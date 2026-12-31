#include "osd_search.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "bounded_best.hpp"
#include "clones.hpp"

namespace feed {

/// Free columns a > b flipped on top of the OSD-0 word; -1 stands for none.
struct OsdSearch::Pair {
    Cost cost;
    int a, b;
    bool operator<(const Pair& o) const {
        return std::tie(cost, a, b) < std::tie(o.cost, o.a, o.b);
    }
};

OsdSearch::OsdSearch(const Problem& problem, const SearchSettings& settings)
    : OsdSearch(problem, settings,
                std::make_shared<const MoveTables>(problem.moves, problem.num_columns())) {}

OsdSearch::OsdSearch(const Problem& problem, const SearchSettings& settings,
                     std::shared_ptr<const MoveTables> moves)
    : num_rows_(problem.num_rows),
      num_columns_(problem.num_columns()),
      settings_(settings),
      weights_(problem.column_weights()),
      column_labels_(problem.column_labels()),
      uniform_weights_(!weights_.empty() &&
                       std::all_of(weights_.begin(), weights_.end(),
                                   [&](Cost w) { return w == weights_.front(); })),
      builder_(problem.columns, problem.num_rows),
      move_tables_(std::move(moves)),
      moves_(*move_tables_, weights_),
      tabulated_cost_(words_for(problem.num_rows)),
      combination_(words_for(problem.num_rows)),
      dependency_(words_for(problem.num_rows)),
      columns_(words_for(num_columns_), 0) {
    if (settings_.shortlist < 1) throw std::invalid_argument("shortlist must be at least 1");
    if (std::any_of(weights_.begin(), weights_.end(), [](Cost w) { return w < 0; }))
        throw std::invalid_argument("priors above 1/2 are not supported");
}

void OsdSearch::set_weights(std::span<const float> weights) {
    for (size_t j = 0; j < weights_.size(); ++j) weights_[j] = to_cost(weights[j]);
    uniform_weights_ = false;
    moves_.weights_changed();
}

void OsdSearch::lower(DescendedCandidate& word) {
    word.cost = moves_.descend_support(word.support);
    word.label = 0;
    for (int column : word.support) word.label ^= column_labels_[column];
}

Label OsdSearch::label(std::span<const uint8_t> word) const {
    Label result = 0;
    for (int j = 0; j < num_columns_; ++j)
        if (word[j]) result ^= column_labels_[j];
    return result;
}

double OsdSearch::score(std::span<const uint8_t> word) const {
    Cost cost = 0;
    for (int j = 0; j < num_columns_; ++j)
        if (word[j]) cost += weights_[j];
    return -from_cost(cost);
}

void OsdSearch::expand(const InformationSet& set, std::span<const int> free_indices) {
    std::copy_n(set.center.begin(), set.num_words, combination_.begin());
    for (int f : free_indices) {
        xor_into(combination_.data(), set.dependency(f, dependency_.data()), set.num_words);
        flip_bit(columns_.data(), set.free_columns[f]);
    }
    for_each_bit(combination_.data(), set.num_words,
                 [&](int pivot) { flip_bit(columns_.data(), set.pivots[pivot]); });
    // the bitmap is read in order, which is cheaper than sorting the columns
    support_.clear();
    for (size_t t = 0; t < columns_.size(); ++t) {
        for (Word rest = columns_[t]; rest != 0; rest &= rest - 1)
            support_.push_back(kWordBits * static_cast<int>(t) + std::countr_zero(rest));
        columns_[t] = 0;
    }
}

// Blocks of 2, 4 and 8 words as one value each; the compiler splits them into the registers of
// the instruction set.
typedef Word Block2 __attribute__((vector_size(2 * sizeof(Word))));
typedef Word Block4 __attribute__((vector_size(4 * sizeof(Word))));
typedef Word Block8 __attribute__((vector_size(8 * sizeof(Word))));

// Blocks are passed by reference: by value they would be passed in other ways by the copies of a
// function for the different instruction sets.
/// Block i of a bit vector
template <typename Block>
__attribute__((always_inline)) inline void load(Block& block, const Word* words, int i) {
    std::memcpy(&block, words + i * (sizeof(Block) / sizeof(Word)), sizeof(Block));
}
/// Replaces every word of a block by the number of its bits.
template <typename Block>
__attribute__((always_inline)) inline void count_bits(Block& x) {
#if __has_builtin(__builtin_elementwise_popcount)
    x = __builtin_elementwise_popcount(x);
#else
    Word words[sizeof(Block) / sizeof(Word)];
    std::memcpy(words, &x, sizeof(Block));
    for (Word& word : words) word = __builtin_popcountll(word);
    std::memcpy(&x, words, sizeof(Block));
#endif
}

/// The sum of the words of a block, modulo 2^64.
template <typename Block>
__attribute__((always_inline)) inline Cost sum_of_words(const Block& x) {
    Word words[sizeof(Block) / sizeof(Word)], total = 0;
    std::memcpy(words, &x, sizeof(Block));
    for (const Word word : words) total += word;
    return static_cast<Cost>(total);
}

// Two bounds on what flipping pivots changes in the cost of the center, where a pivot of the center
// counts negative. They only count bits, block by block: add() takes the pivots x in block i of a
// vector into the sums of the vector, and total() is the bound that these sums give.

/// One cost for all pivots of the center and one for all others: good if the weights are alike.
struct PivotExtremes {
    const Word* center;
    Cost cleared, added;  // of a pivot of the center, which is negative, and of another one

    template <typename Block>
    struct Sums {
        Block all = {}, cleared = {};
    };
    template <typename Block>
    __attribute__((always_inline)) void add(Sums<Block>& sums, const Block& x, int i) const {
        Block count;
        load(count, center, i);
        count &= x;
        count_bits(count);
        sums.cleared += count;
        count = x;
        count_bits(count);
        sums.all += count;
    }
    template <typename Block>
    __attribute__((always_inline)) Cost total(const Sums<Block>& sums) const {
        const Cost num_cleared = sum_of_words(sums.cleared);
        return cleared * num_cleared + added * (sum_of_words(sums.all) - num_cleared);
    }
};

/// Every pivot at its own cost, in steps of `unit`: whole numbers from kLeast to kMost. Plane j has
/// bit j of all these numbers (two's complement), a bit per pivot, and starts at
/// planes[j * stride].
struct PivotSteps {
    static constexpr int kPlanes = 5, kLeast = -16, kMost = 15;
    const Word* planes;
    int stride;
    Cost unit;

    template <typename Block>
    struct Sums {
        Block steps = {};  // modulo 2^64
    };
    template <typename Block>
    __attribute__((always_inline)) void add(Sums<Block>& sums, const Block& x, int i) const {
        for (int j = 0; j < kPlanes; ++j) {
            Block count;
            load(count, planes + j * stride, i);
            count &= x;
            count_bits(count);
            if (j < kPlanes - 1)
                sums.steps += count << j;
            else
                sums.steps -= count << j;
        }
    }
    template <typename Block>
    __attribute__((always_inline)) Cost total(const Sums<Block>& sums) const {
        return unit * sum_of_words(sums.steps);
    }
};

/// Of the listed rows of a bit matrix, keep in `list` those with
///     offsets[row] - 2 * (upper bound for the pivots that the row shares with x) <= limit
/// and return their number. A row has `stride` words, but only its first row_blocks[row] blocks and
/// the first x_blocks blocks of x can be nonzero.
template <typename Bound>
__attribute__((always_inline)) inline int keep_near_rows(const Word* rows, int stride,
                                                         const int* row_blocks, const Word* x,
                                                         int x_blocks, const Bound& bound,
                                                         const Cost* offsets, Cost limit, int* list,
                                                         int size) {
    int kept = 0;
    for (int k = 0; k < size; ++k) {
        const int index = list[k];
        const Word* row = rows + static_cast<size_t>(index) * stride;
        const int in_both = std::min(row_blocks[index], x_blocks);
        typename Bound::template Sums<Block8> sums;
        for (int i = 0; i < in_both; ++i) {
            Block8 shared, block;
            load(shared, row, i);
            load(block, x, i);
            shared &= block;
            bound.add(sums, shared, i);
        }
        list[kept] = index;
        kept += offsets[index] - 2 * bound.total(sums) <= limit;
    }
    return kept;
}
FEED_POPCOUNT_CLONES int keep_near_rows(const Word* rows, int stride, const int* row_blocks,
                                        const Word* x, int x_blocks, PivotExtremes bound,
                                        const Cost* offsets, Cost limit, int* list, int size) {
    return keep_near_rows<PivotExtremes>(rows, stride, row_blocks, x, x_blocks, bound, offsets,
                                         limit, list, size);
}
FEED_POPCOUNT_CLONES int keep_near_rows(const Word* rows, int stride, const int* row_blocks,
                                        const Word* x, int x_blocks, PivotSteps bound,
                                        const Cost* offsets, Cost limit, int* list, int size) {
    return keep_near_rows<PivotSteps>(rows, stride, row_blocks, x, x_blocks, bound, offsets, limit,
                                      list, size);
}

/// Of the listed free columns, keep those with
///     base + their own weight + (lower bound for the first blocks of their dependency) <= limit
/// and return their number.
template <typename Block, int kBlocks, int kRows, typename Bound>
__attribute__((always_inline)) inline int keep_cheap_flips(const InformationSet& set,
                                                           const Cost* weights, const Bound& bound,
                                                           Cost base, Cost limit, int* list,
                                                           int size) {
    int kept = 0;
    for (int k = 0; k < size; ++k) {
        const int f = list[k];
        Block sum[kBlocks] = {};
        const auto add = [&](int row) __attribute__((always_inline)) {
            const Word* combination = set.row_combination(row);
            for (int i = 0; i < kBlocks; ++i) {
                Block block;
                load(block, combination, i);
                sum[i] ^= block;
            }
        };
        // always the same number of rows, if there are not too many: no branch to predict
        const RowSlots& slots = set.slots_of_free(f);
        if (slots.rows[0] >= 0) {
            for (int i = 0; i < kRows; ++i) add(slots.rows[i]);
        } else {
            for (int row : set.rows_of_free(f)) add(row);
        }
        typename Bound::template Sums<Block> sums;
        for (int i = 0; i < kBlocks; ++i) bound.add(sums, sum[i], i);
        list[kept] = f;
        kept += base + weights[set.free_columns[f]] + bound.total(sums) <= limit;
    }
    return kept;
}
/// The same with a `width` of 1, 2, 4, 8 or 16 words, at most the stride of the set.
template <typename Bound>
__attribute__((always_inline)) inline int keep_cheap_flips(int width, const InformationSet& set,
                                                           const Cost* weights, const Bound& bound,
                                                           Cost base, Cost limit, int* list,
                                                           int size) {
    const auto keep = [&]<typename Block, int kBlocks>() __attribute__((always_inline)) {
        constexpr int kSlots = RowSlots::kSlots;
        return set.half_slots() ? keep_cheap_flips<Block, kBlocks, kSlots / 2>(
                                      set, weights, bound, base, limit, list, size)
                                : keep_cheap_flips<Block, kBlocks, kSlots>(set, weights, bound,
                                                                           base, limit, list, size);
    };
    switch (width) {
        case 1:
            return keep.template operator()<Word, 1>();
        case 2:
            return keep.template operator()<Block2, 1>();
        case 4:
            return keep.template operator()<Block4, 1>();
        case 8:
            return keep.template operator()<Block8, 1>();
        default:
            return keep.template operator()<Block8, 2>();
    }
}
FEED_POPCOUNT_CLONES int keep_cheap_flips(int width, const InformationSet& set, const Cost* weights,
                                          PivotExtremes bound, Cost base, Cost limit, int* list,
                                          int size) {
    return keep_cheap_flips<PivotExtremes>(width, set, weights, bound, base, limit, list, size);
}
FEED_POPCOUNT_CLONES int keep_cheap_flips(int width, const InformationSet& set, const Cost* weights,
                                          PivotSteps bound, Cost base, Cost limit, int* list,
                                          int size) {
    return keep_cheap_flips<PivotSteps>(width, set, weights, bound, base, limit, list, size);
}

/// Write first + i for the bits i of x, in increasing order, to `out`, which needs room for 4
/// numbers more than x has bits. Returns the end of what was written.
inline int* list_bits(Word x, int first, int* out) {
    int* const end = out + std::popcount(x);
    // four without a branch on x, which is enough for most words; the surplus is overwritten
    for (int i = 0; i < 4; ++i) {
        out[i] = first + std::countr_zero(x);
        x &= x - 1;
    }
    for (out += 4; x != 0; x &= x - 1) *out++ = first + std::countr_zero(x);
    return end;
}

// Planes of a bit-sliced counter: counts up to 2^16 - 1.
constexpr int kMaxPlanes = 16;

/// Adds to the bit-sliced counters `plane` (num_planes >= 3 bits, a block of columns each), for
/// every listed row of the bit matrix `table`, one in the columns that the row has. A row is
/// `stride` words after the one before, and the list has a multiple of 8 rows.
template <typename Block>
__attribute__((always_inline)) inline void add_rows(Block* plane, int num_planes, const Word* table,
                                                    size_t stride, const int* rows, int count) {
    // Eight rows at a time: seven adders of three bits each leave the sum in three planes and a
    // carry for the higher ones.
    for (int k = 0; k < count; k += 8) {
        Block row[8];
        for (int i = 0; i < 8; ++i)
            std::memcpy(&row[i], table + rows[k + i] * stride, sizeof(Block));
        Block sum = plane[0];
        const Block two_a = (sum & row[0]) | (row[1] & (sum ^ row[0]));
        sum ^= row[0] ^ row[1];
        const Block two_b = (sum & row[2]) | (row[3] & (sum ^ row[2]));
        sum ^= row[2] ^ row[3];
        const Block two_c = (sum & row[4]) | (row[5] & (sum ^ row[4]));
        sum ^= row[4] ^ row[5];
        const Block two_d = (sum & row[6]) | (row[7] & (sum ^ row[6]));
        plane[0] = sum ^ row[6] ^ row[7];
        sum = plane[1];
        const Block four_a = (sum & two_a) | (two_b & (sum ^ two_a));
        sum ^= two_a ^ two_b;
        const Block four_b = (sum & two_c) | (two_d & (sum ^ two_c));
        plane[1] = sum ^ two_c ^ two_d;
        sum = plane[2];
        Block carry = (sum & four_a) | (four_b & (sum ^ four_a));
        plane[2] = sum ^ four_a ^ four_b;
        for (int j = 3; j < num_planes; ++j) {
            const Block up = plane[j] & carry;
            plane[j] ^= carry;
            carry = up;
        }
    }
}

/// One block of columns of a bit matrix `table` stored by rows: a counter per column, bit-sliced.
/// It starts at the number whose bit j is in start[j] (the first start_planes bits, a block
/// each) and adds 2^x_shift for every row of the first list that has the column, and y_weight
/// < 8 times the number 2^y_planes - 1 less the rows of the second list that have it. The lists
/// are as for add_rows, and the second has less than 2^y_planes rows, or y_planes is 0 and it
/// is not read. Bit b of `out` tells whether the counter of column b reaches `threshold`. No
/// counter may exceed num_planes bits, which is at least x_shift + 3 and at most kMaxPlanes.
template <typename Block>
__attribute__((always_inline)) inline void count_columns(const Word* table, size_t stride,
                                                         const Word* start, int start_planes,
                                                         const int* x_rows, int num_x, int x_shift,
                                                         const int* y_rows, int num_y, int y_weight,
                                                         int y_planes, int num_planes,
                                                         uint32_t threshold, Word* out) {
    Block plane[kMaxPlanes];
    for (int j = 0; j < num_planes; ++j) {
        if (j < start_planes)
            std::memcpy(&plane[j], start + j * (sizeof(Block) / sizeof(Word)), sizeof(Block));
        else
            plane[j] = Block{};
    }
    add_rows(plane + x_shift, num_planes - x_shift, table, stride, x_rows, num_x);
    if (y_planes > 0) {
        // the rows of the second list are counted on their own, and what the count lacks is
        // added once per bit of y_weight
        Block held[kMaxPlanes];
        for (int j = 0; j < y_planes; ++j) held[j] = Block{};
        add_rows(held, y_planes, table, stride, y_rows, num_y);
        for (int bit = 0; bit < 3; ++bit) {
            if (((y_weight >> bit) & 1) == 0) continue;
            Block carry = Block{};
            for (int j = 0; j < y_planes; ++j) {
                const Block sum = plane[bit + j], lacking = ~held[j];
                plane[bit + j] = sum ^ lacking ^ carry;
                carry = (sum & lacking) | (carry & (sum ^ lacking));
            }
            for (int j = bit + y_planes; j < num_planes; ++j) {
                const Block up = plane[j] & carry;
                plane[j] ^= carry;
                carry = up;
            }
        }
    }
    // compare from the highest bit down
    Block above = Block{}, equal = ~Block{};
    for (int j = num_planes - 1; j >= 0; --j) {
        if ((threshold >> j) & 1) {
            equal &= plane[j];
        } else {
            above |= equal & plane[j];
            equal &= ~plane[j];
        }
    }
    above |= equal;
    std::memcpy(out, &above, sizeof(Block));
}

using CountBlock = void(const Word*, size_t, const Word*, int, const int*, int, int, const int*,
                        int, int, int, int, uint32_t, Word*);
void count_block_1(const Word* table, size_t stride, const Word* start, int start_planes,
                   const int* x_rows, int num_x, int x_shift, const int* y_rows, int num_y,
                   int y_weight, int y_planes, int num_planes, uint32_t threshold, Word* out) {
    count_columns<Word>(table, stride, start, start_planes, x_rows, num_x, x_shift, y_rows, num_y,
                        y_weight, y_planes, num_planes, threshold, out);
}
void count_block_2(const Word* table, size_t stride, const Word* start, int start_planes,
                   const int* x_rows, int num_x, int x_shift, const int* y_rows, int num_y,
                   int y_weight, int y_planes, int num_planes, uint32_t threshold, Word* out) {
    count_columns<Block2>(table, stride, start, start_planes, x_rows, num_x, x_shift, y_rows, num_y,
                          y_weight, y_planes, num_planes, threshold, out);
}
FEED_POPCOUNT_CLONES void count_block_4(const Word* table, size_t stride, const Word* start,
                                        int start_planes, const int* x_rows, int num_x, int x_shift,
                                        const int* y_rows, int num_y, int y_weight, int y_planes,
                                        int num_planes, uint32_t threshold, Word* out) {
    count_columns<Block4>(table, stride, start, start_planes, x_rows, num_x, x_shift, y_rows, num_y,
                          y_weight, y_planes, num_planes, threshold, out);
}
FEED_POPCOUNT_CLONES void count_block_8(const Word* table, size_t stride, const Word* start,
                                        int start_planes, const int* x_rows, int num_x, int x_shift,
                                        const int* y_rows, int num_y, int y_weight, int y_planes,
                                        int num_planes, uint32_t threshold, Word* out) {
    count_columns<Block8>(table, stride, start, start_planes, x_rows, num_x, x_shift, y_rows, num_y,
                          y_weight, y_planes, num_planes, threshold, out);
}

template <typename PivotCost>
std::vector<OsdSearch::Pair> OsdSearch::cheapest_pairs(PivotCost& cost,
                                                       const CancelFlag* cancel) const {
    const InformationSet& set = current_;
    const int num_words = set.num_words;
    const Word* center = set.center.data();
    const int num_free = set.num_free();
    const int num_paired =
        settings_.pair_columns < 0 ? num_free : std::min(settings_.pair_columns, num_free);
    const int num_single = settings_.single_columns < 0
                               ? num_free
                               : std::clamp(settings_.single_columns, num_paired, num_free);
    // The list keeps the cheapest words under a total order, so it does not depend on the order
    // of the offers, and a word above the worst cost kept by a full list need not be offered.
    BoundedBest<Pair> list(settings_.shortlist);
    constexpr Cost kNoLimit = std::numeric_limits<Cost>::max();
    const auto limit_of_list = [&] { return list.full() ? list.worst().cost : kNoLimit; };

    Cost min_pivot_weight = std::numeric_limits<Cost>::max(), max_pivot_weight = 0;
    for (int column : set.pivots) {
        min_pivot_weight = std::min(min_pivot_weight, weights_[column]);
        max_pivot_weight = std::max(max_pivot_weight, weights_[column]);
    }
    // The bounds below take sums of pivot weights, up to a few times that of all pivots. With a
    // pivot so heavy that such a sum could overflow (a prior of zero, which the Python interface
    // rejects), every word is costed instead; that is exact as long as the cost of a word fits.
    if (max_pivot_weight > kCostInfinity / (4 * kWordBits * std::max<Cost>(num_words, 1))) {
        cost.tabulate(num_words);
        const auto cost_of = [&](const Word* u, const Word* v) {
            Cost total = 0;
            for (int t = 0; t < num_words; ++t) {
                const Word x = v != nullptr ? u[t] ^ v[t] : u[t];
                if (x != 0) total += cost.word(t, x);
            }
            return total;
        };
        list.offer({cost_of(center, nullptr), -1, -1});
        std::vector<Word> scratch(num_words), with_a(num_words);
        for (int a = 0; a < num_single; ++a) {
            if (cancelled(cancel)) break;
            const Word* dependency_a = set.dependency(a, scratch.data());
            for (int t = 0; t < num_words; ++t) with_a[t] = center[t] ^ dependency_a[t];
            const Cost free_cost = weight_of_free(set, a);
            list.offer({cost_of(with_a.data(), nullptr) + free_cost, a, -1});
            for (int b = 0; b < a && a < num_paired; ++b) {
                const Cost cost_ab =
                    cost_of(with_a.data(), set.dependency(b)) + free_cost + weight_of_free(set, b);
                list.offer({cost_ab, a, b});
            }
        }
        return list.take_sorted();
    }

    // A free column depends only on the pivots found before it, and the center mostly on the
    // likeliest ones, so both lie in the first words: the center ends after center_words words
    // and the dependency of paired column b after length[b]. Most costs are taken in these
    // words, which are tabulated.
    int center_words = num_words;
    while (center_words > 0 && center[center_words - 1] == 0) --center_words;
    std::vector<int> length(num_paired);
    int longest = 0;
    size_t num_pivots = 0;  // in all dependencies of paired columns
    for (int b = 0; b < num_paired; ++b) {
        const Word* dependency_b = set.dependency(b);
        int size = num_words;
        while (size >= 4 && (dependency_b[size - 1] | dependency_b[size - 2] |
                             dependency_b[size - 3] | dependency_b[size - 4]) == 0)
            size -= 4;
        while (size > 0 && dependency_b[size - 1] == 0) --size;
        length[b] = size;
        longest = std::max(longest, size);
        for (int t = 0; t < size; ++t) num_pivots += std::popcount(dependency_b[t]);
    }
    // From here on cost.word(t, x) is what flipping the pivots x of word t in the center changes in
    // its cost: costs are integers, so a cost is exactly that of the center plus the changes.
    cost.tabulate(std::max(center_words, longest), center);

    // center_after[t]: cost of the pivots of the center in the words from t on
    const int stride = set.dependency_stride();  // num_words, rounded up to whole blocks
    std::vector<Cost> center_after(stride + 1, 0);
    for (int t = center_words - 1; t >= 0; --t)
        center_after[t] = center_after[t + 1] - cost.word(t, center[t]);
    const Cost center_cost = center_after[0];
    list.offer({center_cost, -1, -1});

    // of the pivots of the center
    Cost center_lightest = std::numeric_limits<Cost>::max(), center_heaviest = 0;
    for_each_bit(center, center_words, [&](int pivot) {
        center_lightest = std::min(center_lightest, weights_[set.pivots[pivot]]);
        center_heaviest = std::max(center_heaviest, weights_[set.pivots[pivot]]);
    });
    if (center_words == 0) center_lightest = 0;

    // Order 1 of the paired columns, whose dependencies are stored in whole blocks. A flip of
    // column b adds pivots to the center and clears others. Offered before the other flips,
    // they make the limit tight from the start.
    static_assert(InformationSet::kWordsPerLine == kBlockWords);
    const Word* const dependencies = num_paired > 0 ? set.dependency(0) : nullptr;
    std::vector<int> blocks(num_paired);
    // The same bits by pivots, for the pairs: `table` has a row of row_words words per pivot,
    // with a bit per paired column whose dependency has the pivot, and at the end an empty row,
    // no_pivot. Its columns are read `width` words at a time: all at once if they fit a block.
    const int width = std::min<int>(
        kBlockWords, std::bit_ceil(static_cast<unsigned>(std::max(words_for(num_paired), 1))));
    const int width_bits = width * kWordBits;
    const int row_words = (num_paired + width_bits - 1) / width_bits * width;
    const int no_pivot = longest * kWordBits;
    std::vector<Word> table((static_cast<size_t>(no_pivot) + 1) * row_words);
    // The rows of the pivots that the flip of column b adds are those from added_rows[b] on in
    // `added_list`, up to added_rows[b + 1], and those of the pivots it clears likewise in
    // `cleared_list`. Each is filled up to a multiple of 8 with the empty row.
    const size_t room = num_pivots + 8 * static_cast<size_t>(num_paired);
    const auto added_list = std::make_unique_for_overwrite<int[]>(room);
    const auto cleared_list = std::make_unique_for_overwrite<int[]>(room);
    std::vector<size_t> added_rows(num_paired + 1, 0), cleared_rows(num_paired + 1, 0);
    std::vector<uint8_t> in_center(static_cast<size_t>(longest) * kWordBits, 0);
    for_each_bit(center, std::min(longest, center_words), [&](int pivot) { in_center[pivot] = 1; });
    std::vector<int> pivots(static_cast<size_t>(longest) * kWordBits + 8);  // of one column
    // single[b]: the cost of the flip; below[b]: the same if the pivots it adds were free twice;
    // single_before[b], below_before[b]: the smallest of each among the columns before b
    std::vector<Cost> single(num_paired), below(num_paired);
    std::vector<Cost> single_before(num_paired), below_before(num_paired);
    Cost least_single = kNoLimit, least_below = kNoLimit, highest_single = 0;
    for (int b = 0; b < num_paired; ++b) {
        const Word* const row = dependencies + static_cast<size_t>(b) * stride;
        blocks[b] = (length[b] + kBlockWords - 1) / kBlockWords;
        Word* const column = table.data() + b / kWordBits;
        int* end = pivots.data();
        for (int t = 0; t < length[b]; ++t) end = list_bits(row[t], t * kWordBits, end);
        // Every pivot is written to both lists, and counts in one.
        int* const added_begin = added_list.get() + added_rows[b];
        int* const cleared_begin = cleared_list.get() + cleared_rows[b];
        size_t num_cleared = 0;
        Cost total = 0, cleared = 0;
        const size_t num = end - pivots.data();
        for (size_t i = 0; i < num; ++i) {
            const int pivot = pivots[i];
            const size_t clears = in_center[pivot];
            added_begin[i - num_cleared] = pivot;
            cleared_begin[num_cleared] = pivot;
            num_cleared += clears;
            const Cost pivot_cost = cost.pivot(pivot);
            total += pivot_cost;
            cleared += pivot_cost & -static_cast<Cost>(clears);
            column[static_cast<size_t>(pivot) * row_words] |= Word{1} << (b % kWordBits);
        }
        const Cost added = total - cleared;
        const auto fill_up = [&](int* list, size_t size) {
            for (; size % 8 != 0; ++size) list[size] = no_pivot;
            return size;
        };
        added_rows[b + 1] = added_rows[b] + fill_up(added_begin, num - num_cleared);
        cleared_rows[b + 1] = cleared_rows[b] + fill_up(cleared_begin, num_cleared);
        single[b] = center_cost + weight_of_free(set, b) + added - cleared;
        below[b] = single[b] - 2 * added;
        list.offer({single[b], b, -1});
        single_before[b] = least_single;
        below_before[b] = least_below;
        least_single = std::min(least_single, single[b]);
        least_below = std::min(least_below, below[b]);
        highest_single = std::max(highest_single, single[b]);
    }

    // Pairs of a with every b < a. Flipping both saves, against the sum of both changes, twice
    // the cost of the pivots that both add, and costs twice that of the pivots of the center
    // that both clear. Both add at most what either adds: the first bound, tested for all b at
    // once. The second bound counts the pivots that the dependencies share: the added ones by
    // the largest pivot weight, the cleared ones by the lightest of the center.
    //
    // The dependencies have few pivots, so the shared ones are counted from the other side: the
    // rows of `table` for the pivots of a are added up in all columns at once, in counters of one
    // bit per plane. Costs are counted in steps, kSteps to twice the largest pivot weight; a
    // pivot of the center that both clear counts y_weight steps. Weights and costs are rounded so
    // that no column is lost, and the columns that pass are tested exactly. `start` has, per
    // `width` words of columns, the bits of highest_start less the steps of single[b] above the
    // lowest (at most highest_start). Any step and any number of planes of `start` give the same
    // pairs; finer steps let fewer columns pass in vain and take more planes.
    constexpr int kStepShift = 2, kSteps = 1 << kStepShift;
    constexpr int kStartPlanes = 12;
    CountBlock* const count_block = width == 1   ? count_block_1
                                    : width == 2 ? count_block_2
                                    : width == 4 ? count_block_4
                                                 : count_block_8;
    // the steps in a cost, rounded down; a cost too large to be multiplied counts less
    const auto floor_steps = [&](Cost value) {
        const Cost capped = std::min(value, kCostInfinity);
        const Cost unit = 2 * max_pivot_weight;
        return kSteps * capped / unit - (kSteps * capped % unit < 0);
    };
    std::vector<Word> start;
    int start_planes = 0, highest_start = 0, y_weight = 0;
    int64_t lowest_step = 0;
    if (num_paired > 1 && max_pivot_weight > 0) {
        lowest_step = floor_steps(least_single);
        start_planes = std::min<int>(
            std::bit_width(static_cast<uint64_t>(floor_steps(highest_single) - lowest_step)),
            kStartPlanes);
        highest_start = (1 << start_planes) - 1;
        y_weight = static_cast<int>(kSteps * center_lightest / max_pivot_weight);
        start.assign(static_cast<size_t>(row_words) * start_planes, 0);
        for (int b = 0; b < num_paired && start_planes > 0; ++b) {
            const int64_t above =
                std::min<int64_t>(floor_steps(single[b]) - lowest_step, highest_start);
            Word* const planes = start.data() +
                                 static_cast<size_t>(b / width_bits) * start_planes * width +
                                 b % width_bits / kWordBits;
            for (int j = 0; j < start_planes; ++j)
                planes[j * width] |= static_cast<Word>((highest_start - above) >> j & 1)
                                     << (b % kWordBits);
        }
    }
    // The planes of PivotSteps for all pivots. Rounded up, the steps are at least what flipping a
    // pivot in the center changes, else at most.
    const auto steps_of_pivots = [&](Cost unit, bool round_up) {
        std::vector<Word> planes(static_cast<size_t>(PivotSteps::kPlanes) * stride);
        for (int pivot = 0; pivot < static_cast<int>(set.pivots.size()); ++pivot) {
            const int t = pivot / kWordBits, bit = pivot % kWordBits;
            const bool negative = center[t] >> bit & 1;
            const Cost weight = weights_[set.pivots[pivot]];
            // the sizes of negative steps are rounded the other way
            const Cost size = (weight + (negative != round_up ? unit - 1 : 0)) / unit;
            const Cost steps = negative ? -size : std::min<Cost>(size, PivotSteps::kMost);
            for (int j = 0; j < PivotSteps::kPlanes; ++j)
                planes[j * stride + t] |= static_cast<Word>(steps >> j & 1) << bit;
        }
        return planes;
    };
    // Both for the pairs and for the flips below, the bound by the extremes is used until it lets
    // many columns pass, which happens if the weights of the pivots differ much, and from then on
    // the one by steps. Its planes are empty before.
    constexpr int kManyNear = 16;
    std::vector<Word> pair_planes;
    // so large that no step is above kMost
    const Cost pair_unit =
        std::max<Cost>(1, (max_pivot_weight + PivotSteps::kMost - 1) / PivotSteps::kMost);
    std::vector<int> near(num_paired);  // the columns b that pass the bounds
    for (int a = 1; a < num_paired; ++a) {
        if (cancelled(cancel)) break;
        // nothing above this cost can enter the list any more
        Cost limit = limit_of_list();
        const Cost change_a = single[a] - center_cost;
        // what single[b], less twice the cost of the shared pivots, may be at most
        const Cost margin = limit == kNoLimit ? kNoLimit : limit - change_a;
        if (single_before[a] - (single[a] - below[a]) > margin || below_before[a] > margin)
            continue;
        const Word* row_a = dependencies + static_cast<size_t>(a) * stride;
        int size = 0;
        const auto take_all = [&] {
            for (int b = 0; b < a; ++b) near[size++] = b;
        };
        if (max_pivot_weight == 0 || margin > kCostInfinity) {
            take_all();
        } else {
            const int num_x = static_cast<int>(added_rows[a + 1] - added_rows[a]);
            const int num_y =
                y_weight == 0 ? 0 : static_cast<int>(cleared_rows[a + 1] - cleared_rows[a]);
            // the cleared pivots that b shares are counted down from this
            const int y_planes = std::bit_width(static_cast<unsigned>(num_y));
            const int64_t y_highest = (int64_t{1} << y_planes) - 1;
            const int64_t highest_count =
                highest_start + int64_t{kSteps} * num_x + y_weight * y_highest;
            // A column b can only be near if its counter reaches this.
            const int64_t needed = highest_start + y_weight * y_highest + lowest_step -
                                   floor_steps(std::max(margin, -kCostInfinity));
            if (needed > highest_count) continue;
            if (highest_count >= (int64_t{1} << kMaxPlanes)) {
                take_all();
            } else {
                const int num_planes = std::max<int>(
                    std::bit_width(static_cast<uint64_t>(highest_count)), kStepShift + 3);
                for (int block = 0; block * width_bits < a; ++block) {
                    Word passed[kBlockWords];
                    count_block(table.data() + block * width, row_words,
                                start.data() + static_cast<size_t>(block) * start_planes * width,
                                start_planes, added_list.get() + added_rows[a], num_x, kStepShift,
                                cleared_list.get() + cleared_rows[a], num_y, y_weight, y_planes,
                                num_planes, static_cast<uint32_t>(std::max<int64_t>(needed, 0)),
                                passed);
                    for (int i = 0; i < width; ++i) {
                        const int first = block * width_bits + i * kWordBits;
                        if (first >= a) break;
                        Word rest = passed[i];
                        if (a - first < kWordBits) rest &= (Word{1} << (a - first)) - 1;
                        for (; rest != 0; rest &= rest - 1)
                            near[size++] = first + std::countr_zero(rest);
                    }
                }
            }
        }
        if (size == 0) continue;
        const auto keep_near = [&](const auto& bound) {
            return keep_near_rows(dependencies, stride, blocks.data(), row_a, blocks[a], bound,
                                  single.data(), margin, near.data(), size);
        };
        if (pair_planes.empty()) {
            size = keep_near(PivotExtremes{center, -center_lightest, max_pivot_weight});
            if (size > kManyNear) pair_planes = steps_of_pivots(pair_unit, true);
        }
        if (!pair_planes.empty())
            size = keep_near(PivotSteps{pair_planes.data(), stride, pair_unit});
        for (int k = 0; k < size; ++k) {
            const int b = near[k];
            const Word* row_b = dependencies + static_cast<size_t>(b) * stride;
            const int in_both = std::min(length[a], length[b]);
            Cost shared = 0;  // of the pivots in both dependencies, those of the center negative
            for (int t = 0; t < in_both; ++t)
                if (const Word x = row_a[t] & row_b[t]; x != 0) shared += cost.word(t, x);
            const Cost cost_ab = change_a + single[b] - 2 * shared;
            if (cost_ab > limit) continue;
            list.offer({cost_ab, a, b});
            limit = limit_of_list();
        }
    }

    // Order 1 beyond the paired columns, last, when the limit is tightest. With sparse
    // combinations a dependency changes few words of the center. With dense ones it is computed a
    // block at a time, as long as a lower bound on the cost of the flip stays within the limit:
    // every pivot the flip adds raises the cost by at least the smallest pivot weight, the pivots
    // of the center it clears lower it by their weights, and the words to come can at most clear
    // their pivots of the center.
    std::vector<Word> dependency(stride), touched(words_for(num_words));
    // The first one or two blocks rule out most flips. They are taken for many columns at a time,
    // against the limit at that time, and the columns that remain are tested from the start.
    constexpr int kFlips = 64, kManyFlips = 16;
    std::vector<Word> flip_planes;
    // so large that no step is below kLeast; a heavy pivot that a flip adds may count too little
    const Cost flip_unit =
        std::max<Cost>(1, (center_heaviest - PivotSteps::kLeast - 1) / -PivotSteps::kLeast);
    int flips[kFlips], num_flips = 0, next_flip = 0;
    const auto keep_cheap = [&](const auto& bound) {
        const auto keep = [&](int width) {
            num_flips = keep_cheap_flips(width, set, weights_.data(), bound,
                                         center_cost - center_after[width], limit_of_list(), flips,
                                         num_flips);
        };
        keep(std::min<int>(std::bit_ceil(static_cast<unsigned>(num_words)), kBlockWords));
        if (num_words >= 2 * kBlockWords) keep(2 * kBlockWords);
    };
    for (int next = num_paired;;) {
        if (next_flip == num_flips) {
            if (next == num_single || cancelled(cancel)) break;
            num_flips = std::min(num_single - next, kFlips);
            std::iota(flips, flips + num_flips, next);
            next += num_flips;
            next_flip = 0;
            if (!set.sparse()) {
                if (flip_planes.empty()) {
                    keep_cheap(PivotExtremes{center, -center_heaviest, min_pivot_weight});
                    if (num_flips > kManyFlips) flip_planes = steps_of_pivots(flip_unit, false);
                }
                if (!flip_planes.empty())
                    keep_cheap(PivotSteps{flip_planes.data(), stride, flip_unit});
            }
            continue;
        }
        const int a = flips[next_flip++];
        const Cost free_cost = weight_of_free(set, a);
        if (set.sparse()) {
            set.add_dependency(a, dependency.data(), touched.data());
            Cost cost_a = center_cost + free_cost;
            for (size_t i = 0; i < touched.size(); ++i) {
                for (Word x = touched[i]; x != 0; x &= x - 1) {
                    const int t = kWordBits * static_cast<int>(i) + std::countr_zero(x);
                    cost_a += cost.word(t, dependency[t]);
                    dependency[t] = 0;
                }
                touched[i] = 0;
            }
            list.offer({cost_a, a, -1});
            continue;
        }
        const Cost limit = limit_of_list();
        const std::span<const int> rows = set.rows_of_free(a);
        // `lower` bounds the cost by the first `done` words. In the first `weighed` of them the
        // cleared pivots count by their weights, in the others by the heaviest of the center,
        // which lowers the bound by at most `slack`: they are weighed once that can decide.
        Cost lower = center_cost + free_cost, slack = 0;
        int done = 0, weighed = 0;
        const auto weigh = [&] {
            for (int t = weighed; t < std::min(done, center_words); ++t) {
                const Word cleared = dependency[t] & center[t];
                lower += center_heaviest * std::popcount(cleared) + cost.word(t, cleared);
            }
            weighed = done;
            slack = 0;
        };
        bool skip = false;
        for (;;) {
            const Cost bound = lower - center_after[done];
            if (bound > limit) {
                skip = true;
                break;
            }
            if (weighed < done && (done == stride || bound + slack > limit)) {
                weigh();
                continue;
            }
            if (done == stride) break;
            Word sum[kBlockWords] = {};
            for (int row : rows) {
                const Word* combination = set.row_combination(row) + done;
                for (int i = 0; i < kBlockWords; ++i) sum[i] ^= combination[i];
            }
            int flipped = 0, cleared = 0;
            for (int i = 0; i < kBlockWords; ++i) {
                dependency[done + i] = sum[i];
                flipped += std::popcount(sum[i]);
                cleared += std::popcount(sum[i] & center[done + i]);
            }
            lower += min_pivot_weight * (flipped - cleared) - center_heaviest * cleared;
            slack += (center_heaviest - center_lightest) * cleared;
            done += kBlockWords;
        }
        if (skip) continue;
        // now `lower` is exact but for the weights of the added pivots
        Cost cost_a = lower;
        for (int t = 0; t < num_words; ++t) {
            const Word added = dependency[t] & ~center[t];
            cost_a += cost.word(t, added) - min_pivot_weight * std::popcount(added);
        }
        list.offer({cost_a, a, -1});
    }
    return list.take_sorted();
}

OsdSearch::Status OsdSearch::search(std::span<const uint8_t> syndrome, std::span<const double> llrs,
                                    std::vector<DescendedCandidate>& shortlist,
                                    const CancelFlag* cancel) {
    // Pairs and the expansion of candidates read the dependencies of the paired columns only, and
    // nothing is read of a free column beyond those that orders 1 and 2 cover.
    const int needed_free = settings_.pair_columns < 0 || settings_.single_columns < 0
                                ? -1
                                : std::max(settings_.pair_columns, settings_.single_columns);
    const Status status =
        builder_.build(syndrome, llrs, cancel, current_, settings_.pair_columns, needed_free);
    if (status != Status::kReady) return status;

    std::vector<Pair> pairs;
    if (uniform_weights_) {
        UniformPivotCost cost(weights_.front());
        pairs = cheapest_pairs(cost, cancel);
    } else {
        tabulated_cost_.assign(weights_, current_.pivots);
        pairs = cheapest_pairs(tabulated_cost_, cancel);
    }

    shortlist.clear();
    for (const Pair& pair : pairs) {
        if (cancelled(cancel)) return Status::kCancelled;
        const int indices[2] = {pair.a, pair.b};
        const size_t count = (pair.a >= 0) + (pair.b >= 0);
        expand(current_, {indices, count});
        DescendedCandidate& word = shortlist.emplace_back();
        if (settings_.keep_raw_supports) word.raw_support = support_;
        word.support = support_;
        lower(word);
    }
    return Status::kReady;
}

}  // namespace feed
