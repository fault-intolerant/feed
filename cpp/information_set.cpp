#include "information_set.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <utility>

#include "clones.hpp"

namespace feed {

namespace {

constexpr int kSlots = RowSlots::kSlots;

/// target = the sum of the first `num_words` words of the given rows of `table`, which has
/// `stride` words per row.
void sum_rows(std::span<const int> rows, const Word* table, int stride, int num_words,
              Word* target) {
    const auto row = [&](size_t i) { return table + static_cast<size_t>(rows[i]) * stride; };
    const auto pass = [&](auto term) {
        for (int t = 0; t < num_words; ++t) target[t] = term(t);
    };
    // four rows in the first pass, then one at a time
    const size_t size = rows.size();
    if (size == 0) {
        pass([](int) { return Word{0}; });
    } else if (size == 1) {
        const Word* a = row(0);
        pass([&](int t) { return a[t]; });
    } else if (size == 2) {
        const Word *a = row(0), *b = row(1);
        pass([&](int t) { return a[t] ^ b[t]; });
    } else if (size == 3) {
        const Word *a = row(0), *b = row(1), *c = row(2);
        pass([&](int t) { return a[t] ^ b[t] ^ c[t]; });
    } else {
        const Word *a = row(0), *b = row(1), *c = row(2), *d = row(3);
        pass([&](int t) { return a[t] ^ b[t] ^ c[t] ^ d[t]; });
        for (size_t i = 4; i < size; ++i) {
            const Word* e = row(i);
            pass([&](int t) { return target[t] ^ e[t]; });
        }
    }
}

/// target = the sum of the given vectors of `num_blocks` blocks each.
void sum_vectors(std::span<const Word* const> vectors, int num_blocks, Word* target) {
    for (int t = 0; t < num_blocks * kBlockWords; t += kBlockWords) {
        Word sum[kBlockWords] = {};
        for (const Word* vector : vectors)
            for (int i = 0; i < kBlockWords; ++i) sum[i] ^= vector[t + i];
        std::copy_n(sum, kBlockWords, target + t);
    }
}

/// target += source, the same.
inline void add_blocks(Word* target, const Word* source, int num_blocks) {
    for (int t = 0; t < num_blocks * kBlockWords; t += kBlockWords)
        for (int i = 0; i < kBlockWords; ++i) target[t + i] ^= source[t + i];
}

/// An integer image of the LLR with the same order; -0.0 and +0.0 have the same one, as they
/// compare equal.
uint64_t wide_key(double llr) {
    const uint64_t bits = std::bit_cast<uint64_t>(llr);
    return (bits >> 63) ? 0 - bits : bits | (uint64_t{1} << 63);
}

/// What rounding the LLRs to floats does. kExact: nothing, every LLR is a float. kNear: every LLR
/// that is not a float becomes one of normal size, neither below the least normal float nor
/// infinite, so fewer than 2^31 doubles lie between the two. kFar: anything else, a NaN included.
enum class Rounding { kExact, kNear, kFar };

/// records[i] = the 32-bit image of llrs[i] rounded to a float, above i, unless the result is
/// kFar.
FEED_CLONES Rounding float_keys(const double* llrs, size_t n, uint64_t* records) {
    constexpr size_t kBlock = 256;  // gives up after the first block with a far one
    constexpr float kLeast = std::numeric_limits<float>::min();
    constexpr float kMost = std::numeric_limits<float>::max();
    uint32_t inexact = 0;
    for (size_t begin = 0; begin < n; begin += kBlock) {
        const size_t end = std::min(n, begin + kBlock);
        uint32_t far = 0;
        for (size_t i = begin; i < end; ++i) {
            const float rounded = static_cast<float>(llrs[i]);
            const float size = std::fabs(rounded);
            const uint32_t changed = static_cast<double>(rounded) != llrs[i];
            inexact |= changed;
            far |= changed & !(size >= kLeast && size <= kMost);
            const uint32_t bits = std::bit_cast<uint32_t>(rounded);
            const uint32_t key = (bits >> 31) ? 0 - bits : bits | (uint32_t{1} << 31);
            records[i] = static_cast<uint64_t>(key) << 32 | i;
        }
        if (far != 0) return Rounding::kFar;
    }
    return inexact != 0 ? Rounding::kNear : Rounding::kExact;
}

/// records[i] = the upper half of the image of llrs[i], above i.
FEED_CLONES void upper_keys(const double* llrs, size_t n, uint64_t* records) {
    for (size_t i = 0; i < n; ++i) records[i] = (wide_key(llrs[i]) >> 32) << 32 | i;
}

/// Whether two of the records in a row have the same key.
FEED_CLONES bool has_tie(const uint64_t* records, size_t n) {
    size_t ties = 0;
    for (size_t i = 1; i < n; ++i) ties += (records[i] ^ records[i - 1]) >> 32 == 0;
    return ties != 0;
}

/// A record is a 32-bit key above a column. Stable radix sort of n records by the key; `spare`
/// has room for n more and `tables` is scratch. The columns go to `columns` in the new order. If
/// `keep`, returns the records in that order, in one of the two buffers.
uint64_t* radix_sort(uint64_t* records, uint64_t* spare, size_t n, std::vector<int>& tables,
                     int* columns, bool keep) {
    // The digits of the key have 10, 11 and 11 bits. Records that follow each other often agree
    // in the top one (sign and exponent), and a counter that was just written is slow to read.
    // So the top digit is counted in two tables in turn, and the last pass fills the buckets from
    // both ends: the first half of the records upwards, the second half downwards.
    constexpr int kDigits = 3;
    constexpr int kShift[kDigits] = {32, 42, 53};
    constexpr uint64_t kMask[kDigits] = {1023, 2047, 2047};
    constexpr size_t kTable[kDigits + 2] = {0, 1024, 3072, 5120, 7168};  // where the counts start
    if (n == 0) return records;
    tables.assign(kTable[kDigits + 1], 0);
    const auto digit = [&](uint64_t record, int d) { return (record >> kShift[d]) & kMask[d]; };
    int* const counts = tables.data();
    int* const starts = counts + kTable[kDigits - 1];
    int* const ends = counts + kTable[kDigits];
    const auto count = [&](uint64_t record, int* top) {
        for (int d = 0; d < kDigits - 1; ++d) ++counts[kTable[d] + digit(record, d)];
        ++top[digit(record, kDigits - 1)];
    };
    for (size_t i = 0; i + 1 < n; i += 2) {
        count(records[i], starts);
        count(records[i + 1], ends);
    }
    if (n % 2 != 0) count(records[n - 1], starts);

    for (int d = 0; d < kDigits - 1; ++d) {
        int* next = counts + kTable[d];
        if (next[digit(records[0], d)] == static_cast<int>(n)) continue;  // one value: no move
        int total = 0;
        for (size_t b = 0; b <= kMask[d]; ++b) total += std::exchange(next[b], total);
        for (size_t i = 0; i < n; ++i) spare[next[digit(records[i], d)]++] = records[i];
        std::swap(records, spare);
    }
    int total = 0;
    for (size_t b = 0; b <= kMask[kDigits - 1]; ++b) {
        const int size = starts[b] + ends[b];
        if (size == 0) continue;  // not looked up
        starts[b] = total;
        total += size;
        ends[b] = total;
    }
    const auto last_pass = [&]<typename Entry>(Entry* target) {
        const auto top = [&](uint64_t record) { return digit(record, kDigits - 1); };
        for (size_t i = 0; i < n / 2; ++i) {
            const uint64_t front = records[i], back = records[n - 1 - i];
            target[starts[top(front)]++] = static_cast<Entry>(front);
            target[--ends[top(back)]] = static_cast<Entry>(back);
        }
        if (n % 2 != 0) target[starts[top(records[n / 2])]] = static_cast<Entry>(records[n / 2]);
    };
    if (!keep) {
        last_pass(columns);  // the lower half of a record is the column
        return nullptr;
    }
    last_pass(spare);
    for (size_t i = 0; i < n; ++i) columns[i] = static_cast<int>(spare[i]);
    return spare;
}

/// Copy the records whose key is at most `limit`, or those above it if `above`, in their order to
/// `target`, which has room for n. Returns their number.
size_t select_records(const uint64_t* records, size_t n, uint32_t limit, bool above,
                      uint64_t* target) {
    size_t count = 0;
    for (size_t i = 0; i < n; ++i) {
        target[count] = records[i];
        count += (static_cast<uint32_t>(records[i] >> 32) > limit) == above;
    }
    return count;
}

/// The fingerprint of a row; see InformationSetBuilder.
uint64_t print_of(int row) {
    if (row < 64) return uint64_t{1} << row;
    // splitmix64 of the row: a fixed pseudorandom vector, the same on every platform
    uint64_t z = static_cast<uint64_t>(row) * UINT64_C(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

/// The number of nonzero words.
FEED_CLONES size_t count_nonzero(const Word* words, size_t n) {
    size_t count = 0;
    for (size_t i = 0; i < n; ++i) count += words[i] != 0;
    return count;
}

}  // namespace

InformationSetBuilder::InformationSetBuilder(const SparseLines& columns, int num_rows)
    : columns_(columns),
      num_rows_(num_rows),
      num_words_(words_for(num_rows)),
      num_blocks_((num_words_ + kBlockWords - 1) / kBlockWords),
      images_(static_cast<size_t>(num_rows + 1) * num_words_),
      row_prints_(num_rows + 1, 0),
      masks_(num_rows + 1, 0),
      slots_(columns.size()),
      holders_(static_cast<size_t>(num_rows) * num_words_),
      order_(columns.size()),
      vector_words_(num_words_),
      vector_(num_words_),
      vector_rows_(num_rows) {
    for (int column = 0; column < columns.size(); ++column) {
        int* slots = slots_[column].rows;
        std::fill_n(slots, kSlots, columns[column].size() > kSlots ? -1 : num_rows);
        half_slots_ &= columns[column].size() <= kSlots / 2;
        if (columns[column].size() <= kSlots)
            std::copy(columns[column].begin(), columns[column].end(), slots);
    }
    for (int row = 0; row < num_rows; ++row) row_prints_[row] = print_of(row);
    while (num_words_ > (kWordBits << mask_shift_)) ++mask_shift_;
    InformationSet any;
    build(std::vector<uint8_t>(num_rows, 0), std::vector<double>(columns.size(), 0.0), nullptr, any,
          0);
    rank_ = static_cast<int>(any.pivots.size());
}

bool InformationSetBuilder::syndrome_is_solved() const {
    uint64_t print = 0;
    for (int row : syndrome_rows_) print ^= prints_[row];
    return print == 0;
}

template <int kRows>
inline uint64_t InformationSetBuilder::print_of_remainder(int column) const {
    const int* slots = slots_[column].rows;
    uint64_t print = 0;
    if (slots[0] >= 0) {
        for (int k = 0; k < kRows; ++k) print ^= prints_[slots[k]];
    } else {
        for (int row : columns_[column]) print ^= prints_[row];
    }
    return print;
}

template <size_t kExtent>
inline Word InformationSetBuilder::remainder(std::span<const int, kExtent> rows) {
    Word mask = 0;
    for (int row : rows) mask |= masks_[row];
    for (Word left = mask; left != 0; left &= left - 1) {
        const int begin = std::countr_zero(left) << mask_shift_;
        const int end = std::min(num_words_, begin + (1 << mask_shift_));
        for (int w = begin; w < end; ++w) {
            Word x = 0;
            for (int row : rows) x ^= images_[static_cast<size_t>(row) * num_words_ + w];
            vector_[w] = x;
        }
    }
    return mask;
}

void InformationSetBuilder::insert_pivot(int column, int new_pivot, uint64_t print) {
    const std::span<const int> rows = columns_[column];
    // most columns fill at most half of their slots; the row past the last has an empty image
    const int* slots = slots_[column].rows;
    const Word vector_mask = slots[0] >= 0 && slots[kSlots / 2] == num_rows_
                                 ? remainder(std::span<const int, kSlots / 2>(slots, kSlots / 2))
                                 : remainder(rows);
    // Any row of the remainder can lead the pivot: take the one that the fewest images have, or
    // the highest one if asked.
    int num_vector_words = 0, num_vector_rows = 0, leading_row = -1, fewest = num_rows_ + 1;
    for (Word mask = vector_mask; mask != 0; mask &= mask - 1) {
        const int begin = std::countr_zero(mask) << mask_shift_;
        const int end = std::min(num_words_, begin + (1 << mask_shift_));
        for (int w = begin; w < end; ++w) {
            vector_words_[num_vector_words] = w;
            num_vector_words += vector_[w] != 0;
            for (Word x = vector_[w]; x != 0; x &= x - 1) {
                const int row = kWordBits * w + std::countr_zero(x);
                vector_rows_[num_vector_rows++] = row;
                const int count = holder_counts_[row];
                leading_row = count < fewest ? row : leading_row;
                fewest = std::min(fewest, count);
            }
        }
    }
    if (highest_leads_) {
        leading_row = vector_rows_[num_vector_rows - 1];
        fewest = holder_counts_[leading_row];
    }

    // The combination of the remainder, which becomes that of the leading row: the column, and
    // what the rows of the column that lead a pivot stand for. The expressions in pivots have no
    // bits past the new pivot.
    const int combination_blocks = new_pivot / (kWordBits * kBlockWords) + 1;
    const auto combination_of = [&](int row) {
        return combinations_[static_cast<size_t>(row) * num_blocks_].words;
    };
    if (leading_rows_.size() < rows.size()) leading_rows_.resize(rows.size());
    size_t num_leading = 0;
    for (int row : rows) {
        leading_rows_[num_leading] = combination_of(row);
        num_leading += holder_counts_[row] == 0;
    }
    // Only the combinations of rows that lead a pivot are kept, so this one is written in full.
    Word* combination = combination_of(leading_row);
    sum_vectors({leading_rows_.data(), num_leading}, combination_blocks, combination);
    std::fill(combination + combination_blocks * kBlockWords,
              combination + num_blocks_ * kBlockWords, 0);
    flip_bit(combination, new_pivot);

    // Clear the leading row from an image that has it, by adding the remainder.
    const auto clear_from = [&](int row) {
        Word* image = &images_[static_cast<size_t>(row) * num_words_];
        Word mask = masks_[row];
        if (num_vector_words <= kExactWords && mask_shift_ == 0) {
            for (int k = 0; k < num_vector_words; ++k) {
                const int w = vector_words_[k];
                image[w] ^= vector_[w];
                mask = (mask & ~(Word{1} << w)) | (Word{image[w] != 0} << w);
            }
        } else {
            for (int k = 0; k < num_vector_words; ++k)
                image[vector_words_[k]] ^= vector_[vector_words_[k]];
            mask |= vector_mask;
        }
        masks_[row] = mask;
        prints_[row] ^= print;
        if (row != leading_row) add_blocks(combination_of(row), combination, combination_blocks);
    };
    // That flips the other rows of the remainder in these images. No image gets the leading row
    // again, so its holders are no longer kept.
    const auto holders_of = [&](int row) {
        return &holders_[static_cast<size_t>(row) * num_words_];
    };
    const Word* cleared = holders_of(leading_row);
    if (fewest == 1) {  // the image of the leading row alone
        clear_from(leading_row);
        for (int k = 0; k < num_vector_rows; ++k) {
            const int row = vector_rows_[k];
            if (row == leading_row) continue;
            Word* holders = holders_of(row);
            if (holder_counts_[row] == 1) {
                std::fill_n(holders, num_words_, 0);
                flip_bit(holders, row);
            }
            flip_bit(holders, leading_row);
            ++holder_counts_[row];
        }
    } else {
        for_each_bit(cleared, num_words_, clear_from);
        for (int k = 0; k < num_vector_rows; ++k) {
            const int row = vector_rows_[k];
            if (row == leading_row) continue;
            Word* holders = holders_of(row);
            if (holder_counts_[row] == 1) {  // the row itself, which is not among the cleared ones
                std::copy_n(cleared, num_words_, holders);
                flip_bit(holders, row);
                holder_counts_[row] = fewest + 1;
                continue;
            }
            int count = 0;
            for (int t = 0; t < num_words_; ++t) count += std::popcount(holders[t] ^= cleared[t]);
            holder_counts_[row] = count;
        }
    }
    holder_counts_[leading_row] = 0;
}

void InformationSetBuilder::reset_insertion(InformationSet& result) {
    // Without pivots every row is its own image. On a large matrix the images, the holders and the
    // combinations are most of what a search moves through the caches, so none of them is filled
    // here: an image is zero outside the words of its mask, and rows of the other two are written
    // when they are first needed.
    for (int row = 0; row < num_rows_; ++row) {
        Word* image = &images_[static_cast<size_t>(row) * num_words_];
        for (Word mask = masks_[row]; mask != 0; mask &= mask - 1) {
            const int begin = std::countr_zero(mask) << mask_shift_;
            std::fill(image + begin, image + std::min(num_words_, begin + (1 << mask_shift_)), 0);
        }
        flip_bit(image, row);
        masks_[row] = Word{1} << ((row / kWordBits) >> mask_shift_);
    }
    prints_ = row_prints_;
    holder_counts_.assign(num_rows_ + 1, 1);
    result.pivots.clear();
    result.free_columns.clear();
    complete_ = false;
    next_ = 0;
}

bool InformationSetBuilder::insert_columns(const CancelFlag* cancel, InformationSet& result,
                                           int needed_free) {
    highest_leads_ = false;
    reset_insertion(result);
    if (!scan(cancel, result, needed_free)) return false;
    // A scan that stopped early has solved the syndrome.
    solved_ = !complete_ || syndrome_is_solved();
    if (solved_) return true;

    // The syndrome has no solution. Its center is then what the leading rows make of it, and they
    // are the highest rows of the remainders by definition: insert again from the start.
    highest_leads_ = true;
    reset_insertion(result);
    return scan(cancel, result, -1);
}

bool InformationSetBuilder::scan(const CancelFlag* cancel, InformationSet& result,
                                 int needed_free) {
    return half_slots_ ? scan<kSlots / 2>(cancel, result, needed_free)
                       : scan<kSlots>(cancel, result, needed_free);
}

template <int kRows>
bool InformationSetBuilder::scan(const CancelFlag* cancel, InformationSet& result,
                                 int needed_free) {
    constexpr int kBatch = 32;  // columns
    const size_t num_columns = order_.size();
    int num_pivots = static_cast<int>(result.pivots.size());
    // A column is free if it lies in the span of the pivots before it, so the free columns found
    // so far, their dependencies and, once the syndrome has no remainder, the center are final:
    // no later pivot enters them. With enough free columns the scan can stop there. Whether the
    // syndrome is solved is tested when the free columns suffice, and then after 1, 2, 4, ... more
    // pivots; stopping later than possible changes nothing that is read.
    int test_at = num_pivots, step = 1;  // pivots
    while (next_ < num_columns && num_pivots != rank_) {
        if (cancelled(cancel)) return false;
        if (needed_free >= 0 && result.num_free() >= needed_free && num_pivots >= test_at) {
            if (syndrome_is_solved()) return true;
            test_at = num_pivots + step;
            step *= 2;
        }
        if (next_ == sorted_) sort_rest();
        // order_ is set up to sorted_: all of it after sort_rest()
        const int size = static_cast<int>(std::min<size_t>(sorted_ - next_, kBatch));
        const int* const columns = &order_[next_];
        const int* const later =
            &order_[std::min(next_ + kBatch, sorted_ - size)];  // the next ones
        uint32_t open = 0;  // the columns that are not in the span of the pivots
        for (int k = 0; k < size; ++k) {
            open |= static_cast<uint32_t>(print_of_remainder<kRows>(columns[k]) != 0) << k;
            __builtin_prefetch(&slots_[later[k]]);
        }
        // The first of them is a pivot. A pivot can bring later ones of them into the span, and
        // none out of it.
        for (uint32_t rest = open; rest != 0; rest &= rest - 1) {
            const int column = columns[std::countr_zero(rest)];
            if (const uint64_t print = print_of_remainder<kRows>(column); print != 0) {
                insert_pivot(column, num_pivots++, print);
                result.pivots.push_back(column);
            } else {
                open ^= rest & -rest;
            }
        }
        int free_columns[kBatch], num_free = 0;
        for (int k = 0; k < size; ++k) {
            free_columns[num_free] = columns[k];
            num_free += (open >> k & 1) == 0;
        }
        result.free_columns.insert(result.free_columns.end(), free_columns,
                                   free_columns + num_free);
        next_ += size;
    }
    // all later columns are free
    if (sorted_ < num_columns) sort_rest();
    result.free_columns.insert(result.free_columns.end(), order_.begin() + next_, order_.end());
    next_ = num_columns;
    complete_ = true;
    return true;
}

void InformationSetBuilder::sort_by_llr(std::span<const double> llrs, int needed_free) {
    // The same order as std::stable_sort with <. If every LLR is a float, a stable radix sort by
    // the 32-bit image of the float is all it takes. Otherwise the columns are sorted by a key
    // that never reverses an order, and then every run that shares a key by the 64-bit images of
    // the LLRs. The key is the image of the LLR rounded to a float if every LLR is near its
    // float, else the upper half of the 64-bit image. Either way the 64-bit images of a run lie
    // within 2^32 of each other.
    const size_t n = order_.size();
    keys_.resize(n);
    spare_keys_.resize(n);
    const Rounding rounding = float_keys(llrs.data(), n, keys_.data());
    sorted_ = n;
    if (rounding == Rounding::kExact) {
        // A scan that may stop early reads at most as many columns as it needs free ones and
        // there are pivots, unless the syndrome is not solved by then. If that is less than half
        // of the columns, only those with a key up to a limit are sorted now, and the others when
        // the scan gets there (sort_rest()). Whatever the limit, the order is the same. It is
        // taken from a sample of the keys, where the last column that is expected to be read
        // would lie, and one standard deviation of that place further, sqrt(kSample) / 2 at most.
        constexpr size_t kSample = 64, kDeviation = 4;
        const size_t expected =
            needed_free >= 0 && rank_ >= 0 ? static_cast<size_t>(needed_free) + rank_ : n;
        if (expected < n / 2 && n >= 8 * kSample) {
            uint32_t sample[kSample];
            for (size_t k = 0; k < kSample; ++k)
                sample[k] = static_cast<uint32_t>(keys_[k * n / kSample] >> 32);
            const size_t place = expected * kSample / n + kDeviation;  // below kSample
            std::nth_element(sample, sample + place, sample + kSample);
            limit_key_ = sample[place];
            more_keys_.resize(n);
            sorted_ = select_records(keys_.data(), n, limit_key_, false, spare_keys_.data());
            radix_sort(spare_keys_.data(), more_keys_.data(), sorted_, counts_, order_.data(),
                       false);
            return;
        }
        radix_sort(keys_.data(), spare_keys_.data(), n, counts_, order_.data(), false);
        return;
    }
    if (rounding == Rounding::kFar) upper_keys(llrs.data(), n, keys_.data());
    uint64_t* const sorted =
        radix_sort(keys_.data(), spare_keys_.data(), n, counts_, order_.data(), true);
    uint64_t* const other = sorted == keys_.data() ? spare_keys_.data() : keys_.data();

    // Blocks without two records in a row that share a key are passed over. The records of a run
    // are not read again once it is in order, and both buffers are scratch from there on. The
    // radix sort goes through some 7000 counters whatever the length, so it is for long runs.
    constexpr size_t kBlock = 64, kLong = 256;
    const auto lower = [&](int a, int b) { return wide_key(llrs[a]) < wide_key(llrs[b]); };
    size_t done = 0;  // the runs that begin before it are in order
    for (size_t first = 0; first < n; first += kBlock) {
        const size_t last = std::min(n, first + kBlock);
        size_t begin = std::max(done, first - (first != 0));  // where a run begins
        if (begin >= last || !has_tie(&sorted[begin], last - begin)) continue;
        for (; begin < last; begin = done) {
            const uint64_t key = sorted[begin] >> 32;
            for (done = begin + 1; done < n && sorted[done] >> 32 == key;) ++done;
            const size_t length = done - begin;
            if (length == 1 || std::is_sorted(order_.begin() + begin, order_.begin() + done, lower))
                continue;
            // The images of the run are less than 2^32 above `low`. Its columns ascend, so the
            // order of its records, an image less `low` above the column, is the stable order.
            const double rounded = static_cast<float>(llrs[order_[begin]]);
            const uint64_t low =
                rounding == Rounding::kFar ? key << 32 : wide_key(rounded) - (uint64_t{1} << 31);
            uint64_t* const run = other + begin;
            for (size_t i = 0; i < length; ++i) {
                const uint64_t column = static_cast<uint64_t>(order_[begin + i]);
                run[i] = (wide_key(llrs[column]) - low) << 32 | column;
            }
            if (length >= kLong) {
                radix_sort(run, sorted + begin, length, counts_, &order_[begin], false);
                continue;
            }
            std::sort(run, run + length);
            for (size_t i = 0; i < length; ++i) order_[begin + i] = static_cast<int>(run[i]);
        }
    }
}

void InformationSetBuilder::sort_rest() {
    const size_t n = order_.size();
    const size_t rest = select_records(keys_.data(), n, limit_key_, true, spare_keys_.data());
    radix_sort(spare_keys_.data(), more_keys_.data(), rest, counts_, &order_[sorted_], false);
    sorted_ = n;
}

InformationSetBuilder::Status InformationSetBuilder::build(
    std::span<const uint8_t> syndrome, std::span<const double> llrs, const CancelFlag* cancel,
    InformationSet& result, int stored_dependencies, int needed_free) {
    syndrome_rows_.resize(num_rows_);
    int syndrome_weight = 0;
    for (int row = 0; row < num_rows_; ++row) {
        syndrome_rows_[syndrome_weight] = row;
        syndrome_weight += syndrome[row] != 0;
    }
    syndrome_rows_.resize(syndrome_weight);

    // One buffer goes back and forth between the builder and the set: with one each, taken in turn,
    // twice the memory would go through the caches.
    if (combinations_.empty()) std::swap(result.row_combinations_, combinations_);
    combinations_.resize(static_cast<size_t>(num_rows_ + 1) * num_blocks_);

    sort_by_llr(llrs, needed_free);
    if (!insert_columns(cancel, result, needed_free) || cancelled(cancel))
        return Status::kCancelled;
    finish(result, stored_dependencies);
    return solved_ ? Status::kReady : Status::kInconsistentSyndrome;
}

void InformationSetBuilder::finish(InformationSet& result, int stored_dependencies) {
    const int words =
        complete_ ? num_words_ : std::max(1, words_for(static_cast<int>(result.pivots.size())));
    result.num_words = words;
    result.stride_ = num_blocks_ * kBlockWords;
    // the rows that lead no pivot, among them the one past the last
    for (int row = 0; row <= num_rows_; ++row)
        if (holder_counts_[row] != 0)
            std::fill_n(combinations_.data() + static_cast<size_t>(row) * num_blocks_, num_blocks_,
                        WordBlock{});
    result.center.assign(result.dependency_stride(), 0);
    sum_rows(syndrome_rows_, words_of(combinations_), result.stride_, words, result.center.data());

    // The set takes the combinations; the next build takes them back.
    result.columns_ = &columns_;
    result.slots_ = slots_.data();
    result.half_slots_ = half_slots_;
    std::swap(result.row_combinations_, combinations_);
    // The lists of nonzero words are only read if the combinations are sparse, and a count that
    // passes the limit settles that they are not.
    const size_t most_words = result.pivots.size() * static_cast<size_t>(words) / 8;
    const std::span<const Word> table(words_of(result.row_combinations_),
                                      result.row_combinations_.size() * kBlockWords);
    constexpr size_t kBlock = 512;
    size_t nonzero_words = 0;
    for (size_t begin = 0; begin < table.size() && nonzero_words <= most_words; begin += kBlock)
        nonzero_words += count_nonzero(&table[begin], std::min(kBlock, table.size() - begin));
    result.sparse_ = nonzero_words <= most_words;
    result.combination_offsets_.clear();
    result.combination_words_.clear();
    if (result.sparse_) {
        result.combination_offsets_.assign(num_rows_ + 1, 0);
        for (int row = 0; row < num_rows_; ++row) {
            const Word* combination = result.row_combination(row);
            for (int w = 0; w < words; ++w)
                if (combination[w] != 0) result.combination_words_.push_back(w);
            result.combination_offsets_[row + 1] =
                static_cast<int>(result.combination_words_.size());
        }
    }
    result.store_dependencies(stored_dependencies < 0 ? result.num_free() : stored_dependencies);
}

void InformationSet::compute_dependency(int f, Word* out) const {
    if (!sparse_) {
        sum_rows((*columns_)[free_columns[f]], words_of(row_combinations_), stride_, num_words,
                 out);
        return;
    }
    std::fill_n(out, num_words, 0);
    for (int row : (*columns_)[free_columns[f]]) {
        const Word* combination = row_combination(row);
        for (int k = combination_offsets_[row]; k < combination_offsets_[row + 1]; ++k)
            out[combination_words_[k]] ^= combination[combination_words_[k]];
    }
}

void InformationSet::add_dependency(int f, Word* out, Word* touched) const {
    for (int row : (*columns_)[free_columns[f]]) {
        const Word* combination = row_combination(row);
        for (int k = combination_offsets_[row]; k < combination_offsets_[row + 1]; ++k) {
            const int w = combination_words_[k];
            out[w] ^= combination[w];
            touched[w / kWordBits] |= Word{1} << (w % kWordBits);
        }
    }
}

void InformationSet::store_dependencies(int count) {
    num_stored_ = std::min(count, num_free());
    const size_t stride = dependency_stride();
    if (dependencies_.size() * kBlockWords < num_stored_ * stride)
        dependencies_.resize(num_stored_ * stride / kBlockWords);
    for (int f = 0; f < num_stored_; ++f) {
        Word* dependency = words_of(dependencies_) + f * stride;  // the stride is 0 without rows
        compute_dependency(f, dependency);
        std::fill(dependency + num_words, dependency + stride, 0);
    }
}

}  // namespace feed
