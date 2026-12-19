#include "osd_search.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "bounded_best.hpp"

namespace feed {
namespace {

std::vector<Cost> column_weights(const std::vector<double>& priors) {
    std::vector<Cost> weights;
    weights.reserve(priors.size());
    for (double p : priors) weights.push_back(to_cost(std::log((1 - p) / p)));
    return weights;
}

}  // namespace

/// Free columns a > b flipped on top of the OSD-0 word; -1 stands for none.
struct OsdSearch::Pair {
    Cost cost;
    int a, b;
    bool operator<(const Pair& o) const {
        return std::tie(cost, a, b) < std::tie(o.cost, o.a, o.b);
    }
};

struct OsdSearch::Triple {
    Cost cost;
    int a, b, c;
    bool operator<(const Triple& o) const {
        return std::tie(cost, a, b, c) < std::tie(o.cost, o.a, o.b, o.c);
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
      weights_(column_weights(problem.priors)),
      column_labels_(problem.column_labels()),
      uniform_weights_(std::all_of(weights_.begin(), weights_.end(),
                                   [&](Cost w) { return w == weights_.front(); })),
      builder_(problem.columns, problem.num_rows),
      move_tables_(std::move(moves)),
      moves_(move_tables_->moves, move_tables_->moves_of_column, weights_, num_columns_,
             settings.two_step_moves),
      tabulated_cost_(words_for(problem.num_rows)),
      word_(num_columns_),
      combination_(words_for(problem.num_rows)),
      dependency_(words_for(problem.num_rows)) {
    if (settings_.shortlist < 1) throw std::invalid_argument("shortlist must be at least 1");
    if (std::any_of(weights_.begin(), weights_.end(), [](Cost w) { return w < 0; }))
        throw std::invalid_argument("priors above 1/2 are not supported");
}

Label OsdSearch::label(std::span<const uint8_t> word) const {
    Label result = 0;
    for (int j = 0; j < num_columns_; ++j)
        if (word[j]) result ^= column_labels_[j];
    return result;
}

double OsdSearch::score(std::span<const uint8_t> word) {
    Cost cost = 0;
    for (int j = 0; j < num_columns_; ++j)
        if (word[j]) cost += weights_[j];
    double bonus = 0.0;
    if (settings_.degeneracy_score && !support_order_) {
        bonus = moves_.degeneracy_bonus(word);
    } else if (settings_.degeneracy_score) {
        support_.clear();
        for (int j = 0; j < num_columns_; ++j)
            if (word[j]) support_.push_back(j);
        bonus = moves_.sparse_degeneracy_bonus(support_);
    }
    return -from_cost(cost) + bonus;
}

void OsdSearch::expand(const InformationSet& set, std::span<const int> free_indices) {
    std::copy(set.center.begin(), set.center.end(), combination_.begin());
    std::fill(word_.begin(), word_.end(), 0);
    for (int f : free_indices) {
        xor_into(combination_.data(), set.dependency(f, dependency_.data()), set.num_words);
        word_[set.free_columns[f]] ^= 1;
    }
    for_each_bit(combination_.data(), set.num_words,
                 [&](int pivot) { word_[set.pivots[pivot]] ^= 1; });
}

void OsdSearch::consider_word(Candidate& best, std::vector<DescendedCandidate>* shortlist) {
    DescendedCandidate* entry = shortlist ? &shortlist->emplace_back() : nullptr;
    if (entry && settings_.keep_raw_supports)
        for (int j = 0; j < num_columns_; ++j)
            if (word_[j]) entry->raw_support.push_back(j);
    moves_.greedy_descent(word_);
    if (entry) {
        for (int j = 0; j < num_columns_; ++j) {
            if (!word_[j]) continue;
            entry->support.push_back(j);
            entry->cost += weights_[j];
            entry->label ^= column_labels_[j];
        }
    }
    // an equal score never replaces `best`, so a word already scored changes nothing
    for (const auto& seen : scored_)
        if (seen == word_) return;
    scored_.push_back(word_);
    const double value = score(word_);
    if (value > best.score) {
        best.score = value;
        best.word = word_;
    }
}

template <typename PivotCost>
std::vector<OsdSearch::Pair> OsdSearch::cheapest_pairs(const PivotCost& cost,
                                                       const CancelFlag* cancel) const {
    const InformationSet& set = current_;
    const int num_free = set.num_free();
    const int num_paired =
        settings_.pair_columns < 0 ? num_free : std::min(settings_.pair_columns, num_free);
    BoundedBest<Pair> list(settings_.shortlist);
    const Cost center_cost = cost(set.center.data());
    list.offer({center_cost, -1, -1});

    // cost of a free column alone, and together with its dependency
    std::vector<Cost> free_weight(num_paired), flip_cost(num_paired);
    for (int b = 0; b < num_paired; ++b) {
        free_weight[b] = weight_of_free(set, b);
        flip_cost[b] = cost(set.dependency(b)) + free_weight[b];
    }

    // Order 1 beyond the paired columns. With sparse combinations a dependency changes few words
    // of the center, so the cost of a single flip is that of the center corrected on these words
    // (exact: costs are integers). With dense ones a cheap lower bound screens the flips first:
    // the pivots of the center that a flip clears lower the cost by their weights, and every other
    // pivot it flips raises it by at least the smallest pivot weight. A flip whose bound exceeds
    // the worst cost kept cannot enter the list.
    std::vector<Cost> center_word_cost(set.num_words);
    for (int t = 0; t < set.num_words; ++t) center_word_cost[t] = cost.word(t, set.center[t]);
    Cost min_pivot_weight = std::numeric_limits<Cost>::max();
    for (int column : set.pivots) min_pivot_weight = std::min(min_pivot_weight, weights_[column]);
    std::vector<Word> dependency(set.num_words), touched(words_for(set.num_words));
    for (int a = num_paired; a < num_free; ++a) {
        if (cancelled(cancel)) return list.take_sorted();
        if (!set.sparse()) {
            const Word* dependency_a = set.dependency(a, dependency.data());
            const Cost free_cost = weight_of_free(set, a);
            if (list.full()) {
                Cost lower = center_cost + free_cost;
                for (int t = 0; t < set.num_words; ++t) {
                    lower += min_pivot_weight * std::popcount(dependency_a[t]);
                    for (Word x = dependency_a[t] & set.center[t]; x != 0; x &= x - 1)
                        lower -= weights_[set.pivots[kWordBits * t + std::countr_zero(x)]] +
                                 min_pivot_weight;
                }
                if (lower > list.worst().cost) continue;
            }
            list.offer({cost(set.center.data(), dependency_a) + free_cost, a, -1});
            continue;
        }
        set.add_dependency(a, dependency.data(), touched.data());
        Cost cost_a = center_cost + weight_of_free(set, a);
        for (size_t i = 0; i < touched.size(); ++i) {
            for (Word x = touched[i]; x != 0; x &= x - 1) {
                const int t = kWordBits * static_cast<int>(i) + std::countr_zero(x);
                cost_a += cost.word(t, set.center[t] ^ dependency[t]) - center_word_cost[t];
                dependency[t] = 0;
            }
            touched[i] = 0;
        }
        list.offer({cost_a, a, -1});
    }

    std::vector<Word> with_a(set.num_words);
    for (int a = 0; a < num_paired; ++a) {
        if (cancelled(cancel)) break;
        const Word* dependency_a = set.dependency(a);
        for (int t = 0; t < set.num_words; ++t) with_a[t] = set.center[t] ^ dependency_a[t];
        const Cost cost_a = cost(with_a.data()) + weight_of_free(set, a);
        list.offer({cost_a, a, -1});
        // nothing above this cost can enter the list any more
        Cost limit = list.full() ? list.worst().cost : std::numeric_limits<Cost>::max();
        const Cost free_cost_a = weight_of_free(set, a);
        for (int b = 0; b < a; ++b) {
            // triangle inequality: the pair costs at least |cost_a - flip_cost[b]|
            if (std::abs(cost_a - flip_cost[b]) > limit) continue;
            const Cost cost_ab =
                cost(with_a.data(), set.dependency(b)) + free_cost_a + free_weight[b];
            if (cost_ab > limit) continue;
            list.offer({cost_ab, a, b});
            if (list.full()) limit = list.worst().cost;
        }
    }
    return list.take_sorted();
}

OsdSearch::Status OsdSearch::search(std::span<const uint8_t> syndrome, std::span<const double> llrs,
                                    Candidate& best, const CancelFlag* cancel,
                                    std::vector<DescendedCandidate>* shortlist) {
    // pairs and the expansion of candidates read the dependencies of the paired columns only
    const Status status = builder_.build(syndrome, llrs, cancel, current_, settings_.pair_columns);
    if (status != Status::kReady) return status;

    std::vector<Pair> pairs;
    if (uniform_weights_) {
        pairs = cheapest_pairs(UniformPivotCost(weights_.front(), current_.num_words), cancel);
    } else {
        tabulated_cost_.assign(weights_, current_.pivots);
        pairs = cheapest_pairs(tabulated_cost_, cancel);
    }

    best.score = -std::numeric_limits<double>::infinity();
    scored_.clear();
    if (shortlist) shortlist->clear();
    for (const Pair& pair : pairs) {
        if (cancelled(cancel)) return Status::kCancelled;
        const int indices[2] = {pair.a, pair.b};
        const size_t count = (pair.a >= 0) + (pair.b >= 0);
        expand(current_, {indices, count});
        consider_word(best, shortlist);
    }
    best.label = label(best.word);
    return Status::kReady;
}

void OsdSearch::save_information_set() { saved_ = current_; }

std::vector<Label> OsdSearch::free_classes(const InformationSet& set, int count) const {
    std::vector<Label> classes(count);
    for (int f = 0; f < count; ++f) {
        classes[f] = column_labels_[set.free_columns[f]];
        for_each_bit(set.dependency(f), set.num_words,
                     [&](int pivot) { classes[f] ^= column_labels_[set.pivots[pivot]]; });
    }
    return classes;
}

template <typename PivotCost>
std::vector<OsdSearch::Triple> OsdSearch::cheapest_triples(const PivotCost& cost,
                                                           const InformationSet& set,
                                                           std::span<const Label> classes,
                                                           Label anchor_class, int max_columns,
                                                           int max_tested) const {
    const int limit = std::min(max_columns, set.num_free());
    // next_other[c]: first free column after c whose class differs from that of c
    std::vector<int> next_other(limit, limit);
    for (int c = limit - 2; c >= 0; --c)
        next_other[c] = classes[c + 1] != classes[c] ? c + 1 : next_other[c + 1];

    BoundedBest<Triple> list(settings_.shortlist);
    std::vector<Word> with_a(set.num_words), with_ab(set.num_words);
    int tested = 0;
    for (int a = 2; a < limit && tested < max_tested; ++a) {
        for (int t = 0; t < set.num_words; ++t) with_a[t] = set.center[t] ^ set.dependency(a)[t];
        for (int b = 1; b < a && tested < max_tested; ++b) {
            for (int t = 0; t < set.num_words; ++t) with_ab[t] = with_a[t] ^ set.dependency(b)[t];
            const Cost free_cost = weight_of_free(set, a) + weight_of_free(set, b);
            const Label excluded = anchor_class ^ classes[a] ^ classes[b];
            for (int c = 0; c < b && tested < max_tested;) {
                if (classes[c] == excluded) {
                    c = next_other[c];
                    continue;
                }
                ++tested;
                list.offer(
                    {cost(with_ab.data(), set.dependency(c)) + free_cost + weight_of_free(set, c),
                     a, b, c});
                ++c;
            }
        }
    }
    return list.take_sorted();
}

Candidate OsdSearch::search_triples(const Candidate& anchor, int max_columns, int max_tested) {
    Candidate best = anchor;
    if (saved_.num_free() == 0) return best;
    // triples run over the first max_columns free columns
    saved_.store_dependencies(max_columns);
    const std::vector<Label> classes =
        free_classes(saved_, std::min(max_columns, saved_.num_free()));
    expand(saved_, {});
    const Label anchor_class = label(word_) ^ label(anchor.word);

    std::vector<Triple> triples;
    if (uniform_weights_) {
        const UniformPivotCost cost(weights_.front(), saved_.num_words);
        triples = cheapest_triples(cost, saved_, classes, anchor_class, max_columns, max_tested);
    } else {
        tabulated_cost_.assign(weights_, saved_.pivots);
        triples = cheapest_triples(tabulated_cost_, saved_, classes, anchor_class, max_columns,
                                   max_tested);
    }
    scored_.clear();
    for (const Triple& triple : triples) {
        const int indices[3] = {triple.a, triple.b, triple.c};
        expand(saved_, indices);
        consider_word(best);
    }
    best.label = label(best.word);
    return best;
}

}  // namespace feed
