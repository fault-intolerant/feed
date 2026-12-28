#include "free_energy.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace feed {
namespace {

// Bitmaps over the nodes of the recombination get one of these numbers of words, for each of which
// split() is compiled, or as many as they need if that is more. The results do not depend on it.
constexpr std::array<size_t, 10> kRowWords{1, 2, 3, 4, 6, 8, 12, 16, 24, 32};

// appends the sorted support of a ^ b
void append_symmetric_difference(std::span<const int> a, std::span<const int> b,
                                 std::vector<int>& out) {
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] < b[j]) {
            out.push_back(a[i++]);
        } else if (b[j] < a[i]) {
            out.push_back(b[j++]);
        } else {
            ++i;
            ++j;
        }
    }
    out.insert(out.end(), a.begin() + i, a.end());
    out.insert(out.end(), b.begin() + j, b.end());
}

}  // namespace

FreeEnergyEstimator::FreeEnergyEstimator(const Problem& problem, const FreeEnergySettings& settings)
    : FreeEnergyEstimator(
          problem, settings,
          std::make_shared<const MoveTables>(problem.moves, problem.num_columns())) {}

FreeEnergyEstimator::FreeEnergyEstimator(const Problem& problem, const FreeEnergySettings& settings,
                                         std::shared_ptr<const MoveTables> moves)
    : columns_(problem.columns),
      move_tables_(std::move(moves)),
      moves_(move_tables_->moves),
      weights_(problem.column_weights()),
      column_labels_(problem.column_labels()),
      num_rows_(problem.num_rows),
      settings_(settings),
      descent_(*move_tables_, weights_),
      seen_pool_(8192),
      seen_raw_child_(32768),
      used_parent_(2048),
      seen_class_(2048),
      paired_(2048),
      class_index_(2048),
      node_of_column_(weights_.size()),
      last_block_(problem.num_rows, -1),
      word_((weights_.size() + 63) / 64, 0) {
    if (settings.recombination_passes < 0)
        throw std::invalid_argument("recombination_passes must be non-negative");
    if (settings.recombination_classes < 0)
        throw std::invalid_argument("recombination_classes must be non-negative");
    arena_.reserve(16384);
    if (settings_.adaptive_valleys &&
        (settings_.valley_max_expansions != 96 || settings_.valley_max_states != 4096 ||
         settings_.valley_min || settings_.beta != 1.0))
        throw std::invalid_argument(
            "adaptive valleys require valley_min off, 96 expansions, 4096 states and beta=1");
    pool_.reserve(512);
    move_hash_.reserve(moves_.size());
    std::vector<Cost> total;  // weight of each move
    for (int move = 0; move < moves_.size(); ++move) {
        move_hash_.push_back(support_hash(moves_[move]));
        total.push_back(0);
        for (int column : moves_[move]) total[move] += weights_[column];
    }
    const Cost least = -to_cost(settings.valley_collect_window);
    lone_offsets_.push_back(0);
    for (size_t column = 0; column < weights_.size(); ++column) {
        Cost best = std::numeric_limits<Cost>::min();
        for (int move : move_tables_->moves_of_column[static_cast<int>(column)]) {
            const Cost gain = 2 * weights_[column] - total[move];
            if (gain >= least) lone_moves_.push_back({move, gain});
            best = std::max(best, gain);
        }
        lone_best_.push_back(best);
        lone_offsets_.push_back(static_cast<int>(lone_moves_.size()));
    }
}

void FreeEnergyEstimator::collect_touching(std::span<const int> support, Cost least) {
    touching_.clear();
    uint64_t* word = word_.data();
    for (int column : support) word[column >> 6] |= uint64_t{1} << (column & 63);
    const auto in_word = [&](int column) { return word[column >> 6] >> (column & 63) & 1; };
    for (int first : support) {
        const auto begin = static_cast<std::ptrdiff_t>(touching_.size());
        const int lone_begin = lone_offsets_[first];
        const int lone_end = lone_best_[first] < least ? lone_begin : lone_offsets_[first + 1];
        for (int k = lone_begin; k < lone_end; ++k) {
            const MoveGain& lone = lone_moves_[k];
            if (lone.gain < least) continue;
            uint64_t met = 0;
            for (int column : moves_[lone.move]) met += in_word(column);
            if (met == 1) touching_.push_back(lone);
        }
        const size_t with_lone = touching_.size();
        move_tables_->for_each_later_partner(
            first, word, [&](int second, std::span<const int> moves) {
                for (int move : moves) {
                    Cost gain = 0;
                    bool earlier = false;  // met before, with other columns
                    for (int column : moves_[move]) {
                        const bool in = in_word(column);
                        gain += in ? weights_[column] : -weights_[column];
                        earlier |= in && column < second && column != first;
                    }
                    if (!earlier && gain >= least) touching_.push_back({move, gain});
                }
            });
        if (touching_.size() > with_lone)
            std::sort(touching_.begin() + begin, touching_.end(),
                      [](const MoveGain& a, const MoveGain& b) { return a.move < b.move; });
    }
    for (int column : support) word[column >> 6] = 0;
}

Label FreeEnergyEstimator::logical_class(std::span<const int> support) const {
    Label label = 0;
    for (int column : support) label ^= column_labels_[column];
    return label;
}

FreeEnergyEstimator::Entry FreeEnergyEstimator::push_entry(std::span<const int> support,
                                                           uint64_t hash, Cost cost, int slot) {
    const auto offset = static_cast<uint32_t>(arena_.size());
    arena_.insert(arena_.end(), support.begin(), support.end());
    return {offset, static_cast<uint32_t>(support.size()), slot, cost, logical_class(support),
            hash};
}

FreeEnergyEstimator::Decision FreeEnergyEstimator::settle(std::span<const int> support,
                                                          double score, bool explored) const {
    return {{support.begin(), support.end()}, score, explored};
}

FreeEnergyEstimator::Decision FreeEnergyEstimator::estimate(
    std::span<const DescendedCandidate> words, FreeEnergyReport* report) {
    if (words.empty()) throw std::invalid_argument("the estimator needs at least one candidate");
    arena_.clear();
    pool_.clear();
    seen_pool_.clear();
    for (size_t slot = 0; slot < words.size(); ++slot) {
        const DescendedCandidate& word = words[slot];
        const uint64_t hash = support_hash(word.support);
        if (!seen_pool_.insert(hash, static_cast<uint32_t>(pool_.size()))) continue;
        const auto offset = static_cast<uint32_t>(arena_.size());
        arena_.insert(arena_.end(), word.support.begin(), word.support.end());
        pool_.push_back({offset, static_cast<uint32_t>(word.support.size()), static_cast<int>(slot),
                         word.cost, word.label, hash});
    }
    if (report) {
        *report = FreeEnergyReport{};
        report->candidates = static_cast<int>(words.size());
        report->pool_size = static_cast<int>(pool_.size());
    }
    if (pool_.size() == 1) return settle(support_of(pool_[0]), -from_cost(pool_[0].cost), false);
    std::sort(pool_.begin(), pool_.end());

    if (settings_.margin_gate > 0.0) {
        const Label lead = pool_[0].label;
        const Cost lead_cost = pool_[0].cost;
        Cost second_cost = std::numeric_limits<Cost>::max();
        for (size_t i = 1; i < pool_.size(); ++i) {
            if (pool_[i].label != lead) {
                second_cost = pool_[i].cost;
                break;
            }
        }
        const bool settled = second_cost == std::numeric_limits<Cost>::max()
                                 ? from_cost(lead_cost) < settings_.lone_class_energy_limit
                                 : from_cost(second_cost - lead_cost) > settings_.margin_gate;
        if (settled) {
            if (report) report->settled_by_gate = true;
            return settle(support_of(pool_[0]), -from_cost(lead_cost), false);
        }
    }

    if (settings_.recombination_passes > 0) {
        const size_t before = pool_.size();
        recombine();
        if (report) report->children = static_cast<int>(pool_.size() - before);
    }
    auto [support, score] = valleys(report);
    return {std::move(support), score, true};
}

Cost FreeEnergyEstimator::greedy_descent(std::vector<int>& support, Label& label) {
    const Cost cost = descent_.descend_support(support);
    label = logical_class(support);
    return cost;
}

FreeEnergyEstimator::Decision FreeEnergyEstimator::estimate_supports(
    std::span<const std::vector<int>> supports, FreeEnergyReport* report) {
    const int num_columns = static_cast<int>(column_labels_.size());
    words_.resize(supports.size());
    for (size_t k = 0; k < supports.size(); ++k) {
        const std::vector<int>& support = supports[k];
        for (size_t i = 0; i < support.size(); ++i) {
            if (support[i] < 0 || support[i] >= num_columns)
                throw std::invalid_argument("a candidate has a column out of range");
            if (i > 0 && support[i] <= support[i - 1])
                throw std::invalid_argument("supports must be sorted and free of repeats");
        }
        syndrome_.assign(num_rows_, 0);
        for (int column : support)
            for (int row : columns_[column]) syndrome_[row] ^= 1;
        if (k == 0) {
            first_syndrome_.swap(syndrome_);
        } else if (syndrome_ != first_syndrome_) {
            throw std::invalid_argument("candidate " + std::to_string(k) +
                                        " has another syndrome than candidate 0");
        }
        DescendedCandidate& word = words_[k];
        word.support.assign(support.begin(), support.end());
        word.cost = greedy_descent(word.support, word.label);
    }
    return estimate(words_, report);
}

// The nodes are the columns that some parent has, ascending. Words are bitmaps over them here, and
// two nodes are neighbors if their columns share a detector.
void FreeEnergyEstimator::index_parents() {
    for (const Entry& e : parents_)
        for (int column : support_of(e)) word_[column >> 6] |= uint64_t{1} << (column & 63);
    nodes_.clear();
    for (size_t k = 0; k < word_.size(); ++k) {
        for (uint64_t rest = word_[k]; rest != 0; rest &= rest - 1) {
            const int column = static_cast<int>(64 * k) + std::countr_zero(rest);
            node_of_column_[column] = static_cast<int>(nodes_.size());
            nodes_.push_back({column, weights_[column]});
        }
        word_[k] = 0;
    }
    node_words_ = (nodes_.size() + 63) / 64;
    for (size_t words : kRowWords)
        if (node_words_ <= words) {
            node_words_ = words;
            break;
        }
    parent_nodes_.assign(parents_.size() * node_words_, 0);
    for (size_t a = 0; a < parents_.size(); ++a)
        for (int column : support_of(parents_[a])) {
            const int node = node_of_column_[column];
            parent_nodes_[a * node_words_ + (node >> 6)] |= uint64_t{1} << (node & 63);
        }

    if (node_words_ <= kRowWords.back())
        index_rows();
    else
        index_words();
}

void FreeEnergyEstimator::index_rows() {
    // the nodes of each detector as a bitmap; the row of a node is the union over its detectors
    first_block_ += num_blocks_;
    num_blocks_ = 0;
    detector_rows_.clear();
    for (size_t node = 0; node < nodes_.size(); ++node) {
        for (int det : columns_[nodes_[node].column]) {
            if (last_block_[det] < first_block_) {
                detector_rows_.resize(detector_rows_.size() + node_words_, 0);
                last_block_[det] = first_block_ + num_blocks_++;
            }
            detector_rows_[(last_block_[det] - first_block_) * node_words_ + (node >> 6)] |=
                uint64_t{1} << (node & 63);
        }
    }
    rows_.assign(nodes_.size() * node_words_, 0);
    for (size_t node = 0; node < nodes_.size(); ++node) {
        uint64_t* row = &rows_[node * node_words_];
        for (int det : columns_[nodes_[node].column]) {
            const uint64_t* nodes =
                &detector_rows_[(last_block_[det] - first_block_) * node_words_];
            for (size_t k = 0; k < node_words_; ++k) row[k] |= nodes[k];
        }
    }
}

void FreeEnergyEstimator::index_words() {
    // the nodes of each detector, as a chain of the nonzero words of a bitmap
    first_block_ += num_blocks_;
    num_blocks_ = 0;
    blocks_.clear();
    for (size_t node = 0; node < nodes_.size(); ++node) {
        const size_t place = node >> 6;
        for (int det : columns_[nodes_[node].column]) {
            int64_t last = std::max(last_block_[det] - first_block_, int64_t{-1});
            if (last < 0 || blocks_[last].nodes.place != place) {
                blocks_.push_back({{0, place}, last});
                last = num_blocks_++;
                last_block_[det] = first_block_ + last;
            }
            blocks_[last].nodes.bits |= uint64_t{1} << (node & 63);
        }
    }
    neighbor_offsets_.assign(1, 0);
    neighbors_.clear();
    rest_.assign(node_words_, 0);
    for (const auto& [column, weight] : nodes_) {
        places_.clear();
        for (int det : columns_[column]) {
            for (int64_t k = last_block_[det] - first_block_; k >= 0; k = blocks_[k].next) {
                const auto& [bits, place] = blocks_[k].nodes;
                if (rest_[place] == 0) places_.push_back(place);
                rest_[place] |= bits;
            }
        }
        for (size_t place : places_) neighbors_.push_back({std::exchange(rest_[place], 0), place});
        neighbor_offsets_.push_back(static_cast<int>(neighbors_.size()));
    }
}

// Both functions move the nodes of one fragment from `rest` to `fragment`, starting from the given
// nodes of word `first`, and return how many of the `left` nodes remain. This one adds up whole
// rows, level by level.
template <size_t W>
size_t FreeEnergyEstimator::join_rows(size_t first, uint64_t nodes, size_t left, uint64_t* rest,
                                      uint64_t* fragment) const {
    std::array<uint64_t, W> open{}, reached{};  // the last level; the neighbors of all before
    open[first] = nodes;
    for (uint64_t joined = nodes; joined != 0;) {
        for (size_t k = 0; k < W; ++k) {
            rest[k] ^= open[k];
            fragment[k] |= open[k];
            left -= std::popcount(open[k]);
        }
        if (left == 0) break;
        for (size_t k = 0; k < W; ++k)
            for (uint64_t level = open[k]; level != 0; level &= level - 1) {
                const uint64_t* row = &rows_[(64 * k + std::countr_zero(level)) * W];
                for (size_t j = 0; j < W; ++j) reached[j] |= row[j];
            }
        joined = 0;
        for (size_t k = 0; k < W; ++k) joined |= open[k] = reached[k] & rest[k];
    }
    return left;
}

// This one looks only at nonzero words, whose places in the fragment are then in places_.
size_t FreeEnergyEstimator::join_words(size_t first, uint64_t nodes, size_t left, uint64_t* rest,
                                       uint64_t* fragment) {
    places_.clear();
    open_.clear();
    const auto join = [&](uint64_t joined, size_t place) {
        if (fragment[place] == 0) places_.push_back(place);
        rest[place] ^= joined;
        fragment[place] |= joined;
        left -= std::popcount(joined);
        open_.push_back({joined, place});
    };
    join(nodes, first);
    while (!open_.empty() && left > 0) {
        const auto [level, k] = open_.back();
        open_.pop_back();
        for (uint64_t bits = level; bits != 0; bits &= bits - 1) {
            const size_t node = 64 * k + std::countr_zero(bits);
            for (int j = neighbor_offsets_[node]; j < neighbor_offsets_[node + 1]; ++j) {
                const auto& [neighbors, place] = neighbors_[j];
                if (const uint64_t joined = neighbors & rest[place]; joined != 0)
                    join(joined, place);
            }
        }
    }
    return left;
}

// The difference of parents a and b splits into fragments, connected sets of the nodes that only
// one of them has. Fills changed_ with the columns of the fragments that lower the cost of a if
// they take the side of b. W: the number of words of a bitmap over the nodes, 0 for any.
template <size_t W>
FreeEnergyEstimator::Split FreeEnergyEstimator::split(size_t a, size_t b) {
    const size_t words = W ? W : node_words_;
    std::array<uint64_t, 2 * W> local{};
    if (!W) {
        bitmaps_.assign(2 * words, 0);
        places_.clear();
    }
    uint64_t* rest = W ? local.data() : bitmaps_.data();  // the nodes in no fragment yet
    uint64_t* fragment = rest + words;
    const uint64_t *nodes_a = &parent_nodes_[a * words], *nodes_b = &parent_nodes_[b * words];
    size_t left = 0;
    for (size_t k = 0; k < words; ++k) left += std::popcount(rest[k] = nodes_a[k] ^ nodes_b[k]);
    const size_t all = left;
    changed_.clear();
    Split result{0, false};
    for (size_t first = 0; left > 0; ++first) {
        while (rest[first] != 0) {
            // the fragment of the lowest node left; stops as soon as no node is left
            const size_t before = left;
            const uint64_t lowest = rest[first] & -rest[first];
            if constexpr (W != 0) {
                std::fill(fragment, fragment + words, 0);
                left = join_rows<W>(first, lowest, left, rest, fragment);
            } else {
                for (size_t k : places_) fragment[k] = 0;
                left = join_words(first, lowest, left, rest, fragment);
            }
            if (left == 0 && before == all) return result;
            const auto for_each_node = [&](const auto& visit) {
                const auto visit_word = [&](size_t k) {
                    for (uint64_t nodes = fragment[k]; nodes != 0; nodes &= nodes - 1)
                        visit(k, std::countr_zero(nodes));
                };
                if constexpr (W != 0)
                    for (size_t k = first; k < words; ++k) visit_word(k);
                else
                    for (size_t k : places_) visit_word(k);
            };
            Cost gain = 0;  // by taking the side of b
            for_each_node([&](size_t k, int bit) {
                const Cost sign = -static_cast<Cost>(nodes_b[k] >> bit & 1);
                gain += (nodes_[64 * k + bit].weight ^ sign) - sign;  // negated if b has it
            });
            if (gain <= 0) continue;
            for_each_node([&](size_t k, int bit) {
                const int column = nodes_[64 * k + bit].column;
                result.hash ^= column_hash(column);
                changed_.push_back(column);
            });
        }
    }
    result.mixed = !changed_.empty() && changed_.size() < all;
    return result;
}

FreeEnergyEstimator::Split FreeEnergyEstimator::split_pair(size_t a, size_t b) {
    switch (node_words_) {
        case 1:
            return split<1>(a, b);
        case 2:
            return split<2>(a, b);
        case 3:
            return split<3>(a, b);
        case 4:
            return split<4>(a, b);
        case 6:
            return split<6>(a, b);
        case 8:
            return split<8>(a, b);
        case 12:
            return split<12>(a, b);
        case 16:
            return split<16>(a, b);
        case 24:
            return split<24>(a, b);
        case 32:
            return split<32>(a, b);
        default:
            return split<0>(a, b);
    }
}

// Recombination: the difference of two parents splits into fragments connected
// through shared detectors; the child takes the cheaper side of every fragment. Children that mix
// both parents are lowered by the greedy descent and pooled.
void FreeEnergyEstimator::recombine() {
    const auto max_parents = static_cast<size_t>(std::max(2, settings_.recombination_parents));

    seen_raw_child_.clear();
    for (const Entry& e : pool_) seen_raw_child_.insert(e.hash);

    for (int pass = 0; pass < settings_.recombination_passes; ++pass) {
        // the cheapest distinct candidates, plus the cheapest one of every other class
        parents_.clear();
        used_parent_.clear();
        seen_class_.clear();
        for (size_t i = 0; i < pool_.size() && parents_.size() < max_parents; ++i) {
            parents_.push_back(pool_[i]);
            used_parent_.insert(pool_[i].hash);
            seen_class_.insert(pool_[i].label);
        }
        const size_t most = parents_.size() + settings_.recombination_classes;
        for (const Entry& e : pool_) {
            if (parents_.size() >= most) break;
            if (seen_class_.insert(e.label) && used_parent_.insert(e.hash)) parents_.push_back(e);
        }

        // Parents that were already paired with each other in the last pass: their children are
        // known, if the pair comes in the same order as then, so that a tie between fragments is
        // broken as before. Two parents that the order of the pool does not tell apart may have
        // changed places, and are combined again.
        known_parent_.clear();
        for (const Entry& e : parents_) {
            uint32_t last = 0;
            known_parent_.push_back(pass > 0 && paired_.find(e.hash, &last));
        }
        paired_.clear();
        for (const Entry& e : parents_) paired_.insert(e.hash);

        index_parents();
        children_.clear();
        const size_t num_parents = parents_.size();
        for (size_t a = 0; a < num_parents; ++a) {
            for (size_t b = a + 1; b < num_parents; ++b) {
                if (known_parent_[a] && known_parent_[b] && parents_[a] < parents_[b]) continue;
                const Entry u = parents_[a], v = parents_[b];
                const Split difference = split_pair(a, b);
                if (!difference.mixed) continue;  // the child would be one of the parents
                if (!seen_raw_child_.insert(u.hash ^ difference.hash)) continue;

                std::sort(changed_.begin(), changed_.end());
                child_support_.clear();
                append_symmetric_difference(support_of(u), changed_, child_support_);
                const Cost child_cost = descent_.descend_support(child_support_);
                const uint64_t child_hash = support_hash(child_support_);
                const int slot = std::min(u.slot, v.slot);
                if (seen_pool_.insert(child_hash,
                                      static_cast<uint32_t>(pool_.size() + children_.size())))
                    children_.push_back(push_entry(child_support_, child_hash, child_cost, slot));
            }
        }
        if (children_.empty()) break;
        pool_.insert(pool_.end(), children_.begin(), children_.end());
        std::sort(pool_.begin(), pool_.end());
    }
}

// Best-first exploration by moves from the candidates of each class, expanding states up to
// valley_expand_window above the class minimum and counting those up to valley_collect_window.
// A move that goes below the minimum is followed by the greedy descent.
std::pair<std::vector<int>, double> FreeEnergyEstimator::valleys(FreeEnergyReport* report) {
    const Cost class_cutoff = pool_[0].cost + to_cost(settings_.valley_cutoff);
    const Cost expand_window = to_cost(settings_.valley_expand_window);
    const Cost collect_window = to_cost(settings_.valley_collect_window);
    const int budget = std::max(0, settings_.valley_max_expansions);
    const auto limit = static_cast<size_t>(std::max(1, settings_.valley_max_states));
    const double beta = settings_.beta;
    const bool free_energy = !settings_.valley_min && beta > 0.0 && std::isfinite(beta);
    const auto max_seeds = static_cast<size_t>(std::max(1, settings_.valley_max_seeds));

    // classes in order of their cheapest candidate, with up to valley_max_seeds seeds each
    classes_.clear();
    class_index_.clear();
    const auto add_seed = [&](uint32_t id, uint32_t idx) {
        std::vector<uint32_t>& seeds = class_seeds_[id];
        if (seeds.size() < max_seeds) seeds.push_back(idx);
    };
    for (uint32_t idx = 0; idx < pool_.size(); ++idx) {
        const Entry& e = pool_[idx];
        if (e.cost > class_cutoff && idx > 0) {
            // too expensive to open a class, but seeds a class already open
            uint32_t id = 0;
            if (class_index_.find(e.label, &id)) {
                ClassGroup& group = classes_[id];
                group.earliest_slot = std::min(group.earliest_slot, e.slot);
                add_seed(id, idx);
            }
            continue;
        }
        auto id = static_cast<uint32_t>(classes_.size());
        if (class_index_.insert(e.label, id, &id)) {
            classes_.push_back({e.label, e.cost, e.slot});
            if (class_seeds_.size() <= id) class_seeds_.emplace_back();
            class_seeds_[id].assign(1, idx);
        } else {
            ClassGroup& group = classes_[id];
            group.seed_min = std::min(group.seed_min, e.cost);
            group.earliest_slot = std::min(group.earliest_slot, e.slot);
            add_seed(id, idx);
        }
    }

    if (report) report->valleys_ran = classes_.size() > 1 && moves_.size() > 0;
    if (classes_.size() <= 1 || moves_.size() == 0) {
        const auto best = support_of(pool_[0]);
        return {{best.begin(), best.end()}, -from_cost(pool_[0].cost)};
    }

    const size_t n = classes_.size();
    const bool adaptive = settings_.adaptive_valleys;
    const size_t count = adaptive ? n : 1;
    if (frontiers_.size() < count) frontiers_.resize(count);
    if (report) report->classes.resize(n);

    auto advance = [&](size_t id, int max_expansions, size_t max_states, bool reset) {
        Frontier& f = frontiers_[adaptive ? id : 0];
        const ClassGroup& group = classes_[id];
        const auto& seeds = class_seeds_[id];
        auto& class_min = f.minimum;
        auto& class_best = f.best;
        auto& expanded = f.expanded;
        auto& visited = f.visited;
        auto& arena = f.arena;
        auto& costs = f.costs;
        auto& heap = f.heap;

        const auto add_state = [&](std::span<const int> support, uint64_t hash, Cost cost) {
            if (!visited.insert(hash)) return;
            costs.push_back(cost);
            if (cost < class_min) {
                class_min = cost;
                class_best.assign(support.begin(), support.end());
            }
            if (cost <= class_min + expand_window) {
                const auto offset = static_cast<uint32_t>(arena.size());
                arena.insert(arena.end(), support.begin(), support.end());
                heap.push_back({cost, hash, offset, static_cast<uint32_t>(support.size()), -1});
                std::push_heap(heap.begin(), heap.end(), std::greater<HeapNode>{});
            }
        };

        if (reset) {
            expanded = 0;
            visited.clear();
            arena.clear();
            costs.clear();
            heap.clear();
            class_min = group.seed_min;
            const auto first = support_of(pool_[seeds[0]]);
            class_best.assign(first.begin(), first.end());
            for (uint32_t seed : seeds)
                add_state(support_of(pool_[seed]), pool_[seed].hash, pool_[seed].cost);
        }
        const int before = expanded;
        while (!heap.empty() && expanded < max_expansions && visited.size() < max_states) {
            std::pop_heap(heap.begin(), heap.end(), std::greater<HeapNode>{});
            const HeapNode node = heap.back();
            heap.pop_back();
            if (node.cost > class_min + expand_window) continue;
            ++expanded;

            const std::span<const int> stored{arena.data() + node.offset, node.len};
            current_support_.clear();
            uint32_t offset = node.offset;  // of the word in the arena
            if (node.move < 0) {
                current_support_.assign(stored.begin(), stored.end());
            } else {
                append_symmetric_difference(stored, moves_[node.move], current_support_);
                offset = static_cast<uint32_t>(arena.size());
                arena.insert(arena.end(), current_support_.begin(), current_support_.end());
            }
            const auto len = static_cast<uint32_t>(current_support_.size());

            const Cost max_cost = class_min + collect_window;
            // node.cost is at least class_min, so no move is asked for that lone_moves_ lacks
            collect_touching(current_support_, node.cost - max_cost);
            for (const auto [move, gain] : touching_) {
                const Cost next_cost = node.cost - gain;
                if (next_cost < class_min) {
                    descended_support_.clear();
                    append_symmetric_difference(current_support_, moves_[move], descended_support_);
                    const Cost descended = descent_.descend_support(descended_support_);
                    add_state(descended_support_, support_hash(descended_support_), descended);
                }
                // The class minimum is now at most next_cost, since the descent raises no cost and
                // no visited state is below the minimum.
                if (visited.size() >= max_states) continue;
                const uint64_t hash = node.hash ^ move_hash_[move];
                if (!visited.insert(hash)) continue;
                costs.push_back(next_cost);
                if (next_cost > class_min + expand_window) continue;
                heap.push_back({next_cost, hash, offset, len, move});
                std::push_heap(heap.begin(), heap.end(), std::greater<HeapNode>{});
            }
        }

        double z = 0;
        int states = 0;
        if (free_energy || report) {
            const Cost cut = class_min + collect_window;
            for (Cost cost : costs) {
                if (cost > cut) continue;
                ++states;
                if (free_energy) z += std::exp(-beta * from_cost(cost - class_min));
            }
        }
        f.score = -from_cost(class_min);
        if (free_energy) f.score += std::log(z) / beta;
        if (report) {
            report->total_expansions += expanded - before;
            auto& entry = report->classes[id];
            entry.label = group.label;
            entry.best_support = class_best;
            entry.seed_energy = from_cost(group.seed_min);
            entry.saddle_energy = from_cost(class_min);
            entry.states = states;
            entry.visited = static_cast<int>(costs.size());
            entry.expansions = expanded;
            entry.log_z = free_energy ? std::log(z) : std::numeric_limits<double>::quiet_NaN();
            entry.score = f.score;
        }
    };

    if (!adaptive) {
        double best_score = -std::numeric_limits<double>::infinity();
        int best_slot = std::numeric_limits<int>::max();
        std::vector<int> winner;
        for (size_t i = 0; i < n; ++i) {
            advance(i, budget, limit, true);
            const Frontier& f = frontiers_[0];
            const int slot = classes_[i].earliest_slot;
            if (f.score > best_score || (f.score == best_score && slot < best_slot)) {
                best_score = f.score;
                best_slot = slot;
                winner = f.best;
            }
        }
        return {std::move(winner), best_score};
    }

    // Break ties by original slot, then class insertion order as in the fixed pass.
    const auto better = [&](size_t a, size_t b) {
        if (frontiers_[a].score != frontiers_[b].score)
            return frontiers_[a].score > frontiers_[b].score;
        if (classes_[a].earliest_slot != classes_[b].earliest_slot)
            return classes_[a].earliest_slot < classes_[b].earliest_slot;
        return a < b;
    };
    const auto top_two = [&]() {
        size_t a = 0, b = 1;
        if (better(b, a)) std::swap(a, b);
        for (size_t i = 2; i < n; ++i) {
            if (better(i, a)) {
                b = a;
                a = i;
            } else if (better(i, b))
                b = i;
        }
        return std::pair{a, b};
    };

    for (size_t i = 0; i < n; ++i) advance(i, 24, limit, true);
    const auto initial = top_two().first;
    // Freeze this threshold before extending any class.
    const double cutoff = frontiers_[initial].score - settings_.adaptive_gap;
    for (size_t i = 0; i < n; ++i)
        if (frontiers_[i].score >= cutoff) advance(i, budget, limit, false);
    const auto [a, b] = top_two();
    if (initial != a || frontiers_[a].score - frontiers_[b].score < 1.5) {
        if (report) report->deep_search = true;
        for (size_t i : {a, b}) {
            // A full state table may have discarded neighbors mid-expansion.
            // Only an uninterrupted search can safely resume in place.
            advance(i, 2 * budget, 2 * limit, frontiers_[i].visited.size() >= limit);
        }
    }
    const Frontier& winner = frontiers_[top_two().first];
    return {winner.best, winner.score};
}

}  // namespace feed
