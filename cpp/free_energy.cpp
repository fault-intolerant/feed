#include "free_energy.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace feed {
namespace {

std::vector<Cost> column_weights(const std::vector<double>& priors) {
    std::vector<Cost> weights;
    weights.reserve(priors.size());
    for (double p : priors) weights.push_back(to_cost(std::log((1 - p) / p)));
    return weights;
}

// sorted support of a ^ b
void symmetric_difference(std::span<const int> a, std::span<const int> b, std::vector<int>& out) {
    out.clear();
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
      moves_of_column_(move_tables_->moves_of_column),
      weights_(column_weights(problem.priors)),
      column_labels_(problem.column_labels()),
      num_rows_(problem.num_rows),
      settings_(settings),
      descent_(moves_, moves_of_column_, weights_, problem.num_columns()),
      seen_pool_(8192),
      seen_raw_child_(32768),
      used_parent_(2048),
      seen_class_(2048),
      class_index_(2048),
      det_head_(problem.num_rows, -1),
      in_current_(problem.num_columns(), 0),
      touch_gen_(problem.moves.size(), 0) {
    if (settings.recombination_passes < 0)
        throw std::invalid_argument("recombination_passes must be non-negative");
    arena_.reserve(16384);
    if (settings_.adaptive_valleys &&
        (settings_.valley_max_expansions != 96 || settings_.valley_max_states != 4096 ||
         settings_.valley_min || settings_.beta != 1.0))
        throw std::invalid_argument(
            "adaptive valleys require valley_min off, 96 expansions, 4096 states and beta=1");
    pool_.reserve(512);
}

Label FreeEnergyEstimator::logical_class(std::span<const int> support) const {
    Label label = 0;
    for (int column : support) label ^= column_labels_[column];
    return label;
}

FreeEnergyEstimator::Entry FreeEnergyEstimator::push_entry(std::span<const int> support, Cost cost,
                                                           int slot) {
    const auto offset = static_cast<uint32_t>(arena_.size());
    arena_.insert(arena_.end(), support.begin(), support.end());
    return {offset,
            static_cast<uint32_t>(support.size()),
            slot,
            cost,
            logical_class(support),
            support_hash(support)};
}

void FreeEnergyEstimator::clear() {
    next_slot_ = 0;
    arena_.clear();
    pool_.clear();
    seen_pool_.clear();
}

void FreeEnergyEstimator::add_run(std::span<const DescendedCandidate> shortlist) {
    for (const DescendedCandidate& word : shortlist) {
        const int slot = next_slot_++;
        const uint64_t hash = support_hash(word.support);
        uint32_t existing = 0;
        if (seen_pool_.insert(hash, static_cast<uint32_t>(pool_.size()), &existing)) {
            const auto offset = static_cast<uint32_t>(arena_.size());
            arena_.insert(arena_.end(), word.support.begin(), word.support.end());
            pool_.push_back({offset, static_cast<uint32_t>(word.support.size()), slot, word.cost,
                             word.label, hash});
        } else if (slot < pool_[existing].slot) {
            pool_[existing].slot = slot;
        }
    }
}

FreeEnergyEstimator::Decision FreeEnergyEstimator::settle(std::span<const int> support,
                                                          double score, bool explored) const {
    return {{support.begin(), support.end()}, score, explored};
}

FreeEnergyEstimator::Decision FreeEnergyEstimator::estimate(FreeEnergyReport* report) {
    if (pool_.empty()) throw std::logic_error("the estimator has no candidates");
    if (report) {
        *report = FreeEnergyReport{};
        report->candidates = next_slot_;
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
        if (report) {
            report->recombination_ran = true;
            report->children = static_cast<int>(pool_.size() - before);
        }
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
    if (supports.empty()) throw std::invalid_argument("the estimator needs at least one candidate");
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
    clear();
    add_run(words_);
    return estimate(report);
}

// Recombination: the difference of two parents splits into fragments connected
// through shared detectors; the child takes the cheaper side of every fragment. Children that mix
// both parents are lowered by the greedy descent and pooled.
void FreeEnergyEstimator::recombine() {
    const bool within_class = settings_.recombination_within_class;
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
        for (const Entry& e : pool_)
            if (seen_class_.insert(e.label) && used_parent_.insert(e.hash)) parents_.push_back(e);

        children_.clear();
        const size_t num_parents = parents_.size();
        for (size_t a = 0; a < num_parents; ++a) {
            for (size_t b = 0; b < num_parents; ++b) {
                if (a == b) continue;
                if (!within_class && b < a) continue;
                const Entry u = parents_[a], v = parents_[b];
                const auto su = support_of(u), sv = support_of(v);
                diff_cols_.clear();
                diff_side_.clear();
                child_support_.clear();  // starts with the common columns

                size_t iu = 0, iv = 0;
                while (iu < su.size() && iv < sv.size()) {
                    if (su[iu] < sv[iv]) {
                        diff_cols_.push_back(su[iu++]);
                        diff_side_.push_back(0);
                    } else if (sv[iv] < su[iu]) {
                        diff_cols_.push_back(sv[iv++]);
                        diff_side_.push_back(1);
                    } else {
                        child_support_.push_back(su[iu]);
                        ++iu;
                        ++iv;
                    }
                }
                while (iu < su.size()) {
                    diff_cols_.push_back(su[iu++]);
                    diff_side_.push_back(0);
                }
                while (iv < sv.size()) {
                    diff_cols_.push_back(sv[iv++]);
                    diff_side_.push_back(1);
                }
                const int num_diff = static_cast<int>(diff_cols_.size());
                if (num_diff == 0) continue;

                // detector -> differing columns, as linked lists
                next_edge_.clear();
                edge_node_.clear();
                touched_dets_.clear();
                for (int id = 0; id < num_diff; ++id) {
                    for (int det : columns_[diff_cols_[id]]) {
                        if (det_head_[det] == -1) touched_dets_.push_back(det);
                        next_edge_.push_back(det_head_[det]);
                        edge_node_.push_back(id);
                        det_head_[det] = static_cast<int>(next_edge_.size() - 1);
                    }
                }

                visited_.assign(num_diff, 0);
                int num_fragments = 0;
                bool took_u = false, took_v = false;
                for (int start = 0; start < num_diff; ++start) {
                    if (visited_[start]) continue;
                    ++num_fragments;
                    queue_.clear();
                    queue_.push_back(start);
                    visited_[start] = 1;
                    Cost cost_u = 0, cost_v = 0;
                    Label label_change = 0;
                    for (size_t q = 0; q < queue_.size(); ++q) {
                        const int node = queue_[q], column = diff_cols_[node];
                        if (diff_side_[node] == 0)
                            cost_u += weights_[column];
                        else
                            cost_v += weights_[column];
                        label_change ^= column_labels_[column];
                        for (int det : columns_[column]) {
                            int edge = det_head_[det];
                            if (edge < 0) continue;
                            det_head_[det] = -2;
                            for (; edge >= 0; edge = next_edge_[edge]) {
                                const int other = edge_node_[edge];
                                if (!visited_[other]) {
                                    visited_[other] = 1;
                                    queue_.push_back(other);
                                }
                            }
                        }
                    }
                    if (cost_v < cost_u && (!within_class || label_change == 0)) {
                        took_v = true;
                        for (int node : queue_)
                            if (diff_side_[node] == 1) child_support_.push_back(diff_cols_[node]);
                    } else {
                        took_u = true;
                        for (int node : queue_)
                            if (diff_side_[node] == 0) child_support_.push_back(diff_cols_[node]);
                    }
                }
                for (int det : touched_dets_) det_head_[det] = -1;
                if (!took_u || !took_v || num_fragments < 2) continue;

                std::sort(child_support_.begin(), child_support_.end());
                if (!seen_raw_child_.insert(support_hash(child_support_))) continue;

                const Cost child_cost = descent_.descend_support(child_support_);
                const uint64_t child_hash = support_hash(child_support_);
                const int slot = within_class ? u.slot : std::min(u.slot, v.slot);
                if (seen_pool_.insert(child_hash,
                                      static_cast<uint32_t>(pool_.size() + children_.size())))
                    children_.push_back(push_entry(child_support_, child_cost, slot));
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

        const auto add_state = [&](std::span<const int> support, Cost cost, bool push) {
            if (!visited.insert(support_hash(support))) return;
            costs.push_back(cost);
            if (cost < class_min) {
                class_min = cost;
                class_best.assign(support.begin(), support.end());
            }
            if (push && cost <= class_min + expand_window) {
                const auto offset = static_cast<uint32_t>(arena.size());
                arena.insert(arena.end(), support.begin(), support.end());
                heap.push_back({cost, offset, static_cast<uint32_t>(support.size())});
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
            for (uint32_t seed : seeds) add_state(support_of(pool_[seed]), pool_[seed].cost, true);
        }
        const int before = expanded;
        while (!heap.empty() && expanded < max_expansions && visited.size() < max_states) {
            std::pop_heap(heap.begin(), heap.end(), std::greater<HeapNode>{});
            const HeapNode node = heap.back();
            heap.pop_back();
            if (node.cost > class_min + expand_window) continue;
            ++expanded;

            current_support_.assign(arena.data() + node.offset,
                                    arena.data() + node.offset + node.len);

            if (++current_touch_gen_ == 0) {
                std::fill(touch_gen_.begin(), touch_gen_.end(), 0);
                current_touch_gen_ = 1;
            }
            touching_.clear();
            for (int column : current_support_) {
                in_current_[column] = 1;
                for (int move : moves_of_column_[column]) {
                    if (touch_gen_[move] != current_touch_gen_) {
                        touch_gen_[move] = current_touch_gen_;
                        touching_.push_back(move);
                    }
                }
            }

            const Cost max_cost = class_min + collect_window;
            for (int move : touching_) {
                Cost delta = 0;
                const auto move_columns = moves_[move];
                for (int column : move_columns)
                    delta += in_current_[column] ? -weights_[column] : weights_[column];
                const Cost next_cost = node.cost + delta;
                if (next_cost > max_cost) continue;

                symmetric_difference(current_support_, move_columns, next_support_);
                if (next_cost < class_min) {
                    descended_support_ = next_support_;
                    const Cost descended = descent_.descend_support(descended_support_);
                    add_state(descended_support_, descended, true);
                }
                if (visited.size() < max_states)
                    add_state(next_support_, next_cost, visited.size() < max_states);
            }
            for (int column : current_support_) in_current_[column] = 0;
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
            entry.earliest_slot = group.earliest_slot;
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
