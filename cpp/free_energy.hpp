#pragma once
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "cost_units.hpp"
#include "flat_hash.hpp"
#include "greedy_descent.hpp"
#include "osd_search.hpp"
#include "sparse_lines.hpp"

namespace feed {

/// Costs and windows are in log-likelihood units, that is, in units of the paper's T_eff. Infinite
/// limits and windows are allowed (they switch the rule off, see each field); costs saturate at
/// kCostInfinity.
struct FreeEnergySettings {
    /// Passes of recombination (pairs of candidates, by fragments); 0: none.
    int recombination_passes = 2;
    /// Only swap fragments that leave the logical class unchanged.
    bool recombination_within_class = false;
    /// Cheapest distinct candidates used as parents, besides the cheapest of every other class.
    int recombination_parents = 36;
    /// Margin gate, on if > 0: keep the cheapest word, without recombination and valleys, if the
    /// cheapest word of another class costs more than this above it, or if no other class is
    /// pooled and the cheapest word costs less than lone_class_energy_limit. <= 0: off (both
    /// rules).
    double margin_gate = 7.5;
    /// Classes whose cheapest candidate costs more than this above the cheapest word are not
    /// explored; +inf: every pooled class is explored.
    double valley_cutoff = 10.0;
    /// States up to this far above the class minimum are expanded by moves ...
    double valley_expand_window = 4.2;
    /// ... and up to this far enter the truncated partition function.
    double valley_collect_window = 6.5;
    int valley_max_expansions = 96;  // per class
    int valley_max_states = 4096;    // per class
    /// Inverse temperature of the partition function (valley_free_energy).
    double beta = 1.0;
    /// Rank classes by their minimum cost alone (valley_min); also selected by beta <= 0.
    bool valley_min = false;
    /// The lone-class rule of the margin gate: a pool of a single class is settled if its cheapest
    /// word costs less than this; -inf: never.
    double lone_class_energy_limit = 36.0;
    /// Pooled candidates that seed the exploration of a class, cheapest first (at least 1).
    int valley_max_seeds = 16;
    /// Expansion schedule 24 -> 96 -> 192 (docs/physics.md). These native defaults are not the
    /// package's: feed.FreeEnergyConfig always passes both fields, with defaults true and 5.3.
    bool adaptive_valleys = false;
    double adaptive_gap = 2.0;
};

/// What the estimator did in one decision (FreeEnergyEstimator::decide with a report).
struct FreeEnergyReport {
    /// One explored class.
    struct ClassEstimate {
        Label label = 0;
        std::vector<int> best_support;  // cheapest word found in the class, sorted
        double seed_energy = 0.0;       // of its cheapest pooled candidate, before exploration
        double saddle_energy = 0.0;     // E_min after exploration (descents included)
        int states = 0;   // distinct states within valley_collect_window of E_min (the valley)
        int visited = 0;  // distinct states visited, all costs
        int expansions = 0;
        /// ln sum over the valley of exp(-beta (cost - E_min)); NaN with valley_min.
        double log_z = 0.0;
        double score = 0.0;  // -E_min + log_z / beta, or -E_min with valley_min
        int earliest_slot = 0;
    };
    int total_expansions = 0;  // includes work discarded when the state limit is raised
    bool deep_search = false;
    int candidates = 0;            // words given (repeats included)
    int pool_size = 0;             // distinct words pooled, before recombination
    int children = 0;              // distinct words added by recombination
    bool settled_by_gate = false;  // the margin gate kept the cheapest word
    bool recombination_ran = false;
    bool valleys_ran = false;            // at least two classes were explored by moves
    std::vector<ClassEstimate> classes;  // in order of their cheapest candidate
};

/// Decides the winning logical class among lowered candidate words: the shortlists of the BP
/// runs used (PerturbedBP), or the corrections of any decoder (estimate_supports).
///
/// The candidates are pooled in the order they are added (repeats merged by hash, each keeping its
/// earliest slot; the slot of a word is its position among all words added since clear(), so that
/// run r's words come after those of runs 0, ..., r - 1). Unless the margin gate settles the
/// decision, recombination adds new candidates, and every class within `valley_cutoff` of the
/// cheapest word is explored by moves: `valley_free_energy` ranks the classes by -E_min +
/// log(Z_valley) / beta, `valley_min` by -E_min. Ties go to the class with the earliest slot.
///
/// Not thread-safe.
class FreeEnergyEstimator {
  public:
    struct Decision {
        std::vector<int> support;  // of the chosen word, sorted
        double score = 0.0;  // -free energy (or -cost when recombination and valleys were skipped)
        bool explored = false;  // whether recombination and valleys ran
    };

    FreeEnergyEstimator(const Problem& problem, const FreeEnergySettings& settings);
    /// The same, descending with `moves`, the tables of problem.moves, which other objects may
    /// share.
    FreeEnergyEstimator(const Problem& problem, const FreeEnergySettings& settings,
                        std::shared_ptr<const MoveTables> moves);
    FreeEnergyEstimator(const FreeEnergyEstimator&) = delete;
    FreeEnergyEstimator& operator=(const FreeEnergyEstimator&) = delete;

    /// Start a new decision.
    void clear();
    /// Add the lowered shortlist of the next run, in run order.
    void add_run(std::span<const DescendedCandidate> shortlist);
    /// Decide among the candidates added since clear(). At least one candidate is required. With
    /// `report`, it is overwritten with what the estimator did.
    Decision estimate(FreeEnergyReport* report = nullptr);

    /// Post-processing of any decoder: decide among the words with the given supports (each
    /// sorted, without repeats), which must all have the same syndrome. Each word is lowered by
    /// single moves, as the search's descent does, and they are pooled as one run in the given
    /// order (slot = index), as add_run() does. Throws std::invalid_argument on an empty list, a
    /// column out of range, an unsorted support or differing syndromes.
    Decision estimate_supports(std::span<const std::vector<int>> supports,
                               FreeEnergyReport* report = nullptr);

    /// Greedy descent of a sorted support by single moves (as in the search) in place; returns its
    /// cost and, in `label`, its class.
    Cost greedy_descent(std::vector<int>& support, Label& label);

  private:
    struct Entry {
        uint32_t offset;
        uint32_t len;
        int slot;
        Cost cost;
        Label label;
        uint64_t hash;
        bool operator<(const Entry& o) const {
            return cost != o.cost ? cost < o.cost : slot < o.slot;
        }
    };
    struct ClassGroup {
        Label label;
        Cost seed_min;
        int earliest_slot;
    };
    struct HeapNode {
        Cost cost;
        uint32_t offset;
        uint32_t len;
        bool operator>(const HeapNode& o) const { return cost > o.cost; }
    };

    Decision settle(std::span<const int> support, double score, bool explored) const;
    void recombine();
    std::pair<std::vector<int>, double> valleys(FreeEnergyReport* report);
    std::span<const int> support_of(const Entry& e) const {
        return {arena_.data() + e.offset, e.len};
    }
    Entry push_entry(std::span<const int> support, Cost cost, int slot);
    Label logical_class(std::span<const int> support) const;

    SparseLines columns_;
    std::shared_ptr<const MoveTables> move_tables_;  // referred to by descent_
    const SparseLines& moves_;
    const SparseLines& moves_of_column_;
    std::vector<Cost> weights_;  // of the priors
    std::vector<Label> column_labels_;
    int num_rows_;
    FreeEnergySettings settings_;
    GreedyDescent descent_;  // single moves, as in the search

    int next_slot_ = 0;
    std::vector<int> arena_;
    std::vector<Entry> pool_, parents_, children_;
    FlatHashSet seen_pool_, seen_raw_child_, used_parent_, seen_class_;
    FlatHashSet class_index_;
    // recombination scratch
    std::vector<int> det_head_, touched_dets_, diff_cols_, next_edge_, edge_node_, queue_,
        child_support_;
    std::vector<uint8_t> diff_side_, visited_;
    // estimate_supports scratch
    std::vector<DescendedCandidate> words_;
    std::vector<uint8_t> syndrome_, first_syndrome_;
    // valley scratch
    std::vector<uint8_t> in_current_;
    std::vector<uint32_t> touch_gen_;
    uint32_t current_touch_gen_ = 1;
    std::vector<int> touching_, current_support_, next_support_, descended_support_;
    std::vector<ClassGroup> classes_;
    std::vector<std::vector<uint32_t>> class_seeds_;  // pool indices, per class; capacity reused
    // Reuse a single frontier for fixed budgets. Adaptive search suspends one per class.
    struct Frontier {
        FlatHashSet visited{2048};
        std::vector<int> arena, best;
        std::vector<Cost> costs;
        std::vector<HeapNode> heap;
        Cost minimum = 0;
        int expanded = 0;
        double score = 0;
    };
    std::vector<Frontier> frontiers_;
};

}  // namespace feed
