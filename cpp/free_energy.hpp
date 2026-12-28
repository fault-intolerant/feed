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
    /// Cheapest distinct candidates used as parents, besides the cheapest of every other class.
    int recombination_parents = 36;
    /// At most so many of these other classes, those with the cheapest words.
    int recombination_classes = 36;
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
    /// Expansion schedule 24 -> 96 -> 192 (docs/physics.md).
    bool adaptive_valleys = true;
    double adaptive_gap = 5.3;
};

/// What the estimator did in one decision.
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
    };
    int total_expansions = 0;  // includes work discarded when the state limit is raised
    bool deep_search = false;
    int candidates = 0;                  // words given (repeats included)
    int pool_size = 0;                   // distinct words pooled, before recombination
    int children = 0;                    // distinct words added by recombination
    bool settled_by_gate = false;        // the margin gate kept the cheapest word
    bool valleys_ran = false;            // at least two classes were explored by moves
    std::vector<ClassEstimate> classes;  // in order of their cheapest candidate
};

/// Decides the winning logical class among the candidate words of one shot.
///
/// The candidates are pooled in their order (repeats merged by hash). The slot of a word is its
/// position among them. Unless the margin gate settles the decision, recombination adds new
/// candidates, and every class within `valley_cutoff` of the cheapest word is explored by moves:
/// the classes are ranked by -E_min + log(Z_valley) / beta, with `valley_min` by -E_min. Ties go to
/// the class with the earliest slot.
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

    /// Decide among words that the greedy descent has lowered. There must be at least one. With
    /// `report`, it is overwritten with what the estimator did.
    Decision estimate(std::span<const DescendedCandidate> words,
                      FreeEnergyReport* report = nullptr);

    /// Decide among the words of any decoder, given by their supports (each sorted, without
    /// repeats), which must all have the same syndrome. The greedy descent lowers them first.
    /// Throws std::invalid_argument on an empty list, a column out of range, an unsorted support or
    /// differing syndromes.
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
    /// A state to expand: the word of `len` columns at `offset` in the arena of its frontier,
    /// changed by `move` unless that is -1. Many states are never expanded, so their words are
    /// not made in advance.
    struct HeapNode {
        Cost cost;
        uint64_t hash;  // of the word
        uint32_t offset;
        uint32_t len;
        int move;
        bool operator>(const HeapNode& o) const { return cost > o.cost; }
    };

    Decision settle(std::span<const int> support, double score, bool explored) const;
    void recombine();
    /// Numbers the columns of the parents and makes the bitmaps that recombine() works with.
    void index_parents();
    void index_rows();
    void index_words();
    /// The columns by which the child of two parents differs from the first one are in changed_.
    struct Split {
        uint64_t hash;  // of these columns
        bool mixed;     // the child differs from both parents
    };
    Split split_pair(size_t a, size_t b);
    template <size_t W>
    Split split(size_t a, size_t b);
    template <size_t W>
    size_t join_rows(size_t first, uint64_t nodes, size_t left, uint64_t* rest,
                     uint64_t* fragment) const;
    size_t join_words(size_t first, uint64_t nodes, size_t left, uint64_t* rest,
                      uint64_t* fragment);
    std::pair<std::vector<int>, double> valleys(FreeEnergyReport* report);
    std::span<const int> support_of(const Entry& e) const {
        return {arena_.data() + e.offset, e.len};
    }
    Entry push_entry(std::span<const int> support, uint64_t hash, Cost cost, int slot);
    /// Fills touching_ for the word `support` (sorted): the moves that meet it and gain at least
    /// `least`, in the order of their first column in the word, then of their index.
    void collect_touching(std::span<const int> support, Cost least);
    Label logical_class(std::span<const int> support) const;

    SparseLines columns_;
    std::shared_ptr<const MoveTables> move_tables_;  // referred to by descent_
    const SparseLines& moves_;
    std::vector<Cost> weights_;  // of the priors
    std::vector<Label> column_labels_;
    int num_rows_;
    FreeEnergySettings settings_;
    std::vector<uint64_t> move_hash_;  // support_hash of each move
    GreedyDescent descent_;            // single moves, as in the search
    struct MoveGain {
        int move;
        Cost gain;  // by how much the move would lower the cost of the word
    };
    // For each column the moves that an expansion may follow if this is their only column in the
    // word, ascending, with their gain then. An expansion follows no move that gains less than
    // -valley_collect_window.
    std::vector<int> lone_offsets_;
    std::vector<MoveGain> lone_moves_;
    std::vector<Cost> lone_best_;  // the largest gain of a column's moves then

    std::vector<int> arena_;
    std::vector<Entry> pool_, parents_, children_;
    FlatHashSet seen_pool_, seen_raw_child_, used_parent_, seen_class_, paired_;
    FlatHashSet class_index_;
    // recombination scratch
    struct NodeWord {  // a word of a bitmap over the nodes
        uint64_t bits;
        size_t place;
    };
    struct Block {
        NodeWord nodes;
        int64_t next;  // -1: none
    };
    std::vector<uint8_t> known_parent_;
    struct Node {
        int column;
        Cost weight;
    };
    std::vector<Node> nodes_;
    std::vector<int> node_of_column_;     // valid for the columns of nodes
    size_t node_words_ = 0;               // of a bitmap over the nodes
    std::vector<uint64_t> parent_nodes_;  // a bitmap per parent
    // The nodes of the detectors, one row or a chain of blocks each. Per detector first_block_ plus
    // its row or last block; smaller than first_block_ if it has none.
    std::vector<int64_t> last_block_;
    int64_t first_block_ = 0, num_blocks_ = 0;
    std::vector<uint64_t> detector_rows_;
    std::vector<Block> blocks_;
    // For each node the bitmap of its neighbors, whole if it is short (this is faster),
    // otherwise its nonzero words.
    std::vector<uint64_t> rows_;
    std::vector<int> neighbor_offsets_;
    std::vector<NodeWord> neighbors_, open_;
    std::vector<uint64_t> rest_, bitmaps_;
    std::vector<size_t> places_;
    std::vector<int> changed_, child_support_;
    // estimate_supports scratch
    std::vector<DescendedCandidate> words_;
    std::vector<uint8_t> syndrome_, first_syndrome_;
    // valley scratch
    std::vector<uint64_t> word_;      // one bit per column, all zero between calls
    std::vector<MoveGain> touching_;  // the moves that an expansion follows
    std::vector<int> current_support_, descended_support_;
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
