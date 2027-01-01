#pragma once
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "../ensemble.hpp"
#include "../greedy_descent.hpp"
#include "../sparse_lines.hpp"
#include "connected_parts.hpp"

namespace feed::atom_loss {

/// The runs of an Ensemble that give the words of a sector.
struct RunSettings {
    SearchSettings search;
    EnsembleSettings ensemble;
    int most;          // for one syndrome and channel
    double scaling;    // of the messages
    int table;         // different runs of the first search of a shot
    int repeat_table;  // and of each repeat, which are behind them in the table
    int rows = 0;      // of the whole table
};

/// The columns of one CSS sector, its DEM stabilizers of low weight, and the class of each column.
struct SectorCode {
    SparseLines columns;
    std::vector<uint32_t> labels;
    int num_checks, most_runs, table, repeat_table;
    MoveTables moves;
    Ensemble runs;  // its siblings make the runs

    /// factors: of the weights of every column, for each run of the table
    SectorCode(SparseLines columns, int num_checks, SparseLines moves, std::vector<uint32_t> labels,
               const RunSettings& settings, std::span<const float> factors);
    uint32_t label(std::span<const int> support) const;
    /// A search with the runs from `run` on of those of this repeat, 0 for the first search of a
    /// shot. Borrows both.
    WeightedShot search(std::span<const uint8_t> syndrome, std::span<const float> weights,
                        int repeat, int run) const {
        const int first = repeat ? table + (repeat - 1) * repeat_table : 0;
        const int runs_here = repeat ? repeat_table : table;
        return {syndrome, weights, first + run % (runs_here - most_runs + 1), most_runs};
    }
};

/// Makes the runs for searches in one sector in place of the Proposer, for example on a GPU. Gives
/// what Ensemble::candidates gives. Many threads call it at the same time.
class RunSource {
  public:
    virtual ~RunSource() = default;
    virtual std::vector<EnsembleCandidates> candidates(int sector,
                                                       std::span<const WeightedShot> searches) = 0;
};

/// Words of low cost in one CSS sector, for one syndrome and a given channel.
///
/// The runs of the ensemble give words. The differences between them, split into connected parts,
/// have no syndrome. Every part is lowered at the best word. Combinations of parts then give the
/// lightest words of all classes.
class Proposer {
  public:
    /// ln((1 - p) / p) of the columns, and at least 0.05
    struct Weights {
        std::vector<float> columns;
        std::vector<Cost> costs;
        explicit Weights(std::span<const double> priors);
    };
    struct Word {
        uint32_t label;
        double cost;
        std::vector<int> support;
    };
    using Found = EnsembleCandidates;

    explicit Proposer(const SectorCode& code);

    /// The words of some runs, and their votes for the classes. Throws std::invalid_argument if no
    /// word has this syndrome.
    std::vector<Found> search(std::span<const WeightedShot> searches);
    /// The words of several searches together, lightest first: up to `per_class` words of each of
    /// `classes` classes, at most `window` above the best one.
    std::vector<Word> combine(const Weights& weights, std::span<const Found> searches, int classes,
                              int per_class, double window);

  private:
    struct Part {
        Cost cost;  // at the present word
        uint32_t label;
        std::vector<int> columns;
    };
    const SectorCode& code_;
    std::unique_ptr<Ensemble> runs_;  // since the first search
    Links links_;                     // the checks
    ConnectedParts split_;

    std::vector<Cost> costs_;
    GreedyDescent descent_;
    // The present word of combine()
    std::vector<int> word_;
    std::vector<char> hit_;
    void flip(std::span<const int> columns);
    std::vector<int> descend(
        std::vector<int> word);  // what the descent changes in the present word
    Cost change(std::span<const int> columns) const;  // of the cost of the present word by a flip
    std::vector<Part> lower_parts(const std::vector<std::vector<int>>& parts, Cost window);
};

}  // namespace feed::atom_loss
