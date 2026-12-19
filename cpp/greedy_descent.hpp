#pragma once
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "cost_units.hpp"
#include "sparse_lines.hpp"

namespace feed {

/// Moves and the moves meeting each column (their transpose), built once and shared read-only by
/// the objects that descend with them (GreedyDescent of the search and of the estimator).
struct MoveTables {
    MoveTables(SparseLines lines, int num_columns)
        : moves(std::move(lines)), moves_of_column(moves.transposed(num_columns)) {}

    SparseLines moves, moves_of_column;
};

/// Moves e -> e + c by vectors c that change neither the syndrome nor the observables: DEM
/// stabilizers, elements of ker D and of ker O, of low weight.
///
/// Greedy descent: apply the move with the largest strict decrease of the cost
/// (lowest index on ties) until none is left. Only moves meeting the word are considered, and
/// column weights are taken to be nonnegative. Words are given either densely (one byte per
/// column) or as supports; both forms follow the same trajectory.
class GreedyDescent {
  public:
    /// Owns copies of the moves and the weights. With `two_step`, a pair of overlapping moves is
    /// tried whenever no single move helps.
    GreedyDescent(SparseLines moves, std::vector<Cost> column_weights, bool two_step);

    /// Refers to the moves, their transpose and the weights, which must outlive this object and
    /// keep their values.
    GreedyDescent(const SparseLines& moves, const SparseLines& moves_of_col,
                  const std::vector<Cost>& weights, int ncol, bool two_step = false);

    GreedyDescent(GreedyDescent&&) = default;

    /// Lower a word given by one byte (0 or 1) per column.
    void greedy_descent(std::span<uint8_t> word);

    /// Lower a support in place and return its final cost. The support is sorted afterwards if
    /// any move was applied; it must be sorted and free of repeats.
    Cost descend_support(std::vector<int>& supp);

    /// First-order estimate of log(sum over the class of e) beyond its cheapest member: every move
    /// meeting e is treated as an independent two-state flip. Dimensionless. Moves are summed in
    /// ascending order.
    double degeneracy_bonus(std::span<const uint8_t> word);

    /// The same estimate for a support; moves are summed in the order they are first met.
    double sparse_degeneracy_bonus(std::span<const int> supp);

    bool empty() const { return moves_->size() == 0; }

  private:
    struct Owned {
        SparseLines moves, moves_of_column;
        std::vector<Cost> weights;
    };
    struct Tally {       // of a move during one call; 16 bytes, so that they stay in cache
        uint32_t epoch;  // of the call; older tallies are void
        int hits;        // number of its columns in the word
        Cost active;     // weight of its columns in the word
    };
    struct Entry {
        Cost gain;
        int move;
    };

    void init_tables(int num_columns);
    uint32_t next_epoch();
    /// Make flip_floor_ at the first degeneracy score; the descent alone never needs it.
    void ensure_flip_floor();
    Cost gain(const uint8_t* word, int move) const;
    void apply(uint8_t* word, int move) const;
    /// Single moves until none decreases the cost; applied moves are appended to applied_. Gains
    /// are updated by the weights of flipped columns and kept in a heap, which picks the same moves
    /// as rescanning all of them.
    void descend(uint8_t* word, std::span<const int> support);
    /// Moves sharing a column with the word, ascending; no other move can have a positive gain.
    /// They are marked in a bitmap that is read in order, which is cheaper than sorting them.
    void collect_touching(std::span<const int> support);
    bool apply_best_pair(uint8_t* word);
    void collect_support(std::span<const uint8_t> word);
    /// Replace `supp` by the columns set in active_ among it and the applied moves.
    void update_support(std::vector<int>& supp);

    std::unique_ptr<Owned> owned_;  // when constructed from copies
    const SparseLines* moves_;
    const SparseLines* moves_of_column_;
    const std::vector<Cost>* weights_;
    bool two_step_;

    // per move: total weight and log1p(exp(-total)), the score of an absent flip (made at the first
    // degeneracy score)
    std::vector<Cost> total_;
    std::vector<double> flip_floor_;

    uint32_t epoch_ = 0;
    std::vector<Tally> tallies_;
    std::vector<uint64_t> marks_;  // scratch: bitmap of moves, all zero between calls
    std::vector<uint8_t> active_;  // scratch: the word of a support, all zero between calls
    std::vector<Entry> heap_;      // scratch
    std::vector<int> touching_, applied_, support_, merged_;  // scratch
};

}  // namespace feed
