#pragma once
#include <bit>
#include <cstdint>
#include <span>
#include <vector>

#include "cost_units.hpp"
#include "sparse_lines.hpp"

namespace feed {

/// Moves and tables of them, built once and shared read-only by the objects that try moves on
/// words. Every move lists its columns in ascending order, without repeats.
///
/// Few moves meet a word in more than one column, and the partners of its columns give them without
/// going through all moves that meet the word. Words are bitmaps here, one bit per column.
struct MoveTables {
    MoveTables(SparseLines lines, int num_columns);

    /// Calls visit(d, moves) for the columns d of the word that share a move with column c, in
    /// ascending order, with all moves that contain both, ascending.
    template <typename Visit>
    void for_each_partner(int c, const uint64_t* word, const Visit& visit) const {
        for (int k = partner_offsets[c]; k < later_offsets[c]; ++k)
            for (uint64_t met = partners[k].columns & word[partners[k].place]; met;
                 met &= met - 1) {
                const int d = static_cast<int>(64 * partners[k].place) + std::countr_zero(met);
                visit(d, moves_with(d, c));
            }
        for_each_later_partner(c, word, visit);
    }
    /// The same for the columns d > c only.
    template <typename Visit>
    void for_each_later_partner(int c, const uint64_t* word, const Visit& visit) const {
        for (int k = later_offsets[c]; k < partner_offsets[c + 1]; ++k) {
            const Partners& block = partners[k];
            for (uint64_t met = block.columns & word[block.place]; met != 0; met &= met - 1) {
                const uint64_t before = (met & -met) - 1;  // the bits below the lowest one of met
                visit(static_cast<int>(64 * block.place) + std::popcount(before),
                      moves_of_pair[block.first_pair + std::popcount(block.columns & before)]);
            }
        }
    }
    /// All moves that contain both columns, c < d, of which there must be one; ascending.
    std::span<const int> moves_with(int c, int d) const;

    SparseLines moves, moves_of_column;
    /// The columns that share a move with a given one, as the nonzero words of two bitmaps: first
    /// that of the columns before it, then, from later_offsets on, that of the columns after it.
    struct Partners {
        uint64_t columns;
        uint32_t place;  // of `columns` in the bitmap
        int first_pair;  // later columns: line of moves_of_pair for the lowest bit; the others
                         // follow
    };
    std::vector<int> partner_offsets, later_offsets;
    std::vector<Partners> partners;
    /// For each pair of columns that share a move the moves that contain both.
    SparseLines moves_of_pair;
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
    /// Refers to the tables and the weights, which must outlive this object.
    GreedyDescent(const MoveTables& tables, const std::vector<Cost>& weights);
    /// To be called after a change of the weights, before anything else.
    void weights_changed();

    /// Lower a word given by one byte (0 or 1) per column.
    void greedy_descent(std::span<uint8_t> word);

    /// Lower a support in place and return its final cost. It must be sorted and free of repeats,
    /// and stays so.
    Cost descend_support(std::vector<int>& supp);

    bool empty() const { return tables_->moves.size() == 0; }

  private:
    struct Entry {
        Cost gain;
        int move;
    };
    struct Remembered {  // a support given to descend_support and what it was lowered to
        uint64_t hash = 0;
        std::vector<int> given, lowered;
    };

    bool in_word(int column) const { return word_[column >> 6] >> (column & 63) & 1; }
    void flip(int column) { word_[column >> 6] ^= uint64_t{1} << (column & 63); }
    /// By how much the move would lower the cost of the current word.
    Cost gain(int move) const;
    /// Put the move on the heap if its gain is positive.
    void push_positive(int move);
    /// After changes of the word: put all moves on the heap whose gain they made positive or
    /// larger, given the columns that changed. Such a move meets one that is in the word now.
    void push_raised(std::span<const int> changed);
    void apply(int move);
    /// Make `support` the current word. The last word was left where no single move helps, so only
    /// moves meeting a column that joins the word can have a positive gain now.
    void change_word(std::span<const int> support);
    /// Single moves until none decreases the cost; applied moves are appended to applied_. The heap
    /// picks the same moves as rescanning all of them: every move with a positive gain has an entry
    /// with that gain or a larger one.
    void descend();
    /// Lower `support` and leave its sorted columns there. Returns whether it changed.
    bool lower(std::vector<int>& support);
    /// After moves were applied: replace `support` by the sorted columns of the current word,
    /// which are in `support` or in an applied move.
    void update_support(std::vector<int>& support);
    void collect_support(std::span<const uint8_t> word);

    const MoveTables* tables_;
    const std::vector<Cost>* weights_;
    static constexpr int kUnknown = -1;
    /// The moves that have a positive gain if this is their only column in the word.
    std::span<const int> lone_moves(int column);
    // These moves in the places of all moves of the column in tables_->moves_of_column, and their
    // number, or kUnknown until they are needed: few columns are met with the same weights.
    std::vector<int> lone_moves_, num_lone_;

    // The current word as a bitmap and, between calls, as a list. It is kept from one call to the
    // next, since successive words share most of their columns.
    std::vector<uint64_t> word_;
    std::vector<int> word_support_;

    // The supports lowered last, each in the slot of its hash: the searches of one shot give many
    // of them again.
    std::vector<Remembered> remembered_;

    std::vector<Entry> heap_;             // scratch
    std::vector<int> applied_, support_;  // scratch
    // scratch within one function: columns in update_support, the joining ones in change_word
    std::vector<int> list_, merged_;
};

}  // namespace feed
