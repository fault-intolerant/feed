#pragma once
#include <cstdint>
#include <span>
#include <vector>

#include "bits.hpp"
#include "cancel.hpp"
#include "cost_units.hpp"
#include "sparse_lines.hpp"

namespace feed {

/// A split of the columns of D into pivots (independent, likeliest errors first) and free columns,
/// together with the solution of D e = s.
///
/// A solution is fixed by its free part, so words are represented by the set of pivots they flip
/// ("pivot space") plus an explicit list of free columns. Working in pivot space rather than on all
/// columns is what keeps the search cheap for wide detector error models.
///
/// The dependency of a free column (the pivots summing to it) is the sum of the combinations of
/// the leading rows it meets. Only those of the first num_stored() free columns are stored; the
/// others are computed when needed, as a wide detector error model has far more free columns than
/// pivots and a table of all their dependencies would not stay in cache.
struct InformationSet {
    int num_words = 0;  // of a pivot-space vector
    std::vector<int> pivots;
    std::vector<int> free_columns;
    std::vector<Word> center;  // pivots of the solution without free columns (OSD-0)

    int num_free() const { return static_cast<int>(free_columns.size()); }
    int num_stored() const { return num_stored_; }
    /// The dependency of free column f < num_stored().
    const Word* dependency(int f) const {
        return &dependencies_[static_cast<size_t>(f) * num_words];
    }
    /// The dependency of any free column f: the stored one, or computed into `scratch`
    /// (num_words words).
    const Word* dependency(int f, Word* scratch) const {
        if (f < num_stored_) return dependency(f);
        compute_dependency(f, scratch);
        return scratch;
    }
    /// Store the dependencies of the first `count` free columns (at most all of them).
    void store_dependencies(int count);
    /// Whether the combinations are sparse enough (at most 1/8 of their words nonzero on average)
    /// that dependencies are better handled by their nonzero words than as dense vectors.
    bool sparse() const { return sparse_; }
    /// Add the dependency of free column f to `out`, marking in `touched` (one bit per word of
    /// `out`, words_for(num_words) words) every word it may change. Costs the nonzero words of
    /// the combinations only.
    void add_dependency(int f, Word* out, Word* touched) const;

  private:
    friend class InformationSetBuilder;
    void compute_dependency(int f, Word* out) const;

    const SparseLines* columns_ = nullptr;  // of D
    std::vector<char> has_leading_;         // per row
    // per row with a leading row: the pivots summing to the unit vector of that row (on the
    // leading rows); num_words per row, unspecified on the other rows
    std::vector<Word> row_combinations_;
    // the nonzero words of the combination of row r: combination_words_[combination_offsets_[r]
    // .. combination_offsets_[r + 1] - 1]
    std::vector<int> combination_offsets_, combination_words_;
    bool sparse_ = false;
    std::vector<Word> dependencies_;  // num_words per stored free column
    int num_stored_ = 0;
};

/// Gaussian elimination by column insertion, bit-packed.
///
/// The basis is kept fully reduced (zero on every other leading row), so a column is reduced by
/// the few basis vectors of the leading rows it meets. Columns are inserted until the rank of D is
/// reached; the later ones are free without being reduced. In a fully reduced basis the
/// combination of the basis vector with leading row r is the set of pivots whose restriction to
/// the leading rows is the unit vector of r. A free column lies in the span of the pivots, whose
/// restriction to the leading rows is invertible, so its dependency is the sum of the combinations
/// of the leading rows it meets. Pivots are chosen greedily in a fixed order and dependencies are
/// unique, so the result does not depend on how they are computed.
///
/// The basis vectors of a sparse D are sparse, and so are the changes to them, so the work goes by
/// nonzero words and set bits rather than by rows of the basis: a column is reduced by the nonzero
/// words of the basis vectors it meets, and a new basis vector is added to exactly the basis
/// vectors that have its leading row, which the holders of that row list.
class InformationSetBuilder {
  public:
    enum class Status { kReady, kInconsistentSyndrome, kCancelled };

    InformationSetBuilder(const SparseLines& columns, int num_rows);

    /// Columns are scanned by increasing signed LLR; ties keep the column order. The dependencies
    /// of the first `stored_dependencies` free columns are stored (-1: all).
    Status build(std::span<const uint8_t> syndrome, std::span<const double> llrs,
                 const CancelFlag* cancel, InformationSet& result, int stored_dependencies = -1);

    int rank() const { return rank_; }

  private:
    /// Reduce `vector` by the basis, accumulating in `combination` the pivots used.
    bool reduces_to_zero(Word* vector, Word* combination) const;
    /// Reduce the column by the basis (into vector_). If it does not vanish it enters the basis as
    /// pivot `new_pivot`, with its expression in pivots.
    bool inserts_as_pivot(int column, int new_pivot);
    /// The holders of `row`, a row without leading row: the basis vectors (bit r stands for the
    /// one with leading row r) that have it. Cleared at its first use in a build.
    Word* holders_of(int row);
    /// order_ = columns by increasing LLR, ties in column order.
    void sort_by_llr(std::span<const double> llrs);

    SparseLines columns_;
    int num_rows_, num_words_;
    int rank_ = -1;  // unknown while the constructor computes it
    // fully reduced echelon basis, indexed by leading row: reduced column and its expression
    // in pivots
    std::vector<char> has_leading_;
    std::vector<Word> basis_vectors_, basis_combinations_;
    // the nonzero words of each basis vector (bit w stands for word w), mask_words_ per vector
    int mask_words_;
    std::vector<Word> nonzero_words_;
    // holders of the rows without leading row, num_words_ per row; valid in the build numbered
    // holders_stamp_[row] only
    std::vector<Word> holders_;
    std::vector<uint64_t> holders_stamp_;
    uint64_t stamp_ = 0;
    std::vector<int> order_;
    std::vector<int> spare_order_;   // scratch of the sort
    std::vector<uint64_t> keys_;     // scratch of the sort
    std::vector<int> used_;          // scratch: leading rows used by a reduction
    std::vector<int> vector_words_;  // scratch: nonzero words of a new basis vector
    std::vector<Word> vector_;       // scratch, zero outside the words in touched_
    std::vector<Word> touched_;      // scratch: words of vector_ that may be nonzero
};

}  // namespace feed
