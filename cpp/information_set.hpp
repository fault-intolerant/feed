#pragma once
#include <cstdint>
#include <span>
#include <vector>

#include "bits.hpp"
#include "cancel.hpp"
#include "cost_units.hpp"
#include "sparse_lines.hpp"

namespace feed {

/// The rows of a column that has at most kSlots of them, then the row past the last. A column with
/// more rows has -1 instead. Half a cache line, aligned to lie in one.
struct alignas(32) RowSlots {
    static constexpr int kSlots = 8;
    int rows[kSlots];
};

/// A split of the columns of D into pivots (independent, likeliest errors first) and free columns,
/// together with the solution of D e = s.
///
/// A solution is fixed by its free part, so words are represented by the set of pivots they flip
/// ("pivot space") plus an explicit list of free columns. Working in pivot space rather than on all
/// columns is what keeps the search cheap for wide detector error models.
///
/// The dependency of a free column (the pivots summing to it) is the sum of the combinations of
/// the rows it meets. Only those of the first free columns are stored, as many as the builder is
/// asked for; the others are computed when needed, as a wide detector error model has far more free
/// columns than pivots and a table of all their dependencies would not stay in cache.
struct InformationSet {
    // Of a pivot-space vector: words_for(the number of rows of D) if all columns were scanned, else
    // just enough for the pivots.
    int num_words = 0;
    // Both in scan order, and only of the columns that were scanned: the builder may stop early,
    // see its build().
    std::vector<int> pivots;
    std::vector<int> free_columns;
    // Pivots of the solution without free columns (OSD-0), with zeros up to dependency_stride().
    std::vector<Word> center;

    int num_free() const { return static_cast<int>(free_columns.size()); }
    /// The dependency of free column f, which must be stored.
    const Word* dependency(int f) const {
        return words_of(dependencies_) + static_cast<size_t>(f) * dependency_stride();
    }
    /// Words from one stored dependency to the next: num_words, rounded up to whole blocks of
    /// kWordsPerLine. The words after a dependency are zero.
    int dependency_stride() const {
        return (num_words + kWordsPerLine - 1) / kWordsPerLine * kWordsPerLine;
    }
    static constexpr int kWordsPerLine = kBlockWords;  // of a cache line
    /// The dependency of any free column f: the stored one, or computed into `scratch`
    /// (num_words words).
    const Word* dependency(int f, Word* scratch) const {
        if (f < num_stored_) return dependency(f);
        compute_dependency(f, scratch);
        return scratch;
    }
    /// The rows of D that free column f meets: its dependency is the sum of their combinations.
    std::span<const int> rows_of_free(int f) const { return (*columns_)[free_columns[f]]; }
    /// The same rows in slots.
    const RowSlots& slots_of_free(int f) const { return slots_[free_columns[f]]; }
    /// Whether no column has more than kSlots / 2 rows.
    bool half_slots() const { return half_slots_; }
    /// The combination of a row, num_words words and zeros up to whole blocks (see
    /// row_combinations_). That of the row past the last is zero.
    const Word* row_combination(int row) const {
        return words_of(row_combinations_) + static_cast<size_t>(row) * stride_;
    }
    /// Whether the combinations are sparse enough (at most 1/8 of their words nonzero on average)
    /// that dependencies are better handled by their nonzero words than as dense vectors.
    bool sparse() const { return sparse_; }
    /// Add the dependency of free column f to `out`, marking in `touched` (one bit per word of
    /// `out`, words_for(num_words) words) every word it may change. Costs the nonzero words of
    /// the combinations only. Requires sparse().
    void add_dependency(int f, Word* out, Word* touched) const;

  private:
    friend class InformationSetBuilder;
    void compute_dependency(int f, Word* out) const;
    /// Store the dependencies of the first `count` free columns (at most all of them).
    void store_dependencies(int count);

    const SparseLines* columns_ = nullptr;  // of D
    const RowSlots* slots_ = nullptr;       // of the same columns
    bool half_slots_ = false;
    // Per row, and one more past the last, stride_ words of which the first num_words are in use:
    // if the row leads a pivot, the pivots summing to the unit vector of that row on the leading
    // rows; otherwise zero.
    std::vector<WordBlock> row_combinations_;
    // if sparse_, the nonzero words of the combination of row r:
    // combination_words_[combination_offsets_[r] .. combination_offsets_[r + 1] - 1]
    std::vector<int> combination_offsets_, combination_words_;
    int stride_ = 0;  // words per row of row_combinations_: whole blocks, at least num_words
    bool sparse_ = false;
    std::vector<WordBlock> dependencies_;  // dependency_stride() per stored free column
    int num_stored_ = 0;                   // free columns
};

/// Gaussian elimination by column insertion, bit-packed.
///
/// Every pivot has a leading row. The builder keeps the image of the unit vector of every row: its
/// remainder modulo the pivots, which is zero on all leading rows. The remainder of a column is the
/// sum of the images of its rows. If it vanishes, the column is free. Otherwise the column is the
/// next pivot, one of the rows of the remainder becomes a leading row, and the remainder is added
/// to all images that have this row, which the holders of the row list. Any row of the remainder
/// can lead: the one that the fewest images have is taken, which leaves the fewest images to
/// update. Only the center of a syndrome without a solution depends on the leading rows. It is
/// defined with the highest row of every remainder leading, and such a syndrome is inserted again
/// so. Columns are inserted until the rank of D is reached; the later ones are free without a test.
/// A build may also stop once it has the free columns that the caller needs (see build()).
///
/// Most columns are free, and all that matters of their remainder is that it vanishes. This is read
/// off a fingerprint: every row has a fixed 64-bit vector, bit k for row k < 64 and pseudorandom
/// for the others, and the fingerprint of a set of rows is the sum of theirs. A remainder of
/// nonzero fingerprint is nonzero; a nonzero remainder has fingerprint 0 with probability 2^-64,
/// as with the labels of the classes, and never with at most 64 rows. The images themselves are
/// only read for the pivots.
///
/// The combination of a row are the pivots that were added to its unit vector. A free column lies
/// in the span of the pivots before it, so its dependency is the sum of the combinations of its
/// rows, and later pivots do not change this sum. Pivots are chosen greedily in a fixed order and
/// dependencies are unique, so the result does not depend on how they are computed, nor on the
/// choice of the leading rows.
class InformationSetBuilder {
  public:
    enum class Status { kReady, kInconsistentSyndrome, kCancelled };

    InformationSetBuilder(const SparseLines& columns, int num_rows);

    /// Columns are scanned by increasing signed LLR; ties keep the column order. The dependencies
    /// of the first `stored_dependencies` free columns are stored (-1: all).
    ///
    /// With needed_free >= 0 the scan may stop once so many free columns are found and the
    /// syndrome is solved. The set then has the pivots and the free columns found up to there. The
    /// center, these free columns and their dependencies are those of a full scan, since a column
    /// depends only on the pivots before it.
    ///
    /// `result` is of use only if the status is kReady.
    Status build(std::span<const uint8_t> syndrome, std::span<const double> llrs,
                 const CancelFlag* cancel, InformationSet& result, int stored_dependencies = -1,
                 int needed_free = -1);

    int rank() const { return rank_; }

  private:
    /// Insert the columns from next_ on, in the order of order_, until the rank is reached or,
    /// with needed_free >= 0, until so many free columns are found and the syndrome (its rows are
    /// in syndrome_rows_) is solved. False if cancelled.
    bool scan(const CancelFlag* cancel, InformationSet& result, int needed_free);
    /// The same with kRows slots read per column: kSlots, or half of them if half_slots_.
    template <int kRows>
    bool scan(const CancelFlag* cancel, InformationSet& result, int needed_free);
    /// Scan from the start, and once more with the highest rows leading, to the end, if the
    /// syndrome has no solution. False if cancelled.
    bool insert_columns(const CancelFlag* cancel, InformationSet& result, int needed_free);
    /// The state before the first column: no pivots.
    void reset_insertion(InformationSet& result);
    /// Fill the center, the combinations and the stored dependencies of the result from the state
    /// of the scan.
    void finish(InformationSet& result, int stored_dependencies);
    /// The fingerprint of the remainder of the column.
    template <int kRows>
    uint64_t print_of_remainder(int column) const;
    /// Whether the syndrome lies in the span of the pivots.
    bool syndrome_is_solved() const;
    /// Write the sum of the images of the rows to vector_, on the words of the returned mask; it
    /// is zero on the others.
    template <size_t kExtent>
    Word remainder(std::span<const int, kExtent> rows);
    /// Make the column pivot `new_pivot`. Its remainder has the fingerprint `print`, not 0.
    void insert_pivot(int column, int new_pivot, uint64_t print);
    /// order_ = columns by increasing LLR, ties in column order. With needed_free >= 0 maybe only
    /// its first sorted_ entries, which are final; the scan asks for the others when it gets
    /// there.
    void sort_by_llr(std::span<const double> llrs, int needed_free);
    /// Put the columns that sort_by_llr left out in order_. Does not read the LLRs.
    void sort_rest();

    // A remainder of at most this many words leaves exact masks of the images it is added to; a
    // longer one adds its own mask to theirs.
    static constexpr int kExactWords = 8;

    SparseLines columns_;
    int num_rows_, num_words_, num_blocks_;
    int rank_ = -1;  // unknown while the constructor computes it
    // The image of every row, num_words_ words each, and an empty one past the last row. Only the
    // words of its mask are set, the others are zero: bit i of the mask stands for the
    // 2^mask_shift_ words from i << mask_shift_ on.
    std::vector<Word> images_;
    std::vector<uint64_t> prints_, row_prints_;  // fingerprints of the images and of the rows
    std::vector<Word> masks_;
    int mask_shift_ = 0;
    // num_blocks_ blocks per row that leads a pivot, the others are undefined, and zeros past the
    // last row; empty between builds
    std::vector<WordBlock> combinations_;
    // Whether the highest row of a remainder leads its pivot, not the one in the fewest images.
    bool highest_leads_ = false;
    bool solved_ = false;  // whether the syndrome of the last build has a solution
    // Per row: the number of its holders, 0 if the row leads a pivot; 1 past the last row.
    std::vector<int> holder_counts_;
    bool half_slots_ = true;       // whether no column has more than kSlots / 2 rows
    std::vector<RowSlots> slots_;  // per column
    // num_words_ words per row that does not lead a pivot: the rows whose images have it. Not set
    // while the only holder is the row itself, that is, while the count is 1.
    std::vector<Word> holders_;
    std::vector<int> order_;
    size_t next_ = 0;        // the first column of order_ that was not scanned
    bool complete_ = false;  // whether the last scan went through all columns
    // order_ is set up to sorted_; the columns that are not in it yet have keys above limit_key_
    size_t sorted_ = 0;
    uint32_t limit_key_ = 0;
    // Per column, a key above the column: keys_ in column order, read again while order_ is not
    // all set; the others are scratch of the sort.
    std::vector<uint64_t> keys_, spare_keys_, more_keys_;
    std::vector<int> counts_;                // scratch of the sort
    std::vector<int> vector_words_;          // scratch: nonzero words of a new pivot's remainder
    std::vector<int> syndrome_rows_;         // scratch: of the syndrome
    std::vector<Word> vector_;               // scratch: remainder of the column being inserted
    std::vector<int> vector_rows_;           // scratch: the rows of a new pivot's remainder
    std::vector<const Word*> leading_rows_;  // scratch: combinations to sum
};

}  // namespace feed
