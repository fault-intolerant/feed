#pragma once
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "cancel.hpp"
#include "sparse_lines.hpp"

namespace feed {

/// Serial-schedule normalized min-sum belief propagation.
///
/// Performs the same floating-point operations in the same order as the serial minimum-sum decoder
/// of ldpc 2.x, so hard decisions, posterior LLRs and the convergence flag agree bit for bit (this
/// requires -ffp-contract=off). Only the data layout and the bookkeeping differ:
///  - messages live in flat arrays instead of linked lists;
///  - the number of unsatisfied checks is maintained incrementally;
///  - the row minimum is found by one of three kernels, chosen from the shape of the matrix.
class SerialMinSum {
  public:
    /// The layout of a matrix that does not depend on the schedule or the priors (edges by row and
    /// by column), which BP runs on the same matrix can share.
    struct Graph;
    /// The graph of the matrix with the given rows and `num_columns` columns.
    static std::shared_ptr<const Graph> make_graph(const SparseLines& rows, int num_columns);

    /// `schedule` is the order in which columns are updated in every iteration; it must be a
    /// permutation of the columns.
    SerialMinSum(const SparseLines& rows, std::span<const double> priors, double scaling,
                 int max_iterations, std::vector<int> schedule);
    /// The same, on a shared graph.
    SerialMinSum(std::shared_ptr<const Graph> graph, std::span<const double> priors, double scaling,
                 int max_iterations, std::vector<int> schedule);

    /// Only affects the vector used to sort OSD columns. Zero selects the last posterior.
    void set_llr_decay(double decay);
    const std::vector<double>& osd_reliability() const {
        return llr_decay_ == 0 ? posterior_ : history_;
    }

    /// Returns whether the hard decision reproduces the syndrome.
    bool decode(std::span<const uint8_t> syndrome, const CancelFlag* cancel = nullptr);

    const std::vector<uint8_t>& hard_decision() const { return hard_; }
    const std::vector<double>& posterior_llrs() const { return posterior_; }
    int iterations() const { return iterations_; }
    /// Number of checks the hard decision violates.
    int num_unsatisfied() const { return num_unsatisfied_; }
    int num_rows() const { return num_rows_; }
    int num_columns() const { return num_columns_; }

    struct Edge {
        int id;         // index into the message arrays
        int row;        // check it belongs to
        int row_begin;  // first edge of that row
        int row_length;
    };
    struct Graph {
        int num_rows, num_columns;
        std::vector<int> row_begin, column_begin;  // one more entry than rows (columns)
        std::vector<Edge> column_edges;            // by column, rows ascending
        SparseLines column_rows;
    };

  private:
    enum class Kernel {
        kRegular36,  // every column has 3 entries and every row 6 (BB codes)
        kScans,      // long rows (circuit-level DEMs): combine old suffixes and new prefixes
        kGeneric,    // rescan the row for every message
    };
    /// One column of a (3, 6)-regular matrix, so that the inner loop needs no indirection.
    struct RegularColumn {
        int column;
        int edge[3];
        int row[3];
        int row_begin[3];
        int position[3];  // of the edge within its row
    };
    /// Summary of a segment of a check row in update order.
    struct RowSummary {
        double minimum;
        int negatives;
        void include(double value);
    };
    /// A column in schedule order, with its rows at ordered_rows_[begin, begin + degree).
    struct OrderedColumn {
        int column;
        int begin;
        int degree;
    };

    void reset(std::span<const uint8_t> syndrome);
    void iterate_regular36();
    void iterate_scans();
    template <int Degree>
    void update_column(size_t index);
    void iterate_generic();

    double regular_message(int row_begin, int position, int row) const;
    double generic_message(const Edge& edge) const;
    void set_hard_decision(int column, uint8_t value, std::span<const int> rows);
    std::span<const Edge> edges_of(int column) const {
        return {column_edges_.data() + column_begin_[column],
                static_cast<size_t>(column_begin_[column + 1] - column_begin_[column])};
    }

    std::shared_ptr<const Graph> graph_;  // the views below refer to it
    int num_rows_, num_columns_, max_iterations_;
    double scaling_;
    Kernel kernel_;
    std::vector<int> schedule_;
    std::span<const int> row_begin_, column_begin_;
    std::span<const Edge> column_edges_;
    const SparseLines& column_rows_;
    std::vector<RegularColumn> regular_columns_;  // in schedule order
    // long rows: edge indices follow the schedule, then ascending row within each column
    std::vector<OrderedColumn> ordered_columns_;
    std::vector<int> ordered_rows_;
    std::vector<double> ordered_channel_llr_;
    std::vector<RowSummary> summaries_, suffixes_;
    std::vector<double> incoming_;  // scratch, one entry per edge of a column

    std::vector<double> channel_llr_, posterior_, to_check_;
    std::vector<uint8_t> syndrome_, hard_, hard_syndrome_;
    int num_unsatisfied_ = 0;
    int iterations_ = 0;
    double llr_decay_ = 0;
    std::vector<double> history_;
};

}  // namespace feed
