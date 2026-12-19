#include "serial_min_sum.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace feed {
namespace {

constexpr double kInfinite = std::numeric_limits<double>::max();
// Average row weight from which scanning prefixes and suffixes beats rescanning the row.
constexpr int kScanRowWeight = 12;

inline double smaller(double a, double b) { return a < b ? a : b; }

inline double signed_message(double scaling, int negatives, double magnitude) {
    const double sign = (negatives & 1) ? -1.0 : 1.0;
    return scaling * sign * magnitude;
}

}  // namespace

SerialMinSum::SerialMinSum(const SparseLines& rows, std::span<const double> priors, double scaling,
                           int max_iterations, std::vector<int> schedule)
    : SerialMinSum(make_graph(rows, static_cast<int>(priors.size())), priors, scaling,
                   max_iterations, std::move(schedule)) {}

std::shared_ptr<const SerialMinSum::Graph> SerialMinSum::make_graph(const SparseLines& rows,
                                                                    int num_columns) {
    auto graph = std::make_shared<Graph>();
    const int num_rows = rows.size(), num_edges = rows.num_entries();
    graph->num_rows = num_rows;
    graph->num_columns = num_columns;
    graph->column_rows = rows.transposed(num_columns);
    graph->row_begin.resize(num_rows + 1);
    for (int r = 0; r < num_rows; ++r) graph->row_begin[r] = rows.begin_of(r);
    graph->row_begin[num_rows] = num_edges;

    graph->column_begin.resize(num_columns + 1);
    for (int v = 0; v < num_columns; ++v) graph->column_begin[v] = graph->column_rows.begin_of(v);
    graph->column_begin[num_columns] = num_edges;
    // rows are visited in ascending order, hence so are the edges of every column
    graph->column_edges.resize(num_edges);
    std::vector<int> next(graph->column_begin.begin(), graph->column_begin.end() - 1);
    for (int r = 0; r < num_rows; ++r) {
        int edge = graph->row_begin[r];
        for (int v : rows[r])
            graph->column_edges[next[v]++] = {edge++, r, graph->row_begin[r], rows.length(r)};
    }
    return graph;
}

SerialMinSum::SerialMinSum(std::shared_ptr<const Graph> graph, std::span<const double> priors,
                           double scaling, int max_iterations, std::vector<int> schedule)
    : graph_(std::move(graph)),
      num_rows_(graph_->num_rows),
      num_columns_(graph_->num_columns),
      max_iterations_(max_iterations),
      scaling_(scaling),
      schedule_(std::move(schedule)),
      row_begin_(graph_->row_begin),
      column_begin_(graph_->column_begin),
      column_edges_(graph_->column_edges),
      column_rows_(graph_->column_rows) {
    if (max_iterations_ < 1) throw std::invalid_argument("max_iterations must be at least 1");
    if (static_cast<int>(priors.size()) != num_columns_)
        throw std::invalid_argument("priors must have one entry per column");
    if (static_cast<int>(schedule_.size()) != num_columns_)
        throw std::invalid_argument("the schedule must list every column once");
    std::vector<char> scheduled(num_columns_, 0);
    for (int v : schedule_) {
        if (v < 0 || v >= num_columns_ || scheduled[v])
            throw std::invalid_argument("the schedule must list every column once");
        scheduled[v] = 1;
    }
    const int num_edges = row_begin_[num_rows_];

    bool regular = true;
    for (int v = 0; v < num_columns_; ++v) regular &= column_rows_.length(v) == 3;
    for (int r = 0; r < num_rows_; ++r) regular &= row_begin_[r + 1] - row_begin_[r] == 6;
    kernel_ = regular                                   ? Kernel::kRegular36
              : num_edges >= kScanRowWeight * num_rows_ ? Kernel::kScans
                                                        : Kernel::kGeneric;
    if (kernel_ == Kernel::kRegular36) {
        regular_columns_.reserve(num_columns_);
        for (int v : schedule_) {
            RegularColumn c{};
            c.column = v;
            const auto edges = edges_of(v);
            for (int j = 0; j < 3; ++j) {
                c.edge[j] = edges[j].id;
                c.row[j] = edges[j].row;
                c.row_begin[j] = edges[j].row_begin;
                c.position[j] = edges[j].id - edges[j].row_begin;
            }
            regular_columns_.push_back(c);
        }
    }
    if (kernel_ == Kernel::kScans) {
        // the edges of the columns in the order they are updated, so that they are read in sequence
        ordered_columns_.reserve(num_columns_);
        ordered_rows_.reserve(num_edges);
        ordered_channel_llr_.reserve(num_columns_);
        for (int v : schedule_) {
            const auto column = column_rows_[v];
            ordered_columns_.push_back(
                {v, static_cast<int>(ordered_rows_.size()), static_cast<int>(column.size())});
            ordered_rows_.insert(ordered_rows_.end(), column.begin(), column.end());
        }
        suffixes_.resize(num_edges);
        summaries_.resize(num_rows_);
    }

    int max_degree = 0;
    for (int v = 0; v < num_columns_; ++v)
        max_degree = std::max(max_degree, column_rows_.length(v));
    incoming_.resize(max_degree);
    channel_llr_.resize(num_columns_);
    for (int v = 0; v < num_columns_; ++v) channel_llr_[v] = std::log((1 - priors[v]) / priors[v]);
    for (const OrderedColumn& c : ordered_columns_)
        ordered_channel_llr_.push_back(channel_llr_[c.column]);
    posterior_.resize(num_columns_);
    to_check_.resize(num_edges);
    syndrome_.resize(num_rows_);
    hard_.resize(num_columns_);
    hard_syndrome_.resize(num_rows_);
}

void SerialMinSum::set_llr_decay(double decay) {
    if (!(decay >= 0 && decay <= 1)) throw std::invalid_argument("llr_decay must be in [0, 1]");
    llr_decay_ = decay;
    if (decay != 0) history_.resize(num_columns_);
}

bool SerialMinSum::decode(std::span<const uint8_t> syndrome, const CancelFlag* cancel) {
    reset(syndrome);
    for (iterations_ = 1;; ++iterations_) {
        switch (kernel_) {
            case Kernel::kRegular36:
                iterate_regular36();
                break;
            case Kernel::kScans:
                iterate_scans();
                break;
            case Kernel::kGeneric:
                iterate_generic();
                break;
        }
        // Accumulate after the complete serial sweep, with no feedback into BP.
        // Overwriting on the first iteration also resets a previously cancelled run.
        if (llr_decay_ != 0) {
            if (iterations_ == 1) {
                history_ = posterior_;
            } else if (llr_decay_ == 1) {
                for (int j = 0; j < num_columns_; ++j) history_[j] += posterior_[j];
            } else {
                for (int j = 0; j < num_columns_; ++j)
                    history_[j] = posterior_[j] + llr_decay_ * history_[j];
            }
        }
        if (num_unsatisfied_ == 0) return true;
        if (iterations_ == max_iterations_ || cancelled(cancel)) return false;
    }
}

void SerialMinSum::reset(std::span<const uint8_t> syndrome) {
    std::copy(syndrome.begin(), syndrome.end(), syndrome_.begin());
    if (kernel_ == Kernel::kScans) {
        for (const OrderedColumn& c : ordered_columns_)
            std::fill_n(to_check_.begin() + c.begin, c.degree, channel_llr_[c.column]);
    } else {
        for (int v = 0; v < num_columns_; ++v)
            for (const Edge& edge : edges_of(v)) to_check_[edge.id] = channel_llr_[v];
    }
    std::fill(hard_.begin(), hard_.end(), 0);
    std::fill(hard_syndrome_.begin(), hard_syndrome_.end(), 0);
    num_unsatisfied_ = static_cast<int>(
        std::count_if(syndrome_.begin(), syndrome_.end(), [](uint8_t s) { return s; }));
}

void SerialMinSum::set_hard_decision(int column, uint8_t value, std::span<const int> rows) {
    if (value == hard_[column]) return;
    hard_[column] = value;
    for (int r : rows) {
        num_unsatisfied_ += hard_syndrome_[r] == syndrome_[r] ? 1 : -1;
        hard_syndrome_[r] ^= 1;
    }
}

// ---- (3, 6)-regular matrices ----------------------------------------------------------------

double SerialMinSum::regular_message(int row_begin, int position, int row) const {
    const double* x = &to_check_[row_begin];
#if defined(__ARM_NEON)
    // |x| with the edge itself masked out; minimum and sign count do not depend on the order
    const int64x2_t self = vdupq_n_s64(position);
    const int64x2_t i01 = {0, 1}, i23 = {2, 3}, i45 = {4, 5};
    const float64x2_t infinite = vdupq_n_f64(kInfinite), zero = vdupq_n_f64(0.0);
    const float64x2_t x01 = vld1q_f64(x), x23 = vld1q_f64(x + 2), x45 = vld1q_f64(x + 4);
    const uint64x2_t s01 = vceqq_s64(i01, self), s23 = vceqq_s64(i23, self),
                     s45 = vceqq_s64(i45, self);
    const float64x2_t a01 = vbslq_f64(s01, infinite, vabsq_f64(x01));
    const float64x2_t a23 = vbslq_f64(s23, infinite, vabsq_f64(x23));
    const float64x2_t a45 = vbslq_f64(s45, infinite, vabsq_f64(x45));
    const double magnitude = vminvq_f64(vminq_f64(vminq_f64(a01, a23), a45));
    // lanes with x <= 0 (other than the edge itself) are all ones, that is, -1
    const uint64x2_t n01 = vbicq_u64(vcleq_f64(x01, zero), s01);
    const uint64x2_t n23 = vbicq_u64(vcleq_f64(x23, zero), s23);
    const uint64x2_t n45 = vbicq_u64(vcleq_f64(x45, zero), s45);
    const uint64x2_t negated = vaddq_u64(vaddq_u64(n01, n23), n45);
    const int negatives =
        syndrome_[row] - static_cast<int>(vaddvq_s64(vreinterpretq_s64_u64(negated)));
#else
    double a[6];
    for (int j = 0; j < 6; ++j) a[j] = j == position ? kInfinite : std::abs(x[j]);
    const double magnitude =
        smaller(smaller(smaller(a[0], a[1]), smaller(a[2], a[3])), smaller(a[4], a[5]));
    int negatives = syndrome_[row] - (x[position] <= 0);
    for (int j = 0; j < 6; ++j) negatives += x[j] <= 0;
#endif
    return signed_message(scaling_, negatives, magnitude);
}

void SerialMinSum::iterate_regular36() {
    for (const RegularColumn& c : regular_columns_) {
        // the incoming messages come from distinct rows, so they can be computed up front
        double incoming[3];
        for (int j = 0; j < 3; ++j)
            incoming[j] = regular_message(c.row_begin[j], c.position[j], c.row[j]);
        double llr = channel_llr_[c.column];
        for (int j = 0; j < 3; ++j) {
            to_check_[c.edge[j]] = llr;
            llr += incoming[j];
        }
        posterior_[c.column] = llr;
        set_hard_decision(c.column, llr <= 0, c.row);
        double suffix = 0;
        for (int j = 2; j >= 0; --j) {
            to_check_[c.edge[j]] += suffix;
            suffix += incoming[j];
        }
    }
}

// ---- long rows: exclusive scans in update order ---------------------------------------------

inline void SerialMinSum::RowSummary::include(double value) {
    minimum = smaller(std::abs(value), minimum);
    negatives += value <= 0;
}

// A check sees the new messages from earlier columns and the old ones from later columns.
// Their minimum and sign parity combine exactly. Keep the two additions for the variable
// messages in ldpc's order, including the final addition of a zero suffix.
template <int Degree>
inline void SerialMinSum::update_column(size_t index) {
    const OrderedColumn& c = ordered_columns_[index];
    const int degree = Degree ? Degree : c.degree;
    const auto rows = std::span<const int>(ordered_rows_).subspan(c.begin, degree);
    double local[Degree ? Degree : 1];
    double* incoming = Degree ? local : incoming_.data();
    double llr = ordered_channel_llr_[index];
    for (int j = 0; j < degree; ++j) {
        const RowSummary& left = summaries_[rows[j]];
        const RowSummary& right = suffixes_[c.begin + j];
        incoming[j] = signed_message(scaling_, left.negatives + right.negatives,
                                     smaller(left.minimum, right.minimum));
        to_check_[c.begin + j] = llr;
        llr += incoming[j];
    }
    posterior_[c.column] = llr;
    set_hard_decision(c.column, llr <= 0, rows);
    double suffix = 0;
    for (int j = degree - 1; j >= 0; --j) {
        double& outgoing = to_check_[c.begin + j];
        outgoing += suffix;
        suffix += incoming[j];
        summaries_[rows[j]].include(outgoing);
    }
}

void SerialMinSum::iterate_scans() {
    // Save exclusive suffixes before updating any column. Each row sees the syndrome once.
    std::fill(summaries_.begin(), summaries_.end(), RowSummary{kInfinite, 0});
    for (size_t e = ordered_rows_.size(); e > 0; --e) {
        RowSummary& row = summaries_[ordered_rows_[e - 1]];
        suffixes_[e - 1] = row;
        row.include(to_check_[e - 1]);
    }
    for (int r = 0; r < num_rows_; ++r) summaries_[r] = {kInfinite, syndrome_[r]};
    for (size_t i = 0; i < ordered_columns_.size(); ++i) {
        switch (ordered_columns_[i].degree) {
            case 1:
                update_column<1>(i);
                break;
            case 2:
                update_column<2>(i);
                break;
            case 3:
                update_column<3>(i);
                break;
            case 4:
                update_column<4>(i);
                break;
            default:
                update_column<0>(i);
                break;
        }
    }
}

// ---- everything else ------------------------------------------------------------------------

double SerialMinSum::generic_message(const Edge& edge) const {
    double magnitude = kInfinite;
    int negatives = syndrome_[edge.row];
    for (int e = edge.row_begin; e < edge.row_begin + edge.row_length; ++e) {
        if (e == edge.id) continue;
        magnitude = smaller(std::abs(to_check_[e]), magnitude);
        negatives += to_check_[e] <= 0;
    }
    return signed_message(scaling_, negatives, magnitude);
}

void SerialMinSum::iterate_generic() {
    for (int v : schedule_) {
        const auto edges = edges_of(v);
        const int degree = static_cast<int>(edges.size());
        for (int j = 0; j < degree; ++j) incoming_[j] = generic_message(edges[j]);
        double llr = channel_llr_[v];
        for (int j = 0; j < degree; ++j) {
            to_check_[edges[j].id] = llr;
            llr += incoming_[j];
        }
        posterior_[v] = llr;
        set_hard_decision(v, llr <= 0, column_rows_[v]);
        double suffix = 0;
        for (int j = degree - 1; j >= 0; --j) {
            to_check_[edges[j].id] += suffix;
            suffix += incoming_[j];
        }
    }
}

}  // namespace feed
