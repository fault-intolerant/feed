#pragma once
#include <array>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "loss_graph.hpp"
#include "loss_times.hpp"

namespace feed::atom_loss {

/// Columns and checks of one sector, or of both
struct Range {
    int column, end_column, check, end_check;
};
inline Range whole(const LossGraph& g) { return {0, g.n_cols, 0, g.n_checks}; }

/// Belief propagation for the faults of a word, for an error model without loss times: a lost atom
/// gives its columns fair random bits with fixed probabilities, the averages over its loss times.
/// These are averaged again after every iteration, with what it tells about the columns. The word
/// of one sector can be known. Then only the checks of the other one are used.
///
/// Checks that share a column which is probably random are summed over together, as one block. A
/// Pauli source hits one column in each sector and connects them. Messages are odds p1 / p0, or
/// biases 1 - 2 p, so that no exponentials are needed.
class JointInference {
  public:
    static constexpr int kLanes = 8;  // entries that the loops take at once
    struct Settings {
        int iterations;  // of every JointShot::infer
        int block_size;  // checks in the largest block, at most 8
    };
    /// Everything is borrowed.
    JointInference(const LossGraph& graph, const LossTimes& times, const Settings& settings);
    /// The syndrome is borrowed. quiet: probability of every column that no random bit acts on it,
    /// given only the flags. open: the part to infer. word: the known hit columns outside.
    void start(const uint8_t* syndrome, std::span<const double> quiet, const Range& open,
               std::span<const int> word = {});
    /// Some iterations, or some more. wanted: the columns that need biases in the end. Unless these
    /// are all, no iterations can follow.
    void run(int iterations, const Range& wanted);
    /// The bias of every wanted column from everything but its checks
    std::span<const float> biases(const Range& wanted) const {
        return std::span(bias_).subspan(wanted.column, wanted.end_column - wanted.column);
    }

  private:
    // A check or a block with its columns, filled up with a column that is never hit. odds, bias:
    // of the columns, with this line and without it
    struct Line {
        const int* cols;
        float *message, *odds, *bias;
        int size;
    };
    // The sources of `kLanes` columns that have equally many: those of column i are first + i,
    // first + i + kLanes, ...
    struct Group {
        std::array<int, kLanes> columns;
        int first, end;
    };
    struct Block {
        int checks, syndrome;  // one bit for each check
        int first, size;       // its columns in block_cols_
        int part, end_part;    // in parts_
    };
    struct Part {  // columns with the same checks of the block
        int checks, end;
    };
    const LossGraph& g_;
    const LossTimes& times_;
    const Settings& settings_;
    float least_odds_;  // in a message, so that all products of messages are finite
    // Constant: the biases of the columns from their own sources and from all sources, and the
    // columns of every check.
    std::vector<float> own_, all_;
    std::vector<int> row_start_, row_cols_;
    // The sources that hit two columns, in groups by their first one. at_second_: their places in
    // this list, in groups by their second column
    std::vector<Group> by_first_, by_second_;
    std::vector<float> pair_bias_;
    std::vector<int> second_, at_second_;

    const uint8_t* syndrome_ = nullptr;
    Range open_{};
    LossTimes::State state_;
    std::vector<double> seen_faults_, now_quiet_, sites_;
    std::vector<float> to_first_, to_second_;  // messages of the sources
    std::vector<float> fault_, quiet_, bias_;  // of the columns: from faults, random bits, both
    std::vector<float> prior_, total_;         // their odds, without and with their checks
    std::vector<float> seen_, known_;  // their biases from the checks alone, and from everything
    std::vector<float> message_, block_message_;  // of the checks and of the blocks
    std::vector<int> single_[2], block_cols_;     // checks in no block, by sector
    std::vector<Block> blocks_;
    std::vector<Part> parts_;

    std::vector<float> odds_[2], without_[2], out_;
    std::vector<std::pair<float, int>> random_;
    std::vector<int> root_, next_, count_;  // rings of checks, and the checks of the ring of a root
    std::vector<int> column_, checks_;

    static size_t filled(size_t size) { return (size + kLanes - 1) / kLanes * kLanes; }
    std::vector<Group> group_sources(int side, std::vector<int>& sources) const;
    void set_biases();
    void send_all();                   // every check sends its messages once
    void update(const Range& wanted);  // the loss times and the sources, after send_all
    void send_sources(const Range& wanted);
    void make_blocks();
    void add_block(int root);
    void receive(const Line& line);
    template <class All>
    void send(const Line& line, const All& all);
    void update_checks(std::span<const int> checks);
    void update_block(const Block& block);
};

}  // namespace feed::atom_loss
