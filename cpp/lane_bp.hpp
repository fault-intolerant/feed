#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <new>
#include <span>
#include <vector>

#include "sparse_lines.hpp"

namespace feed {

/// The matrix of LaneBP, which decoders in several threads can share.
struct LaneGraph {
    LaneGraph(const SparseLines& rows, int num_columns);
    int num_rows() const { return static_cast<int>(row_begin.size()) - 1; }

    int num_columns;
    std::vector<int> row_begin, columns;
    SparseLines rows_of_column;
};

/// Memory aligned to whole SIMD vectors, as the kernels need it. The default allocator of gcc
/// aligns a vector wider than the registers of the baseline instruction set only to those
/// registers.
template <typename Vector>
struct VectorAllocator {
    typedef Vector value_type;
    static constexpr std::align_val_t kAlignment{sizeof(Vector)};
    VectorAllocator() = default;
    template <typename Other>
    VectorAllocator(const VectorAllocator<Other>&) {}
    Vector* allocate(size_t n) {
        return static_cast<Vector*>(::operator new(n * sizeof(Vector), kAlignment));
    }
    void deallocate(Vector* p, size_t) { ::operator delete(p, kAlignment); }
    bool operator==(const VectorAllocator&) const { return true; }
};

/// The SIMD vectors of 4 and 8 lanes, written out one by one: gcc 14 does not take a vector whose
/// size depends on a template parameter for a vector.
template <int kLanes>
struct LaneVectors;
template <>
struct LaneVectors<4> {
    typedef float Floats __attribute__((vector_size(16)));
    typedef int32_t Ints __attribute__((vector_size(16)));
};
template <>
struct LaneVectors<8> {
    typedef float Floats __attribute__((vector_size(32)));
    typedef int32_t Ints __attribute__((vector_size(32)));
};

/// Several min-sum BP runs side by side on one matrix, one per lane of a SIMD vector. The lanes may
/// belong to one syndrome or to several. What a lane computes does not depend on the others.
///
/// The checks are updated one after the other (check-serial), in the order of the rows. One
/// iteration is a single pass over the edges.
///
/// With memory, the field of a column is (1 - gamma) w + gamma L, where L is the posterior after
/// the previous iteration, as in Relay-BP. Every row must have at least two columns (see UnitRows).
///
/// There are versions with 4 and 8 lanes.
template <int kLanes>
class LaneBP {
  public:
    typedef typename LaneVectors<kLanes>::Floats Floats;
    typedef typename LaneVectors<kLanes>::Ints Ints;
    template <typename Vector>
    using Array = std::vector<Vector, VectorAllocator<Vector>>;

    explicit LaneBP(std::shared_ptr<const LaneGraph> graph);

    /// Start a run in a lane. `weights` are the log-likelihood ratios of the columns. `gamma`:
    /// memory strengths, empty for none. `posterior`: where the run starts, empty for the weights.
    void start(int lane, std::span<const uint8_t> syndrome, std::span<const float> weights,
               float scaling, std::span<const float> gamma = {},
               std::span<const float> posterior = {});
    /// One iteration of all lanes. Returns the lanes, as bits, whose hard decision now has the
    /// syndrome. Lanes outside of `active` may be reported or not.
    unsigned iterate(unsigned active);

    /// Checks that were violated when the last iteration came to them: a measure of progress.
    int violated_on_the_way(int lane) const { return violated_[lane]; }

    /// Columns of the hard decision, ascending.
    void support(int lane, std::vector<int>& out) const;
    void posterior(int lane, std::span<float> out) const;
    /// The posterior summed over the iterations of the run.
    void history(int lane, std::span<float> out) const;
    /// Checks that the hard decision violates.
    int num_violated(int lane);
    int num_columns() const { return num_columns_; }

  private:
    // an empty vector (a matrix without columns) has no lanes: no offset from its null pointer
    float* lane_of(Array<Floats>& v, int lane) {
        return v.empty() ? nullptr : reinterpret_cast<float*>(v.data()) + lane;
    }
    const float* lane_of(const Array<Floats>& v, int lane) const {
        return v.empty() ? nullptr : reinterpret_cast<const float*>(v.data()) + lane;
    }

    std::shared_ptr<const LaneGraph> graph_;
    int num_columns_;
    std::vector<uint32_t> places_;  // per edge, by rows: its column times the bytes of a vector
    Array<Floats> messages_;        // per edge, by rows
    Array<Floats> posterior_, history_;
    Array<Ints> syndrome_;  // the sign bit is set where the syndrome is 1
    Array<Floats> weights_, gamma_, field_;
    alignas(4 * kLanes) Floats scaling_{};
    alignas(4 * kLanes) Ints violated_{};
    // 0 in lanes that start with the next iteration, otherwise ~0
    alignas(4 * kLanes) Ints keep_messages_{};
    unsigned starting_ = 0;                    // these lanes, as bits
    unsigned with_memory_ = 0;                 // lanes with memory
    std::array<int, kLanes> seen_violated_{};  // a check of each lane that was not satisfied
    std::vector<uint8_t> leftover_;            // scratch: per check, the lanes that violate it
};

/// Rows with a single column fix its value. This removes such rows and columns, and those that
/// become fixed after them, from the matrix that BP sees. Nothing is lost: every error with the
/// syndrome has the fixed values.
class UnitRows {
  public:
    UnitRows(const SparseLines& columns, int num_rows);
    /// The remaining matrix by rows, with its own numbers of rows and columns.
    const SparseLines& rows() const { return rows_; }
    int num_columns() const { return static_cast<int>(kept_columns_.size()); }
    /// Original index of every remaining column.
    std::span<const int> columns() const { return kept_columns_; }
    /// The syndrome of the remaining rows, and in `fixed` the fixed columns with the value 1.
    /// Returns false if the syndrome contradicts a fixed value; then no error has it.
    bool reduce(std::span<const uint8_t> syndrome, std::vector<uint8_t>& reduced,
                std::vector<int>& fixed) const;
    std::span<const int> fixed_columns() const { return fixed_columns_; }

  private:
    SparseLines columns_, rows_;
    std::vector<int> kept_columns_, kept_rows_;
    std::vector<int> fixed_columns_, fixing_rows_;  // in the order in which they are fixed
    std::vector<int> other_rows_;                   // rows without a remaining column that fix none
};

}  // namespace feed
