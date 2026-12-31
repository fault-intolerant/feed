#pragma once
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "joint_search.hpp"

namespace feed::atom_loss {

/// Classes of the first sector by the total weight of the words of both sectors. All threads read
/// this object, and each shot has a Worker.
class JointDecoder {
  public:
    /// moves: DEM stabilizers of low weight. column_labels: the classes of the single columns. Both
    /// count the columns of the second sector after those of the first. runs, factors: of each
    /// sector. The factors are copied.
    JointDecoder(std::shared_ptr<const LossGraphArrays> graph, SparseLines moves,
                 std::span<const uint32_t> column_labels, const JointSearchSettings& settings,
                 std::span<const RunSettings> runs,
                 std::span<const std::span<const float>> factors);

    /// For one shot at a time on `threads` threads, or the first searches of many. The results do
    /// not depend on the threads. runs: null if these threads make the runs of the ensemble. The
    /// decoder and the runs must outlive the worker.
    struct Worker;
    std::shared_ptr<Worker> worker(int threads, RunSource* runs) const;
    static JointSearch& search(Worker& w);
    /// Energies of words of both sectors, relative to the one without faults
    std::vector<double> energies(const uint8_t* flags, const SparseLines& words) const;
    const LossGraph& graph() const { return graph_; }

  private:
    std::shared_ptr<const LossGraphArrays> arrays_;
    LossGraph graph_;  // of these arrays
    SparseLines moves_;
    SectorCode first_;
    std::unique_ptr<const SectorCode> second_;  // null if there is only one
    JointSearchSettings cfg_;
};

}  // namespace feed::atom_loss
