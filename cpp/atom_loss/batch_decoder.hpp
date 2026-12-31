#pragma once
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

#include "joint_decoder.hpp"

namespace feed::atom_loss {

/// Decodes many shots at the same time. One call at a time does the work, others wait.
class BatchDecoder {
  public:
    explicit BatchDecoder(std::unique_ptr<const JointDecoder> decoder)
        : decoder_(std::move(decoder)) {}
    const JointDecoder& decoder() const { return *decoder_; }

    /// Calls put(i, result of shot i), also at the same time for different shots. In a batch every
    /// thread takes shots of its own, and on a single shot all threads work together. The results
    /// do not depend on their number. The calling thread asks `keep_going` now and then, and the
    /// batch ends early if it returns false.
    void decode(int threads, std::span<const JointSearch::Shot> shots,
                const std::function<void(size_t, const JointSearch::Result&)>& put,
                const std::function<bool()>& keep_going = nullptr);

    /// One shot with given words, see JointSearch::compare
    JointSearch::Result compare(int threads, const JointSearch::Shot& shot,
                                const SparseLines& words);

    /// From now on this makes the runs of the ensemble. Without it the threads of the shot make
    /// them.
    void set_runs(std::shared_ptr<RunSource> runs);

  private:
    std::unique_ptr<const JointDecoder> decoder_;
    std::mutex one_call_;
    std::shared_ptr<RunSource> runs_;
    // Kept between calls: a worker for each thread of a batch, and one with more threads for single
    // shots
    std::vector<std::shared_ptr<JointDecoder::Worker>> workers_;
    std::shared_ptr<JointDecoder::Worker> single_;
    int single_threads_ = 0;
    JointDecoder::Worker& single_worker(int threads);
};

}  // namespace feed::atom_loss
