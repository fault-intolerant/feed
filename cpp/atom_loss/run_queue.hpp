#pragma once
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "proposer.hpp"

namespace feed::atom_loss {

/// Collects the searches of all threads for servers that make the runs of many searches at once
/// (gpu/server.py). A thread that asks waits for its answers.
class RunQueue : public RunSource {
    struct Group {  // the searches of one call
        explicit Group(size_t searches) : left(searches) {}
        size_t left;
        std::string error;
        std::condition_variable done;
    };

  public:
    struct Request {
        int sector;
        const WeightedShot* search;
        EnsembleCandidates* found;  // the answer
        std::shared_ptr<Group> group;
    };
    using Load = std::vector<Request>;  // of one sector

    /// Throws std::runtime_error if a server failed.
    std::vector<EnsembleCandidates> candidates(int sector,
                                               std::span<const WeightedShot> searches) override;

    /// For the servers. Waits for searches and takes up to `most` of the same sector, the oldest
    /// first. Empty after close().
    Load take(size_t most);
    /// The searches of the load have their answers, or there are none because of this error.
    void give(const Load& load, const std::string& error);
    /// All searches without an answer fail, and all later ones.
    void close();

  private:
    std::mutex mutex_;
    std::condition_variable asked_;
    std::deque<Request> waiting_;
    bool closed_ = false;
};

}  // namespace feed::atom_loss
