#include "run_queue.hpp"

#include <stdexcept>
#include <utility>

namespace feed::atom_loss {
namespace {

constexpr const char* kNoServer = "the decoder is closed";

}  // namespace

std::vector<EnsembleCandidates> RunQueue::candidates(int sector,
                                                     std::span<const WeightedShot> searches) {
    std::vector<EnsembleCandidates> out(searches.size());
    const auto group = std::make_shared<Group>(searches.size());
    std::unique_lock lock(mutex_);
    if (closed_) throw std::runtime_error(kNoServer);
    for (size_t i = 0; i < searches.size(); ++i)
        waiting_.push_back({sector, &searches[i], &out[i], group});
    asked_.notify_one();
    group->done.wait(lock, [&] { return group->left == 0; });
    if (!group->error.empty()) throw std::runtime_error(group->error);
    return out;
}

RunQueue::Load RunQueue::take(size_t most) {
    std::unique_lock lock(mutex_);
    asked_.wait(lock, [&] { return closed_ || !waiting_.empty(); });
    Load load;
    if (closed_) return load;
    const int sector = waiting_.front().sector;
    std::deque<Request> rest;
    for (const Request& r : waiting_) {
        if (r.sector == sector && load.size() < most)
            load.push_back(r);
        else
            rest.push_back(r);
    }
    waiting_ = std::move(rest);
    if (!waiting_.empty()) asked_.notify_one();
    return load;
}

void RunQueue::give(const Load& load, const std::string& error) {
    std::vector<std::shared_ptr<Group>> complete;
    {
        const std::lock_guard lock(mutex_);
        for (const Request& r : load) {
            if (!error.empty()) r.group->error = error;
            if (--r.group->left == 0) complete.push_back(r.group);
        }
    }
    // Without the lock, which each of the threads takes first
    for (const auto& group : complete) group->done.notify_one();
}

void RunQueue::close() {
    Load rest;
    {
        const std::lock_guard lock(mutex_);
        closed_ = true;
        rest.assign(waiting_.begin(), waiting_.end());
        waiting_.clear();
    }
    asked_.notify_all();
    give(rest, kNoServer);
}

}  // namespace feed::atom_loss
