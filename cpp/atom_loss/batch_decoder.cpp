#include "batch_decoder.hpp"

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <thread>
#include <utility>

#include "team.hpp"

namespace feed::atom_loss {
namespace {

// The most first searches together: as many as the ensemble has lanes on a CPU. A RunSource works
// on many at the same time.
constexpr int kMostTogether = 8, kMostForSource = 64;

}  // namespace

void BatchDecoder::set_runs(std::shared_ptr<RunSource> runs) {
    const std::lock_guard lock(one_call_);
    workers_.clear();
    single_.reset();
    runs_ = std::move(runs);
}

// More threads than processors are useful for a batch if they wait for a RunSource, but not here.
JointDecoder::Worker& BatchDecoder::single_worker(int threads) {
    if (const int processors = static_cast<int>(std::thread::hardware_concurrency()))
        threads = std::min(threads, processors);
    if (workers_.empty()) workers_.resize(1);
    auto& worker = threads == 1 ? workers_[0] : single_;
    if (!worker || (threads > 1 && single_threads_ != threads)) {
        worker.reset();
        worker = decoder_->worker(threads, runs_.get());
        if (threads > 1) single_threads_ = threads;
    }
    return *worker;
}

JointSearch::Result BatchDecoder::compare(int threads, const JointSearch::Shot& shot,
                                          const SparseLines& words) {
    const std::lock_guard one_call(one_call_);
    return JointDecoder::search(single_worker(threads)).compare(shot, words);
}

void BatchDecoder::decode(int threads, std::span<const JointSearch::Shot> shots,
                          const std::function<void(size_t, const JointSearch::Result&)>& put,
                          const std::function<bool()>& keep_going) {
    const std::lock_guard one_call(one_call_);
    if (shots.size() == 1) {
        JointSearch& search = JointDecoder::search(single_worker(threads));
        put(0, search.finish(shots[0], std::move(search.begin(shots)[0]), true));
        return;
    }
    const int count = static_cast<int>(shots.size());
    Team team(std::min(threads, count));
    if (workers_.size() < size_t(team.size())) workers_.resize(team.size());
    // So few that all threads end at about the same time
    const int together =
        std::clamp(count / (8 * team.size()), 1, runs_ ? kMostForSource : kMostTogether);

    std::mutex mutex;
    std::condition_variable changed;
    std::deque<std::pair<size_t, JointSearch::Answer>> begun;  // for any worker
    int next = 0, beginning = 0;                               // workers that will add to `begun`
    bool stop = false;
    team.run(team.size(), [&](int member, int) {
        auto& worker = workers_[member];
        std::unique_lock lock(mutex, std::defer_lock);
        try {
            if (!worker) worker = decoder_->worker(1, runs_.get());
            JointSearch& search = JointDecoder::search(*worker);
            for (;;) {
                const bool goes_on = member || !keep_going || keep_going();
                lock.lock();
                if (!goes_on) {
                    stop = true;
                    changed.notify_all();
                }
                changed.wait(lock,
                             [&] { return stop || !begun.empty() || next < count || !beginning; });
                if (stop) return;
                if (!begun.empty()) {
                    auto [i, first] = std::move(begun.front());
                    begun.pop_front();
                    lock.unlock();
                    put(i, search.finish(shots[i], std::move(first), false));
                } else if (next < count) {
                    const size_t start = next, size = std::min(together, count - next);
                    next += static_cast<int>(size);
                    ++beginning;
                    lock.unlock();
                    auto first = search.begin(shots.subspan(start, size));
                    if (size == 1)
                        put(start, search.finish(shots[start], std::move(first[0]), true));
                    lock.lock();
                    if (size > 1)
                        for (size_t i = 0; i < size; ++i)
                            begun.emplace_back(start + i, std::move(first[i]));
                    --beginning;
                    changed.notify_all();
                    lock.unlock();
                } else {
                    return;
                }
            }
        } catch (...) {
            if (!lock) lock.lock();
            stop = true;
            changed.notify_all();
            throw;
        }
    });
}

}  // namespace feed::atom_loss
