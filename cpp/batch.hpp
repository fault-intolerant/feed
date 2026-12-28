#pragma once
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

namespace feed {

/// Hands out the shots of a batch to several threads, in order, until all are taken, one of them
/// fails or `keep_going` returns false. Only the calling thread (0) asks `keep_going`.
class ShotQueue {
  public:
    ShotQueue(size_t num_shots, const std::function<bool()>& keep_going)
        : num_shots_(num_shots), keep_going_(keep_going) {}

    std::optional<size_t> next(int thread) {
        if (stop_.load()) return std::nullopt;
        if (thread == 0 && keep_going_ && !keep_going_()) {
            stop_.store(true);
            return std::nullopt;
        }
        const size_t shot = next_shot_.fetch_add(1);
        if (shot >= num_shots_) return std::nullopt;
        return shot;
    }
    /// Call it while handling an exception. The exception of the first shot is kept: shots are
    /// handed out in order, so every shot before a failed one has been decoded or still is.
    void fail(size_t shot) {
        const std::lock_guard lock(mutex_);
        if (!failure_ || shot < failed_shot_) {
            failure_ = std::current_exception();
            failed_shot_ = shot;
        }
        stop_.store(true);
    }
    void stop() { stop_.store(true); }
    void rethrow() const {
        if (failure_) std::rethrow_exception(failure_);
    }

  private:
    size_t num_shots_;
    const std::function<bool()>& keep_going_;
    std::atomic<size_t> next_shot_{0};
    std::atomic<bool> stop_{false};
    std::mutex mutex_;
    std::exception_ptr failure_;  // guarded by mutex_, like the shot it belongs to
    size_t failed_shot_ = 0;
};

/// The number of threads that `num_shots` shots can use.
inline int useful_threads(int threads, size_t num_shots) {
    if (threads < 1) throw std::invalid_argument("threads must be at least 1");
    return static_cast<int>(std::min<size_t>(threads, std::max<size_t>(num_shots, 1)));
}

/// Call work(thread, queue) on every thread, 0 being the caller's, and rethrow what fails. `work`
/// takes shots from the queue until it gives no more. An exception that leaves it counts as shot
/// 0's.
template <typename Work>
void decode_shots(size_t num_shots, int threads, const std::function<bool()>& keep_going,
                  const Work& work) {
    ShotQueue queue(num_shots, keep_going);
    const auto guarded = [&](int thread) {
        try {
            work(thread, queue);
        } catch (...) {
            queue.fail(0);
        }
    };
    {
        struct Joined {
            std::vector<std::thread> threads;
            ShotQueue& queue;
            bool complete = false;
            ~Joined() {
                if (!complete) queue.stop();  // a thread could not be started
                for (std::thread& thread : threads) thread.join();
            }
        } others{{}, queue};
        others.threads.reserve(threads - 1);
        for (int i = 1; i < threads; ++i) others.threads.emplace_back([&, i] { guarded(i); });
        guarded(0);
        others.complete = true;
    }
    queue.rethrow();
}

}  // namespace feed
