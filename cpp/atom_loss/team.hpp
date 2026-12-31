#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace feed::atom_loss {

/// Threads that work together on the parts of a job. The caller is member 0.
class Team {
  public:
    explicit Team(int size) : size_(std::max(1, size)) {
        try {
            for (int m = 1; m < size_; ++m) threads_.emplace_back([this, m] { serve(m); });
        } catch (...) {  // a thread could not be started
            close();
            throw;
        }
    }
    ~Team() { close(); }
    Team(const Team&) = delete;
    Team& operator=(const Team&) = delete;
    int size() const { return size_; }

    /// Calls job(member, i) for all i < count. The order is open: no job may use the result of
    /// another. A member that wakes up when nothing is left does not take part, so nobody waits for
    /// it. Rethrows the first exception.
    void run(int count, const std::function<void(int, int)>& job) {
        if (size_ == 1 || count < 2) {
            for (int i = 0; i < count; ++i) job(0, i);
            return;
        }
        {
            const std::lock_guard lock(mutex_);
            job_ = &job;
            count_ = count;
            next_ = 0;
            ++round_;
        }
        begun_.notify_all();
        work(0);
        std::unique_lock lock(mutex_);
        done_.wait(lock, [&] { return busy_ == 0; });
        job_ = nullptr;
        if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
    }

  private:
    void work(int member) {
        try {
            for (int i; (i = next_.fetch_add(1)) < count_;) (*job_)(member, i);
        } catch (...) {
            next_ = count_;
            const std::lock_guard lock(mutex_);
            if (!error_) error_ = std::current_exception();
        }
    }
    void serve(int member) {
        std::unique_lock lock(mutex_);
        for (unsigned seen = 0;;) {
            begun_.wait(lock, [&] { return closing_ || (job_ && round_ != seen); });
            if (closing_) return;
            seen = round_;
            ++busy_;
            lock.unlock();
            work(member);
            lock.lock();
            if (--busy_ == 0) done_.notify_one();
        }
    }
    void close() {
        {
            const std::lock_guard lock(mutex_);
            closing_ = true;
        }
        begun_.notify_all();
        for (std::thread& thread : threads_) thread.join();
    }

    const int size_;
    std::mutex mutex_;  // guards all but next_. job_ and count_ stay as they are while members work
    std::condition_variable begun_, done_;
    const std::function<void(int, int)>* job_ = nullptr;
    int count_ = 0, busy_ = 0;  // busy_: members at work, without the caller
    unsigned round_ = 0;
    bool closing_ = false;
    std::exception_ptr error_;
    std::atomic<int> next_{0};
    std::vector<std::thread> threads_;
};

}  // namespace feed::atom_loss
