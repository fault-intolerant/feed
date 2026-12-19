#pragma once
#include <atomic>

namespace feed {

/// Request, raised from another thread, to abandon a computation whose result is no longer needed.
using CancelFlag = std::atomic<bool>;

inline bool cancelled(const CancelFlag* flag) {
    return flag != nullptr && flag->load(std::memory_order_relaxed);
}

}  // namespace feed
