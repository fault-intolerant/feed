#pragma once
#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace feed {

/// The `capacity` smallest items seen so far, under operator<.
template <typename Item>
class BoundedBest {
  public:
    explicit BoundedBest(size_t capacity) : capacity_(capacity) { heap_.reserve(capacity); }

    bool full() const { return heap_.size() == capacity_; }
    /// The largest item kept; only meaningful when nonempty.
    const Item& worst() const { return heap_.front(); }

    void offer(const Item& item) {
        if (!full()) {
            heap_.push_back(item);
            std::push_heap(heap_.begin(), heap_.end());
        } else if (capacity_ > 0 && item < worst()) {
            std::pop_heap(heap_.begin(), heap_.end());
            heap_.back() = item;
            std::push_heap(heap_.begin(), heap_.end());
        }
    }

    /// All kept items in increasing order; leaves the container empty.
    std::vector<Item> take_sorted() {
        std::sort_heap(heap_.begin(), heap_.end());
        return std::move(heap_);
    }

  private:
    size_t capacity_;
    std::vector<Item> heap_;  // max-heap
};

}  // namespace feed
