#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace feed {

// The estimator deduplicates words by these 64-bit hashes; equal hashes count as equal words.

inline uint64_t support_hash(std::span<const int> supp) {
    uint64_t h = UINT64_C(14695981039346656037);
    for (int col : supp) {
        uint32_t x = static_cast<uint32_t>(col);
        h ^= x & 255u;
        h *= UINT64_C(1099511628211);
        h ^= (x >> 8) & 255u;
        h *= UINT64_C(1099511628211);
        h ^= (x >> 16) & 255u;
        h *= UINT64_C(1099511628211);
        h ^= (x >> 24) & 255u;
        h *= UINT64_C(1099511628211);
    }
    return h;
}

/// Generation-stamped open-addressing hash map/set: O(1) clear, zero steady-state allocations,
/// automatic power-of-two doubling whenever load factor exceeds 50%.
class FlatHashSet {
  public:
    explicit FlatHashSet(size_t init_cap_pow2 = 8192)
        : cap_(init_cap_pow2),
          keys_(init_cap_pow2, 0),
          vals_(init_cap_pow2, 0),
          gen_(init_cap_pow2, 0) {}

    void clear() {
        if (++cur_gen_ == 0) {
            std::fill(gen_.begin(), gen_.end(), 0);
            cur_gen_ = 1;
        }
        size_ = 0;
    }

    size_t size() const { return size_; }

    /// Returns true if newly inserted; otherwise returns false and writes the existing value.
    bool insert(uint64_t key, uint32_t val = 0, uint32_t* existing_val = nullptr) {
        if ((size_ + 1) * 2 > cap_) grow();
        size_t mask = cap_ - 1;
        size_t idx = static_cast<size_t>(key ^ (key >> 33)) & mask;
        for (;;) {
            if (gen_[idx] != cur_gen_) {
                gen_[idx] = cur_gen_;
                keys_[idx] = key;
                vals_[idx] = val;
                ++size_;
                return true;
            }
            if (keys_[idx] == key) {
                if (existing_val) *existing_val = vals_[idx];
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Whether `key` is present; if so, writes its value.
    bool find(uint64_t key, uint32_t* val) const {
        size_t mask = cap_ - 1;
        size_t idx = static_cast<size_t>(key ^ (key >> 33)) & mask;
        for (;;) {
            if (gen_[idx] != cur_gen_) return false;
            if (keys_[idx] == key) {
                *val = vals_[idx];
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }

  private:
    void grow() {
        size_t new_cap = cap_ * 2;
        std::vector<uint64_t> nkeys(new_cap, 0);
        std::vector<uint32_t> nvals(new_cap, 0);
        std::vector<uint32_t> ngen(new_cap, 0);
        size_t mask = new_cap - 1;
        for (size_t i = 0; i < cap_; ++i) {
            if (gen_[i] != cur_gen_) continue;
            uint64_t k = keys_[i];
            size_t idx = static_cast<size_t>(k ^ (k >> 33)) & mask;
            while (ngen[idx] == cur_gen_) idx = (idx + 1) & mask;
            ngen[idx] = cur_gen_;
            nkeys[idx] = k;
            nvals[idx] = vals_[i];
        }
        cap_ = new_cap;
        keys_.swap(nkeys);
        vals_.swap(nvals);
        gen_.swap(ngen);
    }

    size_t cap_;
    std::vector<uint64_t> keys_;
    std::vector<uint32_t> vals_;
    std::vector<uint32_t> gen_;
    uint32_t cur_gen_ = 1;
    size_t size_ = 0;
};

}  // namespace feed
