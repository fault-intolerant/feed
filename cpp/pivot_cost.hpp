#pragma once
#include <span>
#include <vector>

#include "bits.hpp"
#include "cost_units.hpp"

namespace feed {

/// Costs of pivot-space vectors when every column has the same weight: popcounts.
class UniformPivotCost {
  public:
    UniformPivotCost(Cost weight, int num_words) : weight_(weight), num_words_(num_words) {}

    template <typename... Vectors>
    Cost operator()(Vectors... vectors) const {
        return weight_ * popcount_xor(num_words_, vectors...);
    }
    /// The cost of the pivots in word t of a vector, `x`.
    Cost word(int /*t*/, Word x) const { return weight_ * std::popcount(x); }

  private:
    Cost weight_;
    int num_words_;
};

/// Costs of pivot-space vectors for arbitrary column weights: one 256-entry table per byte.
class TabulatedPivotCost {
  public:
    explicit TabulatedPivotCost(int num_words) : num_words_(num_words) {}

    void assign(std::span<const Cost> column_weights, std::span<const int> pivots);

    template <typename... Vectors>
    Cost operator()(Vectors... vectors) const {
        Cost total = 0;
        for (int t = 0; t < num_words_; ++t) {
            Word x = 0;
            ((x ^= vectors[t]), ...);
            total += word(t, x);
        }
        return total;
    }
    /// The cost of the pivots in word t of a vector, `x`.
    Cost word(int t, Word x) const {
        Cost total = 0;
        while (x != 0) {
            const int byte = std::countr_zero(x) / 8;
            const auto value = static_cast<uint8_t>(x >> (8 * byte));
            total += table_[static_cast<size_t>(8 * t + byte) * 256 + value];
            x &= ~(Word{0xff} << (8 * byte));
        }
        return total;
    }

  private:
    int num_words_;
    std::vector<Cost> table_;
};

}  // namespace feed
