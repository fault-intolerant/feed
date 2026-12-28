#pragma once
#include <span>
#include <vector>

#include "bits.hpp"
#include "cost_units.hpp"

namespace feed {

/// Costs of pivot-space vectors when every column has the same weight: popcounts.
class UniformPivotCost {
  public:
    explicit UniformPivotCost(Cost weight) : weight_(weight) {}

    /// The cost of the pivots in word t of a vector, `x`, where those of the center, if one was
    /// given to tabulate(), count negative.
    Cost word(int t, Word x) const {
        const Word negative = t < center_words_ ? x & center_[t] : 0;
        return weight_ * (std::popcount(x) - 2 * std::popcount(negative));
    }
    /// The cost of one pivot.
    Cost pivot(int /*pivot*/) const { return weight_; }
    /// See TabulatedPivotCost; the center must stay as it is.
    void tabulate(int num_words, const Word* center = nullptr) {
        center_ = center;
        center_words_ = center != nullptr ? num_words : 0;
    }

  private:
    Cost weight_;
    const Word* center_ = nullptr;
    int center_words_ = 0;
};

/// Costs of pivot-space vectors for arbitrary column weights. The first words can be tabulated,
/// one 16-entry table per four pivots (small enough that those of the words in use stay in the
/// first cache), which pays where vectors have many pivots; in the other words the weights of
/// the pivots are added one by one.
class TabulatedPivotCost {
  public:
    explicit TabulatedPivotCost(int num_words)
        : weights_(static_cast<size_t>(num_words) * kWordBits),
          table_(static_cast<size_t>(num_words) * kTableWord) {}

    /// Set the weights of the pivots; no word is tabulated then.
    void assign(std::span<const Cost> column_weights, std::span<const int> pivots);
    /// Tabulate the first `num_words` words. With a center, a vector of so many words, its pivots
    /// count negative in them: the cost of a vector is then what adding it to the center changes.
    void tabulate(int num_words, const Word* center = nullptr);

    /// The cost of the pivots in word t of a vector, `x`. No branch depends on x in a tabulated
    /// word.
    Cost word(int t, Word x) const {
        Cost total = 0;
        if (t < tabulated_) {
            const Cost* entries = &table_[static_cast<size_t>(t) * kTableWord];
            for (int nibble = 0; nibble < 16; ++nibble)
                total += entries[16 * nibble + ((x >> (4 * nibble)) & 15)];
        } else {
            for (; x != 0; x &= x - 1) total += weights_[kWordBits * t + std::countr_zero(x)];
        }
        return total;
    }

    /// The cost of one pivot.
    Cost pivot(int pivot) const { return weights_[pivot]; }

  private:
    static constexpr size_t kTableWord = 16 * 16;  // entries of the 16 tables of a word

    int tabulated_ = 0;          // words
    std::vector<Cost> weights_;  // of every pivot; zero beyond the last
    std::vector<Cost> table_;
};

}  // namespace feed
