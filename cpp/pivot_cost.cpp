#include "pivot_cost.hpp"

#include <algorithm>

namespace feed {

void TabulatedPivotCost::assign(std::span<const Cost> column_weights, std::span<const int> pivots) {
    for (size_t pivot = 0; pivot < pivots.size(); ++pivot)
        weights_[pivot] = column_weights[pivots[pivot]];
    std::fill(weights_.begin() + pivots.size(), weights_.end(), 0);
    tabulated_ = 0;
}

void TabulatedPivotCost::tabulate(int num_words, const Word* center) {
    for (int nibble = 0; nibble < 16 * num_words; ++nibble) {
        Cost* entries = &table_[static_cast<size_t>(nibble) * 16];
        entries[0] = 0;
        for (int bit = 0; bit < 4; ++bit) {
            const int pivot = 4 * nibble + bit;
            const bool negative =
                center != nullptr && (center[pivot / kWordBits] >> (pivot % kWordBits) & 1) != 0;
            const Cost weight = negative ? -weights_[pivot] : weights_[pivot];
            const int below = 1 << bit;
            for (int value = 0; value < below; ++value)
                entries[below + value] = entries[value] + weight;
        }
    }
    tabulated_ = num_words;
}

}  // namespace feed
