#include "pivot_cost.hpp"

namespace feed {

void TabulatedPivotCost::assign(std::span<const Cost> column_weights, std::span<const int> pivots) {
    const int num_bytes = 8 * num_words_;
    const int num_pivots = static_cast<int>(pivots.size());
    table_.assign(static_cast<size_t>(num_bytes) * 256, 0);
    for (int byte = 0; byte < num_bytes && 8 * byte < num_pivots; ++byte) {
        Cost* entries = &table_[static_cast<size_t>(byte) * 256];
        for (unsigned value = 1; value < 256; ++value) {
            const int pivot = 8 * byte + std::countr_zero(value);
            const Cost weight = pivot < num_pivots ? column_weights[pivots[pivot]] : 0;
            entries[value] = entries[value & (value - 1)] + weight;
        }
    }
}

}  // namespace feed
