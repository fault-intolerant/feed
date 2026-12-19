#pragma once
#include <cmath>
#include <cstdint>
#include <limits>

namespace feed {

/// Fixed-point cost (negative log-likelihood ratio) of flipping columns. An integer, so that sums
/// do not depend on their order.
using Cost = int64_t;

/// One unit of log-likelihood in fixed-point costs. A power of two, so conversion back is exact.
inline constexpr double kCostUnit = 1048576.0;

/// The largest cost magnitude: limits and windows that are infinite (switched off) become this.
/// A quarter of the range, so that a sum of a few such values and ordinary costs cannot overflow.
inline constexpr Cost kCostInfinity = std::numeric_limits<Cost>::max() / 4;

/// Rounds to the nearest cost unit. Values beyond +-kCostInfinity (infinities included) saturate
/// there, and NaN becomes +kCostInfinity; ordinary values are unaffected.
inline Cost to_cost(double log_likelihood_ratio) {
    constexpr double kLimit = static_cast<double>(kCostInfinity) / kCostUnit;
    if (!(log_likelihood_ratio < kLimit)) return kCostInfinity;  // also NaN
    if (log_likelihood_ratio <= -kLimit) return -kCostInfinity;
    return static_cast<Cost>(std::llround(log_likelihood_ratio * kCostUnit));
}
inline double from_cost(Cost cost) { return static_cast<double>(cost) / kCostUnit; }

}  // namespace feed
