#pragma once
#include <span>
#include <vector>

#include "../sparse_lines.hpp"

namespace feed::atom_loss {

/// The columns that are in one of two sorted sets only
inline void difference(std::span<const int> a, std::span<const int> b, std::vector<int>& out) {
    out.clear();
    out.reserve(a.size() + b.size());
    append_symmetric_difference(a, b, out);
}
inline std::vector<int> difference(std::span<const int> a, std::span<const int> b) {
    std::vector<int> out;
    difference(a, b, out);
    return out;
}

}  // namespace feed::atom_loss
