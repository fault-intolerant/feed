#pragma once
#include <span>
#include <utility>
#include <vector>

namespace feed {

/// Appends the positions that only one of two sorted lists has, sorted.
inline void append_symmetric_difference(std::span<const int> a, std::span<const int> b,
                                        std::vector<int>& out) {
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] < b[j]) {
            out.push_back(a[i++]);
        } else if (b[j] < a[i]) {
            out.push_back(b[j++]);
        } else {
            ++i;
            ++j;
        }
    }
    out.insert(out.end(), a.begin() + i, a.end());
    out.insert(out.end(), b.begin() + j, b.end());
}

/// The rows (or the columns) of a sparse binary matrix, as sorted lists of nonzero positions.
class SparseLines {
  public:
    SparseLines() : offsets_{0} {}
    /// Line i consists of indices[offsets[i]] .. indices[offsets[i + 1] - 1].
    SparseLines(std::vector<int> offsets, std::vector<int> indices)
        : offsets_(std::move(offsets)), indices_(std::move(indices)) {}

    int size() const { return static_cast<int>(offsets_.size()) - 1; }
    int length(int line) const { return offsets_[line + 1] - offsets_[line]; }
    /// Entries before the line, or all of them for line size().
    int offset(int line) const { return offsets_[line]; }
    std::span<const int> operator[](int line) const {
        return {indices_.data() + offsets_[line], static_cast<size_t>(length(line))};
    }

    /// The lines of the transposed matrix, which has `num_lines` of them.
    SparseLines transposed(int num_lines) const {
        std::vector<int> offsets(num_lines + 1, 0);
        for (int index : indices_) ++offsets[index + 1];
        for (int i = 0; i < num_lines; ++i) offsets[i + 1] += offsets[i];
        std::vector<int> indices(indices_.size());
        std::vector<int> next(offsets.begin(), offsets.end() - 1);
        for (int line = 0; line < size(); ++line)
            for (int index : (*this)[line]) indices[next[index]++] = line;
        return {std::move(offsets), std::move(indices)};
    }

  private:
    std::vector<int> offsets_;
    std::vector<int> indices_;
};

}  // namespace feed
