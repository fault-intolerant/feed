#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

#include "../sparse_lines.hpp"

namespace feed::atom_loss {

/// What connects columns: a common check, or a common source of the faults. A source hits one
/// column, or one in each sector. Two sets of columns are linked if a column of one is connected to
/// a column of the other, or if they share a column. Every column needs a check for that, so the
/// sources matter only between the sectors.
struct Links {
    int num_checks;
    SparseLines checks;  // of every column. One without checks gets one of its own
    int num_sources = 0;
    // By column: the sources that it shares with a column of the other sector, and these columns.
    // Or nothing at all
    SparseLines sources = {}, partners = {};

    int size() const { return num_checks + partners.size(); }  // of a list of marks
    /// Marks everything that is linked to this column: its checks, and its partners, counted after
    /// all checks.
    void mark(int column, std::vector<char>& marks, char value = 1) const {
        for (int r : checks[column]) marks[r] = value;
        if (partners.size())
            for (int j : partners[column]) marks[num_checks + j] = value;
    }
    bool is_marked(int column, std::span<const char> marks) const {
        return marks[num_checks + column] ||
               std::ranges::any_of(checks[column], [&](int r) { return marks[r]; });
    }
};

/// Splits sets of columns into connected parts.
class ConnectedParts {
  public:
    explicit ConnectedParts(const Links& links)  // must outlive this object
        : links_(links), owner_(links.num_checks, -1), node_(links.partners.size(), -1) {}

    /// The parts, each one sorted
    class Parts {
      public:
        size_t size() const { return start_.size() - 1; }
        std::span<const int> operator[](size_t part) const {
            return std::span(columns_).subspan(start_[part], start_[part + 1] - start_[part]);
        }

      private:
        friend class ConnectedParts;
        std::vector<int> columns_, start_;
    };
    /// The parts of a sorted set. They hold until the next call.
    const Parts& operator()(std::span<const int> set) {
        const int n = static_cast<int>(set.size());
        root_.resize(n);
        std::iota(root_.begin(), root_.end(), 0);
        auto find = [&](int i) {
            while (root_[i] != i) i = root_[i] = root_[root_[i]];
            return i;
        };
        for (int i = 0; i < n; ++i) {
            int root = i;
            auto join = [&](int k) {
                k = find(k);
                if (k != root) root = root_[root] = k;
            };
            for (int r : links_.checks[set[i]]) {
                if (owner_[r] < 0)
                    owner_[r] = i;
                else
                    join(owner_[r]);
            }
            if (node_.empty()) continue;
            node_[set[i]] = i;
            for (int j : links_.partners[set[i]]) {
                if (j > set[i])
                    break;  // it finds this column, as all partners are in the other sector
                if (node_[j] >= 0) join(node_[j]);
            }
        }
        // The parts in the order of their first columns
        auto& start = parts_.start_;
        start.assign(1, 0);
        place_.assign(n, -1);
        for (int i = 0; i < n; ++i) {
            int& part = place_[root_[i] = find(i)];
            if (part < 0) part = static_cast<int>(start.size()) - 1, start.push_back(0);
            ++start[part + 1];
            for (int r : links_.checks[set[i]]) owner_[r] = -1;
            if (!node_.empty()) node_[set[i]] = -1;
        }
        std::partial_sum(start.begin(), start.end(), start.begin());
        next_.assign(start.begin(), start.end());
        parts_.columns_.resize(n);
        for (int i = 0; i < n; ++i) parts_.columns_[next_[place_[root_[i]]]++] = set[i];
        return parts_;
    }

  private:
    const Links& links_;
    Parts parts_;
    // Scratch: a column of every check, the place of a column in the set, a column of every part,
    // and the parts of these
    std::vector<int> owner_, node_, root_, place_, next_;
};

/// A connected change of a word: its cost, its columns and their checks, both sorted
struct Change {
    double energy;
    std::vector<int> columns, checks;
    int last;           // of its checks and sources, the sources counted after all checks
    double chance = 0;  // see SumOfSets
    bool open = true;   // its sums with moves are missing
};

/// ln of the sum over all sets of changes that are not linked. It sorts the changes by their last
/// link.
///
/// Link by link: a link multiplies the sum by 1 + the terms of the changes that end there. Such a
/// change excludes the earlier ones that are linked to it. So its term is its own weight, times the
/// part of every earlier factor that is without them. The terms of the others are taken as they
/// are, although it can exclude a change that they exclude too. This also gives the chance of every
/// change: its part of the sum over the changes that end at its last link or before.
class SumOfSets {
  public:
    explicit SumOfSets(const Links& links)  // must outlive this object
        : links_(links),
          row_(links.size()),
          excluded_(links.num_checks + links.num_sources),
          factor_(excluded_.size(), 1.0) {}

    double operator()(std::vector<Change>& changes) {
        sort(changes);
        const int n = static_cast<int>(changes.size()), words = (n + 63) / 64;
        terms_.resize(n), last_.resize(n), met_.assign(words, 0);
        for (int i = 0; i < n; ++i) last_[i] = changes[i].last;
        at_.clear();
        double sum = 0;
        for (int i = 0, first = 0; i < n; first = i) {
            const int last = last_[i];
            for (; i < n && last_[i] == last; ++i) {
                exclude_linked(changes[i]);
                double term = std::exp(-changes[i].energy);
                for (int end : ends_) term *= 1 - std::exchange(excluded_[end], 0) / factor_[end];
                terms_[i] = term;
                factor_[last] += term;
            }
            for (int k = first; k < i; ++k) {
                changes[k].chance = terms_[k] / factor_[last];
                for_each_row(changes[k], [&](Row& row) {
                    if (!row.end)
                        row = {static_cast<int>(at_.size()), k / 64, 0},
                        at_.resize(at_.size() + words);
                    row.end = k / 64 + 1;
                    at_[row.at + k / 64] |= uint64_t(1) << (k % 64);
                });
            }
            sum += std::log(factor_[last]);
        }
        for (const auto& c : changes) {
            for_each_row(c, [](Row& row) { row = {}; });
            factor_[c.last] = 1;
        }
        return sum;
    }

  private:
    struct Row {  // of at_, and its words that are not 0
        int at = 0, first = 0, end = 0;
    };
    template <class F>
    void for_each_row(const Change& change, F use) {
        for (int r : change.checks) use(row_[r]);
        if (links_.partners.size())
            for (int j : change.columns) use(row_[links_.num_checks + j]);
    }
    // Stable, by the last links. It moves every change only once.
    void sort(std::vector<Change>& changes) {
        order_.clear();
        for (size_t i = 0; i < changes.size(); ++i)
            order_.push_back(uint64_t(changes[i].last) << 32 | i);
        if (std::ranges::is_sorted(order_)) return;
        std::ranges::sort(order_);
        sorted_.clear();
        for (const uint64_t x : order_) sorted_.push_back(std::move(changes[x & 0xffffffff]));
        changes.swap(sorted_);
    }
    // Adds the terms of the earlier changes that are linked to this one to excluded_, and lists
    // their last links in ends_. The rounding depends on the order: the checks first, and then the
    // sources.
    void exclude_linked(const Change& change) {
        ends_.clear();
        for (int r : change.checks) exclude(row_[r]);
        by_source_.clear();
        if (links_.partners.size())
            for (int j : change.columns) {
                const auto sources = links_.sources[j], partners = links_.partners[j];
                for (size_t k = 0; k < partners.size(); ++k)  // most of them have nothing new
                    if (const Row& row = row_[links_.num_checks + partners[k]]; has_news(row))
                        by_source_.push_back({sources[k], row});
            }
        if (by_source_.size() > 1) std::ranges::sort(by_source_, {}, &std::pair<int, Row>::first);
        for (const auto& [source, row] : by_source_) exclude(row);
        std::ranges::fill(met_, 0);
    }
    bool has_news(const Row& row) const {
        uint64_t news = 0;
        for (int w = row.first; w < row.end; ++w) news |= at_[row.at + w] & ~met_[w];
        return news;
    }
    // The changes of one row that are not in met_ yet
    void exclude(const Row& row) {
        const uint64_t* at = at_.data() + row.at;
        uint64_t* met = met_.data();
        const double* terms = terms_.data();
        const int* last = last_.data();
        double* excluded = excluded_.data();
        int end = -1;
        double sum = 0;  // excluded[end]
        for (int w = row.first; w < row.end; ++w) {
            uint64_t others = at[w] & ~met[w];
            met[w] |= others;
            for (; others; others &= others - 1) {
                const int other = 64 * w + std::countr_zero(others);
                if (last[other] != end) {
                    if (end >= 0) excluded[end] = sum;
                    end = last[other], sum = excluded[end];
                    if (sum == 0) ends_.push_back(end);
                }
                sum += terms[other];
            }
        }
        if (end >= 0) excluded[end] = sum;
    }

    const Links& links_;
    // Changes as bits: a row of at_ has those before at one check or, counted after all checks,
    // with one column. met_: those that are linked to one
    std::vector<Row> row_;
    std::vector<uint64_t> at_, met_;
    std::vector<std::pair<int, Row>> by_source_;
    std::vector<uint64_t> order_;
    std::vector<Change> sorted_;
    std::vector<double> excluded_,
        factor_;  // by last link: the part of its factor that a change excludes, and itself
    std::vector<double> terms_;     // of the changes
    std::vector<int> last_, ends_;  // the last links of all changes, and of those that one excludes
};

}  // namespace feed::atom_loss
