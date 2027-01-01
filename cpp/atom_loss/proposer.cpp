#include "proposer.hpp"

#include <algorithm>
#include <cmath>
#include <queue>
#include <utility>

#include "difference.hpp"

namespace feed::atom_loss {
namespace {

constexpr int kMaxLabelBits = 32;
constexpr float kLeastWeight = 0.05f;
constexpr float kMostWeight = 1e6f;  // of a prior that is not 0
constexpr double kPartWindow = 6;    // a part is lighter than the window of the search and this
constexpr int kMaxCombinations = 4000;

Ensemble ensemble(const SparseLines& columns, int num_checks, const SparseLines& moves,
                  std::span<const uint32_t> labels, const RunSettings& s,
                  std::span<const float> factors) {
    // Bit k of a label is observable k. The weights come with every search, those of the problem
    // are not used.
    std::vector<int> offsets{0}, entries;
    for (int k = 0; k < kMaxLabelBits; ++k) {
        for (int j = 0; j < columns.size(); ++j)
            if (labels[j] >> k & 1) entries.push_back(j);
        offsets.push_back(static_cast<int>(entries.size()));
    }
    const Problem problem{num_checks, columns, SparseLines(std::move(offsets), std::move(entries)),
                          moves, std::vector<double>(columns.size(), 0.1)};
    const std::vector<float> scalings(s.rows, static_cast<float>(s.scaling));
    return {problem, s.search, FreeEnergySettings{},     s.ensemble,
            s.rows,  factors,  std::span<const float>(), scalings};
}

}  // namespace

SectorCode::SectorCode(SparseLines all_columns, int checks, SparseLines all_moves,
                       std::vector<uint32_t> column_labels, const RunSettings& settings,
                       std::span<const float> factors)
    : columns(std::move(all_columns)),
      labels(std::move(column_labels)),
      num_checks(checks),
      most_runs(settings.most),
      table(settings.table),
      repeat_table(settings.repeat_table),
      moves(std::move(all_moves), columns.size()),
      runs(ensemble(columns, num_checks, moves.moves, labels, settings, factors)) {}

uint32_t SectorCode::label(std::span<const int> support) const {
    uint32_t out = 0;
    for (int j : support) out ^= labels[j];
    return out;
}

Proposer::Weights::Weights(std::span<const double> priors) {
    columns.reserve(priors.size());
    for (const double prior : priors) {
        const auto p = static_cast<float>(prior);
        columns.push_back(std::max(kLeastWeight, std::log((1 - p) / p)));
    }
    // The same as to_cost, but without a call for each column. A positive float and 1/2 of a cost
    // unit add up exactly.
    costs.resize(columns.size());
    for (size_t j = 0; j < costs.size(); ++j)
        costs[j] = static_cast<Cost>(double(std::min(columns[j], kMostWeight)) * kCostUnit + 0.5);
    if (std::ranges::any_of(columns, [](float x) { return !(x < kMostWeight); }))
        std::ranges::transform(columns, costs.begin(), to_cost);
}

Proposer::Proposer(const SectorCode& code)
    : code_(code),
      links_{code.num_checks, code.columns},
      split_(links_),
      costs_(code.columns.size()),
      descent_(code.moves, costs_),
      hit_(code.columns.size()) {}

std::vector<Proposer::Found> Proposer::search(std::span<const WeightedShot> searches) {
    if (!runs_) runs_ = code_.runs.sibling();
    return runs_->candidates(searches);
}

Cost Proposer::change(std::span<const int> columns) const {
    Cost sum = 0;
    for (int j : columns) sum += hit_[j] ? -costs_[j] : costs_[j];
    return sum;
}

void Proposer::flip(std::span<const int> columns) {
    word_ = difference(word_, columns);
    for (int j : columns) hit_[j] ^= 1;
}

std::vector<int> Proposer::descend(std::vector<int> word) {
    descent_.descend_support(word);
    return difference(word, word_);
}

// The parts, each after a descent at the present word. A part that gives a better word is applied,
// and all start again.
std::vector<Proposer::Part> Proposer::lower_parts(const std::vector<std::vector<int>>& parts,
                                                  Cost window) {
    const Cost limit = window + to_cost(kPartWindow);
    std::vector<Part> out;
    for (bool again = true; again;) {
        again = false;
        out.clear();
        std::vector<std::pair<Cost, int>> order;
        for (size_t i = 0; i < parts.size(); ++i)
            if (const Cost c = change(parts[i]); c < limit)
                order.push_back({c, static_cast<int>(i)});
        std::ranges::sort(order);
        FlatHashSet seen(1024);
        for (const auto& [unused, i] : order) {
            const auto lowered = descend(difference(word_, parts[i]));
            const Cost cost = change(lowered);
            if (cost < 0) {
                flip(lowered);
                again = true;
                break;
            }
            if (lowered.empty() || cost >= window || !seen.insert(support_hash(lowered))) continue;
            const auto& pieces = split_(lowered);
            for (size_t k = 0; k < pieces.size(); ++k) {
                const auto p = pieces[k];
                if (pieces.size() > 1 && !seen.insert(support_hash(p))) continue;
                out.push_back({change(p), code_.label(p), {p.begin(), p.end()}});
            }
        }
    }
    std::ranges::stable_sort(out, {}, &Part::cost);
    return out;
}

std::vector<Proposer::Word> Proposer::combine(const Weights& weights,
                                              std::span<const Found> searches, int classes,
                                              int per_class, double largest) {
    const Cost window = to_cost(largest);
    for (int j : word_) hit_[j] = 0;
    word_.clear();
    costs_ = weights.costs;
    descent_.weights_changed();
    const std::vector<int>* lightest = nullptr;
    for (const auto& s : searches)
        for (const auto& w : s.words)
            if (!lightest || change(w.support) < change(*lightest)) lightest = &w.support;
    flip(*lightest);
    flip(descend(word_));
    // Better parts of the other words make a better word.
    std::vector<std::vector<int>> parts;
    FlatHashSet seen(4096);
    for (bool again = true; again;) {
        again = false;
        for (const auto& s : searches)
            for (const auto& w : s.words) {
                const auto& pieces = split_(difference(word_, w.support));
                bool changed = false;
                for (size_t k = 0; k < pieces.size(); ++k)
                    if (change(pieces[k]) < 0) flip(pieces[k]), changed = true;
                if (changed) flip(descend(word_)), again = true;
                for (size_t k = 0; k < pieces.size(); ++k)
                    if (const auto p = pieces[k]; seen.insert(support_hash(p)))
                        parts.emplace_back(p.begin(), p.end());
            }
        for (const auto& p : parts)
            if (change(p) < 0) flip(p), flip(descend(word_)), again = true;
    }
    auto lowered = lower_parts(parts, window);
    std::erase_if(lowered, [](const Part& p) { return !p.label; });

    std::vector<Word> out;
    std::vector<std::pair<uint32_t, int>> count;  // words of each class
    FlatHashSet given(1024);
    auto wanted = [&](uint32_t l) {
        const auto it = std::ranges::find(count, l, &std::pair<uint32_t, int>::first);
        return it == count.end() ? std::ssize(count) < classes : it->second < per_class;
    };
    auto give = [&](const std::vector<int>& support, uint32_t l) {
        if (!wanted(l) || !given.insert(support_hash(support))) return;
        const auto it = std::ranges::find(count, l, &std::pair<uint32_t, int>::first);
        if (it == count.end())
            count.push_back({l, 1});
        else
            ++it->second;
        Cost c = 0;
        for (int j : support) c += costs_[j];
        out.push_back({l, from_cost(c), support});
    };
    // Combinations of parts, the lightest first. The children of a combination add the next part,
    // or put it in the place of the last one.
    struct Node {
        Cost cost;
        int last, parent;
        uint32_t label;
    };
    std::vector<Node> nodes;
    using Item = std::pair<Cost, int>;
    std::priority_queue<Item, std::vector<Item>, std::greater<>> heap;
    auto push = [&](Cost c, int last, int parent, uint32_t l) {
        if (c > window) return;
        nodes.push_back({c, last, parent, l});
        heap.push({c, static_cast<int>(nodes.size()) - 1});
    };
    const uint32_t own = code_.label(word_);
    give(word_, own);
    if (!lowered.empty()) push(lowered[0].cost, 0, -1, lowered[0].label);
    for (int n = 0; n < kMaxCombinations && !heap.empty(); ++n) {
        const int at = heap.top().second;
        heap.pop();
        const Node x = nodes[at];
        if (wanted(own ^ x.label)) {
            auto sum = word_;
            for (int k = at; k >= 0; k = nodes[k].parent)
                sum = difference(sum, lowered[nodes[k].last].columns);
            give(sum, own ^ x.label);
        }
        if (x.last + 1 == std::ssize(lowered)) continue;
        const Part &a = lowered[x.last], &b = lowered[x.last + 1];
        push(x.cost + b.cost, x.last + 1, at, x.label ^ b.label);
        push(x.cost - a.cost + b.cost, x.last + 1, x.parent, x.label ^ a.label ^ b.label);
    }
    std::ranges::stable_sort(out, {}, &Word::cost);
    return out;
}

}  // namespace feed::atom_loss
