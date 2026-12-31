#include "joint_inference.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <utility>

namespace feed::atom_loss {
namespace {

constexpr float kLeastBias = 1e-6f;
constexpr float kMostBias = 1 - 1e-7f;
constexpr float kRandomBias = 0.7f;  // columns with less join their checks to a block
constexpr int kMaxChecks = 8;        // of a block, as in SearchConfig

constexpr int kLanes = JointInference::kLanes;
typedef float Floats __attribute__((vector_size(4 * kLanes)));
typedef int32_t Ints __attribute__((vector_size(4 * kLanes)));

Floats load(const float* x) {
    Floats y;
    std::memcpy(&y, x, sizeof(y));
    return y;
}
void store(const Floats& x, float* y) { std::memcpy(y, &x, sizeof(x)); }
Floats gather(const std::vector<float>& x, const int* at) {
    Floats y;
    for (int i = 0; i < kLanes; ++i) y[i] = x[at[i]];
    return y;
}
void scatter(const Floats& x, std::vector<float>& y, const int* at) {
    for (int i = 0; i < kLanes; ++i) y[at[i]] = x[i];
}

// The lanes compare floats as integers, which have the same order as long as one of the two is not
// negative.
Floats at_least(const Floats& x, const Floats& y) {
    return (Floats)((Ints)x < (Ints)y ? (Ints)y : (Ints)x);
}
Floats at_most(const Floats& x, const Floats& y) {
    return (Floats)((Ints)x < (Ints)y ? (Ints)x : (Ints)y);
}
Floats size_of(const Floats& x) { return (Floats)((Ints)x & 0x7fffffff); }
Floats with_sign(const Floats& size, const Floats& x) {
    return (Floats)((Ints)size | ((Ints)x & ~0x7fffffff));
}

float bounded(float x) { return std::clamp(x, -kMostBias, kMostBias); }
// Products can be divided by the result, and rounding cannot make a bias larger than 1.
Floats limited(const Floats& x) {
    return with_sign(at_most(at_least(size_of(x), Floats{} + kLeastBias), Floats{} + 1.f), x);
}

float product(const float* x, int size) {
    const int rest = size / kLanes * kLanes;
    float all = 1;
    for (int k = rest; k < size; ++k) all *= x[k];
    if (!rest) return all;
    Floats part = load(x);
    for (int k = kLanes; k < rest; k += kLanes) part *= load(x + k);
    for (int i = 0; i < kLanes; ++i) all *= part[i];
    return all;
}

// The new message of a source to one of its columns. old: the last one to the other column, seen:
// the bias of that one from everything
Floats message_of(const Floats& source, const Floats& old, const Floats& seen) {
    return limited((source * old + seen) / (old + source * seen));
}

}  // namespace

JointInference::JointInference(const LossGraph& graph, const LossTimes& times,
                               const Settings& settings)
    : g_(graph),
      times_(times),
      settings_(settings),
      own_(g_.private_bias, g_.private_bias + g_.n_cols),
      seen_faults_(g_.n_cols),
      quiet_(g_.n_cols),
      bias_(g_.n_cols),
      prior_(g_.n_cols),
      total_(g_.n_cols + 1),
      seen_(g_.n_cols),
      known_(g_.n_cols + 1, 1.f),
      out_(filled(g_.n_cols)),
      column_(g_.n_cols + 1),
      checks_(g_.n_cols) {
    for (int slot : {0, 1}) odds_[slot] = without_[slot] = out_;
    own_.push_back(1);
    all_ = own_;
    for (int k = 0; k < g_.n_pairs; ++k)
        for (int side : {0, 1})
            all_[g_.pair_cols[2 * k + side]] *= static_cast<float>(g_.pair_bias[k]);
    for (int r = 0; r < g_.n_checks; ++r) {
        row_start_.push_back(static_cast<int>(row_cols_.size()));
        row_cols_.insert(row_cols_.end(), g_.row_cols + g_.row_offsets[r],
                         g_.row_cols + g_.row_offsets[r + 1]);
        row_cols_.resize(filled(row_cols_.size()), g_.n_cols);
    }
    by_first_ = group_sources(0, second_);
    by_second_ = group_sources(1, at_second_);
    std::vector<int> place(g_.n_pairs + 1);
    for (int& k : second_) {
        place[k] = static_cast<int>(pair_bias_.size());
        pair_bias_.push_back(k < g_.n_pairs ? static_cast<float>(g_.pair_bias[k]) : 1.f);
        k = k < g_.n_pairs ? g_.pair_cols[2 * k + 1] : g_.n_cols;
    }
    place.back() = static_cast<int>(pair_bias_.size());
    pair_bias_.push_back(1);
    for (int& k : at_second_) k = place[k];
    int most = 1;  // checks of a column
    for (int j = 0; j < g_.n_cols; ++j)
        most = std::max(most, g_.col_offsets[j + 1] - g_.col_offsets[j]);
    least_odds_ = std::pow(1e-30f, 1.f / most);
}

std::vector<JointInference::Group> JointInference::group_sources(int side,
                                                                 std::vector<int>& sources) const {
    std::vector<std::vector<int>> of_column(g_.n_cols + 1);
    for (int k = 0; k < g_.n_pairs; ++k) of_column[g_.pair_cols[2 * k + side]].push_back(k);
    std::map<size_t, std::vector<int>> by_count;
    for (int j = 0; j < g_.n_cols; ++j)
        if (const size_t count = of_column[j].size()) by_count[count].push_back(j);
    std::vector<Group> groups;
    for (auto& [count, columns] : by_count) {
        columns.resize(filled(columns.size()), g_.n_cols);
        of_column.back().assign(count, g_.n_pairs);
        for (size_t c = 0; c < columns.size(); c += kLanes) {
            Group& group = groups.emplace_back();
            std::copy_n(columns.begin() + c, kLanes, group.columns.begin());
            group.first = static_cast<int>(sources.size());
            for (size_t k = 0; k < count; ++k)
                for (int j : group.columns) sources.push_back(of_column[j][k]);
            group.end = static_cast<int>(sources.size());
        }
    }
    return groups;
}

void JointInference::start(const uint8_t* syndrome, std::span<const double> quiet,
                           const Range& open, std::span<const int> word) {
    syndrome_ = syndrome;
    open_ = open;
    to_first_ = to_second_ = pair_bias_;
    std::ranges::copy(quiet, quiet_.begin());
    fault_ = all_;
    set_biases();
    std::ranges::fill(prior_, 1.f);
    std::ranges::fill(total_, 1.f);
    total_.back() = 0;
    message_.clear();
    if (open.end_column - open.column == g_.n_cols) return;
    std::ranges::fill(seen_, 1.f);
    std::fill(seen_.begin() + open.column, seen_.begin() + open.end_column, 0.f);
    for (int j : word) seen_[j] = -1;
    update(whole(g_));
}

void JointInference::run(int iterations, const Range& wanted) {
    if (message_.empty()) make_blocks();
    for (int k = 1; k <= iterations; ++k) {
        send_all();
        update(k < iterations ? whole(g_) : wanted);
    }
}

void JointInference::set_biases() {
    for (int j = 0; j < g_.n_cols; ++j) bias_[j] = fault_[j] * quiet_[j];
}

void JointInference::make_blocks() {
    // Every block is a ring of checks. Its root is the lowest one.
    root_.resize(g_.n_checks);
    std::iota(root_.begin(), root_.end(), 0);
    next_ = root_;
    count_.assign(g_.n_checks, 1);
    random_.clear();
    for (int j = open_.column; j < open_.end_column; ++j)
        if (std::abs(bias_[j]) <= kRandomBias) random_.push_back({std::abs(bias_[j]), j});
    std::ranges::sort(random_);
    for (auto [bias, j] : random_)
        for (int u = g_.col_offsets[j]; u < g_.col_offsets[j + 1]; ++u)
            for (int v = u + 1; v < g_.col_offsets[j + 1]; ++v) {
                int a = root_[g_.col_rows[u]], b = root_[g_.col_rows[v]];
                if (a == b || count_[a] + count_[b] > settings_.block_size) continue;
                if (b < a) std::swap(a, b);
                count_[a] += count_[b];
                for (int r = b; root_[r] != a; r = next_[r]) root_[r] = a;
                std::swap(next_[a], next_[b]);
            }
    blocks_.clear();
    parts_.clear();
    block_cols_.clear();
    for (auto& x : single_) x.clear();
    for (int r = open_.check; r < open_.end_check; ++r)
        if (next_[r] == r)
            single_[r >= g_.n_primary_checks].push_back(r);
        else if (root_[r] == r)
            add_block(r);
    message_.assign(row_cols_.size(), 1.f);
    block_message_.assign(block_cols_.size(), 1.f);
}

void JointInference::add_block(int root) {
    Block block{0, 0, static_cast<int>(block_cols_.size()), 0, static_cast<int>(parts_.size()), 0};
    int r = root;
    do {
        const int bit = 1 << block.checks++;
        if (syndrome_[r]) block.syndrome |= bit;
        for (int k = g_.row_offsets[r]; k < g_.row_offsets[r + 1]; ++k) {
            const int j = g_.row_cols[k];
            column_[block.size] = j;
            block.size += !checks_[j];
            checks_[j] |= bit;
        }
        r = next_[r];
    } while (r != root);
    int start[(1 << kMaxChecks) + 1] = {};
    for (int i = 0; i < block.size; ++i) ++start[checks_[column_[i]] + 1];
    for (int s = 0; s < 1 << block.checks; ++s) {
        start[s + 1] += start[s];
        if (start[s + 1] > start[s]) parts_.push_back({s, start[s + 1]});
    }
    block.end_part = static_cast<int>(parts_.size());
    block_cols_.resize(block.first + filled(block.size), g_.n_cols);
    for (int i = 0; i < block.size; ++i)
        block_cols_[block.first + start[std::exchange(checks_[column_[i]], 0)]++] = column_[i];
    blocks_.push_back(block);
}

void JointInference::send_all() {
    for (int j = open_.column; j < open_.end_column; ++j) {
        const float b = bounded(bias_[j]), odds = (1 - b) / (1 + b);
        total_[j] *= odds / prior_[j];
        prior_[j] = odds;
    }
    // Most checks need the result of the one before, but those of the other sector do not.
    const auto &one = single_[0], &two = single_[1];
    const size_t both = std::min(one.size(), two.size());
    for (size_t k = 0; k < both; ++k) update_checks(std::array{one[k], two[k]});
    for (const auto* rest : {&one, &two})
        for (size_t k = both; k < rest->size(); ++k) update_checks({&(*rest)[k], 1});
    for (const Block& b : blocks_) update_block(b);
    for (int j = open_.column; j < open_.end_column; ++j)
        seen_[j] = (prior_[j] - total_[j]) / (prior_[j] + total_[j]);
}

void JointInference::receive(const Line& line) {
    for (int k = 0; k < line.size; k += kLanes) {
        const Floats odds = gather(total_, line.cols + k), old = load(line.message + k);
        store(odds, line.odds + k);
        store(limited((old - odds) / (old + odds)), line.bias + k);
    }
}

// all: the biases of the messages to `kLanes` columns, times those of the columns without them
template <class All>
void JointInference::send(const Line& line, const All& all) {
    const float least = least_odds_;
    for (int k = 0; k < line.size; k += kLanes) {
        const Floats bias = load(line.bias + k), own = size_of(bias),
                     rest = with_sign(Floats{} + 1.f, bias) * all(k);
        const Floats odds = at_least(own - rest, least * own) / at_least(own + rest, least * own);
        scatter(load(line.odds + k) * (odds / load(line.message + k)), total_, line.cols + k);
        store(odds, line.message + k);
    }
}

// One check, or two without a common column
void JointInference::update_checks(std::span<const int> checks) {
    Line lines[2];
    float all[2];
    const int n = static_cast<int>(checks.size());
    for (int i = 0; i < n; ++i) {
        const int at = row_start_[checks[i]],
                  size = g_.row_offsets[checks[i] + 1] - g_.row_offsets[checks[i]];
        lines[i] = {row_cols_.data() + at, message_.data() + at, odds_[i].data(),
                    without_[i].data(), size};
        receive(lines[i]);
    }
    for (int i = 0; i < n; ++i)
        all[i] = (syndrome_[checks[i]] ? -1 : 1) * product(lines[i].bias, lines[i].size);
    for (int i = 0; i < n; ++i) send(lines[i], [x = Floats{} + all[i]](int) { return x; });
}

// For every set y of the checks, let F(y) be the product of the biases of the columns with an odd
// number of checks in y, and of the signs of the syndrome. For a column with the checks s, out_ is
// the sum of F(y) over the sets y with an odd number of checks in s, divided by the sum over the
// others.
void JointInference::update_block(const Block& block) {
    const Line line{&block_cols_[block.first], &block_message_[block.first], odds_[0].data(),
                    without_[0].data(), block.size};
    receive(line);
    const int sets = 1 << block.checks;
    const std::span parts(parts_.data() + block.part, parts_.data() + block.end_part);
    // odd[y] and even[y]: products over the parts s with an odd or even overlap of s and y
    double odd[1 << kMaxChecks], even[1 << kMaxChecks], sum[1 << kMaxChecks];
    std::fill_n(odd, sets, 1.0);
    std::fill_n(even, sets, 1.0);
    int from = 0;
    for (const Part& p : parts) {
        even[p.checks] = product(line.bias + from, p.end - from);
        from = p.end;
    }
    for (int half = 1; half < sets; half *= 2)
        for (int i = 0; i < sets; i += 2 * half)
            for (int y = i; y < i + half; ++y) {
                const double a = odd[y], b = even[y], c = odd[y + half], d = even[y + half];
                odd[y] = a * c, even[y] = b * d, odd[y + half] = a * d, even[y + half] = b * c;
            }
    for (int y = 0; y < sets; ++y)
        sum[y] = std::popcount(unsigned(y & block.syndrome)) % 2 ? -odd[y] : odd[y];
    for (int half = 1; half < sets; half *= 2)
        for (int i = 0; i < sets; i += 2 * half)
            for (int y = i; y < i + half; ++y) {
                const double a = sum[y], b = sum[y + half];
                sum[y] = a + b, sum[y + half] = a - b;
            }
    from = 0;
    for (const Part& p : parts) {
        const double even_sum = sum[0] + sum[p.checks], odd_sum = sum[0] - sum[p.checks];
        const float bias = even_sum > 0 ? float(odd_sum / even_sum) : 0.f;
        std::fill(out_.data() + from, out_.data() + filled(p.end), bias);
        from = p.end;
    }
    send(line, [&](int k) { return load(out_.data() + k); });
}

void JointInference::update(const Range& wanted) {
    const int places = times_.places();
    now_quiet_.resize(places), sites_.resize(times_.sites());
    for (int p = 0; p < places; ++p) {
        const int j = times_.column(p);
        seen_faults_[j] = double(seen_[j]) * fault_[j];
    }
    times_.solve(seen_faults_, state_);
    for (int part = 0; part < times_.parts(); ++part)
        times_.quiet(state_, part, now_quiet_.data(), sites_.data());
    for (int p = 0; p < places; ++p) quiet_[times_.column(p)] = static_cast<float>(now_quiet_[p]);
    send_sources(wanted);
}

// What is known about one column of a source, without this source, tells how likely it hits the
// other one.
void JointInference::send_sources(const Range& wanted) {
    const bool to_first = wanted.column<g_.n_primary, to_second = wanted.end_column> g_.n_primary;
    for (int j = 0; j < g_.n_cols; ++j) known_[j] = bounded(seen_[j] * fault_[j] * quiet_[j]);
    fault_ = own_;
    for (const Group& g : by_first_) {
        const Floats a = gather(known_, g.columns.data());
        Floats all = Floats{} + 1.f;
        for (int at = g.first; at < g.end; at += kLanes) {
            const Floats source = load(&pair_bias_[at]), b = gather(known_, &second_[at]);
            const Floats to_a = load(&to_first_[at]), to_b = load(&to_second_[at]);
            if (to_second) store(message_of(source, to_a, a), &to_second_[at]);
            if (!to_first) continue;
            const Floats now = message_of(source, to_b, b);
            store(now, &to_first_[at]);
            all *= now;
        }
        scatter(gather(fault_, g.columns.data()) * all, fault_, g.columns.data());
    }
    if (!to_second) return set_biases();
    for (const Group& g : by_second_) {
        Floats all = gather(fault_, g.columns.data());
        for (int at = g.first; at < g.end; at += kLanes) all *= gather(to_second_, &at_second_[at]);
        scatter(all, fault_, g.columns.data());
    }
    set_biases();
}

}  // namespace feed::atom_loss
