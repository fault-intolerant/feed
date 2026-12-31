#include "joint_valleys.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "difference.hpp"

namespace feed::atom_loss {
namespace {

constexpr size_t kMaxComponent = 64;  // hit columns that share sources
constexpr size_t kMaxRests = 1 << 14;
constexpr double kMinGain = 1e-3;  // of a pair of faults from its common source

Links links_of(const LossGraph& g) {
    Links out{g.n_checks, {}, g.n_pairs};
    std::vector<int> first{0}, checks;
    for (int j = 0; j < g.n_cols; ++j) {
        checks.insert(checks.end(), g.col_rows + g.col_offsets[j],
                      g.col_rows + g.col_offsets[j + 1]);
        if (g.col_offsets[j] == g.col_offsets[j + 1])
            checks.push_back(out.num_checks++);  // one of its own
        first.push_back(static_cast<int>(checks.size()));
    }
    out.checks = SparseLines(std::move(first), std::move(checks));
    std::vector<int> offsets(g.n_pairs + 1), ends(g.pair_cols, g.pair_cols + 2 * g.n_pairs);
    for (int k = 0; k <= g.n_pairs; ++k) offsets[k] = 2 * k;
    out.sources = SparseLines(std::move(offsets), std::move(ends)).transposed(g.n_cols);
    std::vector<int> starts{0}, partners;
    for (int j = 0; j < g.n_cols; ++j) {
        for (int k : out.sources[j])
            partners.push_back(g.pair_cols[2 * k] ^ g.pair_cols[2 * k + 1] ^ j);
        starts.push_back(static_cast<int>(partners.size()));
    }
    out.partners = SparseLines(std::move(starts), std::move(partners));
    return out;
}

// Without the last digits, so that moves with the same change stay equal, and the first one is
// taken
double rounded(double change) { return std::round(change * 0x1p30) * 0x1p-30; }

// ln of the odds of a bit with this bias
double log_odds(double bias) { return std::log((1 + bias) / (1 - bias)); }

template <class Biases>
void set_channel(const Biases& biases, Channel& out) {
    out.priors.clear();
    out.flips.clear();
    for (const double bias : biases) {
        if (bias < 0) out.flips.push_back(static_cast<int>(out.priors.size()));
        out.priors.push_back(std::max(1e-12, 0.5 * (1 - std::abs(bias))));
    }
}

}  // namespace

JointShot::JointShot(const LossGraph& graph, const JointInference::Settings& settings,
                     const SparseLines& moves)
    : split_(graph.n_primary),
      split_checks_(graph.n_primary_checks),
      g_(graph),
      settings_(settings),
      moves_(moves),
      filled_moves_(moves.size()),
      moves_at_(moves.transposed(g_.n_cols)),
      links_(links_of(g_)),
      times_(g_),
      inference_(g_, times_, settings),
      hidden_(g_.n_cols),
      lone_(g_.n_cols),
      odds_(g_.n_cols),
      rate_(g_.n_cols),
      gain_(g_.n_pairs),
      partner_start_(g_.n_cols + 1),
      source_bias_(g_.private_bias, g_.private_bias + g_.n_cols) {
    for (int q = 0; q < moves.size(); ++q) {
        move_hash_.push_back(support_hash(moves[q]));
        filled_moves_[q].fill(g_.n_cols);
        if (moves[q].size() > filled_moves_[q].size())
            throw std::invalid_argument("a move of too many columns");
        std::ranges::copy(moves[q], filled_moves_[q].begin());
    }
    for (int e = 0; e < 2 * g_.n_pairs; ++e) {
        if ((g_.pair_cols[e] >= split_) != e % 2)
            throw std::invalid_argument("a pair needs a column of either sector");
        source_bias_[g_.pair_cols[e]] *= g_.pair_bias[e / 2];
    }
}

void JointShot::prepare(const uint8_t* syndrome, const uint8_t* flags) {
    syndrome_ = syndrome;
    times_.start(flags);
    times_.solve(std::vector<double>(g_.n_cols), state_);
    times_.quiet(state_, quiet_);
    inference_.start(syndrome, quiet_, whole(g_));
}

void JointShot::infer(bool goes_on) {
    inference_.run(settings_.iterations, goes_on ? whole(g_) : sector(0));
}

Channel JointShot::free_channel(int sector) const {
    Channel out;
    set_channel(inference_.biases(this->sector(sector)), out);
    return out;
}

void JointShot::prepare_energy() {
    add_partners();
    times_.solve(lone_, state_);
    for (int j = 0; j < g_.n_cols; ++j)
        odds_[j] = times_.place(j) == LossTimes::kFair ? 0 : log_odds(lone_[j]);
    cost_ = odds_;
    place_quiet_.resize(times_.places()), sites_.resize(times_.sites());
    for (int part = 0; part < times_.parts(); ++part)
        times_.quiet(state_, part, place_quiet_.data(), sites_.data());
    for (int p = 0; p < times_.places(); ++p)
        cost_[times_.column(p)] = log_odds(place_quiet_[p] * state_.bias[p]);
}

// A source of a pair of faults shows as one fault if a random bit covers its other column or if
// that column has a second fault. This is part of the probability of a lone fault. A visible pair
// gets a factor instead. Both use the probability that a column is covered, given only the flags.
void JointShot::add_partners() {
    const int n = g_.n_cols;
    const auto& quiet = quiet_;
    for (int j = 0; j < n; ++j) {
        rate_[j] = 0.5 * (1 - source_bias_[j]);
        const double coin = 0.5 * (1 - quiet[j]);
        hidden_[j] = coin / (coin + quiet[j]);
        lone_[j] = 0.5 * (1 - g_.private_bias[j]);
    }
    for (int k = 0; k < g_.n_pairs; ++k)
        for (int side : {0, 1}) lone_[g_.pair_cols[2 * k + side]] += hidden_pair(k, side);
    auto mass = [&](int j) { return quiet[j] * lone_[j] + 0.5 * (1 - quiet[j]); };
    std::vector<double> together;
    times_.quiet_together(state_, together);  // the state is still the one of `prepare`
    for (int k = 0; k < g_.n_pairs; ++k) {
        const int a = g_.pair_cols[2 * k], b = g_.pair_cols[2 * k + 1];
        const double apart = quiet[a] * quiet[b], none = apart * together[k];
        const double both = none * 0.5 * (1 - g_.pair_bias[k]);
        const double lone =
            mass(a) * mass(b) + (none - apart) * (0.5 - lone_[a]) * (0.5 - lone_[b]);
        const double w = both / std::max(1e-30, lone);
        gain_[k] = w > kMinGain ? w : 0.0;
    }
    partners_.clear();
    for (int j = 0; j < n; ++j) {
        for (int k : links_.sources[j])
            if (gain_[k] > 0)
                partners_.push_back({k, g_.pair_cols[2 * k] ^ g_.pair_cols[2 * k + 1] ^ j, gain_[k],
                                     0.5 * (1 - g_.pair_bias[k])});
        partner_start_[j + 1] = static_cast<int>(partners_.size());
    }
    for (double& p : lone_) p = 1 - 2 * std::clamp(p, 1e-12, 0.5);
}

double JointShot::hidden_pair(int pair, int side) const {
    const double p = 0.5 * (1 - g_.pair_bias[pair]);
    const int other = g_.pair_cols[2 * pair + 1 - side];
    return p * (hidden_[other] + (1 - hidden_[other]) * std::max(0.0, rate_[other] - p));
}

JointValleys::JointValleys(const JointShot& shot)
    : shot_(shot),
      g_(shot.g_),
      moves_(shot.moves_),
      moves_at_(shot.moves_at_),
      inference_(g_, shot.times_, shot.settings_),
      hit_(g_.n_cols + 1),
      other_hit_(g_.n_cols + 1),
      none_{shot.state_, shot.place_quiet_, shot.sites_},
      near_{now_, quiet_, sites_},
      rise_(g_.n_cols + 1),
      place_(moves_.size(), -1),
      hits_(moves_.size()),
      joined_of_(moves_.size()),
      old_(moves_.size() + 1),
      is_stale_(g_.n_cols),
      node_(g_.n_cols, -1),
      done_(g_.n_cols),
      version_(g_.n_cols),
      pair_version_(g_.n_pairs),
      pair_gain_(g_.n_pairs),
      links_(kMaxComponent),
      linked_(kMaxComponent) {}

void JointValleys::start() {
    const auto& times = shot_.times_;
    known_sums_.clear();
    sums_.clear();
    ways_.clear();
    ends_.clear();
    found_.clear();
    for (int j : word_) {
        hit_[j] = 0;
        for (int q : moves_at_[j]) hits_[q] = 0;
    }
    word_.clear();
    for (const Effect& x : low_) place_[x.move] = -1;
    low_.clear();
    ++shots_;
    now_ = shot_.state_, quiet_ = shot_.place_quiet_, sites_ = shot_.sites_, cost_ = shot_.cost_;
    cost_.push_back(0);
    joined_.clear();
    for (Look* x : {&none_, &near_}) {
        x->sum = x->copy = shot_.state_;
        x->quiet.resize(times.places()), x->sites.resize(times.sites());
        x->known.assign(times.parts(), 0);
    }
    then_quiet_.resize(times.places()), then_sites_.resize(times.sites());
    faults_.resize(times.groups());
    group_hash_.resize(times.groups());
    content_.resize(times.groups());
    for (int k = 0; k < times.groups(); ++k) content_[k] = splitmix64(times.places() + k);
    is_open_.assign(times.groups(), 0);
    std::ranges::fill(rise_, 0);
}

template <class Sum>
double JointValleys::known(uint64_t key, Sum&& sum) {
    uint32_t at = static_cast<uint32_t>(sums_.size());
    if (known_sums_.insert(key, at, &at)) {
        sums_.push_back(0);
        const double value = sum();  // this can add more of them
        sums_[at] = value;
    }
    return sums_[at];
}

double JointValleys::energy(std::span<const int> word) {
    // The ~ because the hash of the empty word is 0, and splitmix64(0) is the hash of a fault at
    // the first place.
    return known(splitmix64(~support_hash(word)), [&] { return new_energy(word); });
}

double JointValleys::new_energy(std::span<const int> word) {
    const auto& times = shot_.times_;
    double e = 0;
    groups_.clear();
    for (int j : word) {
        e += shot_.odds_[j];
        const int p = times.place(j);
        if (p < 0) continue;
        const int k = times.group_of(p);
        if (faults_[k].empty()) groups_.push_back(k);
        faults_[k].push_back(p);
    }
    auto open = [&](int group) {
        return std::exchange(is_open_[group], 1) ? 0 : this->open(none_, faults_[group]);
    };
    for (int k : groups_) {
        group_hash_[k] = support_hash(faults_[k]);
        e -= known(group_hash_[k], [&] { return open(k); });
    }
    auto gain = [&](int a, const JointShot::Partner& partner) {
        const int pa = times.place(a), pb = times.place(partner.column);
        if (pa < 0 && pb < 0) return partner.gain;
        uint64_t key = partner.pair;
        for (int p : {pa, pb})
            if (p >= 0) key = splitmix64(key) + group_hash_[times.group_of(p)];
        return known(splitmix64(key), [&] {
            for (int p : {pa, pb})
                if (p >= 0) open(times.group_of(p));
            return pair_gain(none_, a, partner);
        });
    };
    std::swap(hit_, other_hit_);
    e -= pair_term(word, gain);
    std::swap(hit_, other_hit_);
    close(none_);
    for (int k : groups_) faults_[k].clear(), is_open_[k] = 0;
    return e;
}

// Flips some places in a sum, and returns the change of its ln.
double JointValleys::open(Look& x, std::span<const int> places) {
    const size_t first = x.sum.changed.size();
    const double change = shot_.times_.flip(places, x.base, x.sum);
    for (const int part : std::span(x.sum.changed).subspan(first)) shot_.times_.mark(part, x.copy);
    return change;
}

void JointValleys::close(Look& x) {
    for (int part : x.sum.changed) shot_.times_.mark(part, x.copy);
    shot_.times_.restore(x.base, x.sum);
    for (int part : x.parts) x.known[part] = 0;
    x.parts.clear();
}

// The probability, given the word of a sum, that nothing covers the column at this place
double JointValleys::uncovered(Look& x, int place) {
    const auto& times = shot_.times_;
    const int part = times.part_of(place);
    if (!x.sum.is_changed[part]) return uncovered(x.base_quiet[place], x.sum.bias[place]);
    if (!x.known[part]) {
        times.quiet(x.sum, part, x.quiet.data(), x.sites.data());
        x.known[part] = 1;
        x.parts.push_back(part);
    }
    return uncovered(x.quiet[place], x.sum.bias[place]);
}

// The same for the columns at two places. It is a product if they do not depend on each other.
double JointValleys::uncovered(Look& x, int a, int b) {
    const auto& times = shot_.times_;
    double first = uncovered(x, a), second = uncovered(x, b);
    if (times.group_of(a) != times.group_of(b)) return first * second;
    if (times.part_of(a) == times.part_of(b) && times.part_of(a) < times.atoms())
        return times.none(a, b,
                          (x.sum.is_changed[times.part_of(a)] ? x.sites : x.base_sites).data());
    if (first < second) std::swap(a, b), std::swap(first, second);
    if (second < kLeastUncovered) return 0;
    times.restore(x.sum, x.copy);
    times.exclude(a, x.copy);
    if (const int part = times.part_of(b); x.copy.is_changed[part]) {
        times.quiet(x.copy, part, then_quiet_.data(), then_sites_.data());
        second = uncovered(then_quiet_[b], x.copy.bias[b]);
    }
    return second > 0 ? first * second : 0;  // in a loop the messages can contradict each other
}

// The factor of a pair of faults from its common source, for the word of a sum:
//     gain = rate / (rate_a rate_b) * P(nothing covers a and b | word).
// rate_a and rate_b are those of single faults. They have the loss times at which a random bit
// covers the other column already.
double JointValleys::pair_gain(Look& x, int a, const JointShot::Partner& partner) {
    const int b = partner.column, pa = shot_.times_.place(a), pb = shot_.times_.place(b);
    if (pa < 0 && pb < 0) return partner.gain;  // no loss time matters
    const double p = pa < 0 ? uncovered(x, pb) : pb < 0 ? uncovered(x, pa) : uncovered(x, pa, pb);
    return partner.rate * p / (0.25 * (1 - shot_.lone_[a]) * (1 - shot_.lone_[b]));
}

// Prepares exact_change for the present word: the gains of its pairs, and its columns with a pair
// that a random bit can cover.
void JointValleys::find_pairs() {
    paired_.clear();
    for (int j : word_) {
        if (rise_[j] == 0) continue;
        if (shot_.times_.place(j) >= 0) paired_.push_back(j);
        for (const auto& p : shot_.partners(j)) {
            if (p.column < j || !hit_[p.column]) continue;
            const uint64_t version = (uint64_t(shots_) << 32) + version_[j] + version_[p.column];
            if (std::exchange(pair_version_[p.pair], version) != version)
                pair_gain_[p.pair] = pair_gain(near_, j, p);
        }
    }
}

// The change of the energy if some columns are flipped in the present word, with the same gains of
// pairs as in `energy`. Gains are only computed again for columns whose loss times look different
// then.
double JointValleys::exact_change(std::span<const int> move) {
    const auto& times = shot_.times_;
    double e = 0;
    places_.clear();
    for (int j : move) {
        e += hit_[j] ? -shot_.odds_[j] : shot_.odds_[j];
        if (const int p = times.place(j); p >= 0) places_.push_back(p);
    }
    e -= open(near_, places_);
    auto moved = [&](int j) {
        const int p = times.place(j);
        return p >= 0 && near_.sum.is_changed[times.part_of(p)];
    };
    auto gains = [&](int a, const JointShot::Partner& p) {
        const char both = hit_[a] & hit_[p.column] & 1;
        const bool stays = is_hit_after(hit_[a]) && is_hit_after(hit_[p.column]);
        const double before = both ? pair_gain_[p.pair] : 0;
        return Gains{before, !stays                                  ? 0
                             : both && !moved(a) && !moved(p.column) ? before
                                                                     : pair_gain(near_, a, p)};
    };
    for (int j : move) hit_[j] |= flipped;
    ++stamp_;
    for (int j : move) e += pair_change(j, gains);
    for (int j : paired_)
        if (moved(j)) e += pair_change(j, gains);
    for (int j : move) hit_[j] &= 1;
    close(near_);
    return e;
}

// The effects of the moves at a column are different now.
void JointValleys::forget(int column) {
    if (!std::exchange(is_stale_[column], 1)) stale_.push_back(column);
}

// The costs of the columns of one part of LossTimes. The effect of a move is only computed again if
// one of them is different. It can still be different by rounding.
void JointValleys::set_costs(int part) {
    const auto& times = shot_.times_;
    times.quiet(now_, part, quiet_.data(), sites_.data());
    for (int p = times.first_place(part); p < times.end_place(part); ++p) {
        const int j = times.column(p);
        const double cost = log_odds(quiet_[p] * now_.bias[p]);
        if (cost != std::exchange(cost_[j], cost)) ++version_[j], forget(j);
    }
}

// The sum over the loss times for the present word, if only these groups of atoms have other faults
// than before. It starts from the one without faults, so that it does not depend on the words
// before, not even by rounding.
void JointValleys::sum_times(std::span<const int> groups) {
    const auto& times = shot_.times_;
    for (int k : groups) is_open_[k] = 1;
    const auto old = std::ranges::partition(
        now_.changed, [&](int part) { return !is_open_[times.group_of_part(part)]; });
    const size_t first = now_.changed.size() - old.size();
    LossTimes::State& copy = near_.sum;
    for (int part : old) times.mark(part, copy);
    times.restore(shot_.state_, now_, first);
    places_.clear();
    for (int j : word_)
        if (const int p = times.place(j); p >= 0 && is_open_[times.group_of(p)])
            places_.push_back(p);
    times.flip(places_, shot_.state_, now_);
    for (const int part : std::span(now_.changed).subspan(first)) times.mark(part, copy);
    for (int part : copy.changed) set_costs(part);
    close(near_);
    for (int k : groups) is_open_[k] = 0;
}

// Flips these columns of the present word.
void JointValleys::flip(std::span<const int> columns) {
    difference(word_, columns, next_);
    std::swap(word_, next_);
    const auto& times = shot_.times_;
    groups_.clear();
    for (int j : columns) {
        hit_[j] ^= 1;
        for (int q : moves_at_[j]) hits_[q] += hit_[j] ? 1 : -1;
        forget(j);
        const int p = times.place(j);
        if (p < 0) {
            cost_[j] = -cost_[j];
            continue;
        }
        const int k = times.group_of(p);
        if (std::ranges::find(groups_, k) == groups_.end()) groups_.push_back(k);
        content_[k] ^= splitmix64(p);
    }
    sum_times(groups_);
    // All columns that share sources with the flipped ones, directly or through hit columns
    ++stamp_;
    nodes_.assign(columns.begin(), columns.end());
    for (size_t i = 0; i < nodes_.size(); ++i)
        for (const auto& p : shot_.partners(nodes_[i])) {
            const int j = p.column;
            if (done_[j] == stamp_) continue;
            done_[j] = stamp_;
            if (hit_[j]) nodes_.push_back(j);
            forget(j);
            if (i >= columns.size()) continue;
            double gains = 0;
            for (const auto& other : shot_.partners(j))
                if (hit_[other.column]) gains += other.gain;
            rise_[j] = std::log1p(gains);
        }
}

// The change of the energy by a move, with the gains of pairs from the flags alone, or only a lower
// bound if that is above kSumWindow. It starts from a lower bound, and every group of atoms makes
// it exact for its columns.
double JointValleys::change(const Effect& least) {
    const auto& times = shot_.times_;
    const int q = least.move;
    const auto move = moves_[q];
    double e = least.change, gain = 0;
    bool pair = false;
    for (int j : move)
        if (rise_[j] > 0) pair = true, gain += hit_[j] ? 0 : rise_[j];
    for (const auto [k, columns, one_atom] : joined(q)) {
        places_.clear(), factors_.clear();
        double most = 0;
        for (uint32_t left = columns; left; left &= left - 1) {
            const int j = move[std::countr_zero(left)], p = times.place(j);
            const double bias = shot_.state_.bias[p], lift = (1 + bias) / (1 - bias);
            places_.push_back(p);
            factors_.push_back(hit_[j] ? 1 / lift : lift);
            if (!hit_[j]) e += shot_.odds_[j], most = std::max(most, cost_[j]);
        }
        e -= most;
        if (one_atom) {
            e -= std::log(times.ratio(places_, factors_, sites_.data(), scratch_));
        } else {
            e -= known(splitmix64(content_[k] + q), [&] {
                const double sum = times.flip(places_, now_, near_.sum);
                times.restore(now_, near_.sum);
                return sum;
            });
        }
        if (e >= kSumWindow) return e;
    }
    return pair ? e + gain + pair_change(move) : e;
}

// Collects the hit columns that `start` is connected to by common sources, as bits of a mask. gain:
// of a column and a partner, before and after the flips.
template <class Gain>
void JointValleys::connect(int start, Gain&& gain) {
    nodes_.assign(1, start);
    node_[start] = 0;
    links_[0].clear();
    linked_[0] = 0;
    for (size_t i = 0; i < nodes_.size(); ++i)
        for (const auto& p : shot_.partners(nodes_[i])) {
            int& node = node_[p.column];
            if (!hit_[p.column] || done_[p.column] == stamp_) continue;
            if (node < 0) {
                if (nodes_.size() == kMaxComponent) continue;
                node = static_cast<int>(nodes_.size());
                links_[node].clear();
                linked_[node] = 0;
                nodes_.push_back(p.column);
            }
            if (node > static_cast<int>(i)) links_[i].push_back({node, gain(nodes_[i], p)});
            linked_[i] |= uint64_t(1) << node;
        }
    for (int j : nodes_) node_[j] = -1, done_[j] = stamp_;
}

// Sum over the ways to assign some of these columns in pairs to common sources. The first column
// that is left comes next, so links_ only has later ones. Sums over the same rest are kept. A word
// with more different rests than kMaxRests is far from any minimum, and the pairs of its other
// rests are left out.
template <double JointValleys::Gains::* Side>
double JointValleys::matchings(uint64_t left) {
    while (left && !(linked_[std::countr_zero(left)] & left)) left &= left - 1;
    if (!left) return 1;
    const bool keep = std::popcount(left) > 6;
    if (keep) {
        const auto known = rests_.find(left);
        if (known != rests_.end()) return known->second;
        if (rests_.size() > kMaxRests) return 1;
    }
    const int v = std::countr_zero(left);
    const uint64_t rest = left & (left - 1);
    double sum = matchings<Side>(rest);
    for (const auto& [u, w] : links_[v])
        if (rest >> u & 1) sum += w.*Side * matchings<Side>(rest & ~(uint64_t(1) << u));
    if (keep) rests_.emplace(left, sum);
    return sum;
}

template <double JointValleys::Gains::* Side>
double JointValleys::all_matchings(uint64_t columns) {
    if (!rests_.empty()) rests_.clear();  // some libraries write all buckets even if it is empty
    return matchings<Side>(columns);
}

// What the pairs that `start` is connected to add to the change of the energy. The flipped columns
// are marked in hit_.
template <class Gain>
double JointValleys::pair_change(int start, Gain&& gain) {
    auto is_hit = [&](const auto& p) { return hit_[p.column] != 0; };
    if (done_[start] == stamp_ || std::ranges::none_of(shot_.partners(start), is_hit)) return 0;
    connect(start, gain);
    uint64_t before = 0, after = 0;
    for (size_t i = 0; i < nodes_.size(); ++i) {
        const char h = hit_[nodes_[i]];
        before |= uint64_t(h & 1) << i;
        after |= uint64_t(is_hit_after(h)) << i;
    }
    const double old = all_matchings<&Gains::before>(before);
    return std::log(old / all_matchings<&Gains::after>(after));
}

// The same for some flipped columns, with the gains from the flags alone
double JointValleys::pair_change(std::span<const int> move) {
    double e = 0;
    for (int j : move) hit_[j] |= flipped;
    ++stamp_;
    for (int j : move)
        if (rise_[j] > 0)
            e += pair_change(j, [](int, const auto& p) { return Gains{p.gain, p.gain}; });
    for (int j : move) hit_[j] &= 1;
    return e;
}

template <class Gain>
double JointValleys::pair_term(std::span<const int> word, Gain&& gain) {
    for (int j : word) hit_[j] = 1;
    ++stamp_;
    double sum = 0;
    for (int j : word) {
        if (j >= shot_.split_) break;  // every pair has a column in the first sector
        if (done_[j] == stamp_) continue;
        auto is_hit = [&](const auto& p) { return hit_[p.column]; };
        if (std::ranges::none_of(shot_.partners(j), is_hit)) continue;
        connect(j, [&](int a, const auto& p) { return Gains{gain(a, p), 0}; });
        if (nodes_.size() > 1)
            sum += std::log(all_matchings<&Gains::before>(~uint64_t(0) >> (64 - nodes_.size())));
    }
    for (int j : word) hit_[j] = 0;
    return sum;
}

void JointValleys::join(int q) {
    const auto& times = shot_.times_;
    const auto move = moves_[q];
    const size_t first = joined_.size();
    for (size_t i = 0; i < move.size(); ++i) {
        const int p = times.place(move[i]);
        if (p < 0) continue;
        Joined x{times.group_of(p), 0, times.part_of(p) < times.atoms()};
        for (size_t k = 0; k < move.size(); ++k) {
            const int other = times.place(move[k]);
            if (other < 0 || times.group_of(other) != x.group) continue;
            x.columns |= 1u << k;
            x.one_atom &= times.part_of(other) == times.part_of(p);
        }
        const bool is_first = std::countr_zero(x.columns) == static_cast<int>(i);
        if (is_first && !std::has_single_bit(x.columns)) joined_.push_back(x);
    }
    // The cheap ones first
    std::ranges::sort(joined_.begin() + first, joined_.end(), {},
                      [](const Joined& x) { return std::pair(!x.one_atom, x.group); });
    joined_of_[q] = {shots_, static_cast<int>(first), static_cast<int>(joined_.size() - first)};
}

// A lower bound of `change`. It is exact without common sources and joined columns. Faults on
// several columns of one group of atoms: a covered column costs nothing, and any other one its
// odds. A new fault gains at most rise_ from common sources.
JointValleys::Effect JointValleys::least_change(int q) {
    if (joined_of_[q].shot != shots_) join(q);
    const auto groups = joined(q);
    const auto& move = shot_.filled_moves_[q];
    double e = 0;
    bool exact = groups.empty();
    for (int j : move) {
        e += cost_[j];
        e -= hit_[j] ? 0 : rise_[j];
        exact &= rise_[j] == 0;
    }
    for (const auto& group : groups) {
        double most = 0;
        for (uint32_t left = group.columns; left; left &= left - 1) {
            const int j = move[std::countr_zero(left)];
            e -= cost_[j];
            if (hit_[j])
                e -= shot_.odds_[j];
            else
                most = std::max(most, cost_[j]);
        }
        e += most;
    }
    return {exact ? rounded(e) : e, q, exact};
}

// New lower bounds of the changes by moves near the last flips
void JointValleys::refresh() {
    int n = 0;  // the last entry of old_ is only for what is not counted
    for (int j : stale_) {
        is_stale_[j] = 0;
        for (int q :
             moves_at_[j]) {  // no branches: one of four moves has a hit column, without a pattern
            const uint8_t hits = hits_[q];
            old_[n] = q;
            n += (hits != 0) & (hits < waits);
            hits_[q] = hits | (hits != 0) * waits;
        }
    }
    stale_.clear();
    for (int q : std::span(old_).first(n)) {
        hits_[q] -= waits;
        const Effect x = least_change(q);
        if (place_[q] >= 0)
            low_[place_[q]] = x;
        else if (x.change < kSumWindow)
            place_[q] = static_cast<int>(low_.size()), low_.push_back(x);
    }
    for (size_t i = 0; i < low_.size();) {
        const Effect& x = low_[i];
        if (hits_[x.move] && x.change < kSumWindow) {
            ++i;
            continue;
        }
        place_[low_.back().move] = static_cast<int>(i);
        place_[x.move] = -1;
        low_[i] = low_.back();
        low_.pop_back();
    }
}

std::vector<JointValleys::Step> JointValleys::steps(std::span<const int> word, double limit,
                                                    const Around* around) {
    difference(word_, word, flips_);
    if (!flips_.empty()) flip(flips_);
    refresh();
    auto meets = [&](int j) { return shot_.links().is_marked(j, around->marks); };
    // The hashes come first: most of the sums are known, and the exact change takes much longer.
    auto wanted = [&](int q) {
        uint32_t value;
        return !around->known.find(around->hash ^ shot_.move_hash(q), &value) &&
               std::ranges::any_of(moves_[q], meets);
    };
    // The gain of a pair depends on the other faults of the groups of atoms that can cover its
    // columns. Moves that change a gain are computed with all gains.
    const auto& times = shot_.times_;
    has_pair_.assign(times.groups(), 0);
    for (int j : word_)
        if (const int p = times.place(j); p >= 0 && rise_[j] > 0) has_pair_[times.group_of(p)] = 1;
    auto is_covered = [&](const auto& p) { return hit_[p.column] && times.place(p.column) >= 0; };
    auto moves_gains = [&](int j) -> bool {
        const int p = times.place(j);
        if (p >= 0) return rise_[j] > 0 || has_pair_[times.group_of(p)];
        return std::ranges::any_of(shot_.partners(j), is_covered);
    };
    bool known = false;
    std::vector<Step> out;
    for (Effect& x : low_) {
        const int q = x.move;
        if (x.change >= limit || (around && !wanted(q))) continue;
        if (!x.exact) x.change = rounded(change(x)), x.exact = true;
        if (x.change >= limit) continue;
        double change = x.change;
        if (std::ranges::any_of(moves_[q], moves_gains)) {
            if (!std::exchange(known, true)) find_pairs();
            change = rounded(exact_change(moves_[q]));
        }
        if (change < limit) out.push_back({q, change});
    }
    std::ranges::sort(out, {}, &Step::move);
    return out;
}

// Goes to the lowest word one move away, if it is lower than the present one.
bool JointValleys::descend() {
    refresh();
    double least = -kMinChange;
    int best = -1;
    auto compare = [&](const Effect& x) {
        if (x.change < least || (x.change == least && x.move < best))
            least = x.change, best = x.move;
    };
    for (const Effect& x : low_)
        if (x.exact) compare(x);
    open_.clear();
    for (const Effect& x : low_)
        if (!x.exact && x.change <= least) open_.push_back({x.change, x.move});
    std::ranges::sort(open_);
    for (const auto& [bound, q] : open_) {
        if (bound > least) break;
        Effect& x = low_[place_[q]];
        x.change = rounded(change(x)), x.exact = true;
        compare(x);
    }
    if (best >= 0) flip(moves_[best]);
    return best >= 0;
}

const JointValleys::Valley& JointValleys::minimize(std::span<const int> word) {
    // Every word on the way leads to the same minimum.
    const uint32_t way = static_cast<uint32_t>(ends_.size());
    uint32_t other = way;
    bool old = false, circle = false;
    int steps = 0;
    auto visit = [&](std::span<const int> w) {
        ++steps;
        if (!ways_.insert(support_hash(w), way, &other)) (other < way ? old : circle) = true;
    };
    visit(word);
    if (!old) difference(word_, word, flips_), flip(flips_);
    while (!old && !circle && descend()) visit(word_);
    if (!old) found_.push_back({energy(word_), word_});
    if (circle) {
        // The changes are not exact if lost atoms form a loop, if a message changes too little to
        // go on, or if more than kMaxComponent columns are connected. Then a descent can come back.
        // It ends at the lowest word of the circle, so that the end depends on the first word only.
        const std::vector<int> first = word_;
        for (Valley& end = found_.back(); steps-- && descend() && word_ != first;)
            if (Valley v{energy(word_), word_};
                std::tie(v.energy, v.word) < std::tie(end.energy, end.word))
                end = v;
    }
    ends_.push_back(old ? ends_[other] : static_cast<int>(found_.size()) - 1);
    return found_[ends_.back()];
}

void JointValleys::known_channel(std::span<const int> word, int sector, Channel& out) {
    const Range open = shot_.sector(sector);
    inference_.start(shot_.syndrome_, shot_.quiet_, open, word);
    inference_.run(1, open);
    set_channel(inference_.biases(open), out);
}

void JointValleys::near_channel(std::span<const int> word, int sector, Channel& out) {
    difference(word_, word, flips_);
    if (!flips_.empty()) flip(flips_);
    const Range r = shot_.sector(sector);
    out.priors.clear();
    out.flips.clear();
    for (int j = r.column; j < r.end_column; ++j) {
        const double change = rise_[j] > 0 ? cost_[j] + pair_change({&j, 1}) : cost_[j];
        // A column that costs nothing stays as it is.
        if (hit_[j] ? change >= 0 : change < 0) out.flips.push_back(j - r.column);
        out.priors.push_back(std::max(1e-12, 1 / (1 + std::exp(std::abs(change)))));
    }
}

}  // namespace feed::atom_loss
