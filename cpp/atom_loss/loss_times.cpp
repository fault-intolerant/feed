#include "loss_times.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "../flat_hash.hpp"

namespace feed::atom_loss {
namespace {

constexpr int kMaxPasses = 10;         // of the messages, forward and backward
constexpr double kLeastChange = 1e-3;  // relative change of a message that is passed on
constexpr int kMostCells = 256;        // of a link of three or more atoms. A larger one is a chain

// A new item for every value of `list` that is not there yet, and the item of each value
template <class T>
int find_or_add(std::vector<T>& list, const T& x) {
    const auto it = std::ranges::find(list, x);
    const int at = static_cast<int>(it - list.begin());
    if (it == list.end()) list.push_back(x);
    return at;
}

// Adds every x to the sum of its kind. Neighbours often have the same one, so it stays in a
// register.
void add_by_kind(const double* x, const int* kind, int n, double* sums) {
    if (n == 0) return;
    int now = kind[0];
    double sum = sums[now];
    for (int i = 0; i < n; ++i) {
        if (kind[i] != now) sums[now] = sum, now = kind[i], sum = sums[now];
        sum += x[i];
    }
    sums[now] = sum;
}

}  // namespace

LossTimes::LossTimes(const LossGraph& graph) : g_(graph), both_(graph.n_epochs) {
    std::vector<std::vector<int>> pairs(g_.n_cols);  // by the first column
    for (int k = 0; k < g_.n_pairs; ++k) pairs[g_.pair_cols[2 * k]].push_back(k);
    std::vector<int> mask(g_.n_cols, -1);
    for (int h = 0; h < g_.n_epochs; ++h) {
        const int first = g_.mask_offsets[h], end = g_.mask_offsets[h + 1];
        for (int e = first; e < end; ++e) mask[g_.mask_cols[e]] = e;
        for (int e = first; e < end; ++e)
            for (int k : pairs[g_.mask_cols[e]])
                if (const int f = mask[g_.pair_cols[2 * k + 1]]; f >= 0)
                    both_[h].push_back({k, {e, f}});
        for (int e = first; e < end; ++e) mask[g_.mask_cols[e]] = -1;
    }
}

bool LossTimes::in_mask(const Cover& c, int site) const {
    return std::ranges::binary_search(sites_of(c.mask),
                                      g_.time_offsets[atoms_[c.atom].epoch] + site);
}

void LossTimes::start(const uint8_t* flags) {
    if (!choose_atoms(flags)) return set_priors(flags);
    for (int j : touched_) place_[j] = kFree, head_[j] = -1;
    index_.assign(g_.n_epochs, -1);
    place_.resize(g_.n_cols, kFree), head_.resize(g_.n_cols, -1);
    atoms_.clear(), prior_.clear(), covers_.clear(), gates_.clear(), links_.clear(), ends_.clear();
    ends_at_.clear(), kinds_.clear(), gates_at_.clear(), message_of_.clear(), covered_.clear(),
        touched_.clear();
    layers_.clear(), next_.clear();
    messages_ = 0;
    find_covers();
    auto plans = plan_links();
    sort_atoms(plans);
    set_priors(flags);
    merge_sites(plans);
    for (const Plan& plan : plans) add_link(plan);
    for (Atom& a : atoms_) a.first_end = a.last_end = 0;
    for (const End& e : ends_) ++atoms_[e.atom].last_end;
    for (int at = 0; Atom& a : atoms_) a.first_end = at, at += std::exchange(a.last_end, at);
    ends_at_.resize(ends_.size());
    for (int e = 0; e < std::ssize(ends_); ++e) ends_at_[atoms_[ends_[e].atom].last_end++] = e;
    place_columns(plans);
}

const double* LossTimes::joint_prior(int epoch, const uint8_t* flags) const {
    return g_.time_prior + (flags[epoch] ? g_.time_offsets[g_.n_epochs] : 0) +
           g_.time_offsets[epoch];
}

// The atoms that can be lost with these flags. Survival is one more site of them, if it is
// possible.
bool LossTimes::choose_atoms(const uint8_t* flags) {
    std::vector<int> sites(g_.n_epochs);
    for (int h = 0; h < g_.n_epochs; ++h) {
        const int n = g_.time_offsets[h + 1] - g_.time_offsets[h] - 1;  // without survival
        const double* p = joint_prior(h, flags);
        const bool lost = std::any_of(p, p + n, [](double x) { return x > 0; }), stays = p[n] > 0;
        if (!lost && !stays) throw std::invalid_argument("a flag of an atom that cannot be lost");
        if (lost) sites[h] = n + stays;
    }
    return std::exchange(chosen_, sites) != sites;
}

void LossTimes::set_priors(const uint8_t* flags) {
    for (const Atom& a : atoms_) {
        const double* p = joint_prior(a.epoch, flags);
        double survival = 1;  // of the gates with partners that stay
        for (int s = 0; s < a.end_site - a.site; ++s) {
            const int slot = g_.time_offsets[a.epoch] + s, partner = g_.partners[2 * slot];
            const double* ratio = g_.ratios + 3 * slot;
            prior_[a.site + s] = p[s] * survival;
            if (partner >= 0 && index_[partner] < 0)
                prior_[a.site + s] *= ratio[1], survival *= ratio[0];
        }
    }
}

// The atoms, the gates between them, and the columns that they can cover
void LossTimes::find_covers() {
    for (int h = 0; h < g_.n_epochs; ++h) {
        const int n = chosen_[h], site = static_cast<int>(prior_.size());
        if (!n) continue;
        index_[h] = atoms();
        atoms_.push_back({h, site, site + n, g_.time_offsets[h] + n == g_.time_offsets[h + 1]});
        prior_.resize(site + n);
    }
    for (int i = 0; i < atoms(); ++i) {
        const Atom& a = atoms_[i];
        const int first = g_.time_offsets[a.epoch], size = a.end_site - a.site;
        for (int s = 0; s < size; ++s) {
            const int partner = g_.partners[2 * (first + s)],
                      b = partner < 0 ? -1 : index_[partner];
            if (b > i)
                gates_.push_back({i, s, b,
                                  g_.partners[2 * (first + s) + 1] - g_.time_offsets[partner],
                                  g_.ratios + 3 * (first + s)});
        }
        for (int e = g_.mask_offsets[a.epoch]; e < g_.mask_offsets[a.epoch + 1]; ++e) {
            const int j = g_.mask_cols[e], epoch = g_.guard_sources[2 * e];
            const int source = epoch < 0 ? -1 : index_[epoch];
            if (head_[j] < 0) touched_.push_back(j);
            if (source < 0 && std::ssize(sites_of(e)) == size) place_[j] = kFair;
            covers_.push_back({i, e, source, g_.guard_sources[2 * e + 1], head_[j]});
            head_[j] = static_cast<int>(covers_.size()) - 1;
        }
    }
}

// All gates and shared columns of the same atoms go to one link.
std::vector<LossTimes::Plan> LossTimes::plan_links() const {
    std::map<std::vector<int>, Plan> plans;
    for (int x = 0; x < std::ssize(gates_); ++x)
        plans[{gates_[x].a, gates_[x].b}].gates.push_back(x);
    std::vector<int> all;
    for (int j : touched_) {
        if (place_[j] == kFair) continue;
        const Cover& first = covers_[head_[j]];
        if (first.next < 0 && first.source < 0) continue;
        all.clear();
        for (int k = head_[j]; k >= 0; k = covers_[k].next) {
            all.push_back(covers_[k].atom);
            if (covers_[k].source >= 0) all.push_back(covers_[k].source);
        }
        std::ranges::sort(all);
        all.erase(std::unique(all.begin(), all.end()), all.end());
        if (all.size() > 1) plans[all].columns.push_back(j);
    }
    std::vector<Plan> out;
    for (auto& [atoms, plan] : plans) plan.atoms = atoms, out.push_back(std::move(plan));
    return out;
}

// Group by group, and always the atom next that has the fewest links to those that are left.
// Without loops one pass of messages forward and one backward are enough then.
void LossTimes::sort_atoms(std::vector<Plan>& plans) {
    const int n = atoms();
    std::vector<std::vector<int>> near(n);
    for (const Plan& x : plans)
        for (int a : x.atoms)
            for (int b : x.atoms)
                if (a != b) find_or_add(near[a], b);
    std::vector<int> order, rank(n, -1), group(n, -1);
    groups_ = 0;
    for (int first = 0; first < n; ++first) {
        if (group[first] >= 0) continue;
        std::vector<int> left{first};
        group[first] = groups_;
        for (size_t i = 0; i < left.size(); ++i)
            for (int b : near[left[i]])
                if (group[b] < 0) group[b] = groups_, left.push_back(b);
        ++groups_;
        while (!left.empty()) {
            const auto it =
                std::ranges::min_element(left, {}, [&](int a) { return near[a].size(); });
            const int a = *it;
            left.erase(it);
            for (int b : near[a]) std::erase(near[b], a);
            rank[a] = static_cast<int>(order.size());
            order.push_back(a);
        }
    }
    const auto atoms = std::exchange(atoms_, {});
    group_of_.clear();
    for (int site = 0; int a : order) {
        const Atom& x = atoms[a];
        const int end = site + x.end_site - x.site;
        index_[x.epoch] = this->atoms();
        atoms_.push_back({x.epoch, site, end, x.can_stay});
        group_of_.push_back(group[a]);
        site = end;
    }
    for (Gate& x : gates_) x.a = rank[x.a], x.b = rank[x.b];
    for (Cover& x : covers_) x.atom = rank[x.atom], x.source = x.source < 0 ? -1 : rank[x.source];
    for (Plan& x : plans) {
        for (int& a : x.atoms) a = rank[a];
        std::ranges::sort(x.atoms);
    }
}

// Sites of an atom with the same interactions are one state.
void LossTimes::merge_sites(const std::vector<Plan>& plans) {
    std::vector<uint64_t> kind(prior_.size());
    uint64_t salt = 0;
    for (const Gate& x : gates_) {
        const uint64_t at = splitmix64(++salt), later = splitmix64(++salt);
        for (auto [i, s] : {std::pair(x.a, x.site_a), {x.b, x.site_b}}) {
            kind[atoms_[i].site + s] ^= at;
            for (int t = atoms_[i].site + s + 1; t < atoms_[i].end_site; ++t) kind[t] ^= later;
        }
    }
    for (const Plan& x : plans)
        for (int j : x.columns)
            for (int k = head_[j]; k >= 0; k = covers_[k].next) {
                const Cover& c = covers_[k];
                const uint64_t on = splitmix64(++salt), source = splitmix64(++salt);
                const int shift = atoms_[c.atom].site - g_.time_offsets[atoms_[c.atom].epoch];
                for (int slot : sites_of(c.mask)) kind[slot + shift] ^= on;
                if (c.source < 0) continue;
                const Atom& from = atoms_[c.source];
                for (int t = from.site + c.from; t < from.end_site; ++t) kind[t] ^= source;
            }
    state_.resize(prior_.size());
    sample_.clear();
    std::vector<uint64_t> known;
    for (Atom& a : atoms_) {
        a.state = static_cast<int>(sample_.size());
        known.clear();
        for (int t = a.site; t < a.end_site; ++t) {
            const int s = find_or_add(known, kind[t]);
            if (a.state + s == std::ssize(sample_)) sample_.push_back(t - a.site);
            state_[t] = a.state + s;
        }
        a.states = static_cast<int>(known.size());
    }
}

void LossTimes::add_link(const Plan& plan) {
    const int l = static_cast<int>(links_.size());
    Link link{static_cast<int>(ends_.size()),     0,
              static_cast<int>(gates_at_.size()), 1,
              static_cast<int>(covered_.size()),  static_cast<int>(message_of_.size())};
    std::vector<std::vector<int>> sites;  // of every atom, one for each class
    std::vector<std::vector<int>> known;
    double cells = 1;
    for (int a : plan.atoms) {
        const Atom& atom = atoms_[a];
        End end{a,         l,
                0,         static_cast<int>(std::min(cells, 1e9)),
                messages_, static_cast<int>(kinds_.size())};
        known.clear(), sites.emplace_back();
        for (int v = atom.state; v < atom.state + atom.states; ++v) {
            const int s = sample_[v];
            std::vector<int>
                kind;  // before, at or after every gate, and what it does to every column
            for (int x : plan.gates) {
                const int d = s - (gates_[x].a == a ? gates_[x].site_a : gates_[x].site_b);
                kind.push_back((d > 0) - (d < 0));
            }
            for (int j : plan.columns)
                for (int k = head_[j]; k >= 0; k = covers_[k].next) {
                    if (covers_[k].atom == a) kind.push_back(in_mask(covers_[k], s));
                    if (covers_[k].source == a) kind.push_back(s >= covers_[k].from);
                }
            kinds_.push_back(find_or_add(known, kind));
            if (known.size() > sites.back().size()) sites.back().push_back(s);
        }
        end.classes = static_cast<int>(known.size());
        cells *= end.classes, messages_ += end.classes;
        ends_.push_back(end);
    }
    link.last_end = static_cast<int>(ends_.size());
    if (plan.atoms.size() > 2 && cells > kMostCells) {
        add_chain(link, plan, sites);
        links_.push_back(link);
        return;
    }
    link.cells = static_cast<int>(cells);
    // A site of the class that a cell has for an atom
    auto site = [&](int atom, int c) {
        const size_t i = std::ranges::find(plan.atoms, atom) - plan.atoms.begin();
        const End& end = ends_[link.end + i];
        return sites[i][c / end.stride % end.classes];
    };
    for (int c = 0; c < link.cells; ++c) {
        double factor = 1;
        for (int x : plan.gates) {
            const Gate& gate = gates_[x];
            const int s = site(gate.a, c) - gate.site_a, t = site(gate.b, c) - gate.site_b;
            if (s >= 0 && t >= 0) factor *= gate.ratio[(s == 0) + (t == 0)];
        }
        gates_at_.push_back(factor);
        for (int e = link.end; e < link.last_end; ++e)
            message_of_.push_back(ends_[e].message + c / ends_[e].stride % ends_[e].classes);
    }
    for (int j : plan.columns)
        for (int c = 0; c < link.cells; ++c) {
            bool covered = false;
            for (int k = head_[j]; k >= 0 && !covered; k = covers_[k].next) {
                const Cover& x = covers_[k];
                covered =
                    in_mask(x, site(x.atom, c)) && (x.source < 0 || site(x.source, c) >= x.from);
            }
            covered_.push_back(covered);
        }
    links_.push_back(link);
}

// A gate has two atoms, so a chain has no gates.
void LossTimes::add_chain(Link& link, const Plan& plan,
                          const std::vector<std::vector<int>>& sites) {
    struct Way {  // a cover of a column, or -1 for the column itself
        int column, cover;
    };
    std::vector<Way> ways;
    for (int j : plan.columns) {
        ways.push_back({j, -1});
        for (int k = head_[j]; k >= 0; k = covers_[k].next) ways.push_back({j, k});
    }
    // What is known after some atoms. For every column: 1 if it is covered. For its covers, as long
    // as it is not: 1 if only the source is missing, 2 if only the atom is, 3 if it does not cover.
    using Key = std::vector<char>;
    enum : char { never = 3, both = 4 };
    std::map<Key, int> now{{Key(ways.size()), 0}}, then;
    link.layer = static_cast<int>(layers_.size());
    for (size_t i = 0; i < plan.atoms.size(); ++i, now.swap(then)) {
        const int a = plan.atoms[i], classes = static_cast<int>(sites[i].size());
        then.clear();
        layers_.push_back({static_cast<int>(now.size()), static_cast<int>(next_.size())});
        next_.resize(next_.size() + now.size() * classes);
        for (const auto& [before, step] : now)
            for (int c = 0; c < classes; ++c) {
                const int s = sites[i][c];
                Key key = before;
                size_t column = 0;
                for (size_t w = 0; w < key.size(); ++w) {
                    const auto [j, k] = ways[w];
                    if (k < 0) {
                        column = w;
                        continue;
                    }
                    if (key[column]) continue;
                    const Cover& x = covers_[k];
                    char& known = key[w];
                    if (known == never) continue;
                    if (x.atom == a)
                        known = !in_mask(x, s) ? never : x.source < 0 || known == 2 ? both : 1;
                    else if (x.source == a)
                        known = s < x.from ? never : known == 1 ? both : 2;
                    if (known == both) key[column] = 1;
                }
                for (size_t w = 0; w < key.size(); ++w) {
                    if (ways[w].cover < 0)
                        column = w;
                    else if (key[column])
                        key[w] = 0;
                }
                const int id =
                    then.try_emplace(std::move(key), static_cast<int>(then.size())).first->second;
                next_[layers_.back().next + step * classes + c] = id;
            }
    }
    link.cells = static_cast<int>(now.size());
    gates_at_.resize(link.cell + link.cells, 1.0);
    for (size_t w = 0; w < ways.size(); ++w) {
        if (ways[w].cover >= 0) continue;
        const size_t at = covered_.size();
        covered_.resize(at + link.cells);
        for (const auto& [key, step] : now) covered_[at + step] = key[w];
    }
}

void LossTimes::place_columns(const std::vector<Plan>& plans) {
    columns_.clear(), part_of_.clear(), runs_.clear();
    first_place_.assign(1, 0), run_start_.assign(1, 0);
    auto add = [&](int j) {
        place_[j] = places();
        columns_.push_back(j);
        part_of_.push_back(static_cast<int>(first_place_.size()) - 1);
        run_start_.push_back(static_cast<int>(runs_.size()));
    };
    for (const Plan& x : plans)
        for (int j : x.columns) place_[j] = kFair - 1;
    for (const Atom& a : atoms_) {
        for (int e = g_.mask_offsets[a.epoch]; e < g_.mask_offsets[a.epoch + 1]; ++e) {
            if (place_[g_.mask_cols[e]] != kFree) continue;
            for (int slot : sites_of(e)) {
                const int t = slot - g_.time_offsets[a.epoch] + a.site;
                if (std::ssize(runs_) > run_start_.back() && runs_.back().end == t)
                    ++runs_.back().end;
                else
                    runs_.push_back({t, t + 1});
            }
            add(g_.mask_cols[e]);
        }
        first_place_.push_back(places());
    }
    for (const Plan& x : plans) {
        for (int j : x.columns) add(j);
        first_place_.push_back(places());
        group_of_.push_back(group_of_[x.atoms[0]]);
    }
}

void LossTimes::set_mass(int a, State& s) const {
    const Atom& x = atoms_[a];
    double* mass = s.mass.data();
    std::fill_n(mass + x.state, x.states, 0.0);
    add_by_kind(s.site.data() + x.site, state_.data() + x.site, x.end_site - x.site, mass);
}

void LossTimes::set_table(int l, State& s) const {
    const Link& x = links_[l];
    double* table = s.table.data() + x.cell;
    std::copy_n(gates_at_.data() + x.cell, x.cells, table);
    const char* covered = covered_.data() + x.covered;
    for (int p = first_place(atoms() + l); p < end_place(atoms() + l); ++p, covered += x.cells) {
        const double factor = 1 / (1 + s.bias[p]);
        for (int c = 0; c < x.cells; ++c) table[c] *= covered[c] ? factor : 1;
    }
}

void LossTimes::solve(std::span<const double> bias, State& s) const {
    s.bias.resize(places());
    s.site = prior_;
    for (int p = 0; p < places(); ++p) {
        s.bias[p] = std::clamp(bias[columns_[p]], -1 + 1e-12, 1 - 1e-12);
        const double factor = 1 / (1 + s.bias[p]);
        for (int r = run_start_[p]; r < run_start_[p + 1]; ++r)
            for (int t = runs_[r].first; t < runs_[r].end; ++t) s.site[t] *= factor;
    }
    s.mass.resize(sample_.size()), s.scratch.resize(sample_.size());
    s.table.resize(gates_at_.size());
    s.in.assign(messages_, 1.0), s.out.resize(messages_);
    s.factor.assign(parts(), 1.0);
    s.changed.clear(), s.is_changed.assign(parts(), 0), s.is_unsent.assign(atoms(), 1);
    s.later.assign((atoms() + 63) / 64, 0), s.earlier = s.later;
    for (int a = 0; a < atoms(); ++a) {
        set_mass(a, s);
        send(a, s);
        if (!ends_of(a).empty()) s.earlier[a / 64] |= uint64_t(1) << (a % 64);
    }
    for (int l = 0; l < std::ssize(links_); ++l) set_table(l, s);
    // The first way forward. All atoms have news, so each one receives only once, after the earlier
    // ones.
    for (int a = 0; a < atoms(); ++a) {
        for (int e : ends_of(a))
            if (e > links_[ends_[e].link].end) receive(e, s);
        send(a, s);
    }
    std::ranges::fill(s.later, 0);
    propagate(s);
    for (int part = 0; part < parts(); ++part) mark(part, s);
    add_up(s, 0);
    for (int part : s.changed) s.is_changed[part] = 0;
    s.changed.clear();
}

double LossTimes::log_sum(const State& s) const {
    double sum = 0;
    for (double x : s.factor) sum += std::log(x);
    return sum;
}

void LossTimes::scale(int p, double factor, double bias, State& s) const {
    s.bias[p] = bias;
    mark(part_of_[p], s);
    for (int r = run_start_[p]; r < run_start_[p + 1]; ++r)
        for (int t = runs_[r].first; t < runs_[r].end; ++t) s.site[t] *= factor;
}

void LossTimes::settle(State& s, size_t first) const {
    for (size_t i = first, n = s.changed.size(); i < n; ++i) {
        const int part = s.changed[i];
        if (part < atoms()) {
            set_mass(part, s);
            s.is_unsent[part] = 1;
            s.later[part / 64] |= uint64_t(1) << (part % 64),
                s.earlier[part / 64] |= uint64_t(1) << (part % 64);
        } else {
            const Link& x = links_[part - atoms()];
            set_table(part - atoms(), s);
            for (int e = x.end; e < x.last_end; ++e) receive(e, s);
        }
    }
    propagate(s);
    add_up(s, first);
}

double LossTimes::flip(std::span<const int> places, const State& base, State& s) const {
    const size_t first = s.changed.size();
    for (int p : places) scale(p, (1 + s.bias[p]) / (1 - s.bias[p]), -s.bias[p], s);
    settle(s, first);
    double sum = 0;
    for (const int part : std::span(s.changed).subspan(first))
        sum += std::log(s.factor[part] / base.factor[part]);
    return sum;
}

void LossTimes::exclude(int place, State& s) const {
    scale(place, 0, std::numeric_limits<double>::infinity(), s);
    settle(s, 0);
}

void LossTimes::restore(const State& base, State& s, size_t first) const {
    auto copy = [](const std::vector<double>& from, std::vector<double>& to, int first, int count) {
        for (int i = first; i < first + count; ++i) to[i] = from[i];
    };
    for (const int part : std::span(s.changed).subspan(first)) {
        s.is_changed[part] = 0;
        s.factor[part] = base.factor[part];
        copy(base.bias, s.bias, first_place(part), end_place(part) - first_place(part));
        if (part < atoms()) {
            const Atom& x = atoms_[part];
            copy(base.site, s.site, x.site, x.end_site - x.site);
            copy(base.mass, s.mass, x.state, x.states);
        } else {  // the messages too: all links of the changed atoms are here
            const Link& x = links_[part - atoms()];
            const End &one = ends_[x.end], &last = ends_[x.last_end - 1];
            copy(base.table, s.table, x.cell, x.cells);
            copy(base.in, s.in, one.message, last.message + last.classes - one.message);
            copy(base.out, s.out, one.message, last.message + last.classes - one.message);
        }
    }
    s.changed.resize(first);
}

void LossTimes::send(int a, State& s) const {
    if (!std::exchange(s.is_unsent[a], 0)) return;
    const Atom& x = atoms_[a];
    double* weight = s.scratch.data();
    std::copy_n(s.mass.begin() + x.state, x.states, weight);
    for (int e : ends_of(a)) {
        const double* in = s.in.data() + ends_[e].message;
        const int* kind = kinds_.data() + ends_[e].kind;
        for (int v = 0; v < x.states; ++v) weight[v] *= in[kind[v]];
    }
    double sum = 0;
    for (int v = 0; v < x.states; ++v) sum += weight[v];
    for (int e : ends_of(a)) {
        const double* in = s.in.data() + ends_[e].message;
        double* out = s.out.data() + ends_[e].message;
        const int* kind = kinds_.data() + ends_[e].kind;
        std::fill_n(out, ends_[e].classes, 0.0);
        add_by_kind(weight, kind, x.states, out);
        for (int c = 0; c < ends_[e].classes; ++c) out[c] = in[c] > 0 ? out[c] / (in[c] * sum) : 0;
    }
    s.factor[a] = sum;
}

// Row by row: the cells that differ only in the class of end e, and their weights with the messages
// of the other ends, or of all. use(first cell, weights)
template <class F>
void LossTimes::for_each_row(const Link& x, int e, bool all, const State& s, F use) const {
    const End& end = ends_[e];
    const double *table = s.table.data() + x.cell, *out = s.out.data(), *own = out + end.message;
    const int n = x.last_end - x.end, step = end.stride;
    const int* messages = message_of_.data() + x.message;
    auto run = [&](auto classes, double* weight) {
        if (n == 2) {  // most often. The rows are in the order of the classes of the other end
            const double* other = out + ends_[2 * x.end + 1 - e].message;
            for (int row = 0; row < x.cells; row += step * classes)
                for (int c = row; c < row + step; ++c) {
                    const double factor = *other++;
                    for (int k = 0; k < classes; ++k)
                        weight[k] =
                            (all ? table[c + k * step] * own[k] : table[c + k * step]) * factor;
                    use(c, weight);
                }
            return;
        }
        for (int row = 0; row < x.cells; row += step * classes)
            for (int c = row; c < row + step; ++c) {
                for (int k = 0; k < classes; ++k)
                    weight[k] = all ? table[c + k * step] * own[k] : table[c + k * step];
                for (int i = 0; i < n; ++i)
                    if (i != e - x.end)
                        for (int k = 0; k < classes; ++k) weight[k] *= out[messages[c * n + i]];
                use(c, weight);
            }
    };
    double few[4];  // most often, and faster if the compiler knows how many
    if (end.classes == 2) return run(std::integral_constant<int, 2>(), few);
    if (end.classes == 3) return run(std::integral_constant<int, 3>(), few);
    if (end.classes == 4) return run(std::integral_constant<int, 4>(), few);
    s.weights.resize(std::max<size_t>(s.weights.size(), end.classes));
    run(end.classes, s.weights.data());
}

const std::vector<double>& LossTimes::forward(const Link& x, int atoms, const State& s) const {
    s.before.assign(1, 1.0);
    for (int i = 0; i < atoms; ++i) {
        const Layer& layer = layers_[x.layer + i];
        const End& end = ends_[x.end + i];
        const double* out = s.out.data() + end.message;
        const int* next = next_.data() + layer.next;
        s.next.assign(i + 1 < x.last_end - x.end ? layers_[x.layer + i + 1].steps : x.cells, 0.0);
        for (int step = 0; step < layer.steps; ++step)
            for (int c = 0; c < end.classes; ++c) s.next[*next++] += s.before[step] * out[c];
        s.before.swap(s.next);
    }
    return s.before;
}

template <class F>
void LossTimes::for_each_cell(const Link& x, const State& s, F use) const {
    if (x.layer < 0)
        return for_each_row(x, x.end, true, s, [&](int c, const double* weight) {
            for (int k = 0; k < ends_[x.end].classes; ++k) use(c + k, weight[k]);
        });
    const auto& weight = forward(x, x.last_end - x.end, s);
    for (int c = 0; c < x.cells; ++c) use(c, weight[c] * s.table[x.cell + c]);
}

void LossTimes::receive(int e, State& s) const {
    const End& end = ends_[e];
    const Link& x = links_[end.link];
    double* now = s.scratch.data();
    std::fill_n(now, end.classes, 0.0);
    if (x.layer >= 0) {
        s.after.assign(s.table.begin() + x.cell, s.table.begin() + x.cell + x.cells);
        for (int o = x.last_end - 1; o > e; --o) {
            const Layer& layer = layers_[x.layer + o - x.end];
            const double* out = s.out.data() + ends_[o].message;
            const int* next = next_.data() + layer.next;
            s.next.assign(layer.steps, 0.0);
            for (int step = 0; step < layer.steps; ++step)
                for (int c = 0; c < ends_[o].classes; ++c)
                    s.next[step] += out[c] * s.after[*next++];
            s.after.swap(s.next);
        }
        const auto& before = forward(x, e - x.end, s);
        const int* next = next_.data() + layers_[x.layer + e - x.end].next;
        for (const double weight : before)
            for (int c = 0; c < end.classes; ++c) now[c] += weight * s.after[*next++];
    } else {
        for_each_row(x, e, false, s, [&](int, const double* weight) {
            for (int k = 0; k < end.classes; ++k) now[k] += weight[k];
        });
    }
    double* in = s.in.data() + end.message;
    bool is_news = false;
    if (atoms_[end.atom].can_stay) {
        // Most atoms without a flag are not lost, and what is new about their loss times does not
        // matter to the others. So the changes of the probabilities of the classes count.
        const double* out = s.out.data() + end.message;
        const double all = std::inner_product(now, now + end.classes, out, 0.0);
        double moved = 0;
        for (int c = 0; c < end.classes; ++c) moved += out[c] * std::abs(now[c] / all - in[c]);
        is_news = !(moved <= kLeastChange);  // also if it is not a number
    }
    const double scale = end.classes / std::reduce(now, now + end.classes);
    for (int c = 0; c < end.classes; ++c) {
        now[c] *= scale;
        is_news |=
            !atoms_[end.atom].can_stay && std::abs(now[c] - in[c]) - kLeastChange * in[c] > 0;
        in[c] = now[c];
    }
    mark(end.atom, s);
    s.is_unsent[end.atom] = 1;
    if (!is_news || ends_of(end.atom).size() == 1) return;
    s.later[end.atom / 64] |= uint64_t(1) << (end.atom % 64);
    s.earlier[end.atom / 64] |= uint64_t(1) << (end.atom % 64);
}

void LossTimes::propagate(State& s) const {
    auto pass_on = [&](int a, bool later) {
        send(a, s);
        for (int e : ends_of(a)) {
            const Link& x = links_[ends_[e].link];
            for (int o = later ? e + 1 : x.end, end = later ? x.last_end : e; o < end; ++o)
                receive(o, s);
        }
    };
    const int words = static_cast<int>(s.later.size());
    for (int pass = 0; pass < kMaxPasses; ++pass) {
        bool any = false;
        for (int w = 0; w < words; ++w)
            while (const uint64_t bits = s.later[w]) {
                s.later[w] &= bits - 1;
                pass_on(64 * w + std::countr_zero(bits), true);
                any = true;
            }
        for (int w = words - 1; w >= 0; --w)
            while (const uint64_t bits = s.earlier[w]) {
                const int top = 63 - std::countl_zero(bits);
                s.earlier[w] ^= uint64_t(1) << top;
                pass_on(64 * w + top, false);
                any = true;
            }
        if (!any) return;
    }
    std::ranges::fill(s.later, 0);
    std::ranges::fill(s.earlier, 0);
}

void LossTimes::add_up(State& s, size_t first) const {
    for (size_t i = first; i < s.changed.size();
         ++i) {  // the links of the changed atoms join the list
        const int part = s.changed[i];
        if (part >= atoms()) continue;
        send(part, s);
        for (int e : ends_of(part)) mark(atoms() + ends_[e].link, s);
    }
    for (const int part : std::span(s.changed).subspan(first)) {
        if (part < atoms()) continue;
        const Link& x = links_[part - atoms()];
        s.factor[part] = 0;
        for_each_cell(x, s, [&](int, double weight) { s.factor[part] += weight; });
    }
}

void LossTimes::quiet(const State& s, int part, double* quiet, double* sites) const {
    auto put = [&](int p, double covered) {
        const double rest = std::max(0.0, 1 - covered);
        quiet[p] = rest / (rest + covered * (1 + s.bias[p]));
    };
    if (part >= atoms()) {
        const Link& x = links_[part - atoms()];
        const char* covered = covered_.data() + x.covered;
        for (int p = first_place(part); p < end_place(part); ++p, covered += x.cells) {
            double sum = 0;
            for_each_cell(x, s, [&](int c, double weight) { sum += covered[c] ? weight : 0; });
            put(p, sum / s.factor[part]);
        }
        return;
    }
    const Atom& a = atoms_[part];
    double* weight = s.scratch.data();
    std::fill_n(weight, a.states, 1 / s.factor[part]);
    for (int e : ends_of(part)) {
        const double* in = s.in.data() + ends_[e].message;
        const int* kind = kinds_.data() + ends_[e].kind;
        for (int v = 0; v < a.states; ++v) weight[v] *= in[kind[v]];
    }
    for (int t = a.site; t < a.end_site; ++t) sites[t] = s.site[t] * weight[state_[t] - a.state];
    for (int p = first_place(part); p < end_place(part); ++p) {
        double sum = 0;
        for (int r = run_start_[p]; r < run_start_[p + 1]; ++r)
            for (int t = runs_[r].first; t < runs_[r].end; ++t) sum += sites[t];
        put(p, sum);
    }
}

void LossTimes::quiet(const State& s, std::vector<double>& out) const {
    out.assign(g_.n_cols, 1.0);
    for (int j : touched_) out[j] = 0;  // always covered, unless it has a place
    std::vector<double> now(places()), sites(prior_.size());
    for (int part = 0; part < parts(); ++part) quiet(s, part, now.data(), sites.data());
    for (int p = 0; p < places(); ++p) out[columns_[p]] = now[p];
}

double LossTimes::none(int place, int other, const double* sites) const {
    const Atom& a = atoms_[part_of_[place]];
    std::vector<double> left(sites + a.site, sites + a.end_site);
    for (int p : {place, other})
        for (int r = run_start_[p]; r < run_start_[p + 1]; ++r)
            std::fill(left.begin() + runs_[r].first - a.site, left.begin() + runs_[r].end - a.site,
                      0.0);
    return std::accumulate(left.begin(), left.end(), 0.0);
}

void LossTimes::quiet_together(const State& s, std::vector<double>& out) const {
    out.assign(g_.n_pairs, 1.0);
    std::vector<double> scratch(places()), sites(prior_.size());
    std::vector<char> covers;
    for (int i = 0; i < atoms(); ++i) {
        const Atom& a = atoms_[i];
        if (!a.can_stay || both_[a.epoch].empty()) continue;
        quiet(s, i, scratch.data(), sites.data());
        for (const auto& [pair, masks] : both_[a.epoch]) {
            covers.assign(a.end_site - a.site, 0);
            for (int side : {0, 1})
                for (int slot : sites_of(masks[side]))
                    covers[slot - g_.time_offsets[a.epoch]] |= 1 << side;
            double none = 0, no_first = 0, no_second = 0;
            for (int t = 0; t < std::ssize(covers); ++t) {
                const double p = sites[a.site + t];
                none += covers[t] ? 0 : p, no_first += covers[t] & 1 ? 0 : p,
                    no_second += covers[t] & 2 ? 0 : p;
            }
            if (none > 0) out[pair] *= none / (no_first * no_second);
        }
    }
}

double LossTimes::ratio(std::span<const int> places, std::span<const double> factors,
                        const double* sites, std::vector<double>& scratch) const {
    const Atom& a = atoms_[part_of_[places[0]]];
    scratch.assign(sites + a.site, sites + a.end_site);
    for (size_t i = 0; i < places.size(); ++i)
        for (int r = run_start_[places[i]]; r < run_start_[places[i] + 1]; ++r)
            for (int t = runs_[r].first; t < runs_[r].end; ++t) scratch[t - a.site] *= factors[i];
    return std::reduce(scratch.begin(), scratch.end());
}

}  // namespace feed::atom_loss
