#include "joint_search.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iterator>
#include <limits>
#include <stdexcept>

#include "difference.hpp"

namespace feed::atom_loss {
namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();
// The sum over a class goes on as long as its open changes near the difference to the best class
// have a total chance of more than kLeftOut, and more than the distance to this class / kMostGain.
// Mostly a sum gains less than twice this chance, but a lower minimum behind a barrier gives much
// more. If changes cost nothing there is no end, so a shot makes sums for at most kMostSums
// changes. The weights are then too low.
constexpr double kLeftOut = 0.1, kMostGain = 10;
constexpr int kMostSums = 500;
// Changes of the energy below this are rounding.
constexpr double kMinGain = 1e-6;
// Classes that one search gives, and words of each. They are chosen by the channel of the search
// and then compared by the joint energy.
constexpr int kSearchClasses = 8, kWordsPerClass = 10, kFreeClasses = 48;
// Every round of a recombination lowers the energy. Two or three are usual.
constexpr int kRecombineRounds = 20;

// The same words after more columns are flipped
void flip(Proposer::Found& found, std::span<const int> columns, std::span<const uint32_t> labels) {
    if (columns.empty()) return;
    for (auto& w : found.words) w.support = difference(w.support, columns);
    for (int j : columns)
        for (auto& c : found.classes) c.first ^= labels[j];
}

// classes: the best one first
void relative_to_best(std::vector<JointSearch::ClassScore>& classes) {
    for (const double best = classes[0].score; auto& c : classes) c.score -= best;
}

}  // namespace

JointSearch::JointSearch(Team& team, JointShot& shot, const SectorCode& first,
                         const SectorCode* second, const JointSearchSettings& settings,
                         RunSource* runs)
    : team_(team),
      runs_(runs),
      shot_(shot),
      codes_{&first, second},
      cfg_(settings),
      members_(team.size()) {
    team_.run(team_.size(), [&](int, int m) {
        members_[m] = std::make_unique<Member>(shot_);
        for (int s : {0, 1})
            if (codes_[s]) members_[m]->proposers[s] = std::make_unique<Proposer>(*codes_[s]);
    });
}

JointSearch::Classes JointSearch::classes_of(std::span<const int> word) const {
    Classes out{};
    for (int j : word) {
        if (j < shot_.split())
            out.first ^= codes_[0]->labels[j];
        else
            out.second ^= codes_[1]->labels[j - shot_.split()];
    }
    return out;
}

std::vector<int> JointSearch::part(std::span<const int> word, int sector) const {
    const auto split = std::ranges::lower_bound(word, shot_.split());
    return sector ? std::vector<int>(split, word.end()) : std::vector<int>(word.begin(), split);
}

std::vector<uint8_t> JointSearch::syndrome_after(const uint8_t* syndrome, int sector,
                                                 std::span<const int> flips) const {
    const auto& code = *codes_[sector];
    syndrome += sector ? shot_.split_checks() : 0;
    std::vector<uint8_t> out(syndrome, syndrome + code.num_checks);
    for (int j : flips)
        for (int r : code.columns[j]) out[r] ^= 1;
    return out;
}

std::vector<JointSearch::Answer> JointSearch::ask(int sector, std::vector<Channel> channels,
                                                  std::span<const Shot> shots) {
    const int n = static_cast<int>(channels.size());
    std::vector<Answer> out(n);
    std::vector<std::vector<uint8_t>> syndromes;  // after the flips
    std::vector<WeightedShot> searches;
    for (int i = 0; i < n; ++i) {
        out[i].weights = std::make_unique<Proposer::Weights>(channels[i].priors);
        out[i].flips = std::move(channels[i].flips);
        syndromes.push_back(
            syndrome_after(shots.empty() ? syndrome_ : shots[i].syndrome, sector, out[i].flips));
        searches.push_back(codes_[sector]->search(syndromes[i], out[i].weights->columns, repeat_,
                                                  shots.empty() ? next_run_ : 0));
        if (shots.empty()) next_run_ += codes_[sector]->most_runs;
    }
    const auto put = [&](int first, std::vector<Proposer::Found> found) {
        for (size_t i = 0; i < found.size(); ++i) out[first + i].found = std::move(found[i]);
    };
    if (runs_) {
        put(0, runs_->candidates(sector, searches));
        return out;
    }
    const int share =
        std::max(1, (n + team_.size() - 1) / team_.size());  // of each member, side by side
    team_.run((n + share - 1) / share, [&](int m, int k) {
        const int first = k * share;
        const auto mine = std::span(searches).subspan(first, std::min(share, n - first));
        put(first, members_[m]->proposers[sector]->search(mine));
    });
    return out;
}

std::vector<Proposer::Word> JointSearch::words_of(int member, int sector,
                                                  const Proposer::Weights& weights,
                                                  std::span<const int> flips,
                                                  std::span<const Proposer::Found> runs,
                                                  int classes, int per_class) {
    const uint32_t frame = codes_[sector]->label(flips);
    auto out = members_[member]->proposers[sector]->combine(weights, runs, classes, per_class,
                                                            cfg_.window);
    for (auto& w : out) {
        w.label ^= frame;
        w.support = difference(w.support, flips);
        for (int& j : w.support) j += sector ? shot_.split() : 0;
    }
    return out;
}

// The best word of each class of the first sector. The classes are those of a clear shot, or empty.
std::pair<JointSearch::Words, std::vector<JointSearch::ClassScore>> JointSearch::search_first(
    const Shot& shot, Answer now, bool ready) {
    std::vector<Proposer::Found> found;  // for the channel with these columns flipped
    std::vector<int> flips;
    std::vector<Proposer::Word> words;
    std::vector<ClassScore> classes;
    for (;;) {
        ++searches_;
        const uint32_t frame = codes_[0]->label(now.flips);
        for (const auto& [label, votes] : now.found.classes)
            votes_[label ^ frame] += votes, all_votes_ += votes;
        // The inference went on, so other columns can be flipped now.
        const auto changed = difference(flips, now.flips);
        for (auto& f : found) flip(f, changed, codes_[0]->labels);
        flips = std::move(now.flips);
        found.push_back(std::move(now.found));
        words = words_of(0, 0, *now.weights, flips, found, kFreeClasses, 1);
        // A repeat belongs to a shot that is not clear.
        if (!repeat_ &&
            ends(searches_, words.size() > 1 ? words[1].cost - words[0].cost : kInfinity,
                 words[0].label))
            for (const auto& w : std::span(words).first(std::min<size_t>(2, words.size())))
                classes.push_back({w.label, words[0].cost - w.cost});
        if (!classes.empty()) break;
        if (!std::exchange(ready, true)) shot_.prepare(shot.syndrome, shot.flags), shot_.infer();
        if (searches_ == cfg_.first_searches) break;
        shot_.infer();
        now = std::move(ask(0, {shot_.free_channel(0)})[0]);
    }
    Words out;
    for (auto& w : words) out.push_back(std::move(w.support));
    return {std::move(out), std::move(classes)};
}

bool JointSearch::ends(int searches, double lead, uint32_t first) const {
    const auto it = votes_.find(first);
    const int64_t votes = it == votes_.end() ? 1 : std::max<int64_t>(1, it->second);
    const double share = double(votes) / std::max<int64_t>(1, all_votes_);
    return std::min(lead, cfg_.lead) * searches >= cfg_.lead * (1 - std::log(share));
}

// Forgets all minima. The next ones belong to the prepared shot.
void JointSearch::start_minima() {
    lowest_ = kInfinity;
    valleys_.clear();
    minima_.clear();
    offered_.clear();
    known_.clear();
    centres_.clear();
    for (auto& f : fixed_) f.clear();
    shot_.prepare_energy();
    for (auto& m : members_) m->valleys.start(), m->compared.clear();
}

// Lowers the words that are at most `window` above the lowest one. Every new minimum counts for its
// class of the first sector, and the lowest one of every pair of classes is kept.
void JointSearch::offer(const std::vector<Candidate>& list, double window) {
    for (const auto& c : list) lowest_ = std::min(lowest_, c.energy);
    std::vector<const Candidate*> chosen;
    for (const auto& c : list)
        if (c.energy <= lowest_ + window && offered_.insert(support_hash(c.word)))
            chosen.push_back(&c);
    std::vector<Valley> found(chosen.size());
    team_.run(static_cast<int>(chosen.size()), [&](int m, int i) {
        const auto& [word, energy] = *chosen[i];
        found[i] = valleys(m).minimize(word);
        // The descent knows the gains of pairs only from the flags, so it can end higher.
        if (energy < found[i].energy) found[i] = {energy, word};
    });
    for (const auto& v : found)
        if (known_.insert(support_hash(v.word)))
            minima_[classes_of(v.word).first].found.push_back(v), keep(v);
}

void JointSearch::keep(const Valley& v) {
    lowest_ = std::min(lowest_, v.energy);
    const auto [it, added] = valleys_.try_emplace(classes_of(v.word), v);
    if (!added && v.energy < it->second.energy) it->second = v;
}

void JointSearch::offer(const std::vector<std::vector<Candidate>>& lists) {
    std::vector<Candidate> all;
    for (const auto& list : lists) all.insert(all.end(), list.begin(), list.end());
    offer(all);
}

// The lowest word of every class that the runs give, together with the known words of the other
// sector
std::vector<std::vector<JointSearch::Candidate>> JointSearch::complete(
    int sector, const std::vector<Answer>& answers, const Words& others) {
    std::vector<std::vector<Candidate>> lowest(answers.size());
    team_.run(static_cast<int>(answers.size()), [&](int m, int i) {
        const Answer& a = answers[i];
        std::map<uint32_t, size_t> at;
        for (auto& p : words_of(m, sector, *a.weights, a.flips, {&a.found, 1}, kSearchClasses,
                                kWordsPerClass)) {
            Candidate c;
            const auto &first = sector ? others[i] : p.support,
                       &second = sector ? p.support : others[i];
            c.word = first;
            c.word.insert(c.word.end(), second.begin(), second.end());
            c.energy = valleys(m).energy(c.word);
            const auto [it, added] = at.try_emplace(p.label, lowest[i].size());
            if (added)
                lowest[i].push_back(std::move(c));
            else if (auto& old = lowest[i][it->second]; c.energy < old.energy)
                old = std::move(c);
        }
    });
    return lowest;
}

JointSearch::Words JointSearch::search(const Words& words, int sector) {
    const int n = static_cast<int>(words.size());
    std::vector<Channel> channels(n);
    team_.run(n, [&](int m, int i) { valleys(m).known_channel(words[i], sector, channels[i]); });
    const auto lowest = complete(sector, ask(sector, std::move(channels)), words);
    Words found;
    FlatHashSet seen(64);
    for (const auto& list : lowest)
        for (const auto& c : list)
            if (auto w = part(c.word, sector);
                c.energy <= lowest_ + cfg_.window && seen.insert(support_hash(w)))
                found.push_back(std::move(w));
    offer(lowest);
    return found;
}

// New words of one sector after the other near the lowest minima, once for every minimum. The
// second one starts from the lowest word that the first one gave.
void JointSearch::search_near_minima() {
    auto at = lowest_rivals();
    std::erase_if(at, [&](const Valley& v) { return !centres_.insert(support_hash(v.word)); });
    if (at.empty()) return;
    const int n = static_cast<int>(at.size());
    for (int sector : {0, 1}) {
        std::vector<Channel> channels(n);
        Words others(n);
        team_.run(n, [&](int m, int i) {
            valleys(m).near_channel(at[i].word, sector, channels[i]);
            others[i] = part(at[i].word, 1 - sector);
        });
        const auto lowest = complete(sector, ask(sector, std::move(channels)), others);
        offer(lowest);
        for (int i = 0; i < n; ++i)
            for (const auto& c : lowest[i])
                if (c.energy < at[i].energy) at[i] = {c.energy, c.word};
    }
}

// The lowest minima take the connected parts of their differences to all minima that lower the
// energy, the best one first, until no part does.
void JointSearch::recombine() {
    std::vector<std::pair<const Valley*, uint64_t>> all;
    for (const auto& [label, c] : minima_)
        for (const auto& v : c.found) all.push_back({&v, support_hash(v.word)});
    auto at = lowest_rivals();
    team_.run(static_cast<int>(at.size()), [&](int m, int i) {
        Valley& now = at[i];
        FlatHashSet& compared = members_[m]->compared;
        for (int round = 0; round < kRecombineRounds; ++round) {
            const uint64_t here = splitmix64(support_hash(now.word));
            std::vector<Candidate> better;  // the parts, with the energies that they alone lead to
            FlatHashSet seen(1024);
            std::vector<int> whole;
            for (const auto& [v, hash] : all) {
                if (uint32_t none; compared.find(here + hash, &none)) continue;
                difference(now.word, v->word, whole);
                const auto& parts = members_[m]->split(whole);
                if (parts.size() < 2) continue;  // leads to v itself
                for (size_t k = 0; k < parts.size(); ++k) {
                    const auto p = parts[k];
                    if (!seen.insert(support_hash(p))) continue;
                    const double e = valleys(m).energy(difference(now.word, p));
                    if (e < now.energy - kMinGain) better.push_back({{p.begin(), p.end()}, e});
                }
            }
            if (better.empty()) {
                for (const auto& [v, hash] : all) compared.insert(here + hash);
                break;
            }
            std::ranges::stable_sort(better, {}, &Candidate::energy);
            for (const auto& c : better) {
                auto next = difference(now.word, c.word);
                if (const double e = valleys(m).energy(next); e < now.energy - kMinGain)
                    now = {e, std::move(next)};
            }
            if (const Valley& end = valleys(m).minimize(now.word); end.energy < now.energy)
                now = end;
        }
    });
    std::vector<Candidate> found;
    for (auto& v : at) found.push_back({std::move(v.word), v.energy});
    offer(found);
}

// Words of the first sector with the best word of the second one.
void JointSearch::pair_up(const Words& own) {
    std::vector<int> other;
    if (codes_[1]) other = part(ranked().at(0)->word, 1);
    std::vector<Candidate> list(own.size());
    team_.run(static_cast<int>(own.size()), [&](int m, int i) {
        list[i].word = own[i];
        list[i].word.insert(list[i].word.end(), other.begin(), other.end());
        list[i].energy = valleys(m).energy(list[i].word);
    });
    offer(list);
}

std::vector<const JointValleys::Valley*> JointSearch::ranked() const {
    std::vector<const Valley*> out;
    for (const auto& [classes, v] : valleys_) out.push_back(&v);
    std::ranges::stable_sort(out, {}, &Valley::energy);
    return out;
}

// The lowest words of the sector `known` that were not held fixed before. In the first sector they
// belong to different classes.
JointSearch::Words JointSearch::next_beam(int known) {
    Words words;
    std::vector<uint32_t> classes;
    for (const Valley* v : ranked()) {
        if (std::ssize(words) == cfg_.beam || v->energy > lowest_ + cfg_.window) break;
        auto w = part(v->word, known);
        const uint32_t label = classes_of(w).first;
        if (!known && std::ranges::find(classes, label) != classes.end()) continue;
        if (!fixed_[known].insert(support_hash(w))) continue;
        classes.push_back(label);
        words.push_back(std::move(w));
    }
    return words;
}

// The lowest minima of `beam` classes of the first sector
std::vector<JointSearch::Valley> JointSearch::lowest_rivals() const {
    std::vector<Valley> out;
    std::vector<uint32_t> classes;
    for (const Valley* v : ranked()) {
        const uint32_t label = classes_of(v->word).first;
        if (std::ssize(out) == cfg_.beam || std::ranges::find(classes, label) != classes.end())
            continue;
        classes.push_back(label);
        out.push_back(*v);
    }
    return out;
}

// More words of the second sector, of other classes. They do not depend on the words of the first
// sector that were found so far.
void JointSearch::add_free_words(Words& beam) {
    std::vector<uint32_t> classes;
    for (const auto& w : beam) classes.push_back(classes_of(w).second);
    int left = cfg_.free_words;
    const Answer answer = std::move(ask(1, {shot_.free_channel(1)})[0]);
    for (auto& p :
         words_of(0, 1, *answer.weights, answer.flips, {&answer.found, 1}, kFreeClasses, 1)) {
        if (!left) break;
        if (std::ranges::find(classes, p.label) != classes.end()) continue;
        classes.push_back(p.label);
        fixed_[1].insert(support_hash(p.support));
        beam.push_back(std::move(p.support));
        --left;
    }
}

std::pair<double, std::vector<int>> JointSearch::Minima::open(const Links& links,
                                                              std::span<const char> marked) const {
    std::vector<int> list;
    double sum = 0;
    for (int i = 0; i < std::ssize(changes); ++i) {
        const Change& x = changes[i];
        auto is_marked = [&](int j) { return marked[links.num_checks + j]; };
        if (!x.open || (std::ranges::none_of(x.checks, [&](int r) { return marked[r]; }) &&
                        std::ranges::none_of(x.columns, is_marked)))
            continue;
        list.push_back(i);
        sum += x.chance;
    }
    std::ranges::stable_sort(list, std::greater<>{}, [&](int i) { return changes[i].chance; });
    size_t n = 0;
    for (double left = sum; n < list.size() && left > 0.5 * sum; ++n)
        left -= changes[list[n]].chance;
    list.resize(n);
    return {sum, std::move(list)};
}

// The sum over the words around the minima of a class. A word is the lowest one and a set of
// connected changes that do not touch each other. The energies of the changes are added. The
// changes are moves, the parts of the differences to the other minima, and connected sums of these
// changes and moves. A call makes such sums for the open changes that Minima::open gives. This also
// finds lower minima behind a barrier.
void JointSearch::sum_up(int member, Minima& c, std::span<const char> marked) {
    if (c.used == c.found.size() && marked.empty()) return;
    JointValleys& v = valleys(member);
    const auto& moves = shot_.moves();
    const Links& links = shot_.links();
    std::vector<char> near(links.size());
    // If this change leads to a lower minimum. Then all start again from there.
    auto is_lower = [&](std::span<const int> columns, double& energy) {
        const Valley& best = c.found[0];
        // The changes are not always exact, see JointValleys::minimize.
        Valley low{0, difference(best.word, columns)};
        low.energy = v.energy(low.word);
        energy = low.energy - best.energy;
        if (const Valley& end = v.minimize(low.word); end.energy < low.energy) low = end;
        if (low.energy >= best.energy - JointValleys::kMinChange) return false;
        c.found.push_back(std::move(low));
        return true;
    };
    auto add = [&](std::vector<int> columns, double energy) {
        if (energy < -JointValleys::kMinChange && is_lower(columns, energy)) return false;
        if (energy >= JointValleys::kSumWindow) return true;
        std::vector<int> checks;
        int last = -1;  // source
        for (int j : columns) {
            checks.insert(checks.end(), links.checks[j].begin(), links.checks[j].end());
            if (const auto sources = links.sources[j]; !sources.empty())
                last = std::max(last, sources.back());
        }
        std::ranges::sort(checks);
        checks.erase(std::unique(checks.begin(), checks.end()), checks.end());
        last = last < 0 ? checks.back() : links.num_checks + last;
        c.changes.push_back({energy, std::move(columns), std::move(checks), last});
        return true;
    };
    auto start = [&] {
        std::ranges::stable_sort(c.found, {}, &Valley::energy);
        c.changes.clear();
        c.seen.clear();
        c.seen.insert(0);
        c.used = 1;
    };
    auto add_steps = [&] {
        auto steps = v.steps(c.found[0].word);
        // All steps take long. So the lower ones that do not touch each other are made at once, the
        // lowest first.
        std::vector<int> down;
        std::ranges::stable_sort(steps, {}, &JointValleys::Step::change);
        for (const auto [move, energy] : steps) {
            if (energy >= -JointValleys::kMinChange) break;
            const auto both = difference(down, moves[move]);
            if (members_[member]->split(both).size() > members_[member]->split(down).size())
                down = both;
        }
        if (double energy; !down.empty() && is_lower(down, energy)) return false;
        for (const auto [move, energy] : steps) {
            if (!c.seen.insert(shot_.move_hash(move))) continue;
            if (!add({moves[move].begin(), moves[move].end()}, energy)) return false;
        }
        return true;
    };
    auto add_minima = [&] {
        while (c.used < c.found.size()) {
            const Valley& best = c.found[0];
            const Valley& other = c.found[c.used++];
            if (other.energy < best.energy) return false;
            const auto whole = difference(other.word, best.word);
            const auto& parts = members_[member]->split(whole);
            size_t n = parts.size();
            for (size_t k = 0; k < parts.size(); ++k)
                if (classes_of(parts[k]).first) n = 1;
            for (size_t k = 0; k < n; ++k) {
                const auto p = n == 1 ? std::span(whole) : parts[k];
                if (!c.seen.insert(support_hash(p))) continue;
                const double energy = n == 1 ? other.energy : v.energy(difference(best.word, p));
                if (!add({p.begin(), p.end()}, energy - best.energy)) return false;
            }
        }
        return true;
    };
    auto add_sums = [&] {
        for (int i : c.open(links, marked).second) {
            c.changes[i].open = false;
            const Change now = c.changes[i];
            const uint64_t hash = support_hash(now.columns);
            const JointValleys::Around around{near, hash, c.seen};
            for (int j : now.columns) links.mark(j, near);
            const auto steps = v.steps(difference(c.found[0].word, now.columns),
                                       JointValleys::kSumWindow - now.energy, &around);
            for (int j : now.columns) links.mark(j, near, 0);
            for (const auto [move, energy] : steps) {
                auto columns = difference(now.columns, moves[move]);
                c.seen.insert(hash ^ shot_.move_hash(move));
                if (members_[member]->split(columns).size() > 1) continue;
                if (!add(std::move(columns), now.energy + energy)) return false;
            }
        }
        return true;
    };
    bool done = c.used && add_minima() && (marked.empty() || add_sums());
    while (!done) {
        start();
        done = add_minima() && add_steps();
    }
    c.score = members_[member]->sum_of_sets(c.changes) - c.found[0].energy;
}

std::vector<JointSearch::ClassScore> JointSearch::scores() {
    std::vector<std::pair<uint32_t, Minima*>> all;
    for (auto& [label, c] : minima_) all.push_back({label, &c});
    if (all.empty()) throw std::runtime_error("no word is possible with these flags");
    std::vector<Minima*> wanted;
    for (auto& [label, c] : all) wanted.push_back(c);
    const Links& links = shot_.links();
    std::vector<char> marked;
    while (!wanted.empty()) {
        team_.run(static_cast<int>(wanted.size()),
                  [&](int m, int i) { sum_up(m, *wanted[i], marked); });
        std::ranges::stable_sort(all, std::greater<>{},
                                 [](const auto& x) { return x.second->score; });
        // A change far from the difference of two classes is in both sums, or missing in both. So
        // only the open changes near it count, and the same ones for all classes that get sums. The
        // likely classes come first.
        Minima* best = all[0].second;
        marked.assign(links.size(), 0);
        wanted.assign(1, best);
        int spent = sums_;
        for (auto& [label, c] : all) {
            if (c == best) continue;
            std::vector<char> near(links.size());
            for (int j : difference(c->found[0].word, best->found[0].word)) links.mark(j, near);
            if (c->open(links, near).first <=
                std::max(kLeftOut, (best->score - c->score) / kMostGain))
                continue;
            for (size_t r = 0; r < near.size(); ++r) near[r] |= marked[r];
            wanted.push_back(c);
            size_t n = sums_;
            for (const Minima* x : wanted) n += x->open(links, near).second.size();
            if (n > kMostSums) {
                wanted.pop_back();
                spent = kMostSums;
                break;
            }
            spent = static_cast<int>(n);
            marked = std::move(near);
        }
        sums_ = spent;
        if (wanted.size() == 1) break;
    }
    std::vector<ClassScore> out;
    for (const auto& [label, c] : all) {
        out.push_back({label, c->score});
        for (const auto& v : c->found) keep(v);
    }
    std::ranges::stable_sort(out, std::greater<>{}, &ClassScore::score);
    return out;
}

std::vector<JointSearch::Answer> JointSearch::begin(std::span<const Shot> shots, int repeat) {
    repeat_ = repeat;
    // The first search is enough for most shots, so the others repeat their inference, and it is
    // not kept.
    const bool alone = shots.size() == 1;
    std::vector<Channel> channels;
    for (const Shot& s : shots) {
        shot_.prepare(s.syndrome, s.flags);
        shot_.infer(alone);
        channels.push_back(shot_.free_channel(0));
    }
    return ask(0, std::move(channels), shots);
}

JointSearch::Result JointSearch::finish(const Shot& shot, Answer first, bool at_once) {
    repeat_ = 0;
    Result out{classes(shot, std::move(first), at_once), checks_, sums_};
    if (checks_ && cfg_.repeats > 1) {
        std::map<uint32_t, double> largest;
        for (const auto& [label, score] : out.classes) largest[label] = score;
        for (int r = 1; r < cfg_.repeats; ++r) {
            auto again = std::move(begin({&shot, 1}, r)[0]);
            for (const auto& [label, score] : classes(shot, std::move(again), true)) {
                const auto [it, added] = largest.try_emplace(label, score);
                if (!added) it->second = std::max(it->second, score);
            }
            out.checks += checks_;
            out.sums = std::max(out.sums, sums_);
        }
        out.classes.clear();
        for (const auto& [label, score] : largest) out.classes.push_back({label, score});
        std::ranges::stable_sort(out.classes, std::greater<>{}, &ClassScore::score);
    }
    relative_to_best(out.classes);
    return out;
}

JointSearch::Result JointSearch::compare(const Shot& shot, const SparseLines& words) {
    syndrome_ = shot.syndrome;
    sums_ = 0;
    shot_.prepare(shot.syndrome, shot.flags);
    start_minima();
    std::vector<Candidate> list(words.size());
    team_.run(words.size(), [&](int m, int i) {
        list[i] = {{words[i].begin(), words[i].end()}, valleys(m).energy(words[i])};
    });
    std::erase_if(list, [](const Candidate& c) { return !std::isfinite(c.energy); });
    if (list.empty()) throw std::invalid_argument("no candidate is possible with these loss flags");
    offer(list, kInfinity);
    recombine();
    checks_ = 1;
    auto found = scores();
    relative_to_best(found);
    return {std::move(found), checks_, sums_};
}

std::vector<JointSearch::ClassScore> JointSearch::classes(const Shot& shot, Answer first,
                                                          bool ready) {
    syndrome_ = shot.syndrome;
    searches_ = checks_ = sums_ = 0;
    next_run_ = codes_[0]->most_runs;
    votes_.clear();
    all_votes_ = 0;
    auto [own, out] = search_first(shot, std::move(first), ready);
    if (!out.empty()) return out;
    start_minima();
    if (!codes_[1]) {
        pair_up(own);
        checks_ = 1;
        return scores();
    }
    Words beam{own[0]};
    fixed_[0].insert(support_hash(own[0]));
    for (int sweep = 0; sweep < cfg_.sweeps; ++sweep) {
        const double before = lowest_;
        search(beam, 1);
        if (!sweep) pair_up(own);
        beam = next_beam(1);
        if (!sweep && cfg_.free_words) add_free_words(beam);
        pair_up(search(beam, 0));
        search_near_minima();
        recombine();
        out = scores();
        ++checks_;
        const double lead = out.size() > 1 ? out[0].score - out[1].score : kInfinity;
        beam = next_beam(0);
        if (lowest_ <= before - kMinGain) continue;
        if (beam.empty() || ends(searches_ + 2 * checks_, lead, out[0].label)) break;
    }
    return out;
}

}  // namespace feed::atom_loss
