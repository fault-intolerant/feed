// Which runs and searches the shots of the ensemble need, and when they are decided: the rules of cpp/ensemble.cpp
// for many shots that advance in rounds. ensemble.py calls these functions. In a round
//   ballots_runs      gives the next BP runs of each shot,
//   ballots_searches  takes their results and gives the lanes for OSD: failed runs to search, and hard decisions of
//                     converged runs to lower,
//   ballots_consume   takes the words found and uses the runs in their order, until the rules stop the shot.
// Whatever a round computes ahead of need, a shot uses the same runs and searches as on the CPU.

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <utility>
#include <vector>

namespace {

constexpr double kUnit = 1048576;  // COST_UNIT
constexpr int kLag = 8;  // runs that may start beyond those used if their patience depends on the votes; as on the CPU

struct Settings {  // by ensemble.py, in this order
    double gap, scatter;
    int64_t max_runs, chains, search_every, search_after, votes, agree_votes, lone_votes, votes_after_convergence, idle_runs,
        patience, long_patience;
};

struct Word {
    int64_t cost;
    uint64_t label, hash, address;
    int32_t length;
    int32_t of = 0;  // its class
};

struct Class {
    uint64_t label;
    int64_t votes, lowest;
    bool converged;  // whether a converged run has found it
};

struct Run {
    bool converged = false, searched = false;
    bool longer = false, guessed = false;  // its patience, and whether that was only a guess
    int32_t iterations = 0, residual = 0;
    int32_t row = -1;    // of its results in the BP stage
    int32_t found = -1;  // converged: its word in `lowered`; failed: the lane of its search in this round
};

/// A vector whose first N entries are in the object itself, so that a shot with few of them is in one piece of memory.
template <typename T, int N>
class Few {
public:
    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    T& operator[](size_t i) { return i < N ? first_[i] : rest_[i - N]; }
    const T& operator[](size_t i) const { return i < N ? first_[i] : rest_[i - N]; }
    void clear() {
        size_ = 0;
        if (!rest_.empty()) rest_.clear();
    }
    void push_back(const T& x) {
        if (size_ < N) first_[size_] = x;
        else rest_.push_back(x);
        ++size_;
    }
    void emplace_back() { push_back(T()); }
    T& back() { return (*this)[size_ - 1]; }
    void pop_back() {
        if (size_-- > N) rest_.pop_back();
    }
    /// Takes entry i out and puts the last one in its place.
    void take(size_t i) {
        (*this)[i] = back();
        pop_back();
    }
    struct Place {
        Few* of;
        size_t i;
        T& operator*() const { return (*of)[i]; }
        T* operator->() const { return &(*of)[i]; }
        Place& operator++() { return ++i, *this; }
        bool operator!=(const Place& other) const { return i != other.i; }
    };
    Place begin() const { return {const_cast<Few*>(this), 0}; }
    Place end() const { return {const_cast<Few*>(this), size_}; }

private:
    size_t size_ = 0;
    T first_[N];
    std::vector<T> rest_;
};

/// Where 64-bit values stand in a list that grows. The first ones take a line of the cache.
class Places {
public:
    Places() { clear(); }
    void clear() {
        std::fill(few_, few_ + 64, FREE);
        if (!many_.empty()) many_ = {};
        count_ = 0;
    }
    /// The place of x in a list of `size` values, value(0), value(1), ...; `size` if x is not there, but will be next.
    template <typename Value>
    int find(uint64_t x, int size, const Value& value) {
        x *= 0x9E3779B97F4A7C15ull;
        if (size < 40) {
            size_t i = x >> 58;
            for (; few_[i] != FREE; i = (i + 1) & 63)
                if (value(few_[i]) * 0x9E3779B97F4A7C15ull == x) return few_[i];
            few_[i] = (uint8_t)size;
            return size;
        }
        if (2 * size >= (int)many_.size()) {
            many_.assign(std::max<size_t>(128, 2 * many_.size()), -1);
            count_ = 0;
        }
        for (; count_ < size; ++count_) *slot(value(count_) * 0x9E3779B97F4A7C15ull, value) = count_;
        int32_t& at = *slot(x, value);
        if (at < 0) at = size, ++count_;
        return at;
    }

private:
    template <typename Value>
    int32_t* slot(uint64_t x, const Value& value) {
        const size_t mask = many_.size() - 1;
        size_t i = x >> 32 & mask;
        while (many_[i] >= 0 && value(many_[i]) * 0x9E3779B97F4A7C15ull != x) i = (i + 1) & mask;
        return &many_[i];
    }
    static constexpr uint8_t FREE = 255;
    alignas(64) uint8_t few_[64];
    std::vector<int32_t> many_;  // -1: free
    int count_ = 0;              // values in it
};

struct Shot {
    int used = 0, failed = 0, converged = 0, searches = 0, found = 0, lead = 0;  // lead: the class of the cheapest word
    int64_t iterations = 0, cheapest = 0, most = 0, votes = 0;  // most: of a class; votes: of all
    bool searching = false;
    int32_t flying = 0;         // so many of the last runs are without results
    Few<Run, 8> runs;           // those started
    Few<int32_t, 4> open;       // failed ones without a search, of those used
    Few<int32_t, 6> kept;       // those whose results are still in the BP stage
    Few<uint8_t, 8> scattered;  // by the number of runs used
    Few<Class, 2> classes;
    Few<Word, 4> words;         // distinct
    Places labels, hashes;      // of the classes, and of the words
    Few<std::pair<uint64_t, Word>, 3> lowered;  // hash of a hard decision, and its word after the descent
};

struct Found {  // the arrays of an OSDBatch, [lanes] and [lanes][keep], but one entry for each lane from `searches` on
    int64_t searches, keep;
    const int32_t* count;
    const int64_t* cost;
    const uint64_t* label;
    const int32_t* length;
    const uint64_t* hash;
    const uint64_t* address;
    int64_t place(int64_t lane, int j) const {
        return lane < searches ? lane * keep + j : searches * (keep - 1) + lane + j;
    }
    int64_t cost_of(int64_t lane, int j) const { return cost[place(lane, j)]; }
    Word word(int64_t lane, int j) const {
        const int64_t i = place(lane, j);
        return {cost[i], label[i], hash[i], address[i], length[i]};
    }
};

/// All that is kept of a shot whose runs so far have all converged, with the same hard decision.
struct Agreed {
    Word word;           // after the descent
    uint64_t hash;       // of the hard decision
    int64_t iterations;  // of all runs
    int64_t runs;
};

struct Ballots {
    // NEW: without results, and nothing in `shots` yet. SAME: only in `agreed`, and needs more runs. AGREED: the same, decided
    enum State : uint8_t { OPEN, NEW, SAME, AGREED };
    Settings set;
    std::vector<Shot> shots;
    std::vector<State> state;
    std::vector<Agreed> agreed;
    int64_t enough = 0;        // so many first runs with the same word decide a shot
    std::vector<uint8_t> scattered;  // Shot::scattered of a shot with that many of them
    int64_t first_needed = 0;  // runs that every shot starts with: those that decide it if nothing fails

    Ballots(int64_t count, const Settings& settings) : set(settings), shots(count), state(count, OPEN), agreed(count) {
        Shot s;
        open(s);
        const Found none{};
        s.lowered.push_back({0, {}});
        for (bool done = false; !done; ++enough) {
            s.runs.emplace_back();
            s.runs.back().converged = true, s.runs.back().found = 0;
            done = advance(s, none);
        }
        for (size_t k = 0; k < s.scattered.size(); ++k) scattered.push_back(s.scattered[k]);
        open(s);
        first_needed = std::max(needed(s), enough);
    }

    /// With the runs so far, without their rows.
    void open(Shot& s, const Agreed& a) const {
        open(s);
        if (a.runs == 0) return;
        s.lowered.push_back({a.hash, a.word});
        for (int64_t k = 0; k < a.runs; ++k) {
            s.runs.emplace_back();
            s.runs.back().converged = true, s.runs.back().found = 0;
        }
        s.runs[0].iterations = a.iterations;
        advance(s, Found{});
    }

    void open(Shot& s) const {
        s.used = s.failed = s.converged = s.searches = s.found = s.lead = 0;
        s.iterations = s.cheapest = s.most = s.votes = 0;
        s.searching = set.search_every > 0 && set.search_after == 0, s.flying = 0;
        s.runs.clear(), s.open.clear(), s.kept.clear(), s.scattered.clear(), s.lowered.clear();
        s.classes.clear(), s.words.clear(), s.labels.clear(), s.hashes.clear();
        s.scattered.push_back(0);
    }

    static size_t at_hand(const Shot& s) { return s.runs.size() - s.flying; }

    /// Whether the patience of run s.used was a guess which now turns out to be wrong. A run that converged with the shorter
    /// one is right with the longer one as well.
    bool guessed_wrong(const Shot& s) const {
        const Run& run = s.runs[s.used];
        const bool longer = run.guessed && s.scattered[s.used - kLag + 1];
        return run.guessed && run.longer != longer && !(run.converged && longer);
    }

    /// The results of the runs from `first` on are not needed.
    void forget(Shot& s, size_t first) {
        for (size_t k = 0; k < s.kept.size();)
            if (s.kept[k] >= (int32_t)first) release(s, s.kept[k]), s.kept.take(k);
            else ++k;
    }

    static void start(Shot& s, int32_t row) {
        s.kept.push_back((int32_t)s.runs.size());
        s.runs.emplace_back();
        s.runs.back().row = row;
    }

    /// The shot number shots[i] of a list; loads one of the next, as the shots are not in the cache.
    template <typename Index>
    Shot& next(int64_t i, int64_t count, const Index* list) {
        if (i + AHEAD < count && state[list[i + AHEAD]] == OPEN) {
            const char* const at = (const char*)&shots[list[i + AHEAD]];
            for (size_t k = 0; k < sizeof(Shot); k += 64) __builtin_prefetch(at + k, 1);
        }
        return shots[list[i]];
    }
    static constexpr int64_t AHEAD = 6;
    std::vector<int32_t> free_rows;
    std::vector<int32_t> read_rows;  // free after the searches of this round
    std::vector<uint8_t> dropped;  // rows whose results nobody needs, once they are there
    struct Job {
        int32_t shot, run;  // -1: of a shot that is SAME or AGREED
        int32_t row;
        bool lower;
    };
    std::vector<Job> jobs;  // the lanes of OSD in this round

    bool is_scattered(const Shot& s) const { return s.votes > 0 && s.most <= set.scatter * (double)s.votes; }

    /// Runs that the shot will certainly use, beyond those already used.
    int64_t needed(const Shot& s) const {
        const int64_t after = set.votes_after_convergence, least = std::min(set.lone_votes, set.votes);
        const int64_t fewest = after > 1 ? std::min(least, after) : least;
        int64_t missing = fewest;
        for (const Class& c : s.classes)
            missing = std::min(missing, (after > 1 && c.converged ? after : fewest) - c.votes);
        return missing <= 0 ? 1 : (missing - 1) / converged_votes() + 1;
    }

    /// Votes of a converged run.
    int64_t converged_votes() const {
        return set.votes_after_convergence > 1 ? 1 : std::max(set.agree_votes, set.lone_votes);
    }

    /// Takes the run that violates the fewest checks, the first of those, out of the failed ones without a search; or -1.
    static int next_search(const Shot& s, Few<int32_t, 4>& open) {
        if (open.empty()) return -1;
        const auto rank = [&](size_t i) { return std::pair(s.runs[open[i]].residual, open[i]); };
        size_t best = 0;
        for (size_t i = 1; i < open.size(); ++i)
            if (rank(i) < rank(best)) best = i;
        const int run = open[best];
        open.take(best);
        return run;
    }

    /// Lanes for all searches that the runs at hand lead to if nothing stops the shot before.
    void want_searches(int index) {
        Shot& s = shots[index];
        int used = s.used, failed = s.failed, converged = s.converged;
        bool searching = s.searching;
        const size_t first = jobs.size();
        Few<int32_t, 4> open = s.open;
        const auto want = [&] {
            const int run = next_search(s, open);
            if (run < 0) return;
            s.runs[run].found = (int32_t)jobs.size();
            jobs.push_back({index, run, s.runs[run].row, false});
        };
        while (used < (int)at_hand(s)) {
            const Run& run = s.runs[used++];
            converged += run.converged;
            if (!run.converged) open.push_back(used - 1);
            if (set.search_every == 0) continue;
            int waiting = run.converged ? 0 : 1;
            if (!searching) {
                if (used < set.search_after || converged > 0) continue;
                searching = true;
                waiting = used;
            }
            for (int k = 0; k < waiting; ++k)
                if (++failed % set.search_every == 0) want();
        }
        if (used == set.max_runs && s.words.empty() && converged == 0 && jobs.size() == first) want();
    }

    /// A word with this hash has `votes` more votes. word(): the word, asked for if it is new.
    template <typename Get>
    void add_word(Shot& s, uint64_t hash, int64_t votes, bool converged, const Get& word) const {
        const int at = s.hashes.find(hash, (int)s.words.size(), [&](int i) { return s.words[i].hash; });
        if (at == (int)s.words.size()) {
            s.words.push_back(word());
            Word& w = s.words[at];
            w.of = s.labels.find(w.label, (int)s.classes.size(), [&](int i) { return s.classes[i].label; });
            if (w.of == (int)s.classes.size()) s.classes.push_back({w.label, 0, w.cost, false});
            Class& c = s.classes[w.of];
            c.lowest = std::min(c.lowest, w.cost);
            const Class& lead = s.classes[s.lead];
            if (c.lowest < lead.lowest || (c.lowest == lead.lowest && w.of < s.lead)) s.lead = w.of;
            if (at == 0 || w.cost < s.cheapest) s.cheapest = w.cost, s.found = s.used;
        }
        if (votes == 0) return;
        Class& c = s.classes[s.words[at].of];
        c.votes += votes, c.converged |= converged;
        s.votes += votes, s.most = std::max(s.most, c.votes);
    }

    bool settled(const Shot& s) const {
        if (s.classes.empty()) return false;
        const Class* const lead = &s.classes[s.lead];
        const int64_t after = lead->converged ? set.votes_after_convergence : 0;
        if (lead->votes >= std::max(set.votes, after)) return true;
        if (s.classes.size() == 1) return lead->votes >= (after > 1 ? after : set.lone_votes);
        if (lead->votes < std::max(set.agree_votes, after)) return false;
        for (const Class& c : s.classes)
            if (&c != lead && (c.votes > 0 || (double)(c.lowest - lead->lowest) / kUnit < set.gap)) return false;
        return true;
    }

    template <typename Found>
    bool search(Shot& s, const Found& found) const {
        const int k = next_search(s, s.open);
        if (k < 0) return false;
        Run& run = s.runs[k];
        run.searched = true;
        ++s.searches;
        const int size = found.count[run.found];
        int cheapest = 0;
        for (int j = 1; j < size; ++j)
            if (found.cost_of(run.found, j) < found.cost_of(run.found, cheapest)) cheapest = j;
        for (int j = 0; j < size; ++j)
            add_word(s, found.word(run.found, j).hash, j == cheapest ? 1 : 0, false,
                     [&] { return found.word(run.found, j); });
        return true;
    }

    bool is_idle(const Shot& s) const {
        return set.idle_runs > 0 && !s.words.empty() &&
               s.used - s.found >= std::max<int64_t>(set.idle_runs, s.found);
    }

    /// Use the runs at hand, in order. Whether the shot is decided.
    template <typename Found>
    bool advance(Shot& s, const Found& found) const {
        bool stop = false;
        for (; !stop && s.used < (int)at_hand(s); s.scattered.push_back(is_scattered(s))) {
            if (is_idle(s)) return true;
            if (guessed_wrong(s)) return false;
            const Run& run = s.runs[s.used++];
            s.iterations += run.iterations;
            if (run.converged) {
                ++s.converged;
                const Word& word = s.lowered[run.found].second;
                add_word(s, word.hash, converged_votes(), true, [&] { return word; });
                stop = settled(s);
            } else {
                s.open.push_back(s.used - 1);
            }
            if (set.search_every == 0) continue;
            int waiting = run.converged ? 0 : 1;  // failed runs that now count for a search
            if (!s.searching) {
                if (s.used < set.search_after || s.converged > 0) continue;
                s.searching = true;
                waiting = s.used;
            }
            for (int k = 0; k < waiting && !stop; ++k)
                if (++s.failed % set.search_every == 0) stop = search(s, found) && settled(s);
        }
        if (!stop && s.used < set.max_runs) return is_idle(s);
        if (s.words.empty()) search(s, found);
        return true;
    }

    void release(Shot& s, int32_t run) {
        int32_t& row = s.runs[run].row;
        if (row < 0) return;
        if (run >= (int32_t)at_hand(s)) dropped[row] = true;  // BP is still at it
        else free_rows.push_back(row);
        row = -1;
    }
};

}  // namespace

extern "C" {
#pragma GCC visibility push(default)  // for native.py, which finds them by their names

Ballots* ballots_new(int64_t shots, const Settings* settings) {
    return new Ballots(shots, *settings);
}
void ballots_delete(Ballots* b) { delete b; }

/// The rows 0 .. rows - 1 of the BP stage may hold results. Only without shots at work.
void ballots_rows(Ballots* b, int64_t rows) {
    b->read_rows.clear(), b->free_rows.resize(rows), b->dropped.assign(rows, false);
    for (int64_t k = 0; k < rows; ++k) b->free_rows[k] = (int32_t)(rows - 1 - k);
}

/// Copies the rows of a table of bytes that are not all 0, without the columns outside the parts [part[2k], part[2k + 1]),
/// which ascend. Returns their number, or -1 if something is not 0 there; which: their numbers.
int64_t ballots_nonzero(int64_t rows, int64_t columns, int64_t stride, const uint8_t* table, int64_t parts,
                        const int64_t* part, uint8_t* copy, int64_t* which) {
    int64_t count = 0;
    for (int64_t i = 0; i < rows; ++i) {
        const uint8_t *const from = table + i * stride, *const end = from + columns;
        if (std::find_if(from, end, [](uint8_t x) { return x != 0; }) == end) continue;
        int64_t done = 0;
        uint8_t others = 0;
        for (int64_t k = 0; k <= parts; ++k) {
            const int64_t begin = k < parts ? part[2 * k] : columns;
            for (; done < begin; ++done) others |= from[done];
            if (k < parts) copy = std::copy(from + begin, from + part[2 * k + 1], copy), done = part[2 * k + 1];
        }
        if (others) return -1;
        which[count++] = i;
    }
    return count;
}

void ballots_begin(Ballots* b, int64_t count, const int64_t* shots) {
    for (int64_t i = 0; i < count; ++i) b->state[shots[i]] = Ballots::NEW;
}

/// The next runs of these shots: those they need, and up to `ahead` if that is more. At most `most` lanes, which the
/// arrays have room for. Returns their number. early: after ballots_searches and before ballots_consume of the round, runs
/// for the next one, `ahead` for every shot that may still need them, but at most `most` for all; their patience may be a
/// guess.
int64_t ballots_runs(Ballots* b, int64_t count, const int64_t* shots, int64_t early, int64_t ahead, int64_t most,
                     int32_t* shot, int32_t* run, int32_t* patience, int32_t* row) {
    const Settings& set = b->set;
    int64_t lanes = 0;
    most = std::min<int64_t>(most, b->free_rows.size());
    if (early) {
        int64_t open = 0;
        for (int64_t i = 0; i < count; ++i) open += b->state[shots[i]] == Ballots::OPEN;
        ahead = std::min(ahead, most / std::max<int64_t>(open, 1));
        if (ahead == 0) return 0;
    }
    const bool guess = early && set.long_patience > 0 && set.chains == 0;  // in a chain it would spoil the runs that follow
    for (int64_t i = 0; i < count; ++i) {
        const Ballots::State state = b->state[shots[i]];
        if (early && state != Ballots::OPEN) continue;
        const bool is_new = state == Ballots::NEW;
        Shot* const s = is_new || state == Ballots::SAME ? nullptr : &b->next(i, count, shots);
        const int64_t started = s ? s->runs.size() : is_new ? 0 : b->agreed[shots[i]].runs, used = s ? s->used : started;
        const int64_t needed = early ? 0 : s ? b->needed(*s) : is_new ? b->first_needed : b->enough - started;
        int64_t end = std::min(started + std::max(ahead, needed), set.max_runs);
        if (set.long_patience > 0) end = std::min<int64_t>(end, guess ? started + kLag : used + kLag);
        if (set.chains > 0) end = std::min(end, started + set.chains);  // each goes on from a run that is over
        end = std::min(end, started + most - lanes);
        for (int64_t r = started; r < end; ++r, ++lanes) {
            const int64_t at = r - kLag + 1;
            const bool known = at <= used;
            const bool longer = set.long_patience > 0 && at > 0 &&
                                (s ? s->scattered[known ? at : used] : b->scattered[known ? at : used]);
            shot[lanes] = (int32_t)shots[i], run[lanes] = (int32_t)r;
            patience[lanes] = (int32_t)(longer ? set.long_patience : set.patience);
            row[lanes] = b->free_rows.back();
            b->free_rows.pop_back();
            if (!s) continue;
            b->start(*s, row[lanes]);
            s->runs.back().longer = longer, s->runs.back().guessed = set.long_patience > 0 && !known;
        }
        if (early) s->flying = std::max<int64_t>(0, end - started);
    }
    return lanes;
}

/// The results of these runs, with the rows of ballots_runs. Lanes for OSD: shot, row of the BP results, and whether to lower the hard decision there.
/// The arrays have room for a lane per run at hand. Returns the number of lanes.
int64_t ballots_searches(Ballots* b, int64_t count, const int64_t* shots, int64_t lanes, const int32_t* shot,
                         const int32_t* run, const int32_t* iterations, const int32_t* residual, const uint64_t* hash,
                         const int32_t* row, int32_t* job_shot, int32_t* job_row, uint8_t* job_lower) {
    b->jobs.clear();
    decltype(b->jobs) lower;
    for (int64_t i = 0; i < lanes; ++i) {
        if (b->dropped[row[i]]) {
            b->dropped[row[i]] = false, b->free_rows.push_back(row[i]);
            continue;
        }
        const Ballots::State state = b->state[shot[i]];
        if (state == Ballots::NEW || state == Ballots::SAME) {  // all of its lanes, which are neighbours
            Agreed& a = b->agreed[shot[i]];
            if (state == Ballots::NEW) a.hash = hash[i], a.iterations = a.runs = 0;
            int64_t end = i + 1, same = 0, sum = 0;
            while (end < lanes && shot[end] == shot[i]) ++end;
            for (; a.runs + same < b->enough && i + same < end; ++same) {
                if (iterations[i + same] <= 0 || hash[i + same] != a.hash) break;
                sum += iterations[i + same];
            }
            if (a.runs + same == b->enough || i + same == end) {
                a.runs += same, a.iterations += sum;
                b->state[shot[i]] = a.runs == b->enough ? Ballots::AGREED : Ballots::SAME;
                if (state == Ballots::NEW) lower.push_back({shot[i], -1, row[i], true});
                b->read_rows.insert(b->read_rows.end(), row + i, row + end);
                i = end - 1;
                continue;
            }
            b->state[shot[i]] = Ballots::OPEN;
            Shot& s = b->shots[shot[i]];
            b->open(s, a);
            for (int64_t k = i; k < end; ++k) b->start(s, row[k]);
        }
        Shot& s = b->next(i, lanes, shot);
        Run& r = s.runs[run[i]];
        r.converged = iterations[i] > 0;
        r.iterations = std::abs(iterations[i]), r.residual = residual[i];
        if (!r.converged) continue;
        size_t k = 0;
        while (k < s.lowered.size() && s.lowered[k].first != hash[i]) ++k;
        r.found = (int32_t)k;
        if (k < s.lowered.size()) continue;
        s.lowered.push_back({hash[i], {}});
        lower.push_back({shot[i], run[i], r.row, true});
    }
    for (int64_t i = 0; i < count; ++i) {
        if (b->state[shots[i]] != Ballots::OPEN) continue;
        b->next(i, count, shots).flying = 0;
        b->want_searches((int)shots[i]);
    }
    b->jobs.insert(b->jobs.end(), lower.begin(), lower.end());  // last: the short ones fill the gaps at the end of a launch
    for (size_t k = 0; k < b->jobs.size(); ++k) {
        job_shot[k] = b->jobs[k].shot, job_row[k] = b->jobs[k].row, job_lower[k] = b->jobs[k].lower;
    }
    return (int64_t)b->jobs.size();
}

/// The words of these lanes. done: whether each shot is decided. Returns -1 if a lane has none.
int64_t ballots_consume(Ballots* b, int64_t count, const int64_t* shots, const Found* found, uint8_t* done) {
    b->free_rows.insert(b->free_rows.end(), b->read_rows.begin(), b->read_rows.end());
    b->read_rows.clear();
    for (size_t k = 0; k < b->jobs.size(); ++k) {
        if (found->count[k] == 0) return -1;
        const Ballots::Job& job = b->jobs[k];
        if (!job.lower) continue;
        if (job.run < 0) {
            b->agreed[job.shot].word = found->word(k, 0);
            continue;
        }
        Shot& s = b->shots[job.shot];
        s.lowered[s.runs[job.run].found].second = found->word(k, 0);
    }
    for (int64_t i = 0; i < count; ++i) {
        if (b->state[shots[i]] != Ballots::OPEN) {
            done[i] = b->state[shots[i]] == Ballots::AGREED;
            continue;
        }
        Shot& s = b->next(i, count, shots);
        done[i] = b->advance(s, *found);
        if (done[i]) {
            b->forget(s, 0);
            continue;
        }
        if (s.used < (int)b->at_hand(s)) {  // a wrong guess: once more from this run on
            b->forget(s, s.used);
            while ((int)s.runs.size() > s.used) s.runs.pop_back();
            s.flying = 0;
        }
        const bool never = b->set.search_after > 0 && !s.searching && s.converged > 0;  // will a run be searched
        for (size_t k = 0; k < s.kept.size();) {
            const Run& run = s.runs[s.kept[k]];
            const bool flying = s.kept[k] >= (int32_t)b->at_hand(s);
            if (!flying && (never || run.converged || run.searched)) b->release(s, s.kept[k]), s.kept.take(k);
            else ++k;
        }
    }
    return 0;
}

/// Of these shots: runs used, converged ones, searches, iterations, words.
void ballots_counts(Ballots* b, int64_t count, const int64_t* shots, int64_t* out) {
    for (int64_t i = 0; i < count; ++i) {
        const auto write = [&](std::initializer_list<int64_t> x) { std::copy(x.begin(), x.end(), out + 5 * i); };
        if (b->state[shots[i]] == Ballots::AGREED) {
            write({b->enough, b->enough, 0, b->agreed[shots[i]].iterations, 1});
            continue;
        }
        const Shot& s = b->next(i, count, shots);
        write({s.used, s.converged, s.searches, s.iterations, (int64_t)s.words.size()});
    }
}

/// Their words, one shot after the other.
void ballots_words(Ballots* b, int64_t count, const int64_t* shots, int64_t* start, int64_t* cost, uint64_t* label,
                   uint64_t* hash, uint64_t* address, int32_t* length) {
    int64_t k = 0;
    for (int64_t i = 0; i < count; ++i) {
        start[i] = k;
        const auto write = [&](const Word& w) {
            cost[k] = w.cost, label[k] = w.label, hash[k] = w.hash, address[k] = w.address, length[k] = w.length;
            ++k;
        };
        if (b->state[shots[i]] == Ballots::AGREED) write(b->agreed[shots[i]].word);
        else
            for (const Word& w : b->next(i, count, shots).words) write(w);
    }
    start[count] = k;
}

/// Their classes in the order in which they were found, one shot after the other. Returns how many there are; without
/// `label` nothing is written.
int64_t ballots_classes(Ballots* b, int64_t count, const int64_t* shots, int64_t* start, uint64_t* label, int64_t* votes) {
    int64_t k = 0;
    for (int64_t i = 0; i < count; ++i) {
        const auto write = [&](uint64_t x, int64_t v) {
            if (label) label[k] = x, votes[k] = v;
            ++k;
        };
        if (label) start[i] = k;
        if (b->state[shots[i]] == Ballots::AGREED) write(b->agreed[shots[i]].word.label, b->enough * b->converged_votes());
        else
            for (const Class& c : b->next(i, count, shots).classes) write(c.label, c.votes);
    }
    if (label) start[count] = k;
    return k;
}

/// The words of these shots, in the order of ballots_words and then those of `lowered`, have moved.
int64_t ballots_places(Ballots* b, int64_t count, const int64_t* shots, int64_t move, uint64_t* address, int32_t* length) {
    int64_t k = 0;
    const auto visit = [&](Word& w) {
        if (move) w.address = address[k];
        else if (address) address[k] = w.address, length[k] = w.length;
        ++k;
    };
    for (int64_t i = 0; i < count; ++i) {
        const Ballots::State state = b->state[shots[i]];
        if (state == Ballots::AGREED || state == Ballots::SAME) visit(b->agreed[shots[i]].word);
        if (state != Ballots::OPEN) continue;
        for (Word& w : b->shots[shots[i]].words) visit(w);
        for (auto& [hash, w] : b->shots[shots[i]].lowered) visit(w);
    }
    return k;
}

#pragma GCC visibility pop
}  // extern "C"
