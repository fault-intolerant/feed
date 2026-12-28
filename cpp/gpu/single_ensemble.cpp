// The schedule of a single shot of the ensemble, see single_ensemble.py. The rules are those of ballots.hpp.
//
// Runs go in groups: a kernel does their BP, a second one their searches, with a block for each run that is on the GPU
// from the start and begins once the run ends. Many runs start ahead of need, as the GPU has room for them, but they
// are used in their order, so the decision is that of the rounds in ensemble.py. The second group starts early if the
// first runs fail, and from the third on a group has more runs, which its blocks take one after the other. No API call
// waits for the GPU: the kernels write page-locked memory, which is polled. The two kernels of a group stay on the GPU
// for many groups and wait there for the next one, of this shot or of a later one (kernels/rounds.cu).

#include <atomic>
#include <chrono>
#include <cstring>

#include "ballots.hpp"
#include "single_bell.hpp"
#include "single_estimate.hpp"
#include "single_lower.hpp"

extern "C" {

enum { kReport = 8, kRunsBits = 6 };  // as in kernels/single_bp.cu; kReport: words of the report of a run

// The layout of these is repeated in single_ensemble.py.
struct Group {  // memory for some runs
    // Of streams, always the same. So a kernel of a group starts only when all blocks of the one before are gone, also
    // those that got onto the GPU after the first one had left: they share `here`, `relay`, `mail_here` and `scratch`.
    int64_t pair;
    uint8_t *bp_args, *osd_args, *follow_args;  // the last two: for each pair of streams, `osd_bytes` or `follow_bytes`
    // page-locked, [lanes]
    int32_t *run, *order, *from;             // order: one more, whether no failed run of the shot is searched
    uint32_t* from_number;
    const uint64_t* report;  // [lanes][kReport], with the number of the round above each word, like `hard`
    int32_t* status;
    const int32_t* count;
    const int64_t* cost;    // [lanes][keep], as those that follow
    const uint64_t* label;
    const int32_t* length;
    const uint64_t* hash;
    const uint8_t* support;  // [lanes][keep][capacity] of support_bytes
    Bell *bp_bell, *osd_bell;
    // With minus this number the kernel says that it leaves; 0: it is not on the GPU, negative: it was told to leave.
    int64_t bp_leaves, osd_leaves;
    int64_t serial, number;           // of the last round; the kernels compute the number from the serial one
    int64_t launch;                   // of the kernel for BP
    int64_t lanes;                    // with a run of the last round, 0: free
    uint32_t* here;                   // [step] page-locked: the last launch whose block of BP is on the GPU
    int64_t osd_due;                  // whether the kernel for the searches is still to be launched
    // of what BP reads as it starts: `order` at that time, and the syndromes. whole: null if it is the other one
    int32_t* first_order;
    uint32_t* size;                   // runs, and the number of the round above kRunsBits
    const uint64_t* hard;             // [lanes][hard_words] page-locked, the words of converged runs
    const uint32_t* letter;           // [mail_words] `first_order` to `whole`, which go to `mail` in one piece
    uint64_t* mail;                   // page-locked, with the number of the round above each word
    uint8_t *syndrome, *whole;
};

// Streams share the queues of the GPU, eight by default, in the order in which they were made. A launch behind a kernel
// that waits would wait as well, so there are no more streams than queues, with the one of the estimator.
constexpr int kPairs = 3;

struct EnsembleSettings {
    Launch launch;
    Query query;
    void *bp, *osd;
    int64_t bp_threads, osd_threads, groups, lanes, first_lanes, step, searchers;  // blocks of BP: step
    int64_t bp_shared, osd_shared;           // bytes of shared memory that a launch has to ask for
    double processors, bp_share, osd_share;  // of a processor, by a block
    int64_t checks, reduced, max_runs, max_iterations;     // reduced: entries of the syndrome for BP
    int64_t keep, capacity, support_bytes;
    // the syndromes for BP as sums of checks, and those that must vanish; kept_start: null if they are the syndrome
    const int32_t *kept_start, *kept, *vanish_start, *vanish;
    int64_t vanishing;
    uint8_t *syndrome, *whole;  // [reduced] and [checks]
    // places in the arguments
    int64_t at_bp_serial, at_bp_launch, at_follow_serial, osd_bytes, follow_bytes;
    void* stream[2 * kPairs];   // for the BP and the searches of a group each
    Group* group;               // [groups]
    Ballots* ballots;           // with one shot
    Moves moves;
    int64_t hard_words, mail_words;  // hard: of 32 columns
    // the words by run, [max_runs][keep]
    int32_t* count;
    int64_t* cost;
    uint64_t* label;
    int32_t* length;
    uint64_t* hash;
    uint8_t* support;
    EstimatorSettings* estimator;
    int64_t early;              // failed runs of the first group, before any that converges, that start the second one
    int64_t ahead, growth;      // runs to start ahead of those used: at least `ahead`, and this many times those used
    int64_t prepare;            // whether kernels are launched before there is work for them
    int64_t serial, next;
    // of the last shot
    int64_t started, others, restarts, launches, schedule_ns;  // schedule_ns: until the estimator starts.
    // others: runs started with the other patience as well
    int64_t error;  // of the driver, if kFailed
};

struct Decision {
    uint64_t label;
    int64_t explored, runs, converged, searches, iterations, words, lanes;
    int64_t word, valley;  // where the correction is, see Estimate; or word is the place in the arrays by run
    int64_t run, row;      // with kMoreRoom: a run whose search exceeds a capacity, and the row of its BP results
    int64_t keys;
};

enum { kDecided = 0, kNoError = 1, kMoreRoom = 4, kEmpty = 5, kLate = 6 };  // besides kGivenBack and kFailed
enum { kLongWord = 1 << 20 };                        // besides the status of a search
constexpr int kMostLanes = 32;  // of a group
constexpr std::chrono::seconds kLongest(10);         // for a shot, then kLate; most take less than 50 ms

}  // extern "C"

namespace {

struct ByRun {  // for the rules: the words of the searched runs
    const EnsembleSettings& s;
    const int32_t* count;
    int64_t cost_of(int64_t run, int j) const { return s.cost[run * s.keep + j]; }
    Word word(int64_t run, int j) const {
        const int64_t i = run * s.keep + j;
        return {s.cost[i], s.label[i], s.hash[i], (uint64_t)i, s.length[i]};
    }
};

struct Report {
    int32_t iterations, residual;  // iterations: negative if not converged
    uint64_t hash;
    int32_t before, stalled, cancelled;
};

/// The words that have the number of the round above them: false if one is not there yet.
bool read(const uint64_t* from, int64_t count, uint32_t number, uint32_t* to) {
    uint64_t missing = 0;
    for (int64_t i = 0; i < count; ++i) {
        const uint64_t x = __atomic_load_n(from + i, __ATOMIC_RELAXED);
        missing |= (x >> 32) ^ number, to[i] = (uint32_t)x;
    }
    return !missing;
}

struct Place {
    int group = -1, lane = 0;
    uint32_t number = 0;
    int guess = 0;  // the patience at the start
};

/// Starts a round of a kernel that waits, see kernels/rounds.cu. False if there is none, or it has left.
bool ring_round(Bell& bell, int64_t& leaves, int64_t serial) {
    const int64_t before = leaves;
    if (before <= 0) return false;
    leaves = serial + 1;
    __atomic_store_n(&bell.go, serial, __ATOMIC_SEQ_CST);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (load(&bell.closing) != before) return true;
    for (long turns = 0; turns < 1 << 26; ++turns) {  // it answers at once
        const int64_t answer = load(&bell.answer);
        if (answer == serial) return true;
        if (answer == -before) break;
        relax();
    }
    leaves = 0;
    return false;
}

/// Before the launch of a kernel for this round, which then finds it at its first look. If the bell rang only after the
/// launch, a host that is held up in between for longer than a kernel waits would find that it has left.
void announce(Bell& bell, int64_t serial) { __atomic_store_n(&bell.go, serial, __ATOMIC_SEQ_CST); }

/// Tells a kernel that it is not needed after the last round. It is there until gone() has seen its answer.
void send_away(Bell& bell, int64_t& leaves) {
    if (leaves <= 0) return;
    __atomic_store_n(&bell.late[0], leaves, __ATOMIC_SEQ_CST);
    leaves = -leaves;
}
bool gone(const Bell& bell, int64_t& leaves) {
    if (leaves && load(&bell.answer) == -std::abs(leaves)) leaves = 0;
    return leaves == 0;
}

class Decoding {
public:
    Decoding(EnsembleSettings& settings) : s(settings), b(*settings.ballots), shot(b.shots[0]), by_run{s, s.count},
                                           lowering(settings.moves), word(settings.hard_words) {}

    /// For a kernel of the estimator: no group is needed any more, but the next shot would like to have one.
    void make_room(int64_t processors) {
        const double share = s.step * s.bp_share + s.searchers * s.osd_share;
        double room = s.processors;
        const auto stays = [](const Group& g) { return g.bp_leaves > 0 || g.osd_leaves > 0; };
        for (int k = 0; k < s.groups; ++k) look_after(s.group[k]), room -= stays(s.group[k]) * share;
        for (const bool prepared : {false, true})
            for (int k = 0; k < s.groups && room < (double)processors; ++k)
                if (Group& g = s.group[k]; stays(g) && is_prepared(g) == prepared) {
                    send_away(*g.bp_bell, g.bp_leaves), send_away(*g.osd_bell, g.osd_leaves);
                    room += share;
                }
    }

    /// syndrome: null to go on after kMoreRoom.
    int run(const uint8_t* syndrome, Decision& out) {
        if (!syndrome) {
            saved[wanting] = 0;
            return advance(out);
        }
        if (std::all_of(syndrome, syndrome + s.checks, [](uint8_t x) { return x == 0; })) return kEmpty;
        begin = std::chrono::steady_clock::now();
        b.open(shot);
        if (!set_syndrome(syndrome)) return kNoError;
        place.assign(s.max_runs, {}), other.assign(s.max_runs, {}), saved.assign(s.max_runs, -1);
        s.started = s.others = s.restarts = s.launches = 0;
        lost = idle = false;
        return advance(out);
    }

private:
    int advance(Decision& out) {
        int result = -1;
        for (long turns = 1; result < 0; ++turns) {
            result = lost ? (int)kGivenBack : consume();
            if (result >= 0) break;
            if (!start() || !prepare() || !launch_due()) result = kFailed;
            relax();
            if (turns % (1 << 20)) continue;
            if (failed()) result = kFailed;
            else if (std::chrono::steady_clock::now() - begin > kLongest) result = kLate;
        }
        if (result == kMoreRoom) {
            const Place& at = place[wanting];
            out.run = wanting, out.row = at.group * s.lanes + at.lane;
            return result;
        }
        cancel(0);
        s.schedule_ns = std::chrono::nanoseconds(std::chrono::steady_clock::now() - begin).count();
        return result == kDecided ? decide(out) : result;
    }

    bool set_syndrome(const uint8_t* syndrome) {
        std::memcpy(s.whole, syndrome, s.checks);
        if (!s.kept_start) {
            std::memcpy(s.syndrome, syndrome, s.checks);
            return true;
        }
        const auto sum = [&](const int32_t* start, const int32_t* index, int64_t i) {
            uint8_t odd = 0;
            for (int32_t k = start[i]; k < start[i + 1]; ++k) odd ^= syndrome[index[k]];
            return odd;
        };
        for (int64_t i = 0; i < s.vanishing; ++i)
            if (sum(s.vanish_start, s.vanish, i)) return false;
        for (int64_t i = 0; i < s.reduced; ++i) s.syndrome[i] = sum(s.kept_start, s.kept, i);
        return true;
    }

    /// The patience of a run, as in ballots_runs(). Only known once enough runs are used; before, a guess.
    int patience(int run) const {
        const Settings& set = b.set;
        const int at = run - kLag + 1;
        if (set.long_patience == 0 || run < kLag) return (int)set.patience;
        const bool scattered = shot.scattered[std::min<size_t>(at, shot.scattered.size() - 1)];
        return (int)(scattered ? set.long_patience : set.patience);
    }
    /// Whether that is its patience and not a guess.
    bool is_known(int run) const { return run < kLag || run - kLag + 1 < (int)shot.scattered.size(); }
    /// Whether the patience of a run that starts now may still turn out to be the other one. Classes with a vote for
    /// every run cannot be scattered before there are enough of them.
    bool is_open(int run) const {
        const Settings& set = b.set;
        return set.long_patience > 0 && set.long_patience != set.patience && b.set.chains == 0 && !is_known(run) &&
               (shot.scattered[shot.scattered.size() - 1] || set.scatter * (run - kLag + 1) >= 1);
    }
    /// Whether a run with this patience has the same result.
    bool holds(const Report& r, int patience) const {
        if (r.cancelled) return false;
        const bool end = r.iterations > 0 || -r.iterations >= s.max_iterations;
        return patience == 0 ? end : r.before < patience && (end || r.stalled >= patience);
    }

    /// Uses the runs that are there, in order. kDecided once the shot is; -1: not yet.
    int consume() {
        while (shot.used < s.started) {
            const int run = shot.used;
            const Place& at = place[run];
            const Group& g = s.group[at.group];
            uint32_t x[kReport - 1];
            if (!read(g.report + at.lane * kReport, kReport - 1, at.number, x)) return -1;
            const Report r{(int32_t)x[0], (int32_t)x[1], x[2] | (uint64_t)x[3] << 32, (int32_t)x[4], (int32_t)x[5],
                           (int32_t)x[6]};
            if ((int)shot.runs.size() == run) {
                if (!holds(r, patience(run))) {  // a wrong guess
                    if (other[run].group >= 0) {
                        std::swap(place[run], other[run]), other[run].group = -1;
                        continue;
                    }
                    cancel(run);
                    s.started = run;
                    ++s.restarts;
                    return -1;
                }
                drop(other[run]);
                add(run, r);
            }
            for (size_t k = 0; k < b.jobs.size(); ++k) {
                const int of = b.jobs[k].run;
                const int state = collect(of);
                if (state > 1) wanting = of;
                if (state == kLongWord) return kGivenBack;
                if (state != 0) return state < 0 ? -1 : state == 1 ? kNoError : kMoreRoom;
                Run& run = shot.runs[of];
                if (run.converged) shot.lowered[run.found].second = by_run.word(of, 0);
            }
            b.jobs.clear();
            if (b.advance(shot, by_run)) return kDecided;
            if (never_searches() && !idle) {
                idle = true;
                for (int k = 0; k < s.groups; ++k)
                    if (s.group[k].lanes) __atomic_store_n(&s.group[k].order[s.lanes], 1, __ATOMIC_RELAXED);
            }
            order();
            settle();
        }
        return -1;
    }

    /// The BP result of the next run to use, and what it needs from the searches: b.jobs.
    void add(int index, const Report& r) {
        shot.runs.emplace_back();
        Run& run = shot.runs.back();
        run.converged = r.iterations > 0;
        run.iterations = std::abs(r.iterations), run.residual = r.residual;
        b.jobs.clear();
        b.want_searches(0);
        for (const Ballots::Job& job : b.jobs) shot.runs[job.run].found = job.run;
        if (!run.converged) return;
        size_t k = 0;
        while (k < shot.lowered.size() && shot.lowered[k].first != r.hash) ++k;
        run.found = (int32_t)k;
        if (k < shot.lowered.size()) return;
        shot.lowered.push_back({r.hash, {}});
        b.jobs.push_back({0, index, -1, true});
    }

    /// Copies the words of a run, whose memory is used again: 0; the status if there are none, negative: not yet.
    int collect(int run) {
        if (saved[run] >= 0) return saved[run];
        const Place& at = place[run];
        const Group& g = s.group[at.group];
        if (shot.runs[run].converged) return saved[run] = lower(run, g.hard + at.lane * s.hard_words, at.number);
        const int status = load(&g.status[at.lane]);
        if (status >= 0) saved[run] = status;
        if (status != 0) return status;
        const int count = s.count[run] = g.count[at.lane];
        for (int j = 0; j < count; ++j) {
            const int64_t from = at.lane * s.keep + j, to = run * s.keep + j, bytes = s.capacity * s.support_bytes;
            s.cost[to] = g.cost[from], s.label[to] = g.label[from], s.hash[to] = g.hash[from];
            s.length[to] = g.length[from];
            std::memcpy(s.support + to * bytes, g.support + from * bytes, s.length[to] * s.support_bytes);
        }
        return 0;
    }

    /// The word of a converged run: 0, or kLongWord, or -1 if it is not there yet.
    int lower(int run, const uint64_t* hard, uint32_t number) {
        if (!read(hard, s.hard_words, number, word.data())) return -1;
        lowering.lower(word.data());
        const int64_t to = run * s.keep, length = (int64_t)lowering.support.size();
        if (length > s.capacity) return kLongWord;
        s.count[run] = 1;
        s.cost[to] = lowering.cost, s.label[to] = lowering.label, s.hash[to] = lowering.hash;
        s.length[to] = (int32_t)length;
        uint8_t* const support = s.support + to * s.capacity * s.support_bytes;
        for (int64_t i = 0; i < length; ++i)
            if (s.support_bytes == 2) reinterpret_cast<uint16_t*>(support)[i] = (uint16_t)lowering.support[i];
            else reinterpret_cast<int32_t*>(support)[i] = lowering.support[i];
        return 0;
    }

    /// What the runs at work should know: their patience, as far as it is known.
    void order() {
        for (int run = shot.used; run < s.started; ++run) {
            if (other[run].group >= 0 && !is_known(run)) continue;  // both go on
            const Place& at = place[run];
            __atomic_store_n(&s.group[at.group].order[at.lane], patience(run), __ATOMIC_RELAXED);
        }
    }

    /// Of the runs that were started with both patiences, those with the wrong one are not needed once the patience is
    /// known. A run at work that hears of another patience in time may still be the right one.
    void settle() {
        for (int run = shot.used; run < s.started && is_known(run); ++run) {
            if (other[run].group < 0) continue;
            const Place& at = place[run];
            if (at.guess != patience(run)) {
                uint32_t x[kReport - 1];
                if (!read(s.group[at.group].report + at.lane * kReport, kReport - 1, at.number, x)) continue;
                if (!holds({(int32_t)x[0], 0, 0, (int32_t)x[4], (int32_t)x[5], (int32_t)x[6]}, patience(run)))
                    std::swap(place[run], other[run]);
            }
            drop(other[run]);
        }
    }

    void drop(Place& at) {
        if (at.group >= 0) __atomic_store_n(&s.group[at.group].order[at.lane], -1, __ATOMIC_RELAXED);
        at.group = -1;
    }

    /// Whether no failed run of the shot will be searched: one of the first search_after runs has converged.
    bool never_searches() const { return b.set.search_after > 0 && !shot.searching && shot.converged > 0; }

    /// The runs from this one on are not needed.
    void cancel(int first) {
        for (int run = first; run < s.started; ++run)
            for (const Place* at : {&place[run], &other[run]})
                if (at->group >= 0) __atomic_store_n(&s.group[at->group].order[at->lane], -1, __ATOMIC_RELAXED);
    }

    bool is_free(int number) {
        Group& g = s.group[number];
        if (g.lanes) {
            if (!is_done(g)) return false;
            const auto has = [&](int64_t run) {
                for (const Place* at : {&place[run], &other[run]})
                    if (at->group == number && at->number == (uint32_t)g.number) return true;
                return false;
            };
            for (int64_t run = std::max<int64_t>(0, shot.used - b.set.chains); run < s.started; ++run)
                if (has(run)) return false;
            // failed runs that may be searched later
            for (int run = 0; run < shot.used && !never_searches(); ++run)
                if (has(run) && !shot.runs[run].converged && !shot.runs[run].searched) lost |= collect(run) > 1;
            g.lanes = 0;
        }
        return true;
    }

    /// Whether no other group has kernels in the streams of this one.
    bool has_streams(const Group& group) const {
        for (int k = 0; k < s.groups; ++k)
            if (const Group& g = s.group[k]; &g != &group && g.pair == group.pair && (g.bp_leaves || g.osd_leaves))
                return false;
        return true;
    }

    /// The kernels wait for a round after `serial`.
    bool launch_bp(Group& g, int64_t serial) {
        send_away(*g.osd_bell, g.osd_leaves);  // the searches have to come after BP
        put(g.bp_args, s.at_bp_serial, serial);
        put(g.bp_args, s.at_bp_launch, (uint32_t)++g.launch);
        g.bp_leaves = serial + 1, g.osd_due = 1;
        void* parameters[] = {g.bp_args};
        return launch(s.bp, s.step, s.bp_threads, s.bp_shared, s.stream[2 * g.pair], parameters);
    }

    bool launch_osd(Group& g, int64_t serial) {
        uint8_t* const follow = g.follow_args + g.pair * s.follow_bytes;
        put(follow, s.at_follow_serial, serial);
        g.osd_leaves = serial + 1, g.osd_due = 0;
        void* parameters[] = {g.osd_args + g.pair * s.osd_bytes, follow};
        return launch(s.osd, s.searchers, s.osd_threads, s.osd_shared, s.stream[2 * g.pair + 1], parameters);
    }

    bool launch(void* kernel, int64_t blocks, int64_t threads, int64_t shared, void* stream, void** parameters) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        ++s.launches;
        s.error = s.launch(kernel, (unsigned)blocks, 1, 1, (unsigned)threads, 1, 1, (unsigned)shared, stream,
                           parameters, nullptr);
        return !s.error;
    }

    /// Launches the searches of the groups whose blocks of BP are all on the GPU. Not before: blocks that wait for
    /// others could keep those from getting there. False for an error.
    bool launch_due() {
        for (int k = 0; k < s.groups; ++k) {
            Group& g = s.group[k];
            if (!g.osd_due || !gone(*g.osd_bell, g.osd_leaves)) continue;
            bool all = true;
            for (int64_t block = 0; block < s.step && all; ++block) all = load(&g.here[block]) == (uint32_t)g.launch;
            if (!all) continue;
            if (g.lanes) announce(*g.osd_bell, g.serial);
            if (!launch_osd(g, g.lanes ? g.serial - 1 : new_serial())) return false;
            if (g.lanes) ring_round(*g.osd_bell, g.osd_leaves, g.serial);
        }
        return true;
    }

    /// Larger by 2, so that a kernel that is launched for this round has a number between it and those before.
    int64_t new_serial() { return s.serial += 2; }

    /// Sees which kernels have left, and that both kernels of a free group are there or none.
    static void look_after(Group& g) {
        gone(*g.bp_bell, g.bp_leaves), gone(*g.osd_bell, g.osd_leaves);
        if (g.lanes) return;
        if (g.bp_leaves <= 0) send_away(*g.osd_bell, g.osd_leaves), g.osd_due = 0;
        else if (g.osd_leaves <= 0) g.osd_due = 1;
    }

    /// Whether nothing of the round will be written any more: neither by the searches nor by BP, whose report of a
    /// failed run comes after what starts the search.
    bool is_done(const Group& g) const {
        uint32_t x[kReport - 1];
        for (int64_t lane = 0; lane < g.lanes; ++lane)
            if (load(&g.status[lane]) < 0 || !read(g.report + lane * kReport, kReport - 1, g.number, x)) return false;
        return true;
    }
    /// Whether the GPU still holds blocks of this group.
    bool at_work(const Group& g) const { return g.bp_leaves || g.osd_leaves || !is_done(g); }
    /// Whether its kernels wait for work, or are about to.
    static bool is_prepared(const Group& g) { return g.lanes == 0 && g.bp_leaves > 0; }

    /// A group for more runs, best one with kernels that wait; -1: none, or no room on the GPU for more blocks.
    int choose() {
        int groups = 1;
        for (int k = 0; k < s.groups; ++k) {
            look_after(s.group[k]);
            if (is_prepared(s.group[k])) return k;
            groups += at_work(s.group[k]);
        }
        const bool room = groups == 1 || groups * (s.step * s.bp_share + s.searchers * s.osd_share) <= s.processors;
        for (const bool there : {true, false})
            for (int k = 0; k < s.groups; ++k) {
                const int at = (int)((s.next + k) % s.groups);
                const Group& g = s.group[at];
                if ((there ? g.bp_leaves > 0 : !g.bp_leaves && room && has_streams(g)) && is_free(at)) return at;
            }
        // the kernels of groups whose results are still needed make room for those of another one
        for (int k = 0; k < s.groups; ++k)
            if (Group& g = s.group[k]; g.lanes && is_done(g))
                send_away(*g.bp_bell, g.bp_leaves), send_away(*g.osd_bell, g.osd_leaves), g.osd_due = 0;
        return -1;
    }

    /// Whether many runs of the first group have failed so far, and none has converged.
    bool looks_hard() const {
        int64_t failed = 0;
        for (int run = 0; run < s.started; ++run) {
            const Place& at = place[run];
            const uint64_t x = __atomic_load_n(s.group[at.group].report + at.lane * kReport, __ATOMIC_RELAXED);
            if (x >> 32 != at.number) continue;
            if ((int32_t)(uint32_t)x > 0) return false;
            ++failed;
        }
        return failed >= s.early;
    }

    /// The next group of runs, if it is time for it. False for an error.
    bool start() {
        // most shots need few runs, but one that has used many is likely to need many more
        int64_t wanted = shot.used + std::max(s.ahead, s.growth * shot.used);
        if (s.started == s.first_lanes && looks_hard()) wanted = std::max(wanted, s.started + 1);
        wanted = std::min(wanted, s.max_runs);
        if (s.started >= wanted) return true;
        const int number = choose();
        if (number < 0) return true;
        Group& g = s.group[number];
        const int first = (int)s.started, most = first < 2 * s.first_lanes ? s.first_lanes : s.lanes;
        const int fresh = (int)std::min<int64_t>(most, s.max_runs - first);
        const int chains = (int)b.set.chains;
        // where there is room, runs whose patience is a guess start with the other one too, after all others
        int also[kMostLanes], count = fresh;
        for (int run = first; run < first + fresh && count < s.lanes; ++run)
            if (is_open(run)) also[count++ - fresh] = run;
        g.serial = new_serial(), g.number = g.serial % ((1 << 30) - 1) + 1;
        *g.size = (uint32_t)g.number << kRunsBits | count;
        for (int lane = 0; lane < count; ++lane) {
            const bool again = lane >= fresh;
            const int run = again ? also[lane - fresh] : first + lane, guess = patience(run);
            g.status[lane] = -1;
            g.run[lane] = run, g.from[lane] = -1;
            g.order[lane] = g.first_order[lane] = !again ? guess : (int)(b.set.patience + b.set.long_patience) - guess;
            (again ? other : place)[run] = {number, lane, (uint32_t)g.number, g.first_order[lane]};
            if (!again) other[run].group = -1;
            if (chains == 0 || run < chains) continue;
            const Place& before = place[run - chains];
            g.from[lane] = (int32_t)(before.group * s.lanes + before.lane), g.from_number[lane] = before.number;
        }
        std::memcpy(g.syndrome, s.syndrome, s.reduced);
        if (g.whole) std::memcpy(g.whole, s.whole, s.checks);
        for (int64_t i = 0; i < s.mail_words; ++i) g.mail[i] = (uint64_t)g.number << 32 | g.letter[i];
        g.order[s.lanes] = idle;
        g.lanes = count, s.started += fresh, s.others += count - fresh, s.next = (number + 1) % s.groups;
        if (!ring_round(*g.bp_bell, g.bp_leaves, g.serial)) {
            announce(*g.bp_bell, g.serial);
            if (!launch_bp(g, g.serial - 1)) return false;
            ring_round(*g.bp_bell, g.bp_leaves, g.serial);
        } else if (!ring_round(*g.osd_bell, g.osd_leaves, g.serial)) {
            g.osd_due = 1;
        }
        return true;
    }

    /// Launches the kernels for a group before it is known. False for an error.
    bool prepare() {
        if (!s.prepare) return true;
        const int number = choose();
        return number < 0 || is_prepared(s.group[number]) || launch_bp(s.group[number], new_serial());
    }

    bool failed() {
        for (void* stream : s.stream)
            if (const int e = s.query(stream); e != 0 && e != 600) return s.error = e, true;  // 600: not ready
        return false;
    }

    int decide(Decision& out) {
        out.runs = shot.used, out.converged = shot.converged, out.searches = shot.searches;
        out.iterations = shot.iterations, out.words = (int64_t)shot.words.size(), out.lanes = s.started + s.others;
        std::vector<Candidate> words;
        words.reserve(shot.words.size());
        for (const Word& w : shot.words)
            words.push_back({w.cost, w.label, w.hash, s.support + w.address * s.capacity * s.support_bytes, w.length});
        Estimate found;
        const int result = estimate_words(s.estimator, (int64_t)words.size(), words.data(), &found);
        out.label = found.label, out.explored = found.explored, out.valley = found.valley, out.keys = found.keys;
        out.word = found.explored && found.valley != kGiven ? found.word : (int64_t)shot.words[found.word].address;
        if (result == kFailed) return s.error = s.estimator->error, result;
        return found.explored && !prepare() ? (int)kFailed : result;  // for the next shot, if there was no room
    }

    EnsembleSettings& s;
    Ballots& b;
    Shot& shot;
    const ByRun by_run;
    Lowering lowering;
    std::vector<uint32_t> word;  // the hard decision of a run
    std::vector<Place> place;  // of the runs started
    std::vector<Place> other;  // of the same run with the other patience, if there is one
    std::vector<int> saved;    // status of the runs whose words are in the arrays by run, -1: not there
    int wanting = 0;           // see kMoreRoom
    bool idle = false;         // see never_searches()
    bool lost = false;         // whether such a run has left its memory without being searched
    std::chrono::steady_clock::time_point begin;
};

}  // namespace

#pragma GCC visibility push(default)  // for native.py, which finds them by their names
extern "C" void* ensemble_new(EnsembleSettings* settings) { return new Decoding(*settings); }
extern "C" void ensemble_delete(void* decoding) { delete static_cast<Decoding*>(decoding); }
extern "C" int ensemble_one(void* decoding, const uint8_t* syndrome, Decision* decision) {
    return static_cast<Decoding*>(decoding)->run(syndrome, *decision);
}

extern "C" void ensemble_make_room(void* decoding, int64_t processors) {
    static_cast<Decoding*>(decoding)->make_room(processors);
}

/// The kernels that wait for work leave, and those at work stop as soon as they can.
extern "C" void ensemble_dismiss(EnsembleSettings* s) {
    for (int k = 0; k < s->groups; ++k) {
        send_away(*s->group[k].bp_bell, s->group[k].bp_leaves);
        send_away(*s->group[k].osd_bell, s->group[k].osd_leaves);
    }
}

#pragma GCC visibility pop
