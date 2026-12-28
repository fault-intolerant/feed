// The host side of the estimator for one shot, without NumPy: the rules of GpuEstimator in estimator.py, where they
// are explained, for the words that ensemble_one (single_ensemble.cpp) has found. Only the class is computed; the
// corrections and shots that exceed a capacity are left to estimator.py.
//
// Three things differ, not the result. The words are not entered into the table on the GPU before the pairs, but the
// host drops the children that are words already. The last block of the kernel for the pairs collects the children. And
// the kernels fetch their input from page-locked memory: each call of the driver takes about as long as a short kernel.

#include "single_estimate.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

extern "C" void ensemble_make_room(void* decoding, int64_t processors);  // single_ensemble.cpp

namespace {

constexpr double kUnit = 1048576;             // COST_UNIT
constexpr int64_t kFar = (int64_t)1 << 50;  // FAR
constexpr int64_t kTrials = 9;  // shots whose classes are compared both ways

struct Source {  // the columns of a word, `bytes` each
    const void* support;
    int64_t length, bytes;
};

struct Word {
    int64_t cost;
    int slot;
    uint64_t label, hash;
    int number;  // in the store
    bool old;    // was a parent in the last pass
};

bool comes_first(const Word& a, const Word& b) { return a.cost != b.cost ? a.cost < b.cost : a.slot < b.slot; }

uint64_t mix(uint64_t& state) {  // splitmix64
    uint64_t z = state += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

/// Arrays one after the other in a block that has another address on the GPU, or the same one.
struct Block {
    uint8_t* host;
    uint64_t gpu;
    int64_t room, used = 0;
    template <typename T>
    T* array(uint8_t* args, int64_t at, int64_t count) {  // null without room
        const int64_t start = used;
        used += (count * (int64_t)sizeof(T) + 15) / 16 * 16;
        if (used > room) return nullptr;
        put(args, at, gpu + start);
        return reinterpret_cast<T*>(host + start);
    }
};

/// Other kernels may wait on the processors that the next launch needs.
void make_way(const EstimatorSettings& s, int64_t processors) {
    if (s.decoding) ensemble_make_room(s.decoding, processors);
}

template <typename Done>
bool wait(EstimatorSettings& s, Done done) {  // false if the GPU has failed
    for (long turns = 1; !done(); ++turns) {
        relax();
        if (turns % (1 << 20) == 0)
            if (const int e = s.query(s.stream); e != 600 && !done()) return s.error = e, false;  // 600: not ready
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    return true;
}

int64_t column(const Source& word, int64_t i) {
    return word.bytes == 2 ? static_cast<const uint16_t*>(word.support)[i]
                           : static_cast<const int32_t*>(word.support)[i];
}

/// Whether no pair of the words has a child, as in combine() of estimator.cu: for each pair, one of the two is the
/// cheaper one, or as cheap, in all fragments. Most shots with few words end here, sooner than a kernel starts.
/// False if this takes longer than on the GPU.
bool is_barren(const EstimatorSettings& s, const std::vector<Word>& pool, const std::vector<Source>& source) {
    const size_t count = pool.size();
    if (!s.few || (int64_t)(count * (count - 1) / 2) > s.few) return false;
    struct Different {
        int64_t column, gain;  // gain: the cost of the first word minus that of the second, of a fragment at its root
        int root;
    };
    static thread_local std::vector<Different> all;
    static thread_local std::vector<std::pair<int32_t, int>> met;  // the checks, each with a column
    for (size_t u = 0; u < count; ++u)
        for (size_t v = u + 1; v < count; ++v) {
            const Source &a = source[pool[u].number], &b = source[pool[v].number];
            all.clear(), met.clear();
            for (int64_t i = 0, j = 0; i < a.length || j < b.length;) {
                const int64_t x = i < a.length ? column(a, i) : INT64_MAX, y = j < b.length ? column(b, j) : INT64_MAX;
                if (x != y) {
                    const int64_t c = std::min(x, y);
                    for (int32_t k = s.check_start[c]; k < s.check_start[c + 1]; ++k)
                        met.push_back({s.check[k], (int)all.size()});
                    all.push_back({c, x < y ? s.cost[c] : -s.cost[c], (int)all.size()});
                }
                i += x <= y, j += y <= x;
            }
            if ((int64_t)all.size() > s.most_different) return false;
            const auto root = [&](int i) {
                while (all[i].root != i) i = all[i].root = all[all[i].root].root;
                return i;
            };
            std::sort(met.begin(), met.end());
            for (size_t k = 1; k < met.size(); ++k)
                if (met[k].first == met[k - 1].first) all[root(met[k].second)].root = root(met[k - 1].second);
            for (int i = 0; i < (int)all.size(); ++i)
                if (const int r = root(i); r != i) all[r].gain += std::exchange(all[i].gain, 0);
            bool takes = false, stays = false;
            for (int i = 0; i < (int)all.size(); ++i)
                if (all[i].root == i) (all[i].gain > 0 ? takes : stays) = true;
            if (takes && stays) return false;
        }
    return true;
}

int recombine(EstimatorSettings& s, std::vector<Word>& pool, const std::vector<Source>& source, Estimate& result) {
    const int distinct = (int)pool.size();
    if (distinct > s.rows) return kGivenBack;
    int count = distinct;
    const size_t most = (size_t)std::max<int64_t>(2, s.parents);
    std::vector<int> chosen;
    std::vector<uint64_t> labels;
    std::vector<uint32_t> pair;
    for (int64_t pass = 0; pass < s.passes; ++pass) {
        // the cheapest words, and the cheapest one of each of the next classes
        chosen.clear(), labels.clear();
        bool fresh = false;
        for (size_t i = 0; i < pool.size() && (int64_t)chosen.size() < (int64_t)most + s.beside; ++i) {
            const bool first = std::find(labels.begin(), labels.end(), pool[i].label) == labels.end();
            if (first) labels.push_back(pool[i].label);
            if (i >= most && !first) continue;
            chosen.push_back((int)i);
            fresh |= !pool[i].old;
        }
        const int64_t number = (int64_t)chosen.size(), pairs = number * (number - 1) / 2;
        if (!fresh || !pairs) break;
        if (number >= 1 << 12) return kGivenBack;  // in several launches
        Block block{s.staged, s.on_gpu, s.head};
        uint8_t* const args = s.pair_args;
        uint32_t* const counters = block.array<uint32_t>(args, s.at_counters, 5);
        uint64_t* const salt = block.array<uint64_t>(args, s.at_salt, 1);
        int64_t* const all = block.array<int64_t>(args, s.at_pairs, 2);
        int32_t* const parents = block.array<int32_t>(args, s.at_parents, 2);
        int32_t* const word = block.array<int32_t>(args, s.at_parent_word, number);
        int64_t* const cost = block.array<int64_t>(args, s.at_parent_cost, number);
        uint64_t* const hash = block.array<uint64_t>(args, s.at_parent_hash, number);
        uint64_t* const label = block.array<uint64_t>(args, s.at_parent_label, number);
        uint8_t* const old = block.array<uint8_t>(args, s.at_parent_old, number);
        if (!old) return kGivenBack;
        if (pass == 0) mix(s.salt);
        std::memset(counters, 0, 20);
        counters[1] = (uint32_t)count;
        salt[0] = s.salt * 0xBF58476D1CE4E5B9ull;
        all[0] = 0, all[1] = pairs, parents[0] = 0, parents[1] = (int32_t)number;
        for (int64_t i = 0; i < number; ++i) {
            const Word& x = pool[chosen[i]];
            word[i] = x.number, cost[i] = x.cost, hash[i] = x.hash, label[i] = x.label, old[i] = x.old;
        }
        for (Word& x : pool) x.old = false;
        for (const int i : chosen) pool[i].old = true;
        // see copy_in in estimator.cu
        const int64_t chunk = 4 * 16 * 32 * s.warps, heads = (block.used + chunk - 1) / chunk;
        int64_t chunks = heads + 1;
        if (heads * chunk > s.head) return kGivenBack;
        const uint8_t* const lengths_at = s.staged + s.head - 4 * s.rows;  // on the host
        if (pass == 0) {  // the words follow
            chunks += (distinct * s.cap * s.support_bytes + chunk - 1) / chunk;
            int32_t* const lengths = (int32_t*)lengths_at;
            if (lengths_at < s.staged + block.used) return kGivenBack;
            for (int k = 0; k < distinct; ++k) {
                const Source& from = source[k];
                if (from.length > s.cap) return kGivenBack;
                lengths[k] = (int32_t)from.length;
                uint8_t* to = s.staged + s.head + k * s.cap * s.support_bytes;
                if (s.support_bytes == from.bytes) std::memcpy(to, from.support, from.bytes * from.length);
                else for (int i = 0; i < from.length; ++i)
                    reinterpret_cast<uint16_t*>(to)[i] = (uint16_t)static_cast<const int32_t*>(from.support)[i];
            }
        }
        s.number = s.number % INT32_MAX + 1;
        put(args, s.at_shots, (int32_t)1);
        put(args, s.at_number, (int32_t)s.number);
        s.status[0] = 0, s.out_counters[4] = 0;  // the last number may be of another object with the same stage
        put(args, s.at_num_new, (int32_t)(pass == 0 ? distinct : 0));
        put(args, s.at_heads, (int32_t)heads);
        put(args, s.at_chunks, (int32_t)chunks);
        put(args, s.at_staged, s.staged);
        put(args, s.at_target, s.on_gpu);
        put(args, s.at_staged_words, s.staged + s.head);
        put(args, s.at_staged_length, lengths_at);
        const int64_t blocks = std::max(std::min((pairs + s.warps - 1) / s.warps, 4 * s.processors),
                                        std::min(chunks / 2, s.processors / 4));
        void* parameters[] = {args};
        std::atomic_thread_fence(std::memory_order_seq_cst);
        make_way(s, (blocks + 1) / 2);  // a processor holds two
        if ((s.error = s.launch(s.combine, (unsigned)blocks, 1, 1, (unsigned)(32 * s.warps), 1, 1, 0, s.stream,
                                parameters, nullptr)))
            return kFailed;
        const volatile uint32_t* const out = s.out_counters;
        if (!wait(s, [&] { return out[4] == (uint32_t)s.number; })) return kFailed;
        const int64_t total = out[1], records = out[2];
        result.keys += out[3];
        if (s.status[0] || total > s.words || records > s.records) return kGivenBack;
        if (total == count) break;
        pair.assign(total - count, UINT32_MAX);
        for (int64_t i = 0; i < records; ++i) {
            const int64_t of = (int64_t)s.out_record[2 * i] - count;
            if (of >= 0 && of < total - count) pair[of] = std::min(pair[of], s.out_record[2 * i + 1]);
        }
        const size_t before = pool.size();
        std::vector<int> found(total - count);
        for (size_t i = 0; i < found.size(); ++i) found[i] = (int)i;
        std::sort(found.begin(), found.end(), [&](int a, int b) { return pair[a] < pair[b]; });
        for (const int i : found) {
            const int k = count + i;
            const uint64_t mine = s.out_hash[k];
            bool known = false;  // a word of the OSD
            for (size_t j = 0; j < before && !known; ++j) known = pool[j].hash == mine;
            if (known) continue;
            const int slot = std::min(pool[chosen[pair[i] >> 16]].slot, pool[chosen[pair[i] & 0xffff]].slot);
            pool.push_back({s.out_cost[k], slot, s.out_label[k], mine, k, false});
        }
        count = (int)total;
        std::stable_sort(pool.begin(), pool.end(), comes_first);
    }
    return kDone;
}

struct Class {
    uint64_t label;
    int slot, lead;
    int64_t size;
    std::vector<int> seeds;
};

/// The best class by one launch. winner: -1 if it had not enough room.
int compare_at_once(EstimatorSettings& s, const std::vector<Word>& pool, const std::vector<Class>& classes,
                    int& winner) {
    const int count = (int)classes.size();
    int32_t seeds = 0;
    for (int c = 0; c < count; ++c) {
        s.contest_slot[c] = classes[c].slot, s.contest_first_seed[c] = seeds;
        for (const int i : classes[c].seeds) {
            const Word& x = pool[i];
            s.contest_seed_word[seeds] = x.number, s.contest_seed_cost[seeds] = x.cost;
            s.contest_seed_hash[seeds++] = x.hash;
        }
    }
    s.contest_first_seed[count] = seeds, s.contest_first[1] = count;
    *s.contest_winner = -2;
    put(s.contest_args, s.at_contest_classes, (int32_t)count);
    void* parameters[] = {s.contest_args, s.contest_gone};
    std::atomic_thread_fence(std::memory_order_seq_cst);
    make_way(s, count);
    if ((s.error = s.launch(s.contest, (unsigned)count, 1, 1, (unsigned)s.contest_threads, 1, 1, 0, s.stream,
                            parameters, nullptr)))
        return kFailed;
    if (!wait(s, [&] { return load(s.contest_winner) != -2; })) return kFailed;
    winner = *s.contest_winner;
    return kDone;
}

int compare_in_phases(EstimatorSettings& s, const std::vector<Word>& pool, const std::vector<Class>& classes,
                      int& winner) {
    const int count = (int)classes.size();
    std::vector<double> score(count);
    uint8_t* const args = s.valley_args;
    const auto advance = [&](const std::vector<int>& some, int64_t expansions, int64_t states,
                             const std::vector<char>& reset) {
        if (some.empty()) return (int)kDone;
        Block block{s.seeds_staged, (uint64_t)s.seeds_staged, s.seed_bytes};
        int32_t* const task = block.array<int32_t>(args, s.at_task, some.size());
        uint8_t* const again = block.array<uint8_t>(args, s.at_reset, some.size());
        int32_t* const number = block.array<int32_t>(args, s.at_num_seeds, count);
        int32_t* const word = block.array<int32_t>(args, s.at_seed_word, count * s.seeds);
        int64_t* const cost = block.array<int64_t>(args, s.at_seed_cost, count * s.seeds);
        uint64_t* const hash = block.array<uint64_t>(args, s.at_seed_hash, count * s.seeds);
        if (!hash) return (int)kGivenBack;
        for (size_t i = 0; i < some.size(); ++i) {
            const int c = task[i] = some[i];
            again[i] = reset[i];
            s.out_sum[c] = -1;
            if (!reset[i]) continue;  // it has its seeds
            const std::vector<int>& mine = classes[c].seeds;
            number[c] = (int32_t)mine.size();
            for (size_t k = 0; k < mine.size(); ++k) {
                const Word& x = pool[mine[k]];
                word[c * s.seeds + k] = x.number, cost[c * s.seeds + k] = x.cost, hash[c * s.seeds + k] = x.hash;
            }
        }
        put(args, s.at_max_expansions, (int32_t)expansions);
        put(args, s.at_max_states, (int32_t)states);
        void* parameters[] = {args};
        std::atomic_thread_fence(std::memory_order_seq_cst);
        make_way(s, (int64_t)some.size());
        if ((s.error = s.launch(s.explore, (unsigned)some.size(), 1, 1, (unsigned)s.wide, 1, 1, 0, s.stream, parameters,
                                nullptr)))
            return (int)kFailed;
        for (const int c : some) {
            const volatile double* const sum = s.out_sum + c;
            if (!wait(s, [&] { return *sum >= 0; })) return (int)kFailed;
            if (s.out[c].status) return (int)kGivenBack;
            score[c] = std::log(*sum) - s.out[c].minimum / kUnit;
        }
        return (int)kDone;
    };
    const auto ranking = [&] {  // the best two classes: by score, slot, order of discovery
        int a = -1, b = -1;
        const auto better = [&](int x, int y) {
            if (y < 0) return true;
            if (score[x] != score[y]) return score[x] > score[y];
            return classes[x].slot < classes[y].slot;
        };
        for (int c = 0; c < count; ++c) {
            if (better(c, a)) b = a, a = c;
            else if (better(c, b)) b = c;
        }
        return std::pair<int, int>(a, b);
    };
    std::vector<int> some(count);
    for (int c = 0; c < count; ++c) some[c] = c;
    std::vector<char> reset(count, 1);
    if (const int e = advance(some, s.phases == 1 ? s.budget : s.first_expansions, s.states, reset)) return e;
    if (s.phases > 1) {
        const int initial = ranking().first;
        const double least = score[initial] - s.gap;
        some.clear();
        for (int c = 0; c < count; ++c)
            if (score[c] >= least && !s.out[c].empty && s.out[c].size < s.states) some.push_back(c);
        reset.assign(count, 0);
        if (const int e = advance(some, s.budget, s.states, reset)) return e;
        const auto [a, b] = ranking();
        if (initial != a || score[a] - score[b] < 1.5) {
            some.clear(), reset.clear();
            for (const int c : {a, b}) {
                const bool full = s.out[c].size >= s.states;  // may have cut an expansion short: start again
                if (full || !s.out[c].empty) some.push_back(c), reset.push_back(full);
            }
            if (const int e = advance(some, 2 * s.budget, 2 * s.states, reset)) return e;
        }
    }
    winner = ranking().first;
    return kDone;
}

int compare(EstimatorSettings& s, const std::vector<Word>& pool, const std::vector<Class>& classes, Estimate& result) {
    if ((int64_t)classes.size() > s.classes) return kGivenBack;
    const bool can = s.contest && (int64_t)classes.size() <= s.contest_classes, trial = can && s.tried < kTrials;
    int winner = -1;
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    if (trial || (can && s.spent[1] < s.spent[0]))
        if (const int e = compare_at_once(s, pool, classes, winner)) return e;
    const auto middle = Clock::now();
    const bool enough = winner >= 0;
    if (trial || !enough)
        if (const int e = compare_in_phases(s, pool, classes, winner)) return e;
    if (trial && s.tried++) {
        const auto end = Clock::now();
        s.spent[0] += std::chrono::duration<double>(end - middle).count();
        s.spent[1] += std::chrono::duration<double>((enough ? middle : end) - start).count();  // else for nothing
    }
    result.valley = winner, result.label = classes[winner].label;
    return kDone;
}

/// Whether the cheapest word is clear enough: second: the cost of the cheapest one of another class.
bool is_settled(const EstimatorSettings& s, bool equal, int64_t cost, int64_t second) {
    if (equal || s.gate <= 0) return equal;
    return second == kFar ? cost / kUnit < s.lone : (second - cost) / kUnit > s.gate;
}

/// FEED beyond the margin gate.
int explore(EstimatorSettings& s, std::vector<Word>& pool, const std::vector<Source>& source, Estimate& result) {
    result.explored = 1;
    std::stable_sort(pool.begin(), pool.end(), comes_first);
    const bool barren = is_barren(s, pool, source);
    if (!barren)
        if (const int e = recombine(s, pool, source, result)) return e;
    result.label = pool[0].label, result.word = pool[0].number;
    if (barren) result.valley = kGiven;

    std::vector<Class> classes;  // in the order of their cheapest words
    for (int i = 0; i < (int)pool.size(); ++i) {
        const Word& x = pool[i];
        const auto of =
            std::find_if(classes.begin(), classes.end(), [&](const Class& c) { return c.label == x.label; });
        Class* c = of == classes.end() ? nullptr : &*of;
        if (!c) {
            if (x.cost > pool[0].cost + s.cutoff) continue;  // so are all words of this class that follow
            classes.push_back({x.label, x.slot, i, 0, {}});
            c = &classes.back();
        }
        c->slot = std::min(c->slot, x.slot);
        if ((int64_t)c->seeds.size() < s.seeds) c->seeds.push_back(i);
    }
    if (classes.size() < 2) return kDone;
    if (barren)  // it also brings the words to the GPU
        if (const int e = recombine(s, pool, source, result)) return e;
    return compare(s, pool, classes, result);
}

}  // namespace

extern "C" int estimate_words(EstimatorSettings* settings, int64_t count, const Candidate* words, Estimate* estimate) {
    EstimatorSettings& s = *settings;
    Estimate& result = *estimate;
    result = {0, 0, 0, 0, -1};
    int64_t lead = 0, second = kFar;  // the first of the cheapest words
    for (int64_t i = 1; i < count; ++i)
        if (words[i].cost < words[lead].cost) lead = i;
    for (int64_t i = 0; i < count; ++i)
        if (words[i].label != words[lead].label) second = std::min(second, words[i].cost);
    result.label = words[lead].label, result.word = lead;
    if (is_settled(s, count == 1, words[lead].cost, second)) return kDone;
    std::vector<Word> pool;
    std::vector<Source> source;
    pool.reserve(2 * count), source.reserve(count);
    for (int64_t i = 0; i < count; ++i) {
        const Candidate& x = words[i];
        pool.push_back({x.cost, (int)i, x.label, x.hash, (int)i, false});
        source.push_back({x.support, x.length, s.support_bytes});
    }
    return explore(s, pool, source, result);
}
