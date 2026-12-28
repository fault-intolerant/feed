// The host side of the estimator for batches without NumPy, for one worker: what GpuEstimator in estimator.py does
// otherwise, with the same results. The calls release Python's lock, so that the workers overlap. native.py has the types
// of these functions.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr double kUnit = 1048576;             // COST_UNIT
constexpr int64_t kFar = (int64_t)1 << 50;  // FAR
constexpr uint32_t kNone = UINT32_MAX;
enum Cause { kFine = 0, kWords = 4, kPairs = 6 };  // of CAUSES in estimator.py

struct Word {
    int64_t cost, slot;
    uint64_t label, hash;
    int32_t number;  // in the store on the GPU
    uint8_t old;     // was a parent already
};

bool before(const Word& a, const Word& b) { return a.cost != b.cost ? a.cost < b.cost : a.slot < b.slot; }

/// Sorts the words from `first` on into the sorted ones before them; those of equal cost and slot keep their order.
void put_in_order(std::vector<Word>& pool, size_t first) {
    if (pool.size() - first > 64) {
        std::stable_sort(pool.begin() + first, pool.end(), before);
        std::inplace_merge(pool.begin(), pool.begin() + first, pool.end(), before);
        return;
    }
    for (size_t i = std::max<size_t>(first, 1); i < pool.size(); ++i) {
        if (!before(pool[i], pool[i - 1])) continue;
        const Word x = pool[i];
        const size_t at = std::upper_bound(pool.begin(), pool.begin() + i, x, before) - pool.begin();
        std::memmove(&pool[at + 1], &pool[at], (i - at) * sizeof(Word));
        pool[at] = x;
    }
}

/// Which 64-bit values have come already, of few.
class Seen {
public:
    void clear(size_t values) {
        size_t size = 64;
        while (size < 2 * values) size *= 2;
        if (size > at_.size()) at_.assign(size, 0), value_.resize(size), round_ = 0;
        if (++round_ == 0) std::fill(at_.begin(), at_.end(), 0), round_ = 1;
        mask_ = at_.size() - 1;
    }
    bool add(uint64_t x) {  // whether it is new
        for (size_t i = (x * 0x9E3779B97F4A7C15ull) >> 32;; ++i) {
            i &= mask_;
            if (at_[i] != round_) {
                at_[i] = round_, value_[i] = x;
                return true;
            }
            if (value_[i] == x) return false;
        }
    }

private:
    std::vector<uint32_t> at_;
    std::vector<uint64_t> value_;
    uint32_t round_ = 0;
    size_t mask_ = 0;
};

}  // namespace

extern "C" {
#pragma GCC visibility push(default)  // for native.py, which finds them by their names

/// The margin gate. explored: the shots that it does not settle. Returns their number.
int64_t settle(int64_t shots, const int64_t* start, const int64_t* cost, const uint64_t* label, const uint64_t* hash,
               double gate, double lone, uint64_t* out_label, uint8_t* explored) {
    int64_t open = 0;
    for (int64_t s = 0; s < shots; ++s) {
        const int64_t first = start[s], last = start[s + 1];
        const int64_t lead = std::min_element(cost + first, cost + last) - cost;
        bool equal = true;
        int64_t second = kFar;
        for (int64_t i = first; i < last; ++i) {
            equal &= hash[i] == hash[lead];
            if (label[i] != label[lead]) second = std::min(second, cost[i]);
        }
        bool settled = equal;
        if (gate > 0)
            settled |= second == kFar ? cost[lead] / kUnit < lone : (second - cost[lead]) / kUnit > gate;
        out_label[s] = label[lead];
        explored[s] = !settled;
        open += !settled;
    }
    return open;
}

#pragma GCC visibility pop

struct Pools {  // of up to SHOTS shots, for GpuEstimator._explore_native
    std::vector<std::vector<Word>> pool;  // of each shot, in order
    int64_t most, classes, seeds, cutoff;  // parents; other classes with one more; words of a class to start from; a cost
    std::vector<std::vector<int>> chosen;
    Seen seen;
    // for the kernels; native.py makes arrays of them
    std::vector<int64_t> pairs, parent_cost, seed_cost;
    std::vector<int32_t> parents, parent_word, num_seeds, seed_word;
    std::vector<uint64_t> parent_hash, parent_label, seed_hash, class_label;
    std::vector<uint8_t> parent_old;
    std::vector<int64_t> class_shot, class_slot;
    std::vector<int64_t> contest_shot;
    std::vector<int32_t> crowded, first, shot, slot, first_seed, order;
};

struct Parents {
    int64_t number, total;  // of the parents, and of their pairs
    const int64_t* pairs; const int32_t* parents; const int32_t* word; const int64_t* cost; const uint64_t* hash;
    const uint64_t* label; const uint8_t* old;
};

struct Classes {
    int64_t number;
    const int64_t* shot; const uint64_t* label; const int64_t* slot; const int32_t* num_seeds;
    const int32_t* seed_word; const int64_t* seed_cost; const uint64_t* seed_hash;
};

struct Contest {
    int64_t shots, classes, seeds, crowded;
    const int64_t* index;  // of the shots
    const int32_t* first; const int32_t* shot; const int32_t* slot; const uint64_t* label; const int32_t* first_seed;
    const int32_t* seed_word; const int64_t* seed_cost; const uint64_t* seed_hash;
    const int32_t* crowded_shots;  // with more than `most` classes
    const int32_t* order;
};

#pragma GCC visibility push(default)
Pools* pools_new(int64_t parents, int64_t classes, int64_t seeds, int64_t cutoff) {
    Pools* const p = new Pools;
    p->most = std::max<int64_t>(2, parents), p->classes = classes, p->seeds = seeds, p->cutoff = cutoff;
    return p;
}
void pools_delete(Pools* p) { delete p; }

/// The distinct words of these shots: index, their places in the arrays, and shot, 0 .. shots - 1.
/// Returns their number.
int64_t pools_start(Pools* p, int64_t shots, const int64_t* todo, const int64_t* start, const int64_t* cost,
                    const uint64_t* label, const uint64_t* hash, int64_t* index, int32_t* shot) {
    int64_t count = 0;
    p->pool.resize(std::max<size_t>(p->pool.size(), shots));
    p->chosen.resize(p->pool.size());
    for (int64_t s = 0; s < shots; ++s) {
        const int64_t first = start[todo[s]], last = start[todo[s] + 1];
        auto& pool = p->pool[s];
        pool.clear();
        p->seen.clear(last - first);
        for (int64_t i = first; i < last; ++i) {
            if (!p->seen.add(hash[i])) continue;
            pool.push_back({cost[i], i - first, label[i], hash[i], (int32_t)count, 0});
            index[count] = i, shot[count++] = (int32_t)s;
        }
        put_in_order(pool, 0);
    }
    return count;
}

/// The parents of the next pass, with at most `room` pairs.
void pools_parents(Pools* p, int64_t shots, int64_t room, int32_t* failed, Parents* out) {
    p->pairs.assign(1, 0), p->parents.assign(1, 0);
    p->parent_word.clear(), p->parent_cost.clear(), p->parent_hash.clear(), p->parent_label.clear();
    p->parent_old.clear();
    int64_t total = 0;
    for (int64_t s = 0; s < shots; ++s) {
        auto& pool = p->pool[s];
        auto& chosen = p->chosen[s];
        chosen.clear();
        if (!failed[s]) {
            // the cheapest words, and the cheapest one of each of the next classes
            p->seen.clear(pool.size());
            bool fresh = false;
            for (size_t i = 0; i < pool.size() && (int64_t)chosen.size() < p->most + p->classes; ++i)
                if (p->seen.add(pool[i].label) || (int64_t)i < p->most) {
                    chosen.push_back((int)i);
                    fresh |= !pool[i].old;
                }
            if (!fresh) chosen.clear();
        }
        const int64_t number = (int64_t)chosen.size(), pairs = number * (number - 1) / 2;
        total += pairs;
        if (pairs && (total > room || number > 1 << 16)) {
            failed[s] = kPairs;
            chosen.clear();
        }
        const size_t before = p->parent_old.size();
        for (const int i : chosen) {
            const Word& x = pool[i];
            p->parent_word.push_back(x.number), p->parent_cost.push_back(x.cost), p->parent_hash.push_back(x.hash);
            p->parent_label.push_back(x.label), p->parent_old.push_back(x.old);
        }
        if (p->parent_old.size() > before) {  // old: a parent of the last pass
            for (Word& x : pool) x.old = 0;
            for (const int i : chosen) pool[i].old = 1;
        }
        const int64_t kept = (int64_t)chosen.size();
        p->parents.push_back((int32_t)p->parent_word.size());
        p->pairs.push_back(p->pairs.back() + kept * (kept - 1) / 2);
    }
    *out = {(int64_t)p->parent_word.size(), p->pairs.back(), p->pairs.data(), p->parents.data(), p->parent_word.data(),
            p->parent_cost.data(), p->parent_hash.data(), p->parent_label.data(), p->parent_old.data()};
}

/// Add the words count .. total - 1 that the kernels have found. origin: the first pair of each word.
void pools_children(Pools* p, int64_t shots, int64_t count, int64_t total, int64_t, const uint32_t* origin,
                    const int32_t* shot, const int64_t* cost, const uint64_t* label, const uint64_t* hash,
                    int32_t* failed) {
    const uint32_t* const pair = origin + count;
    std::vector<int32_t> begin(shots + 1, 0), found(total - count);
    for (int64_t k = count; k < total; ++k) ++begin[shot[k] + 1];
    for (int64_t s = 0; s < shots; ++s) begin[s + 1] += begin[s];
    std::vector<int32_t> next(begin.begin(), begin.end() - 1);
    for (int64_t k = count; k < total; ++k) found[next[shot[k]]++] = (int32_t)(k - count);
    for (int64_t s = 0; s < shots; ++s) {
        if (failed[s] || begin[s] == begin[s + 1]) continue;
        const auto first = found.begin() + begin[s], last = found.begin() + begin[s + 1];
        std::sort(first, last, [&](int a, int b) { return pair[a] != pair[b] ? pair[a] < pair[b] : a < b; });
        auto& pool = p->pool[s];
        const auto& chosen = p->chosen[s];
        const size_t sorted = pool.size();
        for (auto i = first; i != last; ++i) {
            if (pair[*i] == kNone) {
                failed[s] = kWords;
                break;
            }
            const int64_t slot = std::min(pool[chosen[pair[*i] >> 16]].slot, pool[chosen[pair[*i] & 0xffff]].slot);
            const int64_t k = count + *i;
            const Word x = {cost[k], slot, label[k], hash[k], (int32_t)k, 0};
            pool.push_back(x);
        }
        put_in_order(pool, sorted);
    }
}

#pragma GCC visibility pop
}  // extern "C"

namespace {

/// label: the class of the cheapest word of each shot. visit(shot, pool, labels, slots, members) for the shots that have
/// several classes to compare: these in the order of their cheapest words, and the words to start from of each.
template <typename V>
void each_contest(const Pools* p, int64_t shots, const int32_t* failed, uint64_t* label, V visit) {
    std::vector<uint64_t> labels;
    std::vector<int64_t> slots;
    std::vector<std::vector<int>> members;
    for (int64_t s = 0; s < shots; ++s) {
        const auto& pool = p->pool[s];
        if (failed[s] || pool.empty()) continue;
        label[s] = pool[0].label;
        labels.clear(), slots.clear();
        for (int i = 0; i < (int)pool.size(); ++i) {
            const Word& x = pool[i];
            const size_t c = std::find(labels.begin(), labels.end(), x.label) - labels.begin();
            if (c == labels.size()) {
                if (x.cost > pool[0].cost + p->cutoff) continue;  // so are all words of this class that follow
                labels.push_back(x.label), slots.push_back(x.slot);
                if (members.size() < labels.size()) members.emplace_back();
                members[c].clear();
            }
            slots[c] = std::min(slots[c], x.slot);
            if ((int64_t)members[c].size() < p->seeds) members[c].push_back(i);
        }
        if (labels.size() > 1) visit(s, pool, labels, slots, members);
    }
}

}  // namespace

extern "C" {
#pragma GCC visibility push(default)

/// The classes to compare; see each_contest.
void pools_classes(Pools* p, int64_t shots, const int32_t* failed, uint64_t* label, Classes* out) {
    p->class_shot.clear(), p->class_label.clear(), p->class_slot.clear(), p->num_seeds.clear();
    p->seed_word.clear(), p->seed_cost.clear(), p->seed_hash.clear();
    each_contest(p, shots, failed, label, [&](int64_t s, const auto& pool, const auto& labels, const auto& slots,
                                              const auto& members) {
        for (size_t c = 0; c < labels.size(); ++c) {
            p->class_shot.push_back(s), p->class_label.push_back(labels[c]), p->class_slot.push_back(slots[c]);
            p->num_seeds.push_back((int32_t)members[c].size());
            for (int64_t k = 0; k < p->seeds; ++k) {
                const Word& x = pool[members[c][std::min<size_t>(k, members[c].size() - 1)]];
                p->seed_word.push_back(x.number), p->seed_cost.push_back(x.cost), p->seed_hash.push_back(x.hash);
            }
        }
    });
    *out = {(int64_t)p->class_shot.size(), p->class_shot.data(), p->class_label.data(), p->class_slot.data(),
            p->num_seeds.data(), p->seed_word.data(), p->seed_cost.data(), p->seed_hash.data()};
}

/// The same for compare_classes in estimator.cu: shots are numbered as they come, and the seeds follow each other.
/// order: the classes, those of a shot together. The shots whose two best classes cost about the same go first, as they
/// often take the longest, and nothing else is left to do while the last shots end.
void pools_contest(Pools* p, int64_t shots, const int32_t* failed, uint64_t* label, int64_t most, Contest* out) {
    p->contest_shot.clear(), p->crowded.clear(), p->shot.clear(), p->slot.clear(), p->class_label.clear();
    p->first.assign(1, 0), p->first_seed.assign(1, 0);
    p->seed_word.clear(), p->seed_cost.clear(), p->seed_hash.clear();
    each_contest(p, shots, failed, label, [&](int64_t s, const auto& pool, const auto& labels, const auto& slots,
                                              const auto& members) {
        if ((int64_t)labels.size() > most) {
            p->crowded.push_back((int32_t)s);
            return;
        }
        for (size_t c = 0; c < labels.size(); ++c) {
            p->shot.push_back((int32_t)p->contest_shot.size()), p->slot.push_back((int32_t)slots[c]);
            p->class_label.push_back(labels[c]);
            for (const int i : members[c]) {
                const Word& x = pool[i];
                p->seed_word.push_back(x.number), p->seed_cost.push_back(x.cost), p->seed_hash.push_back(x.hash);
            }
            p->first_seed.push_back((int32_t)p->seed_word.size());
        }
        p->contest_shot.push_back(s), p->first.push_back((int32_t)p->shot.size());
    });
    constexpr int kParts = 64;  // of the costs up to the cutoff
    const auto part = [&](size_t k) {
        const int32_t* const seed = p->first_seed.data() + p->first[k];
        const double gap = (double)(p->seed_cost[seed[1]] - p->seed_cost[seed[0]]);
        return std::min(kParts - 1, (int)(kParts * gap / (double)std::max<int64_t>(1, p->cutoff)));
    };
    int32_t place[kParts + 1] = {};
    for (size_t k = 0; k < p->contest_shot.size(); ++k) place[part(k) + 1] += p->first[k + 1] - p->first[k];
    for (int i = 0; i < kParts; ++i) place[i + 1] += place[i];
    p->order.resize(p->shot.size());
    for (size_t k = 0; k < p->contest_shot.size(); ++k) {
        int32_t& at = place[part(k)];
        for (int32_t c = p->first[k]; c < p->first[k + 1]; ++c) p->order[at++] = c;
    }
    *out = {(int64_t)p->contest_shot.size(), (int64_t)p->shot.size(), (int64_t)p->seed_word.size(),
            (int64_t)p->crowded.size(), p->contest_shot.data(), p->first.data(), p->shot.data(), p->slot.data(),
            p->class_label.data(), p->first_seed.data(), p->seed_word.data(), p->seed_cost.data(), p->seed_hash.data(),
            p->crowded.data(), p->order.data()};
}

#pragma GCC visibility pop
}  // extern "C"
