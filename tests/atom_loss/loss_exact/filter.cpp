// Exact probabilities of the outcomes of a small CSS circuit with Pauli errors and lost atoms, for any number of
// rounds and losses. See filter.py.
//
// The state is a sum over branches with different lost atoms. In each branch it is 2^-n sum_g v_g g over a group of
// commuting products of X, Z and free bits, and only the numbers v_g are stored. A Pauli channel multiplies them, a CNOT
// changes the group, a lost atom leaves the elements that do not touch it, and a readout joins pairs of them. Branches
// with the same lost atoms and the same group are added. Parts of the circuit that did not meet yet are separate.

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>
#include <map>
#include <thread>
#include <tuple>
#include <vector>

using Word = uint64_t;
enum Code { reset_z, reset_x, cnot, x_error, z_error, depolarize1, depolarize2, loss1, loss2, read_z, read_x, forget };

struct Op {
    int32_t code, a, b, measurement, flag_a, flag_b;  // flags: of the readouts that end the atoms
    double p, q;
    Word free;  // of a readout: the free bits that are added to its result. Of a reset: to the state
};

// A product of X on some atoms, Z on others, and of the signs of free bits. Every operator is either X or Z type.
struct Row {
    Word x = 0, z = 0, free = 0;
    Row operator^(const Row& o) const { return {x ^ o.x, z ^ o.z, free ^ o.free}; }
    auto operator<=>(const Row&) const = default;
};

struct Branch {
    Word lost = 0;
    std::vector<Row> rows;  // independent products that generate the group
    std::vector<double> v;  // bit i of the index: row i is in the product
};

struct Part {
    Word atoms = 0;
    std::vector<Branch> branches;
};

using Lists = std::vector<uint32_t>;  // each a set of old rows

template <class T>
static std::vector<T> sums(const std::vector<T>& rows) {  // of all subsets
    std::vector<T> out(size_t(1) << rows.size());
    for (size_t i = 0; i < rows.size(); ++i)
        for (size_t c = 0; c < (size_t(1) << i); ++c) out[c | size_t(1) << i] = out[c] ^ rows[i];
    return out;
}

template <class Test>
static std::vector<char> which(const std::vector<Row>& rows, Test test) {  // elements where the bit is odd
    std::vector<char> bits;
    for (const Row& r : rows) bits.push_back(test(r));
    return sums(bits);
}

// Multiplies the elements that act on one of the atoms, with X or with Z
static void scale(Branch& b, Word xs, Word zs, double f) {
    if (f == 1 || !(xs | zs)) return;
    std::vector<char> on(b.v.size());
    auto add = [&](const std::vector<char>& one) { for (size_t i = 0; i < on.size(); ++i) on[i] |= one[i]; };
    for (Word w = xs; w; w &= w - 1) add(which(b.rows, [&](const Row& r) { return (r.x & w & -w) != 0; }));
    for (Word w = zs; w; w &= w - 1) add(which(b.rows, [&](const Row& r) { return (r.z & w & -w) != 0; }));
    const double by[2] = {1, f};
    for (size_t i = 0; i < on.size(); ++i) b.v[i] *= by[int(on[i])];
}

static void choose(Branch& b, const Lists& to) {
    const auto from = sums(to);
    std::vector<double> v(from.size());
    for (size_t i = 0; i < v.size(); ++i) v[i] = b.v[from[i]];
    std::vector<Row> rows;
    for (uint32_t t : to) {
        Row r;
        for (; t; t &= t - 1) r = r ^ b.rows[std::countr_zero(t)];
        rows.push_back(r);
    }
    b.v.swap(v);
    b.rows.swap(rows);
}

// Only the elements where the bit is even
template <class Test>
static void keep(Branch& b, Test test) {
    int pivot = -1;
    Lists to;
    for (int i = 0; i < int(b.rows.size()); ++i) {
        const bool on = test(b.rows[i]);
        if (on && pivot < 0) pivot = i;
        else to.push_back(1u << i | (on ? 1u << pivot : 0));
    }
    if (pivot >= 0) choose(b, to);
}

static void lose(Branch& b, int q) {
    keep(b, [&](const Row& r) { return r.x >> q & 1; });
    keep(b, [&](const Row& r) { return r.z >> q & 1; });
    b.lost |= Word(1) << q;
}

static Word highest(const Row& r) { return r.x ? std::bit_floor(r.x) : r.z ? std::bit_floor(r.z) : std::bit_floor(r.free); }
static bool has(const Row& r, const Row& pivot) {  // the highest bit of the pivot
    return pivot.x ? r.x & highest(pivot) : pivot.z ? r.z & highest(pivot) : r.free & highest(pivot);
}

// Reduced rows, and the old rows in each of them
static std::vector<std::pair<Row, uint32_t>> reduced(const std::vector<Row>& rows) {
    std::vector<std::pair<Row, uint32_t>> out;
    for (size_t i = 0; i < rows.size(); ++i) {
        std::pair now{rows[i], 1u << i};
        for (const auto& [r, k] : out)
            if (has(now.first, r)) now = {now.first ^ r, now.second ^ k};
        if (now.first == Row{}) continue;
        for (auto& [r, k] : out)
            if (has(r, now.first)) r = r ^ now.first, k ^= now.second;
        out.push_back(now);
    }
    std::ranges::sort(out);
    return out;
}

// Reads q in Z (or X). s: the mean of (-1)^result if the state is certain, with the sign of the result
static void read(Branch& b, int q, bool in_x, Word free, double s, bool random_if_lost) {
    const Word bit = Word(1) << q;
    if (b.lost & bit) {
        b.lost ^= bit;
        if (random_if_lost) {
            for (double& v : b.v) v *= 0.5;
            return;
        }
        // The result is 0, as from an atom in the state |0> (or |+>) without errors.
        b.rows.push_back(in_x ? Row{bit, 0, 0} : Row{0, bit, 0});
        const size_t n = b.v.size();
        b.v.resize(2 * n);
        std::copy_n(b.v.begin(), n, b.v.begin() + n);
        s = s < 0 ? -1 : 1;
    }
    keep(b, [&](const Row& r) { return ((in_x ? r.z : r.x) & bit) != 0; });
    const Row seen{in_x ? bit : 0, in_x ? 0 : bit, free};
    const auto on = which(b.rows, [&](const Row& r) { return ((in_x ? r.x : r.z) & bit) != 0; });
    // Is the operator that is read an element? Then the elements come in pairs.
    Row left = seen;
    uint32_t used = 0;
    for (const auto& [r, k] : reduced(b.rows))
        if (has(left, r)) left = left ^ r, used ^= k;
    if (left != Row{}) {  // a random result
        for (size_t c = 0; c < on.size(); ++c) b.v[c] *= on[c] ? 0.5 * s : 0.5;
    } else {
        const int drop = std::countr_zero(used);
        for (size_t c = 0; c < on.size(); ++c)
            if (!(c >> drop & 1)) {
                const double u = b.v[c], w = b.v[c ^ used];
                b.v[c] = on[c] ? 0.5 * (s * u + w) : 0.5 * (u + s * w);
            }
        Lists to;
        for (int i = 0; i < int(b.rows.size()); ++i)
            if (i != drop) to.push_back(1u << i);
        choose(b, to);
    }
    for (Row& r : b.rows)
        if ((in_x ? r.x : r.z) & bit) r = r ^ seen;
}

// Adds the branches with the same lost atoms and the same group
static void merge(Part& part) {
    if (part.branches.size() < 2) return;
    std::map<std::pair<Word, std::vector<Row>>, size_t> seen;
    std::vector<Branch> out;
    for (auto& b : part.branches) {
        if (b.v[0] == 0) continue;
        Lists to;
        for (const auto& [r, k] : reduced(b.rows)) to.push_back(k);
        choose(b, to);
        const auto [it, added] = seen.try_emplace({b.lost, b.rows}, out.size());
        if (added) out.push_back(std::move(b));
        else for (size_t i = 0; i < b.v.size(); ++i) out[it->second].v[i] += b.v[i];
    }
    part.branches.swap(out);
}

static size_t part_of(const std::vector<Part>& parts, int q) {
    size_t i = 0;
    while (!(parts[i].atoms >> q & 1)) ++i;
    return i;
}

static Part& join(std::vector<Part>& parts, size_t a, size_t b) {
    if (a == b) return parts[a];
    auto i = parts.begin() + a, j = parts.begin() + b;
    Part whole{i->atoms | j->atoms, {}};
    for (const auto& s : i->branches)
        for (const auto& t : j->branches) {
            Branch w{s.lost | t.lost, s.rows, std::vector<double>(s.v.size() * t.v.size())};
            w.rows.insert(w.rows.end(), t.rows.begin(), t.rows.end());
            for (size_t m = 0; m < t.v.size(); ++m)
                for (size_t l = 0; l < s.v.size(); ++l) w.v[m * s.v.size() + l] = s.v[l] * t.v[m];
            whole.branches.push_back(std::move(w));
        }
    parts.erase(std::max(i, j));
    parts.erase(std::min(i, j));
    parts.push_back(std::move(whole));
    return parts.back();
}

static void step(std::vector<Part>& parts, const Op& o, const uint8_t* results, const uint8_t* flags, bool random_if_lost) {
    const Word a = o.a < 0 ? 0 : Word(1) << o.a, b = o.b < 0 ? 0 : Word(1) << o.b;
    if (o.code == reset_z || o.code == reset_x) {
        Branch s;
        s.rows.push_back(o.code == reset_z ? Row{0, a, o.free} : Row{a, 0, o.free});
        s.v = {1, 1};
        parts.push_back({a, {std::move(s)}});
        return;
    }
    if (o.code == forget) {  // the sum over a free bit that no other readout needs
        size_t first = parts.size();
        for (size_t i = 0; i < parts.size(); ++i) {
            const auto& all = parts[i].branches;
            if (!std::ranges::any_of(all, [&](auto& s) { return std::ranges::any_of(s.rows, [&](auto& r) { return r.free & o.free; }); })) continue;
            if (first == parts.size()) first = i;
            else join(parts, first, i), i = size_t(-1), first = parts.size();  // look again, the order has changed
        }
        if (first == parts.size()) return;
        for (auto& s : parts[first].branches) keep(s, [&](const Row& r) { return (r.free & o.free) != 0; });
        merge(parts[first]);
        return;
    }
    Part& part = join(parts, part_of(parts, o.a), part_of(parts, o.b < 0 ? o.a : o.b));
    auto& all = part.branches;
    switch (o.code) {
        case cnot:
            for (auto& s : all)
                if (!(s.lost & (a | b))) {
                    for (Row& w : s.rows) w.x ^= w.x & a ? b : 0, w.z ^= w.z & b ? a : 0;
                }
            break;
        case x_error:
        case z_error:
            for (auto& s : all)
                if (!(s.lost & a)) scale(s, o.code == z_error ? a : 0, o.code == x_error ? a : 0, 1 - 2 * o.p);
            break;
        case depolarize1:
            for (auto& s : all) scale(s, a & ~s.lost, a & ~s.lost, 1 - 4 * o.p / 3);
            break;
        case depolarize2:
            for (auto& s : all)
                if (const Word here = (a | b) & ~s.lost; here == (a | b) || o.q) scale(s, here, here, 1 - 16 * o.p / 15);
            break;
        case loss1:
        case loss2: {
            std::vector<Branch> now;
            const double both = o.q * o.p + (1 - o.q) * o.p * o.p;
            for (auto& s : all) {
                const bool one = !(s.lost & a), two = b && !(s.lost & b);
                auto add = [&](bool u, bool w, double p) {
                    if (!p || (u && !flags[o.flag_a]) || (w && !flags[o.flag_b])) return;
                    Branch t = s;
                    if (u) lose(t, o.a);
                    if (w) lose(t, o.b);
                    for (double& v : t.v) v *= p;
                    now.push_back(std::move(t));
                };
                if (one && two) add(0, 0, 1 - 2 * o.p + both), add(1, 0, o.p - both), add(0, 1, o.p - both), add(1, 1, both);
                else if (one || two) add(0, 0, 1 - o.p), add(one, two, o.p);
                else now.push_back(std::move(s));
            }
            all.swap(now);
            merge(part);
            break;
        }
        default:
            if (flags[o.flag_a]) std::erase_if(all, [&](const Branch& s) { return !(s.lost & a); });
            for (auto& s : all) read(s, o.a, o.code == read_x, o.free, (results[o.measurement] ? -1 : 1) * (1 - 2 * o.p), random_if_lost);
            merge(part);
            part.atoms &= ~a;
    }
}

// The probability of every class of results of every shot. results: for each shot and class one row
extern "C" void exact_filter(int n_ops, const Op* ops, int n_measurements, int n_flags, int shots, int classes, int split,
                             const uint8_t* results, const uint8_t* flags, int random_if_lost, int threads, double* out) {
    std::atomic<int> next{0};
    auto work = [&] {
        for (int i; (i = next++) < shots;) {
            std::vector<Part> parts;
            const uint8_t* mine = results + size_t(i) * classes * n_measurements;
            auto run = [&](std::vector<Part>& p, int from, int to, const uint8_t* r) {
                for (int k = from; k < to; ++k) step(p, ops[k], r, flags + size_t(i) * n_flags, random_if_lost);
            };
            run(parts, 0, split, mine);
            for (int c = 0; c < classes; ++c) {
                auto rest = parts;
                run(rest, split, n_ops, mine + size_t(c) * n_measurements);
                double p = 1;
                for (const auto& q : rest) {
                    double sum = 0;
                    for (const auto& b : q.branches) sum += b.v[0];
                    p *= sum;
                }
                out[size_t(i) * classes + c] = p;
            }
        }
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < threads; ++t) pool.emplace_back(work);
    work();
    for (auto& t : pool) t.join();
}
