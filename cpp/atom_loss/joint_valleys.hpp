#pragma once
#include <array>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../flat_hash.hpp"
#include "../sparse_lines.hpp"
#include "connected_parts.hpp"
#include "joint_inference.hpp"
#include "loss_graph.hpp"
#include "loss_times.hpp"

namespace feed::atom_loss {

/// The averaged DEM of one sector. Columns that are more likely hit than not are flipped, `flips`
/// lists them, and `priors` belongs to the flipped columns. Both count from the first column of the
/// sector.
struct Channel {
    std::vector<double> priors;
    std::vector<int> flips;
};

/// The inference for one shot, and what the energies of words need. Many JointValleys can read it.
class JointShot {
  public:
    /// The borrowed arrays must outlive this object. moves: stabilizers of low weight.
    JointShot(const LossGraph& graph, const JointInference::Settings& settings,
              const SparseLines& moves);
    /// The syndrome and the flags are borrowed.
    void prepare(const uint8_t* syndrome, const uint8_t* flags);
    /// Some iterations of the inference, or some more. If it does not go on, only the channel of
    /// the first sector follows.
    void infer(bool goes_on = true);
    /// Once for a prepared shot, before the first energy. This needs nothing but the flags.
    void prepare_energy();
    /// Channel of a sector if nothing is known about the word of the other one.
    Channel free_channel(int sector) const;
    const SparseLines& moves() const { return moves_; }
    uint64_t move_hash(int move) const { return move_hash_[move]; }  // see support_hash
    const Links& links() const {
        return links_;
    }  // changes that are not linked are taken as independent
    int split() const { return split_; }                // first column of the second sector
    int split_checks() const { return split_checks_; }  // and its first check

  private:
    friend class JointValleys;
    struct Partner {
        int pair, column;
        double gain;  // see gain_
        double rate;  // probability of the common source
    };
    int split_, split_checks_;
    LossGraph g_;
    const JointInference::Settings& settings_;
    const SparseLines& moves_;
    std::vector<std::array<int, 4>> filled_moves_;  // with n_cols, a column that costs nothing
    SparseLines moves_at_;
    Links links_;
    std::vector<uint64_t> move_hash_;
    LossTimes times_;
    JointInference inference_;
    const uint8_t* syndrome_ = nullptr;
    std::vector<double>
        quiet_;  // probability of every column that no random bit acts on it, given the flags

    LossTimes::State state_;                   // the sum over the loss times without faults
    std::vector<double> place_quiet_, sites_;  // see LossTimes::quiet, for this sum
    std::vector<double> hidden_;  // probability that a random bit covers a quiet column
    std::vector<double> lone_;    // bias of a column without a visible partner
    std::vector<double> odds_;    // ln odds of no fault for this bias, 0 for a fair column
    std::vector<double> cost_;    // the same with the random bits that perhaps cover the column
    std::vector<double> rate_;    // probability of a fault, for known loss times
    std::vector<double>
        gain_;  // factor of a pair of faults from its common source, given the flags alone
    std::vector<int> partner_start_;
    std::vector<Partner> partners_;    // by column, those with a gain
    std::vector<double> source_bias_;  // of the columns, from all their sources
    std::span<const Partner> partners(int j) const {
        return {partners_.data() + partner_start_[j], partners_.data() + partner_start_[j + 1]};
    }
    void add_partners();
    // Rate of faults on one column of a pair from its source, if nothing shows on the other one.
    double hidden_pair(int pair, int side) const;
    Range sector(int s) const {
        return s ? Range{split_, g_.n_cols, split_checks_, g_.n_checks}
                 : Range{0, split_, 0, split_checks_};
    }
};

/// Energies of words of both CSS sectors for one shot, and searches with them. A word lists its
/// columns in the joint index, sorted.
///
/// The energy of a word is -ln P(word and loss flags), summed over the loss times and over the
/// sources of the faults. A Pauli source hits one column, or one in each sector. Its two faults can
/// also come from separate sources, and one of them can hide behind a random bit. The rate of these
/// hidden faults is approximate: it takes the probability that a random bit covers a column from
/// the flags alone, and not from the word.
///
/// The descent compares many words. There, the gain of a visible pair also comes from the flags
/// alone.
class JointValleys {
  public:
    /// A local minimum of the energy
    struct Valley {
        double energy;
        std::vector<int> word;
    };
    static constexpr double kMinChange = 1e-9;  // of a descent
    static constexpr double kSumWindow = 6.5;   // for the change of the energy by a move in a sum
    explicit JointValleys(const JointShot& shot);
    /// After every JointShot::prepare_energy
    void start();

    double energy(std::span<const int> word);
    /// Descent to a local minimum: always to the lowest word one move away. This depends on nothing
    /// but the word. The reference holds until the next call.
    const Valley& minimize(std::span<const int> word);
    /// The moves with a column of the word that raise its energy by less than `limit`, at most
    /// kSumWindow, and by how much. For the descent the change must be below `limit` too. For a
    /// change of a word: only the moves that are linked to it, and only if their sum with the
    /// change is not known yet.
    struct Step {
        int move;
        double change;
    };
    struct Around {
        std::span<const char> marks;  // of what is linked to the change
        uint64_t hash;                // of the change
        const FlatHashSet& known;     // hashes of the sums
    };
    std::vector<Step> steps(std::span<const int> word, double limit = kSumWindow,
                            const Around* around = nullptr);
    /// Channel of a sector for a known word of the other one. `word` holds no other columns.
    void known_channel(std::span<const int> word, int sector, Channel& out);
    /// Channel of a sector near a word of both sectors: the changes of its energy by single flips,
    /// with the gains of pairs from the flags alone
    void near_channel(std::span<const int> word, int sector, Channel& out);

  private:
    const JointShot& shot_;
    const LossGraph& g_;
    const SparseLines &moves_, &moves_at_;

    // Energies and sums over the loss times, kept by a hash
    FlatHashSet known_sums_{1024};
    std::vector<double> sums_;
    template <class Sum>
    double known(uint64_t key, Sum&& sum);
    double new_energy(std::span<const int> word);
    JointInference inference_;

    // The present word
    std::vector<int> word_;
    std::vector<char> hit_, other_hit_;  // the second one: of the word of new_energy, else 0
    LossTimes::State now_;               // the sum over the loss times
    std::vector<double> quiet_, sites_;  // see LossTimes::quiet, for this sum
    // For looks at words near another one, the base: a copy of its sum, and the probabilities that
    // nothing covers a column. The sum changes with the word and comes back.
    struct Look {
        const LossTimes::State& base;
        const std::vector<double>&base_quiet, &base_sites;
        LossTimes::State sum = {}, copy = {};  // copy: of the sum, but for its parts `changed`
        std::vector<double> quiet = {}, sites = {};  // of the known changed parts
        std::vector<char> known = {};
        std::vector<int> parts = {};
    };
    Look none_, near_;  // near the word without faults, and near the present word
    double open(Look& x, std::span<const int> places);
    void close(Look& x);
    static double uncovered(double quiet, double bias) {
        return quiet / (quiet + (1 - quiet) / (1 + bias));
    }
    double uncovered(Look& x, int place);
    double uncovered(Look& x, int a, int b);
    double pair_gain(Look& x, int a, const JointShot::Partner& partner);
    static constexpr double kLeastUncovered = 1e-9;
    std::vector<uint64_t> content_;  // by group of atoms: a hash of the group and its faults
    std::vector<char> is_open_;      // by group, see sum_times and energy
    std::vector<double> cost_;       // of a flip of one column, without common sources
    std::vector<double> rise_;       // ln of 1 + the sum of the gains of the hit partners
    // Of a move with a hit column, on the energy
    struct Effect {
        double change;  // or a lower bound
        int move;
        bool exact;
    };
    std::vector<Effect> low_;  // those with a change below kSumWindow, in any order
    std::vector<int> place_;   // of the moves in low_, or -1
    std::vector<uint8_t>
        hits_;  // of the moves: how many columns are hit. In `refresh` also `waits`
    static constexpr uint8_t waits = 128;
    // Groups of atoms that can cover several columns of a move
    struct Joined {
        int group;
        uint32_t columns;  // as bits
        bool one_atom;     // covers all these columns
    };
    struct JoinedOf {  // a move
        uint32_t shot;
        int first, count;  // in joined_
    };
    std::vector<Joined> joined_;
    std::vector<JoinedOf> joined_of_;
    void join(int q);
    std::span<const Joined> joined(int q) const {
        return std::span(joined_).subspan(joined_of_[q].first, joined_of_[q].count);
    }
    std::vector<int> stale_, old_;  // columns, and their moves, whose effects are old
    std::vector<char> is_stale_;
    void forget(int column);
    void set_costs(int part);
    void sum_times(std::span<const int> groups);
    void flip(std::span<const int> columns);
    double change(const Effect& least);
    Effect least_change(int q);
    void refresh();
    bool descend();

    // Minima, the words on all ways to them, and the minimum at the end of each way
    std::vector<Valley> found_;
    FlatHashSet ways_{1024};
    std::vector<int> ends_;

    // Scratch space.
    std::vector<std::pair<double, int>> open_;
    std::vector<int> node_, nodes_, next_, flips_, groups_;
    std::vector<std::vector<int>> faults_;  // by group
    std::vector<uint64_t> group_hash_;
    std::vector<int> places_;
    std::vector<double> factors_, scratch_;
    std::vector<uint32_t> done_;
    uint32_t stamp_ = 0;
    std::vector<double> then_quiet_, then_sites_;
    std::vector<char> has_pair_;  // by group

    // The pairs of the present word with a common source. version_: of the columns, counts the
    // changes of cost_. A gain is still right if the sum of its two versions is the same.
    uint32_t shots_ = 0;
    std::vector<uint32_t> version_;
    std::vector<uint64_t> pair_version_;  // by pair
    std::vector<double> pair_gain_;
    std::vector<int> paired_;
    void find_pairs();
    double exact_change(std::span<const int> move);

    // In hit_: 1 for a hit column, and `flipped` if it is flipped next
    static constexpr char flipped = 2;
    static bool is_hit_after(char hit) { return (hit & 1) != hit >> 1; }
    struct Gains {
        double before, after;
    };
    std::vector<std::vector<std::pair<int, Gains>>> links_;
    std::vector<uint64_t> linked_;  // the same as bits
    std::unordered_map<uint64_t, double> rests_;
    template <class Gain>
    void connect(int start, Gain&& gain);
    template <double Gains::* Side>
    double matchings(uint64_t left);
    template <double Gains::* Side>
    double all_matchings(uint64_t columns);
    template <class Gain>
    double pair_change(int start, Gain&& gain);
    double pair_change(std::span<const int> move);
    template <class Gain>
    double pair_term(std::span<const int> word, Gain&& gain);
};

}  // namespace feed::atom_loss
