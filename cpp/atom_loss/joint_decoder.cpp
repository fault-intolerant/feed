#include "joint_decoder.hpp"

#include <stdexcept>
#include <utility>

namespace feed::atom_loss {
namespace {

// One sector alone, with the moves that keep its class.
SectorCode sector_code(const LossGraph& g, const SparseLines& moves,
                       std::span<const uint32_t> labels, bool second, const RunSettings& runs,
                       std::span<const float> factors) {
    const int first = second ? g.n_primary : 0, last = second ? g.n_cols : g.n_primary;
    const int row = second ? g.n_primary_checks : 0, end = second ? g.n_checks : g.n_primary_checks;
    if (factors.size() != size_t(runs.table) * (last - first))
        throw std::invalid_argument("expected one factor for each run and column");
    std::vector<int> offsets{0}, rows, move_offsets{0}, move_cols;
    for (int j = first; j < last; ++j) {
        for (int e = g.col_offsets[j]; e < g.col_offsets[j + 1]; ++e)
            rows.push_back(g.col_rows[e] - row);
        offsets.push_back(static_cast<int>(rows.size()));
    }
    for (int q = 0; q < moves.size(); ++q) {
        uint32_t label = 0;
        for (int j : moves[q]) label ^= labels[j];
        if (label || moves[q][0] < first || moves[q][0] >= last) continue;
        for (int j : moves[q]) move_cols.push_back(j - first);
        move_offsets.push_back(static_cast<int>(move_cols.size()));
    }
    return {{std::move(offsets), std::move(rows)},
            end - row,
            {std::move(move_offsets), std::move(move_cols)},
            {labels.begin() + first, labels.begin() + last},
            runs,
            factors};
}

}  // namespace

struct JointDecoder::Worker {
    Team team;
    JointShot shot;
    JointSearch search;

    Worker(const JointDecoder& d, int threads, RunSource* runs)
        : team(threads),
          shot(d.graph_, d.cfg_.inference, d.moves_),
          search(team, shot, d.first_, d.second_.get(), d.cfg_, runs) {}
};

JointDecoder::JointDecoder(std::shared_ptr<const LossGraphArrays> graph, SparseLines moves,
                           std::span<const uint32_t> column_labels,
                           const JointSearchSettings& settings, std::span<const RunSettings> runs,
                           std::span<const std::span<const float>> factors)
    : arrays_(std::move(graph)),
      graph_(arrays_->view()),
      moves_(std::move(moves)),
      first_(sector_code(graph_, moves_, column_labels, false, runs[0], factors[0])),
      cfg_(settings) {
    if (graph_.n_primary < graph_.n_cols)
        second_.reset(
            new SectorCode(sector_code(graph_, moves_, column_labels, true, runs[1], factors[1])));
}

std::shared_ptr<JointDecoder::Worker> JointDecoder::worker(int threads, RunSource* runs) const {
    return std::make_shared<Worker>(*this, threads, runs);
}

JointSearch& JointDecoder::search(Worker& w) { return w.search; }

std::vector<double> JointDecoder::energies(const uint8_t* flags, const SparseLines& words) const {
    const std::vector<uint8_t> syndrome(graph_.n_checks);
    JointShot shot(graph_, cfg_.inference, moves_);
    shot.prepare(syndrome.data(), flags);
    shot.prepare_energy();
    JointValleys valleys(shot);
    valleys.start();
    std::vector<double> out;
    for (int i = 0; i < words.size(); ++i) out.push_back(valleys.energy(words[i]));
    return out;
}

}  // namespace feed::atom_loss
