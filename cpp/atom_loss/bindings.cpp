#include "../bindings.hpp"

#include <pybind11/stl.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "batch_decoder.hpp"
#include "loss_graph.hpp"
#include "loss_times.hpp"
#include "run_queue.hpp"
#include "simulator.hpp"

namespace py = pybind11;
using namespace pybind11::literals;

namespace feed::atom_loss {
namespace {

template <typename T>
Array<T> matrix(size_t rows, size_t columns) {
    return Array<T>(std::vector<size_t>{rows, columns});
}

template <typename T>
void need_columns(const Array<T>& array, int columns, const char* name) {
    if (array.ndim() != 2 || array.shape(1) != columns)
        throw std::invalid_argument(std::string(name) + " must have " + std::to_string(columns) +
                                    " columns");
}

/// Lists of columns, each of them sorted
SparseLines to_words(const Array<int>& offsets, const Array<int>& columns, int num_columns) {
    SparseLines words = to_lines(offsets, columns);
    if (offsets.size() < 1 || offsets.at(0) != 0 || words.offset(words.size()) != columns.size())
        throw std::invalid_argument("the offsets do not fit to the columns");
    for (int i = 0; i < words.size(); ++i) {
        if (words.length(i) < 0) throw std::invalid_argument("the offsets must not decrease");
        for (int last = -1; int j : words[i]) {
            if (j <= last || j >= num_columns)
                throw std::invalid_argument("a word must list different columns in order");
            last = j;
        }
    }
    return words;
}

void bind_simulator(py::module_& m) {
    py::class_<SimCircuit>(m, "LossSimulator")
        .def(py::init([](int num_qubits, int num_measurements, int num_flags, bool random_if_lost,
                         const Array<int>& instructions, const Array<double>& arguments,
                         const Array<int>& targets, const std::array<int, 3>& num_parities,
                         const Array<int>& parity_offsets, const Array<int>& measurements) {
                 need_columns(instructions, 4, "instructions");
                 need_columns(arguments, 2, "arguments");
                 if (instructions.shape(0) != arguments.shape(0))
                     throw std::invalid_argument("expected the arguments of every instruction");
                 SimCircuit circuit{num_qubits,   num_measurements,
                                    num_flags,    random_if_lost,
                                    {},           to_vector(targets),
                                    num_parities, to_lines(parity_offsets, measurements)};
                 int first = 0;
                 for (py::ssize_t i = 0; i < instructions.shape(0); ++i) {
                     const int* x = instructions.data(i, 0);
                     circuit.instructions.push_back({static_cast<SimOp>(x[0]), x[1] != 0, x[2],
                                                     first, x[3], arguments.at(i, 0),
                                                     arguments.at(i, 1)});
                     first += x[3];
                 }
                 circuit.check();
                 return circuit;
             }),
             "num_qubits"_a, "num_measurements"_a, "num_flags"_a, "random_if_lost"_a,
             "instructions"_a, "arguments"_a, "targets"_a, "num_parities"_a, "parity_offsets"_a,
             "measurements"_a)
        .def(
            "sample",
            [](const SimCircuit& self, int shots, uint64_t seed, bool onsets, int threads) {
                if (shots < 0 || threads < 1)
                    throw std::invalid_argument("expected shots >= 0 and threads >= 1");
                std::array<Array<uint8_t>, 3> parities;
                SimResults out{};
                for (size_t k = 0; k < parities.size(); ++k) {
                    parities[k] = matrix<uint8_t>(shots, self.num_parities[k]);
                    out.parities[k] = parities[k].mutable_data();
                }
                auto flags = matrix<uint8_t>(shots, self.num_flags);
                out.flags = flags.mutable_data();
                std::optional<Array<int32_t>> lost_at;
                if (onsets) {
                    lost_at = matrix<int32_t>(shots, self.num_flags);
                    out.onsets = lost_at->mutable_data();
                }
                SignalCheck signals;
                {
                    const py::gil_scoped_release release;
                    simulate(self, shots, seed, threads, out, std::ref(signals));
                }
                signals.rethrow();
                return py::make_tuple(parities[0], parities[1], parities[2], flags, lost_at);
            },
            "shots"_a, "seed"_a, "onsets"_a, "threads"_a);
}

void bind_graph(py::module_& m) {
    py::class_<LossGraphArrays, std::shared_ptr<LossGraphArrays>>(m, "LossGraph")
        .def(py::init([](int n_primary, int n_primary_checks, const Array<int>& row_offsets,
                         const Array<int>& row_cols, const Array<int>& col_offsets,
                         const Array<int>& col_rows, const Array<int>& time_offsets,
                         const Array<int>& partners, const Array<double>& time_prior,
                         const Array<double>& ratios, const Array<int>& mask_offsets,
                         const Array<int>& mask_cols, const Array<int>& active_offsets,
                         const Array<int>& active_slots, const Array<int>& guard_sources,
                         const Array<double>& private_bias, const Array<int>& pair_cols,
                         const Array<double>& pair_bias) {
                 auto graph = std::make_shared<LossGraphArrays>(LossGraphArrays{
                     n_primary, n_primary_checks, to_vector(row_offsets), to_vector(row_cols),
                     to_vector(col_offsets), to_vector(col_rows), to_vector(time_offsets),
                     to_vector(partners), to_vector(time_prior), to_vector(ratios),
                     to_vector(mask_offsets), to_vector(mask_cols), to_vector(active_offsets),
                     to_vector(active_slots), to_vector(guard_sources), to_vector(private_bias),
                     to_vector(pair_cols), to_vector(pair_bias)});
                 graph->view();  // checks them
                 return graph;
             }),
             py::kw_only(), "n_primary"_a, "n_primary_checks"_a, "row_offsets"_a, "row_cols"_a,
             "col_offsets"_a, "col_rows"_a, "time_offsets"_a, "partners"_a, "time_prior"_a,
             "ratios"_a, "mask_offsets"_a, "mask_cols"_a, "active_offsets"_a, "active_slots"_a,
             "guard_sources"_a, "private_bias"_a, "pair_cols"_a, "pair_bias"_a)
        .def_property_readonly("time_prior",
                               [](const py::object& self) {
                                   auto& prior = self.cast<LossGraphArrays&>().time_prior;
                                   const std::vector<size_t> shape{2, prior.size() / 2};
                                   return Array<double>(shape, prior.data(), self);
                               })
        .def(
            "sum_loss_times",
            [](const LossGraphArrays& self, const Array<uint8_t>& flags,
               const Array<double>& biases) {
                const LossGraph g = self.view();
                const auto f = view(flags, g.n_epochs, "loss_flags");
                const auto x = view(biases, g.n_cols, "biases");
                std::vector<double> quiet;
                double log_sum;
                {
                    const py::gil_scoped_release release;
                    LossTimes times(g);
                    times.start(f.data());
                    LossTimes::State state;
                    times.solve(x, state);
                    log_sum = times.log_sum(state);
                    times.quiet(state, quiet);
                }
                return py::make_tuple(log_sum, to_array(quiet));
            },
            "loss_flags"_a, "biases"_a);
}

/// Searches for a server, until it gives the answers.
struct RunLoad {
    RunQueue::Load searches;

    /// One row for each search
    template <typename T>
    Array<T> rows(std::span<const T> WeightedShot::* part) const {
        auto out = matrix<T>(searches.size(), (searches.at(0).search->*part).size());
        T* to = out.mutable_data();
        for (const auto& r : searches) to = std::ranges::copy(r.search->*part, to).out;
        return out;
    }
};

void bind_runs(py::module_& m) {
    py::class_<RunSettings>(m, "RunSettings")
        .def(py::init([](const SearchSettings& search, const EnsembleSettings& ensemble,
                         int max_runs, double scaling, int table, int repeat_table) {
                 return RunSettings{search, ensemble, max_runs, scaling, table, repeat_table};
             }),
             "search"_a, "ensemble"_a, "max_runs"_a, "scaling"_a, "table"_a, "repeat_table"_a);

    py::class_<RunLoad>(m, "RunLoad")
        .def_property_readonly("sector",
                               [](const RunLoad& self) { return self.searches.at(0).sector; })
        .def_property_readonly(
            "syndromes",
            [](const RunLoad& self) { return self.rows<uint8_t>(&WeightedShot::syndrome); })
        .def_property_readonly(
            "weights", [](const RunLoad& self) { return self.rows<float>(&WeightedShot::weights); })
        .def_property_readonly("first_runs", [](const RunLoad& self) {
            std::vector<int> out;
            for (const auto& r : self.searches) out.push_back(r.search->first_run);
            return to_array(out);
        });

    py::class_<RunQueue, std::shared_ptr<RunQueue>>(m, "RunQueue")
        .def(
            "take",
            [](RunQueue& self, int most) -> std::unique_ptr<RunLoad> {
                const py::gil_scoped_release release;
                auto load = self.take(most);
                if (load.empty()) return nullptr;
                return std::make_unique<RunLoad>(RunLoad{std::move(load)});
            },
            "most"_a)
        .def(
            "give",
            [](RunQueue& self, RunLoad& load, const Array<int64_t>& start,
               const Array<int64_t>& offset, const Array<int32_t>& length,
               const Array<int32_t>& columns, const Array<int64_t>& class_start,
               const Array<uint64_t>& label, const Array<int64_t>& votes) {
                const auto fits = [&](const Array<int64_t>& starts, py::ssize_t entries) {
                    const int64_t* x = starts.data();
                    return starts.ndim() == 1 && starts.size() == std::ssize(load.searches) + 1 &&
                           x[0] == 0 && std::is_sorted(x, x + starts.size()) &&
                           x[starts.size() - 1] == entries;
                };
                bool good = fits(start, length.size()) && fits(class_start, label.size()) &&
                            offset.size() == length.size() && votes.size() == label.size();
                for (py::ssize_t w = 0; good && w < length.size(); ++w)
                    good = length.data()[w] >= 0 && offset.data()[w] >= 0 &&
                           offset.data()[w] + length.data()[w] <= columns.size();
                if (!good) throw std::invalid_argument("the words do not fit to the searches");
                const py::gil_scoped_release release;
                for (size_t i = 0; i < load.searches.size(); ++i) {
                    EnsembleCandidates& found = *load.searches[i].found;
                    for (int64_t w = start.data()[i]; w < start.data()[i + 1]; ++w) {
                        const int32_t* first = columns.data() + offset.data()[w];
                        found.words.emplace_back().support.assign(first, first + length.data()[w]);
                    }
                    for (int64_t c = class_start.data()[i]; c < class_start.data()[i + 1]; ++c)
                        found.classes.push_back({label.data()[c], votes.data()[c]});
                }
                self.give(load.searches, "");
                load.searches.clear();
            },
            "load"_a, "start"_a, "offset"_a, "length"_a, "columns"_a, "class_start"_a, "label"_a,
            "votes"_a)
        .def(
            "fail",
            [](RunQueue& self, RunLoad& load, const std::string& error) {
                const py::gil_scoped_release release;
                self.give(load.searches, error.empty() ? "unknown error" : error);
                load.searches.clear();
            },
            "load"_a, "error"_a)
        .def("close", &RunQueue::close, py::call_guard<py::gil_scoped_release>());
}

/// The labels and the scores of the best max_classes classes of every shot, and its checks and
/// sums. A missing class has the score -inf.
class ResultArrays {
  public:
    ResultArrays(size_t shots, int max_classes)
        : width_(max_classes),
          labels_(matrix<uint32_t>(shots, width_)),
          scores_(matrix<double>(shots, width_)),
          checks_(static_cast<py::ssize_t>(shots)),
          sums_(static_cast<py::ssize_t>(shots)),
          label_(labels_.mutable_data()),
          score_(scores_.mutable_data()),
          check_(checks_.mutable_data()),
          sum_(sums_.mutable_data()) {
        std::fill_n(label_, shots * width_, 0u);
        std::fill_n(score_, shots * width_, -std::numeric_limits<double>::infinity());
    }
    /// Also without the GIL
    void put(size_t shot, const JointSearch::Result& r) {
        check_[shot] = r.checks;
        sum_[shot] = r.sums;
        for (size_t k = 0; k < std::min(r.classes.size(), width_); ++k) {
            label_[shot * width_ + k] = r.classes[k].label;
            score_[shot * width_ + k] = r.classes[k].score;
        }
    }
    py::tuple tuple() const { return py::make_tuple(labels_, scores_, checks_, sums_); }

  private:
    size_t width_;
    Array<uint32_t> labels_;
    Array<double> scores_;
    Array<int32_t> checks_, sums_;
    uint32_t* label_;
    double* score_;
    int32_t *check_, *sum_;
};

py::tuple decode_batch(BatchDecoder& self, const Array<uint8_t>& syndromes,
                       const Array<uint8_t>& flags, int max_classes, int threads) {
    const LossGraph& g = self.decoder().graph();
    need_columns(syndromes, g.n_checks, "syndromes");
    need_columns(flags, g.n_epochs, "loss_flags");
    if (syndromes.shape(0) != flags.shape(0))
        throw std::invalid_argument("expected the loss flags of every shot");
    if (max_classes < 1 || threads < 1)
        throw std::invalid_argument("max_classes and threads must be at least 1");
    const auto count = static_cast<size_t>(syndromes.shape(0));
    ResultArrays out(count, max_classes);
    std::vector<JointSearch::Shot> shots;
    for (size_t i = 0; i < count; ++i)
        shots.push_back({syndromes.data() + i * g.n_checks, flags.data() + i * g.n_epochs});
    SignalCheck signals;
    {
        const py::gil_scoped_release release;
        self.decode(
            threads, shots, [&](size_t i, const JointSearch::Result& r) { out.put(i, r); },
            std::ref(signals));
    }
    signals.rethrow();
    return out.tuple();
}

/// The same for one shot with given words, which must have this syndrome
py::tuple decode_candidates(BatchDecoder& self, const Array<uint8_t>& syndrome,
                            const Array<uint8_t>& flags, const Array<int>& offsets,
                            const Array<int>& columns, int max_classes, int threads) {
    const LossGraph& g = self.decoder().graph();
    const JointSearch::Shot shot{view(syndrome, g.n_checks, "syndrome").data(),
                                 view(flags, g.n_epochs, "loss_flags").data()};
    const SparseLines words = to_words(offsets, columns, g.n_cols);
    if (max_classes < 1 || threads < 1)
        throw std::invalid_argument("max_classes and threads must be at least 1");
    ResultArrays out(1, max_classes);
    {
        const py::gil_scoped_release release;
        out.put(0, self.compare(threads, shot, words));
    }
    return out.tuple();
}

void bind_decoder(py::module_& m) {
    py::class_<JointSearchSettings>(m, "JointSearchSettings")
        .def(py::init([](int iterations, int block_size, double window, double lead,
                         int first_searches, int sweeps, int beam, int free_words, int repeats) {
                 return JointSearchSettings{{iterations, block_size},
                                            window,
                                            lead,
                                            first_searches,
                                            sweeps,
                                            beam,
                                            free_words,
                                            repeats};
             }),
             "iterations"_a, "block_size"_a, "window"_a, "lead"_a, "first_searches"_a, "sweeps"_a,
             "beam"_a, "free_words"_a, "repeats"_a);

    py::class_<BatchDecoder>(m, "AtomLossDecoder")
        .def(py::init([](std::shared_ptr<LossGraphArrays> graph, const Array<int>& move_offsets,
                         const Array<int>& move_columns, const Array<uint32_t>& column_labels,
                         const JointSearchSettings& settings, std::vector<RunSettings> runs,
                         const std::vector<Array<float>>& factors) {
                 const LossGraph g = graph->view();
                 const size_t sectors = g.n_primary < g.n_cols ? 2 : 1;
                 if (runs.size() < sectors || factors.size() != runs.size())
                     throw std::invalid_argument("expected the runs and factors of every sector");
                 std::vector<std::span<const float>> tables;
                 for (size_t s = 0; s < runs.size(); ++s) {
                     RunSettings& r = runs[s];
                     r.rows = r.table + (settings.repeats - 1) * r.repeat_table;
                     if (std::min(r.table, r.repeat_table) < r.most || factors[s].ndim() != 2 ||
                         factors[s].shape(0) != r.rows)
                         throw std::invalid_argument("expected factors for every run");
                     tables.emplace_back(factors[s].data(), size_t(factors[s].size()));
                 }
                 return std::make_unique<BatchDecoder>(std::make_unique<JointDecoder>(
                     std::move(graph), to_words(move_offsets, move_columns, g.n_cols),
                     view(column_labels, g.n_cols, "column_labels"), settings, runs, tables));
             }),
             "graph"_a, "move_offsets"_a, "move_columns"_a, "column_labels"_a, "settings"_a,
             "runs"_a, "factors"_a)
        .def("decode_batch", &decode_batch, "syndromes"_a, "loss_flags"_a, "max_classes"_a,
             "threads"_a)
        .def("decode_candidates", &decode_candidates, "syndrome"_a, "loss_flags"_a, "offsets"_a,
             "columns"_a, "max_classes"_a, "threads"_a)
        .def(
            "energies",
            [](const BatchDecoder& self, const Array<uint8_t>& flags, const Array<int>& offsets,
               const Array<int>& columns) {
                const LossGraph& g = self.decoder().graph();
                const auto f = view(flags, g.n_epochs, "loss_flags");
                const SparseLines words = to_words(offsets, columns, g.n_cols);
                std::vector<double> energies;
                {
                    const py::gil_scoped_release release;
                    energies = self.decoder().energies(f.data(), words);
                }
                return to_array(energies);
            },
            "loss_flags"_a, "offsets"_a, "columns"_a)
        .def("serve_runs", [](BatchDecoder& self) {
            auto queue = std::make_shared<RunQueue>();
            const py::gil_scoped_release release;
            self.set_runs(queue);
            return queue;
        });
}

}  // namespace

void bind(py::module_& m) {
    bind_simulator(m);
    bind_graph(m);
    bind_runs(m);
    bind_decoder(m);
}

}  // namespace feed::atom_loss
