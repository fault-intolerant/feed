"""Types of the native extension (cpp/bindings.cpp and cpp/atom_loss/bindings.cpp)."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from feed._typing import BitArray, FloatArray, IntArray

class Problem:
    def __init__(
        self,
        num_rows: int,
        column_offsets: ArrayLike,
        column_rows: ArrayLike,
        observable_offsets: ArrayLike,
        observable_columns: ArrayLike,
        move_offsets: ArrayLike,
        move_columns: ArrayLike,
        priors: ArrayLike,
    ) -> None: ...

class SearchSettings:
    def __init__(
        self,
        pair_columns: int,
        shortlist: int,
        keep_raw_supports: bool = False,
        single_columns: int = -1,
    ) -> None: ...

class DescendedCandidate:
    @property
    def support(self) -> IntArray: ...
    @property
    def cost(self) -> float: ...
    @property
    def label(self) -> int: ...
    @property
    def raw_support(self) -> IntArray: ...

class OsdSearch:
    def __init__(self, problem: Problem, settings: SearchSettings) -> None: ...
    @property
    def rank(self) -> int: ...
    def search_shortlist(
        self, syndrome: ArrayLike, llrs: ArrayLike
    ) -> list[DescendedCandidate]: ...
    def greedy_descent(self, word: ArrayLike) -> BitArray: ...
    def score(self, word: ArrayLike) -> float: ...
    def label(self, word: ArrayLike) -> int: ...

class FreeEnergySettings:
    def __init__(
        self,
        recombination_passes: int,
        recombination_parents: int,
        margin_gate: float,
        valley_cutoff: float,
        valley_expand_window: float,
        valley_collect_window: float,
        valley_max_expansions: int,
        valley_max_states: int,
        beta: float,
        valley_min: bool,
        lone_class_energy_limit: float,
        valley_max_seeds: int,
        adaptive_valleys: bool,
        adaptive_gap: float,
        recombination_classes: int | None,
    ) -> None: ...

class ClassEstimate:
    @property
    def label(self) -> int: ...
    @property
    def best_support(self) -> IntArray: ...
    @property
    def seed_energy(self) -> float: ...
    @property
    def saddle_energy(self) -> float: ...
    @property
    def states(self) -> int: ...
    @property
    def visited(self) -> int: ...
    @property
    def expansions(self) -> int: ...
    @property
    def log_z(self) -> float: ...
    @property
    def score(self) -> float: ...

class FreeEnergyReport:
    @property
    def total_expansions(self) -> int: ...
    @property
    def deep_search(self) -> bool: ...
    @property
    def candidates(self) -> int: ...
    @property
    def pool_size(self) -> int: ...
    @property
    def children(self) -> int: ...
    @property
    def settled_by_gate(self) -> bool: ...
    @property
    def valleys_ran(self) -> bool: ...
    @property
    def classes(self) -> list[ClassEstimate]: ...

class FreeEnergyEstimator:
    def __init__(self, problem: Problem, settings: FreeEnergySettings) -> None: ...
    def estimate_supports(
        self, supports: list[IntArray]
    ) -> tuple[IntArray, float, bool, FreeEnergyReport]: ...

class EnsembleSettings:
    def __init__(
        self,
        max_iterations: int,
        patience: int,
        chains: int,
        search_every: int,
        search_after: int,
        votes: int,
        agree_votes: int,
        lone_votes: int,
        gap: float,
        votes_after_convergence: int,
        idle_runs: int,
        long_patience: int,
        scatter: float,
    ) -> None: ...

class EnsembleResult:
    @property
    def support(self) -> IntArray: ...
    @property
    def runs_used(self) -> int: ...
    @property
    def converged_runs(self) -> int: ...
    @property
    def searches(self) -> int: ...
    @property
    def bp_iterations(self) -> int: ...

class EnsembleCandidates:
    @property
    def words(self) -> list[DescendedCandidate]: ...
    @property
    def classes(self) -> list[tuple[int, int]]: ...
    @property
    def runs_used(self) -> int: ...
    @property
    def converged_runs(self) -> int: ...
    @property
    def searches(self) -> int: ...

class Ensemble:
    def __init__(
        self,
        problem: Problem,
        search: SearchSettings,
        estimator: FreeEnergySettings,
        settings: EnsembleSettings,
        weights: ArrayLike,
        gammas: ArrayLike | None = None,
        *,
        scalings: ArrayLike,
        threads: int = 1,
    ) -> None: ...
    def decode(self, syndrome: ArrayLike) -> EnsembleResult: ...
    def words(self) -> list[DescendedCandidate]: ...
    def candidates(
        self, syndromes: ArrayLike, weights: ArrayLike, first_run: int = 0, *, max_runs: int
    ) -> list[EnsembleCandidates]: ...
    def decode_batch(self, syndromes: ArrayLike, observables: bool = False) -> BitArray: ...

# Of feed.atom_loss

class LossSimulator:
    def __init__(
        self,
        num_qubits: int,
        num_measurements: int,
        num_flags: int,
        random_if_lost: bool,
        instructions: ArrayLike,
        arguments: ArrayLike,
        targets: ArrayLike,
        num_parities: tuple[int, int, int],
        parity_offsets: ArrayLike,
        measurements: ArrayLike,
    ) -> None: ...
    def sample(
        self, shots: int, seed: int, onsets: bool, threads: int
    ) -> tuple[BitArray, BitArray, BitArray, BitArray, IntArray | None]: ...

class LossGraph:
    def __init__(
        self,
        *,
        n_primary: int,
        n_primary_checks: int,
        row_offsets: ArrayLike,
        row_cols: ArrayLike,
        col_offsets: ArrayLike,
        col_rows: ArrayLike,
        time_offsets: ArrayLike,
        partners: ArrayLike,
        time_prior: ArrayLike,
        ratios: ArrayLike,
        mask_offsets: ArrayLike,
        mask_cols: ArrayLike,
        active_offsets: ArrayLike,
        active_slots: ArrayLike,
        guard_sources: ArrayLike,
        private_bias: ArrayLike,
        pair_cols: ArrayLike,
        pair_bias: ArrayLike,
    ) -> None: ...
    @property
    def time_prior(self) -> FloatArray: ...  # the numbers themselves, not a copy
    def sum_loss_times(
        self, loss_flags: ArrayLike, biases: ArrayLike
    ) -> tuple[float, FloatArray]: ...

class RunSettings:
    def __init__(
        self,
        search: SearchSettings,
        ensemble: EnsembleSettings,
        max_runs: int,
        scaling: float,
        table: int,
        repeat_table: int,
    ) -> None: ...

class RunLoad:
    @property
    def sector(self) -> int: ...
    @property
    def syndromes(self) -> BitArray: ...
    @property
    def weights(self) -> NDArray[np.float32]: ...
    @property
    def first_runs(self) -> IntArray: ...

class RunQueue:
    def take(self, most: int) -> RunLoad | None: ...
    def give(
        self,
        load: RunLoad,
        start: ArrayLike,
        offset: ArrayLike,
        length: ArrayLike,
        columns: ArrayLike,
        class_start: ArrayLike,
        label: ArrayLike,
        votes: ArrayLike,
    ) -> None: ...
    def fail(self, load: RunLoad, error: str) -> None: ...
    def close(self) -> None: ...

class JointSearchSettings:
    def __init__(
        self,
        iterations: int,
        block_size: int,
        window: float,
        lead: float,
        first_searches: int,
        sweeps: int,
        beam: int,
        free_words: int,
        repeats: int,
    ) -> None: ...

class AtomLossDecoder:
    def __init__(
        self,
        graph: LossGraph,
        move_offsets: ArrayLike,
        move_columns: ArrayLike,
        column_labels: ArrayLike,
        settings: JointSearchSettings,
        runs: list[RunSettings],
        factors: list[NDArray[np.float32]],
    ) -> None: ...
    def decode_batch(
        self, syndromes: ArrayLike, loss_flags: ArrayLike, max_classes: int, threads: int
    ) -> tuple[NDArray[np.uint32], FloatArray, IntArray, IntArray]: ...
    def decode_candidates(
        self,
        syndrome: ArrayLike,
        loss_flags: ArrayLike,
        offsets: ArrayLike,
        columns: ArrayLike,
        max_classes: int,
        threads: int,
    ) -> tuple[NDArray[np.uint32], FloatArray, IntArray, IntArray]: ...
    def energies(
        self, loss_flags: ArrayLike, offsets: ArrayLike, columns: ArrayLike
    ) -> FloatArray: ...
    def serve_runs(self) -> RunQueue: ...
