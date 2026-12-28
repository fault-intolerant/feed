"""Types of the native extension (cpp/bindings.cpp)."""

from numpy.typing import ArrayLike

from feed._typing import BitArray, IntArray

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
    def decode_batch(self, syndromes: ArrayLike, observables: bool = False) -> BitArray: ...
