"""Types of the native extension (cpp/bindings.cpp)."""

from numpy.typing import ArrayLike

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
        degeneracy_score: bool,
        two_step_moves: bool,
        keep_raw_supports: bool = False,
    ) -> None: ...

class SerialMinSum:
    def __init__(
        self,
        row_offsets: ArrayLike,
        row_columns: ArrayLike,
        priors: ArrayLike,
        scaling: float,
        max_iterations: int,
        schedule: ArrayLike,
    ) -> None: ...
    def decode(self, syndrome: ArrayLike) -> bool: ...
    @property
    def osd_reliability(self) -> FloatArray: ...
    def set_llr_decay(self, decay: float) -> None: ...
    @property
    def hard_decision(self) -> BitArray: ...
    @property
    def posterior_llrs(self) -> FloatArray: ...
    @property
    def iterations(self) -> int: ...

class Candidate:
    @property
    def word(self) -> BitArray: ...
    @property
    def score(self) -> float: ...
    @property
    def label(self) -> int: ...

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
    def search(self, syndrome: ArrayLike, llrs: ArrayLike) -> Candidate: ...
    def search_shortlist(
        self, syndrome: ArrayLike, llrs: ArrayLike
    ) -> list[DescendedCandidate]: ...
    def save_information_set(self) -> None: ...
    def search_triples(self, anchor: Candidate, max_columns: int, max_tested: int) -> Candidate: ...
    def greedy_descent(self, word: ArrayLike) -> BitArray: ...
    def score(self, word: ArrayLike) -> float: ...
    def label(self, word: ArrayLike) -> int: ...

class BpRun:
    def __init__(
        self,
        scaling: float,
        max_iterations: int,
        schedule: ArrayLike,
        priors: ArrayLike,
        llr_decay: float = 0.0,
    ) -> None: ...

class DecodeResult:
    @property
    def correction(self) -> BitArray: ...
    @property
    def runs_used(self) -> int: ...
    @property
    def bp_iterations(self) -> int: ...
    @property
    def bp_converged(self) -> bool: ...
    @property
    def score(self) -> float: ...
    @property
    def explored(self) -> bool: ...
    @property
    def from_estimator(self) -> bool: ...
    @property
    def converged_runs(self) -> int: ...
    @property
    def shortlists(self) -> list[DescendedCandidate]: ...
    @property
    def shortlist_runs(self) -> IntArray: ...

class FreeEnergySettings:
    def __init__(
        self,
        recombination_passes: int,
        recombination_within_class: bool,
        recombination_parents: int,
        margin_gate: float,
        valley_cutoff: float,
        valley_expand_window: float,
        valley_collect_window: float,
        valley_max_expansions: int,
        valley_max_states: int,
        beta: float,
        valley_min: bool,
        lone_class_energy_limit: float = 36.0,
        valley_max_seeds: int = 16,
        adaptive_valleys: bool = False,
        adaptive_gap: float = 2.0,
    ) -> None: ...
    recombination_passes: int
    recombination_within_class: bool
    recombination_parents: int
    margin_gate: float
    valley_cutoff: float
    valley_expand_window: float
    valley_collect_window: float
    valley_max_expansions: int
    valley_max_states: int
    beta: float
    valley_min: bool
    lone_class_energy_limit: float
    valley_max_seeds: int
    adaptive_valleys: bool
    adaptive_gap: float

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
    @property
    def earliest_slot(self) -> int: ...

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
    def recombination_ran(self) -> bool: ...
    @property
    def valleys_ran(self) -> bool: ...
    @property
    def classes(self) -> list[ClassEstimate]: ...

class FreeEnergyEstimator:
    def __init__(self, problem: Problem, settings: FreeEnergySettings) -> None: ...
    def estimate_supports(
        self, supports: list[IntArray]
    ) -> tuple[IntArray, float, bool, FreeEnergyReport]: ...

class PerturbedBP:
    def __init__(
        self,
        problem: Problem,
        settings: SearchSettings,
        runs: list[BpRun],
        votes: int,
        workers: int,
        estimator: FreeEnergySettings | None = None,
        degeneracy_in_support_order: bool = False,
        search_after_convergence: bool = False,
        votes_after_convergence: int = 0,
        unanimous_stop: int = 0,
        unanimous_require_repeat: bool = False,
    ) -> None: ...
    def decode(
        self, syndrome: ArrayLike, keep_shortlists: bool = False, estimate: bool = True
    ) -> DecodeResult: ...

class RelayCandidates:
    @property
    def extended(self) -> bool: ...
    @property
    def residuals(self) -> list[int]: ...
    @property
    def posteriors(self) -> list[FloatArray]: ...
    @property
    def legs(self) -> int: ...
    @property
    def iterations(self) -> int: ...
    @property
    def converged_legs(self) -> list[int]: ...
    @property
    def supports(self) -> list[IntArray]: ...

class RelayBP:
    def __init__(self, problem: Problem) -> None: ...
    def generate(
        self,
        syndrome: ArrayLike,
        seed: int,
        gamma0: float,
        low: float,
        high: float,
        alpha: float,
        pre_iter: int,
        set_max_iter: int,
        num_sets: int,
        stop_nconv: int,
        schedule: ArrayLike | None = None,
        competitive_nconv: int = 0,
        posterior_osd: int = 0,
        ordering: int = 0,
        carry_posterior: bool = True,
    ) -> RelayCandidates: ...
