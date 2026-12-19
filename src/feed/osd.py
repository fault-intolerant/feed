"""Ordered-statistics search around a BP posterior."""

from __future__ import annotations

from dataclasses import dataclass

from numpy.typing import ArrayLike

from feed import _core
from feed._typing import BitArray
from feed.config import SearchSettings
from feed.problem import MAX_OBSERVABLES, DecodingProblem


@dataclass(frozen=True)
class OSDCandidate:
    """A word with the requested syndrome.

    Attributes:
        word: the error pattern.
        score: log-likelihood (up to a constant), plus the degeneracy bonus if enabled.
        label: observables flipped by the word, packed into an integer (bit k: observable k).
    """

    word: BitArray
    score: float
    label: int
    core: _core.Candidate

    @classmethod
    def from_core(
        cls, core: _core.Candidate, problem: DecodingProblem | None = None
    ) -> OSDCandidate:
        # beyond MAX_OBSERVABLES, the kernel's label is a fingerprint: compute the observables
        """Recover the exact observable label for a supplied problem with over 64 observables."""
        if problem is None or problem.num_observables <= MAX_OBSERVABLES:
            return cls(core.word, core.score, int(core.label), core)
        return cls(core.word, core.score, problem.logical_class(core.word), core)


class OSDSearch:
    """Orders 0 to 2, greedy descent by DEM stabilizers and scoring; optionally an order-3 tail."""

    def __init__(self, problem: DecodingProblem, settings: SearchSettings | None = None) -> None:
        self.problem = problem
        self._core = _core.OsdSearch(problem.to_core(), (settings or SearchSettings()).to_core())

    def search(self, syndrome: ArrayLike, llrs: ArrayLike) -> OSDCandidate:
        """Best-scoring candidate. Raises ValueError if no error has this syndrome."""
        return OSDCandidate.from_core(self._core.search(syndrome, llrs), self.problem)

    def save_information_set(self) -> None:
        """Remember the information set of the last search for :meth:`search_triples`."""
        self._core.save_information_set()

    def search_triples(
        self, anchor: OSDCandidate, max_columns: int = 320, max_tested: int = 50_000
    ) -> OSDCandidate:
        """Look for a better word of another class at order 3 in the saved information set."""
        return OSDCandidate.from_core(
            self._core.search_triples(anchor.core, max_columns, max_tested), self.problem
        )

    def greedy_descent(self, word: BitArray) -> BitArray:
        """Lower a word by the greedy descent, within its logical class."""
        return self._core.greedy_descent(word)

    def score(self, word: BitArray) -> float:
        """Return the native log score, including the degeneracy term if enabled."""
        return self._core.score(word)

    def label(self, word: BitArray) -> int:
        """Observables flipped by the word, packed into an integer (bit k: observable k)."""
        if self.problem.num_observables > MAX_OBSERVABLES:
            return self.problem.logical_class(word)
        return int(self._core.label(word))
