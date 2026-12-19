"""Serial normalized min-sum belief propagation."""

from __future__ import annotations

from numpy.typing import ArrayLike
from scipy.sparse import csr_array

from feed import _core
from feed._typing import BitArray, FloatArray
from feed.config import BPRunSettings
from feed.problem import DecodingProblem


class SerialMinSumDecoder:
    """Serial min-sum BP tested against ldpc 2.4.1 with a matching column schedule."""

    def __init__(self, problem: DecodingProblem, settings: BPRunSettings) -> None:
        rows = csr_array(problem.checks)
        rows.sort_indices()
        self._core = _core.SerialMinSum(
            row_offsets=rows.indptr,
            row_columns=rows.indices,
            priors=settings.perturbed(problem.priors),
            scaling=settings.scaling,
            max_iterations=settings.max_iterations,
            schedule=settings.schedule(problem.num_mechanisms),
        )
        self.converged = False

    def decode(self, syndrome: ArrayLike) -> BitArray:
        """Return the hard decision; `converged` tells whether it reproduces the syndrome."""
        self.converged = self._core.decode(syndrome)
        return self._core.hard_decision

    @property
    def posterior_llrs(self) -> FloatArray:
        """Posterior log-likelihood ratios of the last call; negative means an error is likely."""
        return self._core.posterior_llrs

    @property
    def iterations(self) -> int:
        """Iterations used by the last call."""
        return self._core.iterations
