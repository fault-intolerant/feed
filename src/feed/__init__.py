"""FEED, the free energy estimator for decoding, for quantum error correction."""

from .candidate_generators import (
    CandidateGenerator,
    CandidatePool,
    Hybrid,
    PerturbedBP,
    PerturbedBPConfig,
    RelayBP,
    RelayBPConfig,
)
from .config import FreeEnergyConfig
from .decoder import DecodeResult, FEEDDecoder
from .dem_stabilizers import find_dem_stabilizers
from .energy import energy
from .free_energy import ClassEstimate, FreeEnergyEstimate, FreeEnergyEstimator
from .problem import DecodingProblem

__version__ = "0.1.0"
__all__ = [
    "CandidateGenerator",
    "CandidatePool",
    "ClassEstimate",
    "DecodingProblem",
    "DecodeResult",
    "FEEDDecoder",
    "FreeEnergyConfig",
    "FreeEnergyEstimate",
    "FreeEnergyEstimator",
    "Hybrid",
    "PerturbedBP",
    "PerturbedBPConfig",
    "RelayBP",
    "RelayBPConfig",
    "energy",
    "find_dem_stabilizers",
]
