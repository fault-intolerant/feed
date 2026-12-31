"""The exact reference for decoding with unknown loss times, for small codes.

ExactCircuit sums over all histories of the lost atoms. For a fixed history it deletes the gates
that did not happen, and gets what the remaining faults and the fair coins flip. `distribution` sums
over these with a Walsh transform of 2^n numbers for n detectors and observables. ExactFilter
follows the state in time, for any number of rounds and lost atoms. Both take their circuits from
feed.atom_loss, but nothing of the decoder, and must stay that way. The tests compare ExactCircuit
with Stim, ExactFilter with ExactCircuit, and the simulator and the decoder with both.
"""

from .circuits import refreshed_surface3
from .filter import ExactFilter
from .instructions import ExactCircuit
from .model import distribution

__all__ = ["ExactCircuit", "ExactFilter", "distribution", "refreshed_surface3"]
