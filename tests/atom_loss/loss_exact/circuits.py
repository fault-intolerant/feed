"""A small circuit for the exact reference."""

import numpy as np

from feed.atom_loss.memory import ScheduledCode, UniformNoise, build_refreshed_memory

# The gates of the rotated surface code with d = 3 in Stim: (check, data atom) for every layer.
STIM_X_LAYERS = (
    ((0, 1), (2, 7), (1, 5)),
    ((0, 0), (2, 6), (1, 4)),
    ((2, 4), (1, 2), (3, 8)),
    ((2, 3), (1, 1), (3, 7)),
)
STIM_Z_LAYERS = (
    ((2, 6), (0, 4), (3, 8)),
    ((2, 3), (0, 1), (3, 5)),
    ((0, 3), (3, 7), (1, 5)),
    ((0, 0), (3, 4), (1, 2)),
)


def refreshed_surface3(p, *, rounds=2, basis="Z", period=2):
    """The d=3 surface code in the uniform noise model with teleportation."""
    row, column = np.zeros((2, 1, 9), np.uint8)
    row[0, :3] = column[0, ::3] = 1
    code = ScheduledCode(9, STIM_X_LAYERS, STIM_Z_LAYERS, column, row, 4, 4)
    return build_refreshed_memory(code, rounds, UniformNoise(p), basis=basis, period=period)
