"""The moves that contain two given columns, for kernels/pairs.cu.

A move can lower the cost of a word only if it meets the word in two columns at least, or if it meets it in one column
that costs more than all others of the move together. Few moves do, and these tables lead to them without a look at the
others that contain a column of the word.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .arrays import ProblemArrays


@dataclass(frozen=True)
class PairTables:
    slots: np.ndarray  # int32 [2^bits, 4]: a hash table: columns c < d, first one in moves, number; -1: empty
    moves: np.ndarray  # int32, the moves of each pair, ascending
    lone_start: np.ndarray  # int32 [n + 1]
    lone_move: np.ndarray  # int32, moves in which the column costs more than all others together, ascending
    bits: int


def place_of(c: np.ndarray, d: np.ndarray, bits: int) -> np.ndarray:
    """As in pairs.cu."""
    mixed = (c.astype(np.uint32) * np.uint32(0x9E3779B1)) ^ (d.astype(np.uint32) * np.uint32(0x85EBCA77))
    return (mixed * np.uint32(0xC2B2AE3D)) >> np.uint32(32 - bits)


def pair_tables(a: ProblemArrays) -> PairTables:
    size = np.diff(a.move_offsets)
    width = int(size.max(initial=1))
    columns = np.full((max(1, len(size)), width), -1, np.int64)
    if len(size):
        columns[np.arange(width) < size[:, None]] = a.move_columns
    c, d, move = [], [], []
    for i, j in combinations(range(width), 2):
        both = np.flatnonzero((columns[:, i] >= 0) & (columns[:, j] >= 0))
        c.append(np.minimum(columns[both, i], columns[both, j]))
        d.append(np.maximum(columns[both, i], columns[both, j]))
        move.append(both)
    key = np.concatenate(c) * a.n + np.concatenate(d) if c else np.zeros(0, np.int64)
    moves = np.concatenate(move) if move else np.zeros(0, np.int64)
    order = np.lexsort((moves, key))
    key, moves = key[order], moves[order]
    first = np.flatnonzero(np.concatenate([[True], key[1:] != key[:-1]])) if len(key) else np.zeros(0, np.int64)
    pairs, count = key[first], np.diff(np.append(first, len(key)))
    bits = max(4, int(2 * len(pairs)).bit_length())
    slots = np.full((1 << bits, 4), -1, np.int32)
    rows = np.stack([pairs // a.n, pairs % a.n, first, count], axis=1).astype(np.int32)
    place, left = place_of(rows[:, 0], rows[:, 1], bits).astype(np.int64), np.arange(len(rows))
    while len(left):  # linear probing, all pairs that are left at once: the first one that asks for a slot gets it
        free = np.flatnonzero(slots[place[left], 0] < 0)
        at, index = np.unique(place[left[free]], return_index=True)
        slots[at] = rows[left[free[index]]]
        left = np.delete(left, free[index])
        place[left] = (place[left] + 1) & ((1 << bits) - 1)
    cost = np.where(columns >= 0, a.cost[columns], 0)
    lone = np.argwhere(2 * cost > cost.sum(axis=1, keepdims=True))
    owner = columns[lone[:, 0], lone[:, 1]]
    order = np.lexsort((lone[:, 0], owner))
    return PairTables(
        slots, (moves if len(moves) else np.zeros(1, np.int64)).astype(np.int32),
        np.concatenate([[0], np.cumsum(np.bincount(owner, minlength=a.n))]).astype(np.int32),
        (lone[order, 0] if len(lone) else np.zeros(1, np.int64)).astype(np.int32), bits)
