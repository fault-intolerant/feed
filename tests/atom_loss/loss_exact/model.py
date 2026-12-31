"""The exact probabilities of the outputs from independent faults and fair coins. Imports nothing
from the decoder."""

import math

import numpy as np


def _walsh(a, n):
    for _ in range(n):
        u, v = np.split(a, 2)
        a = np.empty_like(a)
        np.add(u, v, out=a[::2])
        np.subtract(u, v, out=a[1::2])
    return a


def distribution(circuit, fair, faults):
    """Array [logical, syndrome] of probabilities. Practical up to about 20 bits.

    The outputs of the circuit are its `parities`, the last k of them logical. fair: what every coin
    flips, as a bit mask of outputs. faults: the same for every fault, with its probability.
    """
    n = len(circuit.parities)
    if n > 22:
        raise ValueError("too many output bits for an exact sum")
    weight, coin = np.zeros(1 << n), np.zeros(1 << n)
    for v, q in faults:
        weight[v] -= math.log(1 - 2 * q)
    for v in set(fair):
        coin[v] = 1
    decay = (weight.sum() - _walsh(weight, n)) / 2
    hidden = (coin.sum() - _walsh(coin, n)) / 2
    p = _walsh(np.exp(-decay) * (hidden < 0.5), n) / 2**n
    return np.maximum(p, 0).reshape(1 << circuit.k, -1)
