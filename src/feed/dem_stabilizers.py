"""Low-weight DEM stabilizers: sets of mechanisms that flip no check and no observable.

They are the elements of S_DEM = ker D ∩ ker O, with D the detector matrix (checks) and O the
observable matrix of the detector error model (DEM). Flipping one changes neither the syndrome nor
the logical class of a fault configuration, so FEED moves between configurations of a class by them.
"""

from __future__ import annotations

from itertools import combinations
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csc_array, csr_array

from feed._typing import MatrixLike
from feed.sparse import as_scipy

Coverage = Literal["paired", "complete"]

# Upper bound on the (pair, third column) candidates held at once by the complete weight-4 search.
_CANDIDATES_PER_CHUNK = 1 << 18


def find_dem_stabilizers(
    checks: MatrixLike,
    observables: MatrixLike,
    max_weight: int = 4,
    *,
    coverage: Coverage = "paired",
    minimal: bool = False,
) -> csr_array:
    """DEM stabilizers of weight 2 to `max_weight`, as the rows of a matrix.

    These are the vectors in the common kernel of the two binary matrices, kernel vectors below.

    Columns with the same entries in both matrices are identical; the first of them (lowest index)
    is their representative, and every column without a duplicate is its own. A column with no
    entry in `checks` "touches no check". The rows returned are:

    - weight 2: every pair of identical columns (these are all the weight-2 kernel vectors);
    - weight 3: every kernel vector of weight 3 that contains two representatives which share a
      check, and with `coverage="complete"` also those that contain two representatives which both
      touch no check. The third column may be any column. With "complete" this includes every
      weight-3 kernel vector made of representatives; with "paired" only those with three columns
      that touch no check can be missing (they need two observables or more);
    - weight 4, `coverage="paired"`: the kernel vectors made of two pairs of representatives where
      each pair shares a check;
    - weight 4, `coverage="complete"`: every kernel vector of weight 4 made of representatives,
      such as a column touching three checks plus three columns touching one of them each. Kernel
      vectors that contain a duplicate are omitted: they are the sum of one made of representatives
      and weight-2 rows (or of two weight-2 rows).

    Every row of "paired" is a row of "complete". `minimal=True` keeps only rows of which no proper
    nonempty subset is in the kernel. For the rows above this drops exactly the rows that contain a
    column with no entry at all: if a proper subset of weight 1 or 3 is in the kernel, it or its
    complement is such a column, and a subset of weight 2 in the kernel is a pair of identical
    columns, which a row of weight 4 made of representatives does not contain. Problems built from
    a stim model have no such columns, so there every row is minimal.

    Returns a matrix whose rows are ordered by weight, then lexicographically by support.
    """
    if max_weight not in (2, 3, 4):
        raise ValueError("max_weight must be 2, 3 or 4")
    if coverage not in ("paired", "complete"):
        raise ValueError('coverage must be "paired" or "complete"')
    checks, observables = csc_array(as_scipy(checks)), csc_array(as_scipy(observables))
    num_columns = checks.shape[1]
    if observables.shape[1] != num_columns:
        raise ValueError("checks and observables must have the same number of columns")
    if num_columns == 0:
        return _rows_from_supports([], 0)

    signatures = _column_signatures(checks) ^ _column_signatures(observables, seed=1)
    order = np.argsort(signatures, kind="stable")
    sorted_signatures = signatures[order]
    is_first = np.concatenate([[True], sorted_signatures[1:] != sorted_signatures[:-1]])
    representative = np.zeros(num_columns, dtype=bool)
    representative[order[is_first]] = True
    checkless = representative & (np.diff(checks.indptr) == 0)

    supports = [_identical_columns(order, np.flatnonzero(is_first))]
    if max_weight >= 3:
        first, second = _pairs_sharing_a_check(checks, representative)
        pair_signatures = signatures[first] ^ signatures[second]
        triples = _triples(first, second, pair_signatures, order, sorted_signatures)
        if coverage == "complete":
            e, f = _all_pairs(np.flatnonzero(checkless))
            more = _triples(e, f, signatures[e] ^ signatures[f], order, sorted_signatures)
            triples = _sorted_unique_rows(np.concatenate([triples, more]))
        supports.append(triples)
    if max_weight >= 4:
        if coverage == "paired":
            supports.append(_quadruples(first, second, pair_signatures))
        else:
            supports.append(
                _all_quadruples(checks, signatures, representative, first, second, pair_signatures)
            )

    found = [_drop_hash_collisions(s, checks, observables) for s in supports if len(s)]
    if minimal:
        empty = (np.diff(checks.indptr) == 0) & (np.diff(observables.indptr) == 0)
        found = [s[~empty[s].any(axis=1)] for s in found]
    return _rows_from_supports(found, num_columns)


def _column_signatures(matrix: csc_array, seed: int = 0) -> NDArray[np.uint64]:
    """64-bit hash of every column that is linear over GF(2): sums of columns XOR their hashes."""
    row_hash = np.random.default_rng([2025, seed]).integers(
        0, 2**64, size=matrix.shape[0], dtype=np.uint64
    )
    signatures = np.zeros(matrix.shape[1], dtype=np.uint64)
    column_of_entry = np.repeat(np.arange(matrix.shape[1]), np.diff(matrix.indptr))
    np.bitwise_xor.at(signatures, column_of_entry, row_hash[matrix.indices])
    return signatures


def _identical_columns(
    order: NDArray[np.int64], group_starts: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Weight 2: pairs of columns with equal signatures."""
    pairs = [
        pair
        for group in np.split(order, group_starts[1:])
        if len(group) > 1
        for pair in combinations(sorted(group.tolist()), 2)
    ]
    return _sorted_unique_rows(np.array(pairs, dtype=np.int64).reshape(-1, 2))


def _pairs_sharing_a_check(
    checks: csc_array, allowed: NDArray[np.bool_]
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Distinct pairs a < b of allowed columns that have a check in common."""
    rows = csr_array(checks)
    rows.sort_indices()
    num_columns = checks.shape[1]
    codes = []
    for row in range(rows.shape[0]):
        columns = rows.indices[rows.indptr[row] : rows.indptr[row + 1]].astype(np.int64)
        columns = columns[allowed[columns]]
        a, b = np.triu_indices(len(columns), 1)
        codes.append(columns[a] * num_columns + columns[b])
    unique = np.unique(np.concatenate(codes)) if codes else np.zeros(0, dtype=np.int64)
    return unique // num_columns, unique % num_columns


def _triples(
    first: NDArray[np.int64],
    second: NDArray[np.int64],
    pair_signatures: NDArray[np.uint64],
    order: NDArray[np.int64],
    sorted_signatures: NDArray[np.uint64],
) -> NDArray[np.int64]:
    """Weight 3: pairs whose sum is a third column."""
    low = np.searchsorted(sorted_signatures, pair_signatures, side="left")
    high = np.searchsorted(sorted_signatures, pair_signatures, side="right")
    counts = high - low
    pair = np.repeat(np.arange(len(first)), counts)
    offset = np.arange(len(pair)) - np.repeat(np.cumsum(counts) - counts, counts)
    third = order[low[pair] + offset]
    supports = np.column_stack([first[pair], second[pair], third])
    return _sorted_unique_rows(_with_distinct_entries(supports))


def _quadruples(
    first: NDArray[np.int64], second: NDArray[np.int64], pair_signatures: NDArray[np.uint64]
) -> NDArray[np.int64]:
    """Weight 4: two pairs with equal sums."""
    order = np.argsort(pair_signatures, kind="stable")
    ordered = pair_signatures[order]
    starts = np.flatnonzero(np.concatenate([[True], ordered[1:] != ordered[:-1]]))
    sizes = np.diff(np.append(starts, len(ordered)))
    supports = [np.zeros((0, 4), dtype=np.int64)]
    for size in np.unique(sizes[sizes > 1]):
        members = order[starts[sizes == size][:, None] + np.arange(size)]
        for i, j in combinations(range(size), 2):
            p, q = members[:, i], members[:, j]
            supports.append(np.column_stack([first[p], second[p], first[q], second[q]]))
    return _sorted_unique_rows(_with_distinct_entries(np.concatenate(supports)))


def _all_pairs(columns: NDArray[np.int64]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    i, j = np.triu_indices(len(columns), 1)
    return columns[i], columns[j]


def _all_quadruples(
    checks: csc_array,
    signatures: NDArray[np.uint64],
    representative: NDArray[np.bool_],
    first: NDArray[np.int64],
    second: NDArray[np.int64],
    pair_signatures: NDArray[np.uint64],
) -> NDArray[np.int64]:
    """Weight 4: every kernel vector of four representatives (up to hash collisions).

    Let {a, b, c, d} be one and D the check matrix. If one of its columns touches a check, at
    least two do; let a be the lowest of them. Some b shares a check with a. If D(a + b) != 0 for
    one such b, one of the two others, c, touches a check of D(a + b), so c > a, and the fourth
    column d is found from the signature of a + b + c (`_connected_quadruples`). Otherwise
    D(a) = D(b) and D(c) = D(d), and so does a vector in which no column touches a check: it is
    two pairs of columns with equal checks (or none) and equal sums, found as in `_quadruples`.
    """
    connected = _connected_quadruples(
        checks, signatures, representative, first, second, pair_signatures
    )
    twin_first, twin_second = _pairs_with_equal_checks(checks, representative)
    twins = _quadruples(twin_first, twin_second, signatures[twin_first] ^ signatures[twin_second])
    return _sorted_unique_rows(np.concatenate([connected, twins]))


def _connected_quadruples(
    checks: csc_array,
    signatures: NDArray[np.uint64],
    representative: NDArray[np.bool_],
    first: NDArray[np.int64],
    second: NDArray[np.int64],
    pair_signatures: NDArray[np.uint64],
) -> NDArray[np.int64]:
    """Weight 4: a < b share a check, c > a touches a check of D(a + b), d = a + b + c.

    The pairs are processed in chunks of about `_CANDIDATES_PER_CHUNK` triples (a, b, c).
    """
    num_checks, num_columns = checks.shape
    checks = checks.copy()
    checks.sum_duplicates()
    column_of_entry = np.repeat(np.arange(num_columns), np.diff(checks.indptr))
    kept = representative[column_of_entry]
    rows = csr_array(
        (np.ones(int(kept.sum()), np.uint8), (checks.indices[kept], column_of_entry[kept])),
        shape=(num_checks, num_columns),
    )
    row_starts, row_lengths = rows.indptr[:-1].astype(np.int64), np.diff(rows.indptr)
    row_columns = rows.indices.astype(np.int64)
    column_starts, column_lengths = checks.indptr[:-1].astype(np.int64), np.diff(checks.indptr)
    column_checks = checks.indices.astype(np.int64)

    members = np.flatnonzero(representative)
    by_signature = np.argsort(signatures[members])
    lookup_signatures, lookup_columns = signatures[members][by_signature], members[by_signature]

    column_cost = np.zeros(num_columns, dtype=np.int64)
    np.add.at(column_cost, column_of_entry, row_lengths[column_checks])
    pair_cost = column_cost[first] + column_cost[second]
    cumulative = np.cumsum(pair_cost)
    total = int(cumulative[-1]) if len(cumulative) else 0
    bounds = np.searchsorted(
        cumulative, np.arange(_CANDIDATES_PER_CHUNK, total, _CANDIDATES_PER_CHUNK)
    )
    found = [np.zeros((0, 4), dtype=np.int64)]
    start = 0
    for end in np.unique(np.append(bounds, len(first))):
        if end <= start:
            continue
        a, b, ab = first[start:end], second[start:end], pair_signatures[start:end]
        start = end
        # checks of D(a + b): entries of D(a) and D(b) that occur once
        owner_a, entry_a = _ragged(column_starts[a], column_lengths[a])
        owner_b, entry_b = _ragged(column_starts[b], column_lengths[b])
        keys = (
            np.concatenate([owner_a, owner_b]) * num_checks
            + column_checks[np.concatenate([entry_a, entry_b])]
        )
        keys, counts = np.unique(keys, return_counts=True)
        keys = keys[counts == 1]
        pair, check = keys // num_checks, keys % num_checks
        owner, entry = _ragged(row_starts[check], row_lengths[check])
        pair, c = pair[owner], row_columns[entry]
        valid = (c > a[pair]) & (c != b[pair])
        pair, c = pair[valid], c[valid]
        target = ab[pair] ^ signatures[c]
        position = np.minimum(np.searchsorted(lookup_signatures, target), len(members) - 1)
        hit = lookup_signatures[position] == target
        pair, c = pair[hit], c[hit]
        found.append(np.column_stack([a[pair], b[pair], c, lookup_columns[position[hit]]]))
    return _sorted_unique_rows(_with_distinct_entries(np.concatenate(found)))


def _pairs_with_equal_checks(
    checks: csc_array, allowed: NDArray[np.bool_]
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Pairs a < b of allowed columns with the same checks (no check at all included)."""
    columns = np.flatnonzero(allowed)
    check_signatures = _column_signatures(checks)[columns]
    order = np.argsort(check_signatures, kind="stable")
    ordered = check_signatures[order]
    starts = np.flatnonzero(np.concatenate([[True], ordered[1:] != ordered[:-1]]))
    pairs = [
        pair
        for group in np.split(columns[order], starts[1:])
        if len(group) > 1
        for pair in combinations(sorted(group.tolist()), 2)
    ]
    array = np.array(pairs, dtype=np.int64).reshape(-1, 2)
    return array[:, 0], array[:, 1]


def _ragged(
    starts: NDArray[np.int64], lengths: NDArray[np.int64]
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """(owner, position) of every element of the ranges starts[i] + range(lengths[i])."""
    owner = np.repeat(np.arange(len(starts)), lengths)
    offsets = np.cumsum(lengths) - lengths
    return owner, starts[owner] + np.arange(len(owner)) - offsets[owner]


def _with_distinct_entries(supports: NDArray[np.int64]) -> NDArray[np.int64]:
    supports = np.sort(supports, axis=1)
    distinct: NDArray[np.bool_] = (np.diff(supports, axis=1) != 0).all(axis=1)
    return supports[distinct]


def _sorted_unique_rows(supports: NDArray[np.int64]) -> NDArray[np.int64]:
    return np.unique(supports, axis=0) if len(supports) else supports


def _drop_hash_collisions(
    supports: NDArray[np.int64], checks: csc_array, observables: csc_array
) -> NDArray[np.int64]:
    """Keep only the supports that really are in both kernels."""
    candidates = _rows_from_supports([supports], checks.shape[1])
    valid = np.ones(len(supports), dtype=bool)
    for matrix in (checks, observables):
        product = csr_array(candidates @ matrix.T.astype(np.uint8))
        row_of_entry = np.repeat(np.arange(len(supports)), np.diff(product.indptr))
        valid[row_of_entry[product.data % 2 == 1]] = False
    return supports[valid]


def _rows_from_supports(supports: list[NDArray[np.int64]], num_columns: int) -> csr_array:
    lengths = np.concatenate([[0], *(np.full(len(s), s.shape[1]) for s in supports)])
    indices = np.concatenate([np.zeros(0, np.int32), *(s.ravel() for s in supports)])
    return csr_array(
        (np.ones(len(indices), np.uint8), indices.astype(np.int32), np.cumsum(lengths)),
        shape=(len(lengths) - 1, num_columns),
    )
