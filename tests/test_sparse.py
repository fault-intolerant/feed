"""The pure-NumPy binary matrices of feed.sparse."""

import numpy as np
import pytest
from scipy.sparse import coo_array, csr_array

from feed.sparse import BinaryCSC, BinaryCSR, as_scipy, has_odd_product


@pytest.fixture
def dense(rng):
    return (rng.random((19, 31)) < 0.3).astype(np.uint8)


@pytest.mark.parametrize("kind", [BinaryCSR, BinaryCSC])
def test_conversions(dense, kind):
    matrix = kind.from_matrix(dense)
    np.testing.assert_array_equal(matrix.toarray(), dense)
    np.testing.assert_array_equal(matrix.tocsr().toarray(), dense)
    np.testing.assert_array_equal(matrix.tocsc().toarray(), dense)
    np.testing.assert_array_equal(kind.from_matrix(csr_array(dense)).toarray(), dense)
    np.testing.assert_array_equal(as_scipy(matrix).toarray(), dense)
    assert matrix.indptr.dtype == matrix.indices.dtype == np.int32
    assert kind.from_matrix(matrix) is matrix


@pytest.mark.parametrize("kind", [BinaryCSR, BinaryCSC])
def test_matvec(dense, kind, rng):
    vector = rng.integers(0, 2, 31, dtype=np.uint8)
    expected = dense.astype(int) @ vector % 2
    np.testing.assert_array_equal(kind.from_matrix(dense).matvec_mod2(vector), expected)
    with pytest.raises(ValueError, match="vector length"):
        kind.from_matrix(dense).matvec_mod2(vector[:-1])


def test_repeated_entries_cancel_in_pairs():
    coo = coo_array(([1, 1, 1, 1], ([0, 0, 1, 1], [2, 2, 0, 0])), shape=(2, 3))
    coo_odd = coo_array(([1, 1, 1], ([0, 0, 0], [2, 2, 2])), shape=(2, 3))
    assert BinaryCSR.from_matrix(coo).nnz == 0
    np.testing.assert_array_equal(BinaryCSC.from_matrix(coo_odd).toarray(), [[0, 0, 1], [0, 0, 0]])


def test_rejects_other_entries():
    with pytest.raises(ValueError, match="0 or 1"):
        BinaryCSR.from_matrix(np.array([[0, 2]]))
    with pytest.raises(ValueError, match="2D"):
        BinaryCSC.from_matrix(np.zeros(3))


def test_has_odd_product(dense, rng):
    columns = BinaryCSC.from_matrix(dense)
    rows = BinaryCSR.from_matrix((rng.random((7, 31)) < 0.3).astype(np.uint8))
    expected = (dense.astype(int) @ rows.toarray().T.astype(int) % 2).any()
    assert has_odd_product(columns, rows) == expected
    assert not has_odd_product(columns, BinaryCSR.empty(3, 31))
