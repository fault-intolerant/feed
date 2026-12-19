"""Array types shared by the package."""

from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

BitArray: TypeAlias = NDArray[np.uint8]
FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int32]
# anything scipy.sparse.csr_array accepts: dense 0/1 matrices or sparse ones
MatrixLike: TypeAlias = Any
