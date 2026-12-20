import math
import numpy as np
from numpy.linalg import _umath_linalg

_eigvals = _umath_linalg.eigvals
_eigvalsh = _umath_linalg.eigvalsh_lo
_asarray = np.asarray
_array = np.array
_float64 = np.float64
_sqrt = math.sqrt


def calculate_eigenvalues(matrix: list) -> np.ndarray:
    n = len(matrix)
    if n == 1:
        return _array((float(matrix[0][0]),), dtype=_float64)
    if n == 2:
        r0, r1 = matrix[0], matrix[1]
        a, b, c, d = r0[0], r0[1], r1[0], r1[1]
        tr = a + d
        disc = _sqrt((a - d) * (a - d) + 4.0 * b * c)
        return _array(((tr - disc) * 0.5, (tr + disc) * 0.5), dtype=_float64)

    m = _asarray(matrix, dtype=_float64)
    if n >= 16 and (m == m.T).all():
        return _eigvalsh(m)

    res = _eigvals(m).real
    res.sort()
    return res