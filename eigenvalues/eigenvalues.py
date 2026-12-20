import math
import numpy as np

def calculate_eigenvalues(matrix: list) -> np.ndarray:
    n = len(matrix)
    if n == 1:
        return np.array([float(matrix[0][0])])
    if n == 2:
        a, b = float(matrix[0][0]), float(matrix[0][1])
        c, d = float(matrix[1][0]), float(matrix[1][1])
        tr = a + d
        disc = math.sqrt((a - d) * (a - d) + 4.0 * b * c)
        return np.array([(tr - disc) * 0.5, (tr + disc) * 0.5])

    m = np.asarray(matrix, dtype=np.float64)
    if np.array_equal(m, m.T):
        return np.linalg.eigvalsh(m)

    eigvals = np.linalg.eigvals(m).real
    eigvals.sort()
    return eigvals