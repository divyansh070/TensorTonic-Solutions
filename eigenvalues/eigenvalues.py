import numpy as np

def calculate_eigenvalues(matrix: list) -> np.ndarray:
    """
    Returns a sorted NumPy array of real eigenvalues.
    """
    matrix_1= np.asarray(matrix)
    eigen_values= np.linalg.eigvals(matrix_1)
    return np.sort(eigen_values)