import numpy as np

def vector_norm_3d(v: list) -> float | np.ndarray:
    """
    Returns a float or a NumPy array.
    """
    values = np.asarray(v,dtype=float)
    norms =np.linalg.norm(values , axis =-1)
    return norms