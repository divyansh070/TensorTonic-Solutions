import numpy as np

def gradient_descent_step(values: list, gradients: list, learning_rate: float) -> tuple[list, float]:
    """
    Returns a fresh list of updated values and the predicted objective change.
    """
    if not values:
        return [], 0.0

    theta = np.asarray(values, dtype=np.float64)
    g = np.asarray(gradients, dtype=np.float64)
    lr = float(learning_rate)

    updated = theta - lr * g
    predicted_change = float(np.dot(g, updated - theta)) + 0.0

    return updated.tolist(), predicted_change