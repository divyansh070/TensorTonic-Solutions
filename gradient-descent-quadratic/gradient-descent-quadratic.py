def gradient_descent_quadratic(a: float, b: float, c: float, x0: float, lr: float, steps: int) -> float:
    """
    Returns the final scalar x after the requested iterations.
    """
    # Write code her
    x1=x0
    for _ in range(steps):
        x1-=lr*(2*a*x1+b)
    return x1