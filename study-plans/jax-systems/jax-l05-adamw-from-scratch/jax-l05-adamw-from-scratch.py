from typing import Any
import jax
import jax.numpy as jnp

def adamw_step(params: Any, grads: Any, state: dict, learning_rate: float, b1: float, b2: float, eps: float, weight_decay: float) -> dict:
    """
    Returns a dict with the updated params and the new state holding step, mu and nu.
    """
    step = jnp.asarray(state["step"], dtype=jnp.int32) + jnp.int32(1)
    mu_old= state["mu"]
    mu_new = jax.tree.map(lambda m, g: b1 * m + (1.0 - b1) * g, mu_old, grads)
    nu_old= state["nu"]
    nu_new= jax.tree.map(lambda n, g: b2 * n + (1.0 - b2) * g*g, nu_old, grads)
    bc1 = jnp.float32(1.0) - jnp.float32(b1) ** step
    bc2 = jnp.float32(1.0) - jnp.float32(b2) ** step
    # mu_bar=jax.tree.map(lambda m, bc1: m/bc1, mu_new, bc1)
    # nu_bar=jax.tree.map(lambda n, bc2: m/bc1, nu_new, bc2)

    para_new= jax.tree.map(lambda p,m,v:p - learning_rate * ((m / bc1) / (jnp.sqrt(v / bc2) + eps) + weight_decay * p), params, mu_new, nu_new)
    
    return {
        "params": para_new,
        "state": {
            "step": step,
            "mu": mu_new,
            "nu": nu_new,
        },
    }

    
    
