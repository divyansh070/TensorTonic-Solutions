import jax
import jax.numpy as jnp

def hessian_vector_product(w: jax.Array, v: jax.Array, x: jax.Array, y: jax.Array, alpha: float) -> jax.Array:
    """
    Returns the float32 Hessian-vector product of shape (D,).
    """
    def loss(w):
        logits = x @ w
        term_1 = jnp.mean(jnp.logaddexp(0.0, logits) - y * logits)
        reg = (alpha / 4.0) * jnp.sum(w ** 4)
        return term_1 + reg

    grad_loss = jax.grad(loss)
    _, hvp = jax.jvp(grad_loss, (w,), (v,))
    return hvp.astype(jnp.float32)