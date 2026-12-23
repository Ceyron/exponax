from math import factorial
from typing import TypeVar

import jax.numpy as jnp
from jaxtyping import Array, Complex

M = TypeVar("M")


def roots_of_unity(M: int) -> Complex[Array, "M"]:
    """
    Return (complex-valued) array with M roots of unity. Useful to perform
    contour integrals in the complex plane.

    **Arguments:**

    - `M`: The number of roots of unity.

    **Returns:**

    - `roots`: The M roots of unity in an array of shape `(M,)`.
    """
    # return jnp.exp(1j * jnp.pi * (jnp.arange(1, M+1) - 0.5) / M)
    return jnp.exp(2j * jnp.pi * (jnp.arange(1, M + 1) - 0.5) / M)


def phi_functions(
    z: Complex[Array, "..."],
) -> tuple[
    Complex[Array, "..."],
    Complex[Array, "..."],
    Complex[Array, "..."],
]:
    r"""
    Evaluate the functions

    $$
    \varphi_1(z) = \frac{e^z - 1}{z},
    \qquad
    \varphi_{k+1}(z) = \frac{\varphi_k(z) - 1/k!}{z}
    $$

    for $k + 1 \leq 3$. A truncated Taylor series is used for $|z| \leq 1$ and
    the closed form elsewhere, so there is no cancellation or division by zero
    close to the origin.

    **Arguments:**

    - `z`: The (elementwise) argument.

    **Returns:**

    - `phi_1`, `phi_2`, `phi_3`: Arrays of the same shape as `z`.
    """
    small = jnp.abs(z) <= 1
    # Each branch only sees arguments for which it is finite.
    z_series = jnp.where(small, z, 0)
    z_closed = jnp.where(small, 1, z)

    closed_1 = jnp.expm1(z_closed) / z_closed
    closed_2 = (closed_1 - 1) / z_closed
    closed_3 = (closed_2 - 0.5) / z_closed

    def series(k):
        value = 1 / factorial(20 + k)
        for j in range(19, -1, -1):
            value = value * z_series + 1 / factorial(j + k)
        return value

    return (
        jnp.where(small, series(1), closed_1),
        jnp.where(small, series(2), closed_2),
        jnp.where(small, series(3), closed_3),
    )
