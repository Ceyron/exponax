import jax.numpy as jnp
import pytest

import exponax as ex
from exponax.etdrk._utils import phi_functions, roots_of_unity


def test_roots_of_unity():
    """Verify roots_of_unity returns M points on the unit circle."""
    M = 16
    roots = roots_of_unity(M)

    assert roots.shape == (M,)
    # All roots should lie on the unit circle
    assert jnp.abs(roots) == pytest.approx(jnp.ones(M), abs=1e-6)
    # Roots should sum to approximately zero (equally spaced on circle)
    assert jnp.sum(roots) == pytest.approx(0.0, abs=1e-6)


def test_etdrk0_exact_for_linear():
    """ETDRK0 (used for purely linear PDEs) should solve diffusion exactly."""
    num_spatial_dims = 1
    domain_extent = 10.0
    num_points = 100
    dt = 0.1
    diffusivity = 0.1

    def analytical_solution(t, x):
        return jnp.exp(
            -((4 * 2 * jnp.pi / domain_extent) ** 2) * diffusivity * t
        ) * jnp.sin(4 * 2 * jnp.pi * x / domain_extent)

    grid = ex.make_grid(num_spatial_dims, domain_extent, num_points)
    u_0 = analytical_solution(0.0, grid)
    u_1_exact = analytical_solution(dt, grid)

    # Diffusion stepper uses order=0 (ETDRK0) by default
    stepper = ex.stepper.Diffusion(
        num_spatial_dims, domain_extent, num_points, dt, diffusivity=diffusivity
    )

    u_1_pred = stepper(u_0)

    # Should be exact to machine precision (linear PDE, spectral in space)
    assert u_1_pred == pytest.approx(u_1_exact, abs=1e-5)


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_etdrk_convergence_order(order):
    """
    Verify that ETDRK of the given order converges at rate O(dt^order) on
    Burgers equation. We use large enough dt values that the temporal error
    dominates over float32 precision.
    """
    num_spatial_dims = 1
    domain_extent = 3.0
    num_points = 64
    diffusivity = 0.02

    # Smooth initial condition with moderate amplitude
    grid = ex.make_grid(num_spatial_dims, domain_extent, num_points)
    u_0 = jnp.sin(2 * jnp.pi * grid / domain_extent)

    # Use large dt so temporal errors dominate, scale with order so
    # higher-order methods don't converge "too fast" to the noise floor
    dt_base = 0.2

    # Reference solution: very small dt with ETDRK4 (highest order)
    n_ref_steps = 256
    dt_ref = dt_base / n_ref_steps
    stepper_ref = ex.stepper.Burgers(
        num_spatial_dims,
        domain_extent,
        num_points,
        dt_ref,
        diffusivity=diffusivity,
        order=4,
    )
    u_ref = ex.repeat(stepper_ref, n_ref_steps)(u_0)

    # Test with refinements: 1, 2, 4 sub-steps to cover the same T=dt_base
    errors = []
    for refinement in [1, 2, 4]:
        n_steps = refinement
        dt = dt_base / refinement
        stepper = ex.stepper.Burgers(
            num_spatial_dims,
            domain_extent,
            num_points,
            dt,
            diffusivity=diffusivity,
            order=order,
        )
        u_pred = ex.repeat(stepper, n_steps)(u_0)
        error = float(jnp.sqrt(jnp.mean((u_pred - u_ref) ** 2)))
        errors.append(error)

    # Compute convergence rate from first two refinements
    rate = jnp.log2(errors[0] / errors[1])

    # The convergence rate should be approximately equal to the ETDRK order.
    # Allow generous tolerance since we're comparing against a numerical
    # reference and using single precision.
    assert rate > order - 0.25, (
        f"ETDRK{order}: expected rate ~{order}, got {rate:.2f} (errors: {errors})"
    )


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_etdrk_convergence_order_dispersive(order):
    """
    Verify the convergence order on the Korteweg-de Vries equation. Its linear
    operator is purely imaginary, so the ETDRK coefficients are complex.
    """
    domain_extent = 2 * jnp.pi
    num_points = 33
    t_end = 0.3

    grid = ex.make_grid(1, domain_extent, num_points)
    u_0 = 1.5 * jnp.sin(grid) + 0.75 * jnp.cos(2 * grid)

    def final_state(num_steps, order):
        stepper = ex.stepper.KortewegDeVries(
            1,
            domain_extent,
            num_points,
            t_end / num_steps,
            convection_scale=1.5,
            dispersivity=0.05,
            hyper_diffusivity=0.0,
            single_channel=True,
            conservative=True,
            order=order,
        )
        return ex.repeat(stepper, num_steps)(u_0)

    u_ref = final_state(256, 4)
    errors = [
        float(jnp.sqrt(jnp.mean((final_state(n, order) - u_ref) ** 2))) for n in (8, 16)
    ]
    rate = jnp.log2(errors[0] / errors[1])

    # Orders two to four would show a rate of one with real coefficients.
    assert rate > order - 0.5, (
        f"ETDRK{order}: expected rate ~{order}, got {rate:.2f} (errors: {errors})"
    )


def test_phi_functions():
    """Compare with a complex contour mean that stays away from the origin."""
    radii = jnp.array([0.0, 1e-3, 0.5, 0.99, 1.01, 3.0, 20.0])
    angles = jnp.array([0.5, 0.75, 1.0]) * jnp.pi
    z = radii[:, None] * jnp.exp(1j * angles)

    # 64 points on a circle of radius 2 around z
    zeta = z[..., None] + 2 * roots_of_unity(64)
    exp_zeta = jnp.exp(zeta)
    references = (
        jnp.mean((exp_zeta - 1) / zeta, axis=-1),
        jnp.mean((exp_zeta - 1 - zeta) / zeta**2, axis=-1),
        jnp.mean((exp_zeta - 1 - zeta - zeta**2 / 2) / zeta**3, axis=-1),
    )

    for phi, reference in zip(phi_functions(z), references, strict=True):
        assert phi == pytest.approx(reference, abs=1e-5)


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_etdrk_coefficients_opposite_contour_node(order):
    """The coefficients stay finite if L * dt is the negative of a contour node."""
    linear_operator = -roots_of_unity(16)[None]
    nonlinear_fun = ex.nonlin_fun.ZeroNonlinearFun(1, 30)
    etdrk = getattr(ex.etdrk, f"ETDRK{order}")(1.0, linear_operator, nonlinear_fun)

    for name, value in vars(etdrk).items():
        if name.startswith("_coef"):
            assert jnp.all(jnp.isfinite(value)), name
