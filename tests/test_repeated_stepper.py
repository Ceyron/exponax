import jax
import jax.numpy as jnp
import pytest

import exponax as ex


def test_repeated_stepper():
    DOMAIN_EXTENT = 1.0
    NUM_POINTS = 81
    DT = 0.1
    NUM_REPEATS = 10

    burgers_stepper = ex.stepper.Burgers(1, DOMAIN_EXTENT, NUM_POINTS, DT)

    burgers_stepper_repeated = ex.RepeatedStepper(burgers_stepper, NUM_REPEATS)

    burgers_stepper_repeated_manually = ex.repeat(burgers_stepper, NUM_REPEATS)

    u_0 = ex.ic.RandomTruncatedFourierSeries(1, max_one=True)(
        NUM_POINTS, key=jax.random.PRNGKey(0)
    )

    u_final = burgers_stepper_repeated(u_0)
    u_final_manually = burgers_stepper_repeated_manually(u_0)

    # Need a looser rel tolerance because Burgers is a decaying phenomenon,
    # hence the expected/reference state has low magnitude after 10 steps.
    assert u_final == pytest.approx(u_final_manually, rel=1e-3)


def test_repeated_stepper_dt():
    """RepeatedStepper.dt should equal sub_stepper.dt * num_sub_steps."""
    DT = 0.05
    NUM_REPEATS = 8

    sub_stepper = ex.stepper.Diffusion(1, 3.0, 32, DT, diffusivity=0.1)
    repeated = ex.RepeatedStepper(sub_stepper, NUM_REPEATS)

    assert repeated.dt == pytest.approx(DT * NUM_REPEATS, abs=1e-10)


def test_repeated_stepper_convergence():
    """
    For Burgers 1D, sub-stepping with many small steps should be more
    accurate than a single large step.
    """
    domain_extent = 3.0
    num_points = 64
    total_dt = 0.2
    diffusivity = 0.05

    grid = ex.make_grid(1, domain_extent, num_points)
    u_0 = jnp.sin(2 * jnp.pi * grid / domain_extent)

    # Reference: very fine sub-stepping
    dt_ref = total_dt / 64
    ref_stepper = ex.stepper.Burgers(
        1, domain_extent, num_points, dt_ref, diffusivity=diffusivity
    )
    u_ref = ex.repeat(ref_stepper, 64)(u_0)

    # Single large step
    single_stepper = ex.stepper.Burgers(
        1, domain_extent, num_points, total_dt, diffusivity=diffusivity
    )
    u_single = single_stepper(u_0)

    # Sub-stepped: 8 steps of total_dt/8
    dt_sub = total_dt / 8
    sub_stepper = ex.stepper.Burgers(
        1, domain_extent, num_points, dt_sub, diffusivity=diffusivity
    )
    repeated = ex.RepeatedStepper(sub_stepper, 8)
    u_sub = repeated(u_0)

    error_single = float(jnp.sqrt(jnp.mean((u_single - u_ref) ** 2)))
    error_sub = float(jnp.sqrt(jnp.mean((u_sub - u_ref) ** 2)))

    # Sub-stepped should be more accurate
    assert error_sub < error_single


@pytest.mark.parametrize("num_spatial_dims,num_points", [(2, 24), (2, 25), (3, 20)])
def test_repeated_stepper_keeps_unstable_equations_bounded(
    num_spatial_dims, num_points
):
    """
    Round-off in the conjugate pairs of the state grows like the unstable linear
    modes. It must not reach the solution in one long call.
    """
    # The fastest pair grows by exp(7 * 400 * 0.03), more than 1 / eps**2 in
    # double precision.
    stepper = ex.stepper.reaction.AllenCahn(
        num_spatial_dims,
        2 * jnp.pi,
        num_points,
        0.03,
        diffusivity=1.0,
        first_order_coefficient=8.0,
        third_order_coefficient=-8.0,
    )
    u_0 = 0.5 + 0.3 * ex.ic.RandomTruncatedFourierSeries(
        num_spatial_dims, cutoff=3, max_one=True
    )(num_points, key=jax.random.PRNGKey(0))

    u_repeated = ex.RepeatedStepper(stepper, 400)(u_0)
    u_physical = ex.repeat(stepper, 400)(u_0)

    assert u_repeated == pytest.approx(u_physical, abs=1e-4)


@pytest.mark.parametrize("num_points", [12, 13])
@pytest.mark.parametrize("num_spatial_dims", [1, 2, 3])
def test_repeated_stepper_matches_plain_fourier_sub_stepping(
    num_spatial_dims, num_points
):
    """
    Short runs must not change, including the Nyquist modes of an odd-derivative
    equation on an even grid.
    """
    stepper = ex.stepper.AdvectionDiffusion(
        num_spatial_dims, 1.0, num_points, 0.01, velocity=0.7, diffusivity=0.001
    )
    u_0 = jax.random.normal(
        jax.random.PRNGKey(1), (1,) + (num_points,) * num_spatial_dims
    )
    u_hat = ex.fft(u_0, num_spatial_dims=num_spatial_dims)
    u_plain = ex.ifft(
        ex.repeat(stepper.step_fourier, 10)(u_hat),
        num_spatial_dims=num_spatial_dims,
        num_points=num_points,
    )

    assert ex.RepeatedStepper(stepper, 10)(u_0) == pytest.approx(u_plain, abs=1e-5)
