"""
The VL2-FV gradient must not depend on how its steps were rounded.

The van Leer limiter of the VL2 reconstruction (``_finite_volume/_reconstruction.py``,
``_van_leer_half_difference``) has a kink where one one-sided difference vanishes. At mirror-symmetric data (a sine
sampled at four cells per wavelength: every cell has one neighbour of equal value) the branch that reverse-mode AD
differentiates was picked by the sign of the rounding error of the "equal" neighbours, and that rounding differs
between the forward loop and the recomputation inside the checkpointed loop: the gradient changed by 25 % between 2
and 4 checkpoints (float64, 8^3, 4 steps). The limiter's derivative rule averages the two branches at such a tie.

1. The derivative of the half difference at Delta_L = +-1 ulp and 0, Delta_R = 1 is the same in all three cases.
2. The VL2-FV MHD testbed (ideal gas, beta 1 oblique field, 8^3, 4 adaptive steps) gives the same gradient with 2
   and with 4 checkpoints. (Without the rule this fails only where XLA rounds the recomputed step differently from
   the forward one, as on the CPU with jax 0.9.2; tests 1 and 3 do not depend on that.)
3. One step of the same testbed: the gradient's projection on three density-only random directions equals the
   central difference (the branch average at the single layer of kinks).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from astronomix import (
    BACKWARDS,
    CARTESIAN,
    FINITE_VOLUME,
    FORWARDS,
    NATIVE_JAX,
    PERIODIC_BOUNDARY,
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    SimulationConfig,
    SimulationParams,
    construct_primitive_state,
    finalize_config,
    get_helper_data,
    get_registered_variables,
    time_integration,
)
from astronomix.option_classes.presets import ATHENAPK_VL2  

pytestmark = pytest.mark.x64

CELLS, T_END, EPSILON = 8, 0.05, 1.0e-6
RHO_B, C_S, GAMMA = 1.0, 2.0, 5.0 / 3.0
P_B = C_S**2 * RHO_B / GAMMA
FIELD = (2.0 * P_B) ** 0.5  # plasma beta 1
DIRECTION = (2.0**-0.5, 2.0**-0.5, 0.0)


def _config(num_checkpoints, mode=BACKWARDS, t_end=T_END):
    periodic = BoundarySettings1D(left_boundary=PERIODIC_BOUNDARY, right_boundary=PERIODIC_BOUNDARY)
    config = SimulationConfig(
        solver_mode=FINITE_VOLUME,
        geometry=CARTESIAN,
        progress_bar=False,
        mhd=True,
        dimensionality=3,
        box_size=1.0,
        num_cells=CELLS,
        boundary_settings=BoundarySettings(periodic, periodic, periodic),
        return_snapshots=False,
        backend_config=BackendConfig(backend=NATIVE_JAX),
        solver_config=ATHENAPK_VL2,
        rematerialize_stages=True,
        donate_state=False,
        differentiation_mode=mode,
        num_checkpoints=num_checkpoints,
    )
    params = SimulationParams(C_cfl=0.3, t_end=t_end, gamma=GAMMA, gravitational_constant=0.0)
    return config, params


def _cost(rho_perturbation, velocity_x, config, params):
    """J = 1/2 sum(rho'^2 + |v|^2 + |B - B_0|^2) dV of the final state."""
    registered = get_registered_variables(config)
    ones = jnp.ones_like(rho_perturbation)
    state = construct_primitive_state(
        config,
        registered,
        density=RHO_B + rho_perturbation,
        velocity_x=velocity_x,
        velocity_y=0.0 * ones,
        velocity_z=0.0 * ones,
        gas_pressure=P_B + C_S**2 * rho_perturbation,
        magnetic_field_x=FIELD * DIRECTION[0] * ones,
        magnetic_field_y=FIELD * DIRECTION[1] * ones,
        magnetic_field_z=FIELD * DIRECTION[2] * ones,
    )
    final = time_integration(state, finalize_config(config, state.shape), params, registered)
    velocity, field = registered.velocity_index, registered.magnetic_index
    squared = (final[registered.density_index] - RHO_B) ** 2
    for axis in range(3):
        squared = squared + final[(velocity.x, velocity.y, velocity.z)[axis]] ** 2
        squared = squared + (final[(field.x, field.y, field.z)[axis]] - FIELD * DIRECTION[axis]) ** 2
    return 0.5 * jnp.sum(squared) / CELLS**3


def _initial_perturbation():
    """eps sin(4 pi (x + y + z)): a phase step of pi/2 per cell, so every cell has one neighbour of equal value
    along each axis (a one-sided difference that is zero up to rounding)."""
    config, _ = _config(2)
    centres = get_helper_data(config).geometric_centers
    rho = EPSILON * jnp.sin(4.0 * jnp.pi * (centres[..., 0] + centres[..., 1] + centres[..., 2]))
    return rho, jnp.zeros_like(rho)


def _gradient(num_checkpoints, t_end=T_END):
    config, params = _config(num_checkpoints, t_end=t_end)
    rho, velocity = _initial_perturbation()
    gradient = jax.jit(jax.grad(lambda r, v: _cost(r, v, config, params), argnums=(0, 1)))(rho, velocity)
    return np.concatenate([np.asarray(g).ravel() for g in gradient])


def test_van_leer_tangent_independent_of_rounding_sign():
    from astronomix._finite_volume._reconstruction import _van_leer_half_difference

    one_ulp = float(np.spacing(1.0))
    tangents = []
    for left in (one_ulp, -one_ulp, 0.0):
        _, tangent = jax.jvp(_van_leer_half_difference, (jnp.asarray(left), jnp.asarray(1.0)),
                             (jnp.asarray(1.0), jnp.asarray(0.0)))
        tangents.append(float(tangent))
    # the same derivative whichever way the rounding of a tie went (release: 1.0, 0.0, 0.0)
    assert tangents[0] == pytest.approx(tangents[1], abs=1e-12)
    assert tangents[0] == pytest.approx(tangents[2], abs=1e-12)
    # and the value is unchanged: Delta_L Delta_R / (Delta_L + Delta_R) where the signs agree, zero otherwise
    assert float(_van_leer_half_difference(jnp.asarray(1.0), jnp.asarray(3.0))) == 0.75
    assert float(_van_leer_half_difference(jnp.asarray(-1.0), jnp.asarray(3.0))) == 0.0


@pytest.fixture(scope="module")
def gradients():
    return {c: _gradient(c) for c in (2, 4)}


@pytest.mark.slow
def test_vl2_mhd_gradient_independent_of_checkpoint_count(gradients):
    # release (rel4): 6.7e-1 here (2.2e-1 in repro.py: |dJ/drho| 4.891e-9 against 6.097e-9); the patch: < 1e-6
    difference = np.linalg.norm(gradients[2] - gradients[4]) / np.linalg.norm(gradients[4])
    assert difference < 1e-6, difference


@pytest.mark.slow
def test_vl2_mhd_gradient_matches_central_difference_one_step():
    # One step (t_end 0.01 < dt 0.0134): the limiter kinks of the corrector form a single layer, so J(h) along a
    # direction is J_0 + g h + sum_i c_i max(0, a_i h) + O(h^2) and its central difference is the branch average.
    # A density-only direction: the field of the half step stays uniform (the velocity is zero), so it adds no kink.
    # Release (rel4): 6.59e-9 / -8.28e-9 / -3.44e-8 against 1.373e-8 / -1.419e-8 / -2.910e-8 (52 % off);
    # the patch: 1.372923e-8 / -1.419259e-8 / -2.909704e-8 (5e-5).
    t_end = 0.01
    config, params = _config(1, FORWARDS, t_end=t_end)
    rho, velocity = _initial_perturbation()
    cost = jax.jit(lambda r, v: _cost(r, v, config, params))
    rng = np.random.default_rng(0)
    gradient = _gradient(1, t_end=t_end)
    h = 1e-4 * EPSILON
    for _ in range(3):
        direction_rho = jnp.asarray(rng.standard_normal(rho.shape))
        central = (float(cost(rho + h * direction_rho, velocity))
                   - float(cost(rho - h * direction_rho, velocity))) / (2.0 * h)
        projection = float(np.asarray(direction_rho).ravel() @ gradient[: rho.size])
        assert projection == pytest.approx(central, rel=1e-3), (projection, central)
