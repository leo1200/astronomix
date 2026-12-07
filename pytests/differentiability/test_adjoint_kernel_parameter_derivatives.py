"""
Derivatives with respect to the gas constants (``params``) through runs whose reverse mode takes the Pallas adjoint
kernels (``BackendConfig.pallas_adjoint``). The kernels carry no such derivative; the reverse rules take it from the
VJP of the native form with respect to the constants alone when a differentiation asks for it, so a gradient with
respect to gamma or the isothermal sound speed equals the one through the native tangent of the kernels, and both
equal a central difference.

Scheme: VL2-FV (the stage adjoint kernels; GLM MHD with HLLD and the isothermal gas with HLL).

    JAX_PLATFORMS=cpu python -m pytest -m "" pytests/differentiability/test_adjoint_kernel_parameter_derivatives.py
"""

# numerics
import numpy as np

# testing
import pytest

# jax
import jax
import jax.numpy as jnp

# astronomix constants
from astronomix.option_classes.simulation_config import (
    BACKWARDS,
    FINITE_VOLUME,
    HLL,
    IDEAL_GAS,
    ISOTHERMAL,
    PALLAS,
    PERIODIC_BOUNDARY,
)

# astronomix containers
from astronomix.option_classes.presets import ATHENAPK_VL2
from astronomix.option_classes.simulation_config import (
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    SimulationConfig,
)
from astronomix.option_classes.simulation_params import SimulationParams

# astronomix functions
from astronomix.initial_condition_generation.construct_primitive_state import construct_primitive_state
from astronomix.option_classes.simulation_config import finalize_config
from astronomix.time_stepping.time_integration import time_integration
from astronomix.variable_registry.registered_variables import get_registered_variables

PARAMS = SimulationParams(gamma=5.0 / 3.0, isothermal_sound_speed=1.0, minimum_density=1e-10, minimum_pressure=1e-12)
#: Two fixed steps of this size.
NUM_STEPS = 2
TIME_STEP = 0.002
#: The step of the central difference of the parameter, and the bound of the derivative against it (relative):
#: the difference also sees what the derivative holds constant (the correction mask, the limiter branches, the
#: largest signal speed of the cleaning), 2e-4 in the GLM case.
DIFFERENCE_STEP = 1e-6
DIFFERENCE_TOLERANCE = 2e-3
#: The bound of the derivative with the adjoint kernels against the one through the native tangent (relative).
KERNEL_TOLERANCE = 1e-10
#: The cases: (scheme, dimensionality, mhd, equation of state, cells, the parameter).
CASES = {
    "vl2_fv_glm_mhd_gamma": ("vl2", 2, True, IDEAL_GAS, 16, "gamma"),
    "vl2_fv_isothermal_mhd_sound_speed": ("vl2", 2, True, ISOTHERMAL, 16, "isothermal_sound_speed"),
}


def _loss(case_name, pallas_adjoint, interpret):
    """The weighted sum of the state after two fixed steps, as a function of the parameter of the case."""
    scheme, dimensionality, mhd, equation_of_state, cells, parameter_name = CASES[case_name]
    periodic = BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY)
    solver_mode = FINITE_VOLUME
    solver_config = ATHENAPK_VL2 if equation_of_state == IDEAL_GAS else ATHENAPK_VL2._replace(riemann_solver=HLL)
    config = SimulationConfig(
        solver_mode=solver_mode,
        solver_config=solver_config,
        dimensionality=dimensionality,
        mhd=mhd,
        equation_of_state=equation_of_state,
        num_cells=cells,
        box_size=1.0,
        boundary_settings=periodic if dimensionality == 1 else BoundarySettings(*([periodic] * dimensionality)),
        backend_config=BackendConfig(backend=PALLAS, pallas_interpret=interpret, pallas_adjoint=pallas_adjoint),
        differentiation_mode=BACKWARDS,
        fixed_timestep=True,
        num_timesteps=NUM_STEPS,
        progress_bar=False,
    )
    registered_variables = get_registered_variables(config)
    rng = np.random.default_rng(4)
    shape = (cells,) * dimensionality
    fields = dict(density=1.0 + 0.2 * rng.uniform(size=shape))
    for axis in "xyz"[: 3 if mhd else dimensionality]:
        fields[f"velocity_{axis}"] = 0.3 * rng.normal(size=shape)
    if equation_of_state == IDEAL_GAS:
        fields["gas_pressure"] = 1.0 + 0.2 * rng.uniform(size=shape)
    if mhd:
        for axis, strength in zip("xyz", (0.4, 0.3, 0.2)):
            # A uniform field: no divergence.
            fields[f"magnetic_field_{axis}"] = strength * np.ones(shape)
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        **{name: jnp.asarray(value, dtype=jnp.float64) for name, value in fields.items()},
    )
    config = finalize_config(config, state.shape)
    weights = jnp.asarray(np.random.default_rng(5).normal(size=state.shape), jnp.float64)

    def loss(parameter):
        params = PARAMS._replace(t_end=NUM_STEPS * TIME_STEP, **{parameter_name: parameter})
        return jnp.sum(weights * time_integration(state, config, params, registered_variables))

    return loss, getattr(PARAMS, parameter_name)


def _check_parameter_derivative(case_name, interpret):
    """The derivative with and without the adjoint kernels, and the central difference."""
    with jax.enable_x64(True):
        loss_kernels, value = _loss(case_name, True, interpret)
        loss_native, _ = _loss(case_name, False, interpret)
        value = jnp.asarray(value, jnp.float64)
        with_kernels = float(jax.jit(jax.grad(loss_kernels))(value))
        with_native_tangent = float(jax.jit(jax.grad(loss_native))(value))
        evaluate = jax.jit(loss_native)
        central = (float(evaluate(value + DIFFERENCE_STEP)) - float(evaluate(value - DIFFERENCE_STEP))) / (
            2.0 * DIFFERENCE_STEP
        )
        print(f"{case_name}: adjoint kernels {with_kernels:+.10e}, native tangent {with_native_tangent:+.10e}, "
              f"central difference {central:+.10e}")
        assert abs(with_kernels - with_native_tangent) <= KERNEL_TOLERANCE * abs(with_native_tangent)
        assert abs(with_kernels - central) <= DIFFERENCE_TOLERANCE * abs(central)


@pytest.mark.slow
@pytest.mark.parametrize("case_name", list(CASES))
def test_parameter_derivative_with_the_adjoint_kernels(case_name):
    """d loss / d parameter with the adjoint kernels equals the native tangent and the central difference."""
    _check_parameter_derivative(case_name, True)


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("case_name", list(CASES))
def test_parameter_derivative_with_the_compiled_adjoint_kernels(case_name):
    """The same with the compiled kernels."""
    _check_parameter_derivative(case_name, False)
