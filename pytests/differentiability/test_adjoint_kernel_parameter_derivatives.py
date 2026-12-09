"""
Derivatives with respect to the gas constants (``params``) through runs whose reverse mode takes the Pallas adjoint
kernels (``BackendConfig.pallas_adjoint``). The kernels carry no such derivative; the reverse rules take it from the
VJP of the native form with respect to the constants alone when a differentiation asks for it, so a gradient with
respect to gamma or the isothermal sound speed equals the one through the native tangent of the kernels, and both
equal a central difference. Where an adjoint kernel has no such path (the WENO fluxes, any ``pallas_vjp_call``
without ``aux_backward``), the differentiation raises instead of returning a silent zero.

Schemes: VL2-FV (the stage adjoint kernels; GLM MHD with HLLD and the isothermal gas with HLL), R5-FD (the
Riemann-flux scheme with its own adjoint kernels, hydrodynamic form, 1D; and with the straight-through rule, whose
reverse mode takes the sibling's adjoint kernels in the MHD form, 3D, compiled only). The straight-through
derivative is compared with the native tangent only: it is the sibling's derivative along the scheme's trajectory,
which no central difference of a forward map measures.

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
    FINITE_DIFFERENCE,
    FINITE_VOLUME,
    HLL,
    IDEAL_GAS,
    ISOTHERMAL,
    PALLAS,
    PERIODIC_BOUNDARY,
)

# astronomix containers
from astronomix.option_classes.presets import ATHENAPK_VL2, FD_RIEMANN_IDEAL_GAS
from astronomix.option_classes.simulation_config import (
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    SimulationConfig,
)
from astronomix.option_classes.simulation_params import SimulationParams

# astronomix functions
from astronomix._pallas_helpers import pallas_vjp_call
from astronomix.initial_condition_generation.construct_primitive_state import construct_primitive_state
from astronomix.option_classes.simulation_config import finalize_config
from astronomix.time_stepping.time_integration import time_integration
from astronomix.variable_registry.registered_variables import get_registered_variables

PARAMS = SimulationParams(gamma=5.0 / 3.0, isothermal_sound_speed=1.0, minimum_density=1e-10, minimum_pressure=1e-12)
#: Two fixed steps of this size.
NUM_STEPS = 2
TIME_STEP = 0.002
#: The step of the central difference of the parameter, and the bound of the derivative against it (relative).
#: Measured on a CPU: 8.6e-9 (VL2-FV, gamma), 1.4e-8 (VL2-FV, sound speed), 1.2e-8 (R5-FD hydro, gamma). Other
#: states can sit closer to a selection the derivative holds constant (correction mask, limiter branch, largest
#: signal speed), where the two differ by more (2e-4 seen in the review), hence the margin.
DIFFERENCE_STEP = 1e-6
DIFFERENCE_TOLERANCE = 1e-5
#: The bound of the derivative with the adjoint kernels against the one through the native tangent (relative).
KERNEL_TOLERANCE = 1e-10
#: The cases: (scheme, dimensionality, mhd, equation of state, cells, the parameter).
CASES = {
    "vl2_fv_glm_mhd_gamma": ("vl2", 2, True, IDEAL_GAS, 16, "gamma"),
    "vl2_fv_isothermal_mhd_sound_speed": ("vl2", 2, True, ISOTHERMAL, 16, "isothermal_sound_speed"),
    "r5_fd_hydro_gamma": ("r5", 1, False, IDEAL_GAS, 32, "gamma"),
    "r5_fd_straight_through_mhd_gamma": ("r5_straight_through", 3, True, IDEAL_GAS, 8, "gamma"),
}


def _loss(case_name, pallas_adjoint, interpret):
    """The weighted sum of the state after two fixed steps, as a function of the parameter of the case."""
    scheme, dimensionality, mhd, equation_of_state, cells, parameter_name = CASES[case_name]
    periodic = BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY)
    if scheme == "vl2":
        solver_mode = FINITE_VOLUME
        solver_config = ATHENAPK_VL2 if equation_of_state == IDEAL_GAS else ATHENAPK_VL2._replace(riemann_solver=HLL)
    else:
        solver_mode = FINITE_DIFFERENCE
        solver_config = FD_RIEMANN_IDEAL_GAS._replace(ad_smooth_sibling=scheme == "r5_straight_through")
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
            # A uniform field: no divergence for the cell-centred (VL2-FV) and the face-centred (R5-FD) field.
            fields[f"magnetic_field_{axis}"] = strength * np.ones(shape)
            if solver_mode == FINITE_DIFFERENCE:
                fields[f"interface_magnetic_field_{axis}"] = strength * np.ones(shape)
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
        if CASES[case_name][0] != "r5_straight_through":
            # The straight-through rule takes the sibling's derivative along the configured scheme's trajectory: it
            # is the derivative of no forward map, so no central difference measures it (on this case, float64:
            # -0.26854 against -0.24236 for the scheme's map and -0.3346 for the sibling's).
            assert abs(with_kernels - central) <= DIFFERENCE_TOLERANCE * abs(central)


@pytest.mark.slow
@pytest.mark.parametrize("case_name", [name for name in CASES if CASES[name][0] != "r5_straight_through"])
def test_parameter_derivative_with_the_adjoint_kernels(case_name):
    """d loss / d parameter with the adjoint kernels equals the native tangent and the central difference."""
    _check_parameter_derivative(case_name, True)


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("case_name", list(CASES))
def test_parameter_derivative_with_the_compiled_adjoint_kernels(case_name):
    """The same with the compiled kernels (the straight-through MHD form only here: its interpreted reverse mode
    compiles for a long time on a CPU)."""
    _check_parameter_derivative(case_name, False)


def test_adjoint_kernel_without_a_parameter_rule_raises():
    """A ``pallas_vjp_call`` without ``aux_backward`` raises when its ``aux`` is differentiated (no silent zero),
    and differentiates its state as before."""

    def forward(state, aux):
        return state * aux

    def backward(state, aux, cotangent):
        return cotangent * aux

    def call(state, aux):
        return jnp.sum(pallas_vjp_call(state, aux, pallas_forward=forward, pallas_backward=backward))

    state = jnp.arange(3.0)
    aux = jnp.asarray(2.0)
    np.testing.assert_allclose(np.asarray(jax.grad(call)(state, aux)), 2.0 * np.ones(3))
    with pytest.raises(NotImplementedError, match="pallas_adjoint=False"):
        jax.grad(call, argnums=1)(state, aux)

    def call_with_rule(state, aux):
        return jnp.sum(
            pallas_vjp_call(
                state,
                aux,
                pallas_forward=forward,
                pallas_backward=backward,
                aux_backward=lambda state, aux, cotangent: jnp.sum(cotangent * state),
            )
        )

    assert float(jax.grad(call_with_rule, argnums=1)(state, aux)) == pytest.approx(3.0)


def test_parameters_no_kernel_reads_need_no_parameter_rule():
    """
    With simulation parameters as ``aux`` only the fields the kernels read (``KERNEL_PARAMETER_FIELDS``, the gas
    constants) count: a derivative with respect to another field (here ``t_end``, as the weights of a network in
    ``per_step_update_params`` would be) runs without ``aux_backward`` and is zero through the kernels, one with
    respect to gamma raises.
    """

    def forward(state, params):
        return state * params.gamma

    def backward(state, params, cotangent):
        return cotangent * params.gamma

    def call(state, t_end, gamma):
        params = SimulationParams(gamma=gamma, t_end=t_end)
        return jnp.sum(pallas_vjp_call(state, params, pallas_forward=forward, pallas_backward=backward) * t_end)

    state = jnp.arange(3.0)
    t_end, gamma = jnp.asarray(2.0), jnp.asarray(1.5)
    # through the kernels the result does not depend on t_end; the factor t_end outside gives sum(state * gamma)
    assert float(jax.grad(call, argnums=1)(state, t_end, gamma)) == pytest.approx(4.5)
    with pytest.raises(NotImplementedError, match="pallas_adjoint=False"):
        jax.grad(call, argnums=2)(state, t_end, gamma)
