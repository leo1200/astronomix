"""
The fused finite-volume stage kernel (``_finite_volume/_stage_pallas.py``) leaves the ghost cells of its output
unwritten when it has no base state; before explicit sources are added to that output the ghost cells are filled,
so that the gradient of a run with ghost cells and an explicit source (viscosity) is finite and equals the gradient
on the native backend. Interpreted (``BackendConfig.pallas_interpret``), float64.

    JAX_PLATFORMS=cpu python -m pytest -m "" pytests/hydrodynamics/test_fv_stage_kernel_explicit_sources.py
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
    HLLC,
    NATIVE_JAX,
    OPEN_BOUNDARY,
    PALLAS,
    PIECEWISE_LINEAR,
    VAN_LEER,
    VL2,
)

# astronomix containers
from astronomix.option_classes.simulation_config import (
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    FVSolverConfig,
    SimulationConfig,
)
from astronomix.option_classes.simulation_params import SimulationParams

# astronomix functions
from astronomix.initial_condition_generation.construct_primitive_state import construct_primitive_state
from astronomix.option_classes.simulation_config import finalize_config
from astronomix.time_stepping.time_integration import time_integration
from astronomix.variable_registry.registered_variables import get_registered_variables

PARAMS = SimulationParams(gamma=5.0 / 3.0, minimum_density=1e-10, minimum_pressure=1e-12)


def _hydro_setup(cells, boundary, backend=PALLAS, pallas_adjoint=False, extra=None):
    """2D hydrodynamics (VL2, HLLC, PLM) on ``cells``^2 with a rough state."""
    side = BoundarySettings1D(boundary, boundary)
    config = SimulationConfig(
        solver_mode=FINITE_VOLUME,
        dimensionality=2,
        mhd=False,
        num_cells=cells,
        box_size=1.0,
        boundary_settings=BoundarySettings(side, side),
        solver_config=FVSolverConfig(
            time_integrator=VL2,
            reconstruction=PIECEWISE_LINEAR,
            limiter=VAN_LEER,
            riemann_solver=HLLC,
            first_order_flux_correction=True,
        ),
        backend_config=BackendConfig(backend=backend, pallas_interpret=True, pallas_adjoint=pallas_adjoint),
        differentiation_mode=BACKWARDS,
        progress_bar=False,
        **(extra or {}),
    )
    registered_variables = get_registered_variables(config)
    rng = np.random.default_rng(11)
    shape = (cells, cells)
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=jnp.asarray(10.0 ** rng.uniform(-0.5, 0.0, shape)),
        velocity_x=jnp.asarray(rng.uniform(-0.6, 0.6, shape)),
        velocity_y=jnp.asarray(rng.uniform(-0.6, 0.6, shape)),
        gas_pressure=jnp.asarray(10.0 ** rng.uniform(-0.5, 0.0, shape)),
    )
    return config, registered_variables, state


@pytest.mark.slow
@pytest.mark.parametrize("pallas_adjoint", [False, True], ids=["native_tangent", "adjoint_kernels"])
def test_gradient_with_ghost_cells_and_an_explicit_source(pallas_adjoint):
    """
    Two fixed steps with open boundaries and viscosity (an explicit source between the stages; its coefficient is
    the default, zero): the gradient on the Pallas backend is finite and equals the native backend's.
    """
    with jax.enable_x64(True):
        viscosity = dict(diffusion_config=SimulationConfig().diffusion_config._replace(viscosity=True))
        gradients = {}
        for backend in (PALLAS, NATIVE_JAX):
            config, registered_variables, state = _hydro_setup(
                16, OPEN_BOUNDARY, backend=backend, pallas_adjoint=pallas_adjoint, extra=viscosity
            )
            config = finalize_config(config._replace(fixed_timestep=True, num_timesteps=2), state.shape)
            params = PARAMS._replace(t_end=0.004)
            weights = jnp.asarray(np.random.default_rng(5).normal(size=state.shape))

            def loss(initial_state):
                return jnp.sum(weights * time_integration(initial_state, config, params, registered_variables))

            gradients[backend] = np.asarray(jax.jit(jax.grad(loss))(state))
        assert np.all(np.isfinite(gradients[PALLAS]))
        difference = np.max(np.abs(gradients[PALLAS] - gradients[NATIVE_JAX])) / np.max(np.abs(gradients[NATIVE_JAX]))
        assert difference < 1e-10
