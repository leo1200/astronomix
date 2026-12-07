"""
The fused finite-volume stage kernel (``_finite_volume/_stage_pallas.py``) on a device mesh: the kernel resolves its
block on the shard it runs on, and a shard the block does not tile would leave cells unwritten, so the support
predicate refuses such a mesh and the step takes the native stage (the same result as on one device), while a mesh
whose shards the block tiles runs the kernel. Interpreted (``BackendConfig.pallas_interpret``), float64.

    JAX_PLATFORMS=cpu python -m pytest -m "" pytests/hydrodynamics/test_fv_stage_kernel_on_a_mesh.py
"""

# numerics
import numpy as np

# testing
import pytest

# jax
import jax
import jax.numpy as jnp
from jax.sharding import AxisType, NamedSharding, PartitionSpec

# astronomix constants
from astronomix.option_classes.simulation_config import (
    BACKWARDS,
    FINITE_VOLUME,
    HLLC,
    PALLAS,
    PERIODIC_BOUNDARY,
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
from astronomix._pallas_helpers import pallas_mesh_context
from astronomix._finite_volume._integrators import vl2_step
from astronomix._finite_volume._stage_pallas import _fv_stage_pallas_supported
from astronomix.data_classes.simulation_helper_data import get_helper_data
from astronomix.initial_condition_generation.construct_primitive_state import construct_primitive_state
from astronomix.option_classes.simulation_config import finalize_config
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


@pytest.fixture
def without_shardy():
    """The GSPMD partitioner for the duration of a test (the mesh wrapper of the kernels needs it)."""
    previous = jax.config.jax_use_shardy_partitioner
    jax.config.update("jax_use_shardy_partitioner", False)
    yield
    jax.config.update("jax_use_shardy_partitioner", previous)


@pytest.mark.slow
@pytest.mark.devices(4)
@pytest.mark.parametrize("num_devices, kernel_runs", [(4, False), (2, True)], ids=["untiled_shard", "tiled_shard"])
def test_a_step_on_a_mesh_equals_one_device(num_devices, kernel_runs, without_shardy):
    """
    24^2 cells split along x: on four devices a shard holds 6 x 24 cells, which no block of at least 32 cells
    tiles, so the predicate refuses the kernel and the step runs the native stage; on two devices (12 x 24) the
    kernel runs. Either way the step equals the step on one device.
    """
    with jax.enable_x64(True):
        config, registered_variables, state = _hydro_setup(24, PERIODIC_BOUNDARY)
        config = finalize_config(config, state.shape)
        helper_data = get_helper_data(config)

        def step(primitive_state):
            return vl2_step(primitive_state, 0.002, PARAMS.gamma, config, PARAMS, helper_data, registered_variables)

        expected = np.asarray(jax.jit(step)(state))
        mesh = jax.make_mesh(
            (num_devices,),
            ("x",),
            axis_types=(AxisType.Auto,),
            devices=jax.devices()[:num_devices],
        )
        spec = PartitionSpec(None, "x")
        with mesh, pallas_mesh_context(mesh, spec):
            assert _fv_stage_pallas_supported(state, config) == kernel_runs
            sharded = np.asarray(jax.jit(step)(jax.device_put(state, NamedSharding(mesh, spec))))
        assert np.all(np.isfinite(sharded))
        assert np.max(np.abs(sharded - expected)) <= 1e-12 * np.max(np.abs(expected))
