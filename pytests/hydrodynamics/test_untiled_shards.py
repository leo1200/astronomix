"""
Kernels on shards that the block does not tile: a grid with ghost cells has ``N + 2 * num_ghost_cells`` cells per
axis, so its shards are often no block multiple (1032 cells over four devices give 258). ``_pallas_call_sharded``
then extends every split axis of the shard to a block multiple (``_shard_alignment``) and cuts the extension off
again. Checked on a 3D finite-difference box with ghost cells (periodic x and y, open z, as a mixing layer) on four
fake CPU devices in Pallas interpret mode: meshes whose shards need the extension, which the kernels refused
before, give the result of one device, and a mesh whose shards a block already tiles is left as it was.

    JAX_PLATFORMS=cpu python -m pytest -m "" pytests/hydrodynamics/test_untiled_shards.py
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
from astronomix import (
    FINITE_DIFFERENCE,
    OPEN_BOUNDARY,
    PALLAS,
    PERIODIC_BOUNDARY,
)
from astronomix.option_classes.simulation_config import (
    VARAXIS,
    XAXIS,
    YAXIS,
    ZAXIS,
)

# astronomix containers
from astronomix import (
    BoundarySettings,
    BoundarySettings1D,
    FDSolverConfig,
    SimulationConfig,
    SimulationParams,
)
from astronomix.option_classes.simulation_config import (
    BackendConfig,
    StaticFloatVector,
    StaticIntVector,
)

# astronomix functions
from astronomix import (
    construct_primitive_state,
    finalize_config,
    get_registered_variables,
    time_integration,
)
from astronomix._pallas_helpers import _shard_alignment

NUM_CELLS = 12
NUM_CELLS_Z = 16
NUM_STEPS = 3


def test_shards_tiled_by_a_smaller_block_are_not_extended():
    """The extension per split axis, for the shards of a 1024^2 x 1536 grid with 4 ghost cells, block (4, 4, 4)."""
    block = (4, 4, 4)
    # 2 x 4 devices: (2, 4, 4) tiles the shard, the kernels run on it as before
    assert _shard_alignment((516, 258, 1544), block, {0, 1}) == (0, 0, 0)
    # 4 x 4 devices: (2, 2, 4) holds fewer cells than a warp
    assert _shard_alignment((258, 258, 1544), block, {0, 1}) == (2, 2, 0)
    # 8 x 8 devices, with the block-rounded halo of 4 cells along x
    assert _shard_alignment((137, 129, 1544), block, {0, 1}) == (3, 3, 0)


def _mixing_layer_box():
    """A shear layer of contrast 10 with a rough state, ghost cells along z (open), block (4, 4, 4)."""
    config = SimulationConfig(
        dimensionality=3,
        box_size=StaticFloatVector(1.0, 1.0, NUM_CELLS_Z / NUM_CELLS),
        num_cells=StaticIntVector(NUM_CELLS, NUM_CELLS, NUM_CELLS_Z),
        solver_mode=FINITE_DIFFERENCE,
        solver_config=FDSolverConfig(weno_positivity_preserving=True),
        backend_config=BackendConfig(backend=PALLAS, pallas_interpret=True, pallas_block_shape=(4, 4, 4)),
        boundary_settings=BoundarySettings(
            x=BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY),
            y=BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY),
            z=BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY),
        ),
        progress_bar=False,
        fixed_timestep=True,
        num_timesteps=NUM_STEPS,
        donate_state=False,
    )
    shape = (NUM_CELLS, NUM_CELLS, NUM_CELLS_Z)
    config = finalize_config(config, (5,) + shape)
    params = SimulationParams(
        t_end=1e-3 * NUM_STEPS, gamma=5.0 / 3.0, minimum_density=1e-2, minimum_pressure=1e-4
    )
    registered_variables = get_registered_variables(config)
    rng = np.random.default_rng(3)
    z = (np.arange(NUM_CELLS_Z) + 0.5) / NUM_CELLS
    layer = 0.5 * (1.0 + np.tanh((z - 0.5 * NUM_CELLS_Z / NUM_CELLS) / 0.05))
    layer = np.broadcast_to(layer, shape)
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=jnp.asarray((10.0 - 9.0 * layer) * (1.0 + 0.05 * rng.standard_normal(shape))),
        velocity_x=jnp.asarray(0.65 * (layer - 0.5)),
        velocity_y=jnp.asarray(0.05 * rng.standard_normal(shape)),
        velocity_z=jnp.asarray(0.05 * rng.standard_normal(shape)),
        gas_pressure=jnp.asarray(1.0 + 0.02 * rng.standard_normal(shape)),
    )
    return config, params, registered_variables, state


@pytest.fixture
def without_shardy():
    """The GSPMD partitioner for the duration of a test (the mesh wrapper of the kernels needs it)."""
    previous = jax.config.jax_use_shardy_partitioner
    jax.config.update("jax_use_shardy_partitioner", False)
    yield
    jax.config.update("jax_use_shardy_partitioner", previous)


@pytest.mark.slow
@pytest.mark.x64
@pytest.mark.devices(4)
@pytest.mark.parametrize("split", [(2, 1), (2, 2), (4, 1)], ids=["tiled", "extended_xy", "extended_x"])
def test_steps_on_untiled_shards_equal_one_device(split, without_shardy):
    """
    20 x 20 x 24 cells with the ghost cells. Over 2 x 1 devices a shard (10 x 20 x 24) is tiled by (2, 4, 4) and
    runs as before; over 2 x 2 (10 x 10) and 4 x 1 (5 x 20) devices no block of a warp tiles it, the kernels
    refused it before and now run on the extended shard.
    """
    config, params, registered_variables, state = _mixing_layer_box()
    expected = np.asarray(time_integration(state, config, params, registered_variables))

    num_x, num_y = split
    mesh = jax.make_mesh(
        (1, num_x, num_y, 1),
        (VARAXIS, XAXIS, YAXIS, ZAXIS),
        axis_types=(AxisType.Auto,) * 4,
        devices=jax.devices()[: num_x * num_y],
    )
    sharding = NamedSharding(mesh, PartitionSpec(VARAXIS, XAXIS, YAXIS, ZAXIS))
    result = time_integration(
        jax.device_put(state, sharding), config, params, registered_variables, sharding=sharding
    )
    result = np.asarray(result)
    assert np.all(np.isfinite(result))
    assert np.max(np.abs(result - expected)) <= 1e-12 * np.max(np.abs(expected))
