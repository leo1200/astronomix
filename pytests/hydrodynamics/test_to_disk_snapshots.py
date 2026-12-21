"""
Disk checkpointing (``snapshot_storage_mode = TO_DISK``) with the snapshot callback and with donated state buffers.

The segmented driver runs one jitted segment between two snapshot times and saves the carry after each. The user
callable of ``activate_snapshot_callback`` is invoked (under jit) on the re-padded carry at ``t_start`` on a cold start
and at every segment end; ``donate_state`` lets each segment reuse the buffers of its input carry.

    JAX_PLATFORMS=cpu python -m pytest -m "" pytests/hydrodynamics/test_to_disk_snapshots.py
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
    PERIODIC_BOUNDARY,
)
from astronomix.option_classes.simulation_config import (
    ON_DEVICE,
    TO_DISK,
    VARAXIS,
    XAXIS,
    YAXIS,
    ZAXIS,
    StaticFloatVector,
    StaticIntVector,
)

# astronomix containers
from astronomix import (
    BoundarySettings,
    BoundarySettings1D,
    FDSolverConfig,
    SimulationConfig,
    SimulationParams,
)

# astronomix functions
from astronomix import (
    construct_primitive_state,
    finalize_config,
    get_registered_variables,
    time_integration,
)
from astronomix.time_stepping._utils import _unpad
from astronomix.setup_helpers.restart import restart_from_latest_checkpoint

pytestmark = pytest.mark.x64

NUM_CELLS = 8
NUM_SNAPSHOTS = 3
T_END = 0.03


def _run_setup(directory, **settings):
    """A 3D finite-difference hydro box with ghost cells (open along z), checkpointed to ``directory``."""
    settings = {
        "num_snapshots": NUM_SNAPSHOTS,
        "snapshot_storage_mode": TO_DISK,
        "snapshot_storage_path": None if directory is None else str(directory),
        **settings,
    }
    config = SimulationConfig(
        dimensionality=3,
        box_size=StaticFloatVector(1.0, 1.0, 1.0),
        num_cells=StaticIntVector(NUM_CELLS, NUM_CELLS, NUM_CELLS),
        solver_mode=FINITE_DIFFERENCE,
        solver_config=FDSolverConfig(),
        boundary_settings=BoundarySettings(
            x=BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY),
            y=BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY),
            z=BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY),
        ),
        progress_bar=False,
        **settings,
    )
    shape = (NUM_CELLS,) * 3
    config = finalize_config(config, (5,) + shape)
    registered_variables = get_registered_variables(config)
    params = SimulationParams(t_end=T_END, gamma=5.0 / 3.0, C_cfl=0.4)
    rng = np.random.default_rng(7)
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=jnp.asarray(1.0 + 0.2 * rng.random(shape)),
        velocity_x=jnp.asarray(0.3 * rng.standard_normal(shape)),
        velocity_y=jnp.asarray(0.3 * rng.standard_normal(shape)),
        velocity_z=jnp.asarray(0.3 * rng.standard_normal(shape)),
        gas_pressure=jnp.asarray(1.0 + 0.2 * rng.random(shape)),
    )
    return config, params, registered_variables, state


def _frame_recorder():
    """A snapshot callable that sends the time and the (padded) state to the host, and the list it fills."""
    frames = []

    def record(time, state):
        frames.append((float(time), np.asarray(state)))

    def snapshot_callable(time, state, registered_variables):
        jax.debug.callback(record, time, state)

    return snapshot_callable, frames


def test_frames_at_the_start_and_every_segment_end(tmp_path):
    """One frame at t_start and one per segment end; the last one holds the returned state, padded."""
    config, params, registered_variables, state = _run_setup(tmp_path / "run", activate_snapshot_callback=True)
    snapshot_callable, frames = _frame_recorder()
    final_state = np.asarray(
        time_integration(state, config, params, registered_variables, snapshot_callable=snapshot_callable)
    )
    jax.effects_barrier()
    times = [time for time, _ in frames]
    np.testing.assert_allclose(times, [T_END * k / NUM_SNAPSHOTS for k in range(NUM_SNAPSHOTS + 1)], rtol=1e-12)
    padded_shape = (5,) + (NUM_CELLS + 2 * config.num_ghost_cells,) * 3
    assert all(frame.shape == padded_shape for _, frame in frames)
    np.testing.assert_array_equal(np.asarray(_unpad(jnp.asarray(frames[0][1]), config)), np.asarray(state))
    np.testing.assert_array_equal(np.asarray(_unpad(jnp.asarray(frames[-1][1]), config)), final_state)


def test_resumed_run_emits_no_start_frame(tmp_path):
    """
    A run resumed from the last-but-one checkpoint records only the end of its one segment. (Resumed into the
    last segment, so that no snapshot time is recomputed from the restored start time.)
    """
    config, params, registered_variables, state = _run_setup(tmp_path / "run", activate_snapshot_callback=True)
    snapshot_callable, frames = _frame_recorder()
    uninterrupted = np.asarray(
        time_integration(state, config, params, registered_variables, snapshot_callable=snapshot_callable)
    )
    jax.effects_barrier()

    restored, restart_params, restart_state = restart_from_latest_checkpoint(
        tmp_path / "run", params, step=NUM_SNAPSHOTS - 1
    )
    resumed_config = config._replace(snapshot_storage_path=str(tmp_path / "resumed"), num_snapshots=1)
    resumed_callable, resumed_frames = _frame_recorder()
    resumed = np.asarray(
        time_integration(
            restored, resumed_config, restart_params, registered_variables,
            snapshot_callable=resumed_callable, restart_state=restart_state,
        )
    )
    jax.effects_barrier()
    np.testing.assert_array_equal(resumed, uninterrupted)
    assert len(resumed_frames) == 1
    np.testing.assert_allclose([time for time, _ in resumed_frames], [time for time, _ in frames[-1:]], rtol=1e-12)
    for (_, resumed_frame), (_, frame) in zip(resumed_frames, frames[-1:]):
        np.testing.assert_array_equal(resumed_frame, frame)


def test_donated_segments_equal_undonated(tmp_path):
    """With donate_state every segment reuses its input carry: same result, and frames still written."""
    results = {}
    for donate in (False, True):
        config, params, registered_variables, state = _run_setup(
            tmp_path / str(donate), activate_snapshot_callback=True, donate_state=donate
        )
        snapshot_callable, frames = _frame_recorder()
        results[donate] = np.asarray(
            time_integration(state, config, params, registered_variables, snapshot_callable=snapshot_callable)
        )
        jax.effects_barrier()
        assert len(frames) == NUM_SNAPSHOTS + 1
    np.testing.assert_array_equal(results[True], results[False])


def test_on_device_callback_sees_the_same_number_of_frames():
    """The ON_DEVICE loop calls the callable at t_start, once per snapshot interval and at the end, as TO_DISK."""
    config, params, registered_variables, state = _run_setup(
        None, activate_snapshot_callback=True, snapshot_storage_mode=ON_DEVICE
    )
    snapshot_callable, frames = _frame_recorder()
    time_integration(state, config, params, registered_variables, snapshot_callable=snapshot_callable)
    jax.effects_barrier()
    assert len(frames) == NUM_SNAPSHOTS + 1


@pytest.fixture
def without_shardy():
    """The GSPMD partitioner for the duration of a test (the sharded runs need it)."""
    previous = jax.config.jax_use_shardy_partitioner
    jax.config.update("jax_use_shardy_partitioner", False)
    yield
    jax.config.update("jax_use_shardy_partitioner", previous)


@pytest.mark.slow
@pytest.mark.devices(4)
def test_frames_of_a_sharded_run_equal_one_device(tmp_path, without_shardy):
    """Over 2 x 2 devices, with donated segments, the frames and the final state equal those of one device."""
    config, params, registered_variables, state = _run_setup(
        tmp_path / "one", activate_snapshot_callback=True, donate_state=True
    )
    snapshot_callable, frames = _frame_recorder()
    single = np.asarray(
        time_integration(jnp.array(state), config, params, registered_variables, snapshot_callable=snapshot_callable)
    )
    jax.effects_barrier()

    mesh = jax.make_mesh((1, 2, 2, 1), (VARAXIS, XAXIS, YAXIS, ZAXIS), axis_types=(AxisType.Auto,) * 4,
                         devices=jax.devices()[:4])
    sharding = NamedSharding(mesh, PartitionSpec(VARAXIS, XAXIS, YAXIS, ZAXIS))
    sharded_config = config._replace(snapshot_storage_path=str(tmp_path / "four"))
    sharded_callable, sharded_frames = _frame_recorder()
    sharded = np.asarray(
        time_integration(
            jax.device_put(state, sharding), sharded_config, params, registered_variables,
            snapshot_callable=sharded_callable, sharding=sharding,
        )
    )
    jax.effects_barrier()
    tolerance = 1e-12 * np.max(np.abs(single))
    np.testing.assert_allclose(sharded, single, rtol=0, atol=tolerance)
    assert len(sharded_frames) == len(frames) == NUM_SNAPSHOTS + 1
    # Under the module's thread-local ``jax.enable_x64`` the operands of a multi-device callback reach the host in
    # 32-bit floats (the callback runs on another thread); with 64-bit floats enabled globally they are 64-bit and
    # bit-identical. Compare at the precision that arrives.
    for (time, frame), (sharded_time, sharded_frame) in zip(frames, sharded_frames):
        # Temporary fix, until it is settled on main: pytest.approx takes a Python float as tolerance, not a NumPy
        # float32.
        precision = max(1e-12, 4 * float(np.finfo(sharded_frame.dtype).eps))
        assert sharded_time == pytest.approx(time, rel=precision)
        np.testing.assert_allclose(sharded_frame, frame, rtol=0, atol=precision * np.max(np.abs(frame)))
