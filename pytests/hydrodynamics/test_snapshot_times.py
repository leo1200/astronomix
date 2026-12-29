"""A finite snapshot schedule must not terminate the adaptive integration."""

# jax
import jax
import jax.numpy as jnp

# numerics
import numpy as np

# testing
import pytest

# astronomix
import astronomix as ax


def _run(points, callback=None, slots=3):
    """Advance a uniform periodic gas with a time step that misses the end time without clipping."""
    config = ax.SimulationConfig(
        dimensionality=1,
        num_cells=16,
        box_size=1.0,
        boundary_settings=ax.BoundarySettings1D(ax.PERIODIC_BOUNDARY, ax.PERIODIC_BOUNDARY),
        progress_bar=False,
        return_snapshots=callback is None,
        activate_snapshot_callback=callback is not None,
        use_specific_snapshot_timepoints=True,
        num_snapshots=slots,
    )
    registered_variables = ax.get_registered_variables(config)
    state = ax.construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=jnp.ones(16),
        velocity_x=jnp.zeros(16),
        gas_pressure=jnp.ones(16),
    )
    config = ax.finalize_config(config, state.shape)
    params = ax.SimulationParams(t_end=0.05, dt_max=0.013, snapshot_timepoints=jnp.array(points))
    return ax.time_integration(state, config, params, registered_variables, snapshot_callable=callback)


@pytest.mark.parametrize("points", [[0.0, 0.02], [0.0, 0.02, 0.05]])
def test_specific_times_reach_end(points):
    result = _run(points)
    np.testing.assert_allclose(result.time_points, [0.0, 0.02, 0.05])


def test_final_snapshot_keeps_reserved_slot():
    result = _run([0.0, 0.02], slots=2)
    np.testing.assert_allclose(result.time_points, [0.0, 0.05])


def test_callback_uses_specific_times_then_final_state():
    recorded = []

    def callback(time, state, variables):
        jax.debug.callback(recorded.append, time, ordered=True)

    jax.block_until_ready(_run([0.0, 0.01], callback))
    jax.effects_barrier()
    np.testing.assert_allclose(recorded, [0.0, 0.01, 0.05])


def test_empty_schedule_only_records_the_final_state():
    result = _run([], slots=1)
    np.testing.assert_allclose(result.time_points, [0.05])
