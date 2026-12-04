"""
The halo of the Riemann-flux stage on a device mesh (``_padded_stage``).

The stage is exchanged once per split axis with the halo ``_stage_halo``, and
every step of the stage runs on the padded shard. A halo that is too small does
not fail loudly: the cells near the shard edge are computed from wrapped or
stale halo cells, and in the MHD form with the ramped correction weight a too
small halo (7 instead of 8) left the velocity falls four cells outside the
shard wrong while every stage increment of the tested states stayed equal (the
falls enter the update only through the guard). So the test compares what the
flux kernel reads, the x velocity falls at the four cells on either side of a
shard, inside the padded stage against the falls of the whole grid.

Two CPU devices (``conftest``: ``JAX_PLATFORMS=cpu`` gives several), the
Pallas interpreter, float64, 16^3 isothermal MHD with a rough state, x split
into two shards of 8 cells.
"""

# general
import numpy as np
import pytest

# jax
import jax
import jax.numpy as jnp
from jax.sharding import AxisType, NamedSharding, PartitionSpec

# astronomix
import astronomix._finite_difference._time_integrators._padded_stage as padded_stage
from astronomix._fluid_equations._equations_mhd import conserved_state_from_primitive_isothermal
from astronomix._finite_difference._magnetic_update._constrained_transport import update_cell_center_fields
from astronomix._pallas_helpers import pallas_mesh_context
from astronomix._spatial_operators._differencing import finite_difference_int6
from astronomix._spatial_operators._interpolate import interp_face_to_center
from astronomix.initial_condition_generation.construct_primitive_state import construct_primitive_state
from astronomix.option_classes.presets import FD_RIEMANN_ISOTHERMAL
from astronomix.option_classes.simulation_config import (
    FINITE_DIFFERENCE,
    ISOTHERMAL,
    NATIVE_JAX,
    PALLAS,
    PERIODIC_BOUNDARY,
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    SimulationConfig,
    finalize_config,
)
from astronomix.option_classes.simulation_params import SimulationParams
from astronomix.variable_registry.registered_variables import get_registered_variables

pytestmark = [pytest.mark.devices(2), pytest.mark.slow, pytest.mark.x64]

N = 16
SHARD = N // 2
#: The cells outside a shard whose falls the flux kernel reads: the guarded flux of the shard's first face reads
#: F_H one face further out, and F_H at a face reads the falls of the cells from three below to two above it.
READ_OFFSETS = list(range(-4, 0)) + list(range(SHARD, SHARD + 4))
#: The agreement required. Measured with the right halo: 1e-16 with float64 enabled for the whole process, 1.5e-7
#: under the suite's per-module x64 context (part of the interpreted path then runs in single precision); with the
#: halo one cell too small the fall four cells out was off by 1.5e-2 to 2.4e-1 fast speeds (6.3e-2 for this state).
TOLERANCE = 1e-5
PARAMS = SimulationParams(C_cfl=0.5, minimum_density=1e-10, isothermal_sound_speed=0.1, t_end=0.01)


def _config(backend, ramp):
    side = BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY)
    return SimulationConfig(
        solver_mode=FINITE_DIFFERENCE,
        dimensionality=3,
        mhd=True,
        equation_of_state=ISOTHERMAL,
        num_cells=N,
        box_size=1.0,
        boundary_settings=BoundarySettings(side, side, side),
        backend_config=BackendConfig(backend=backend, pallas_interpret=True, pallas_block_shape=(2, 8, 8)),
        solver_config=FD_RIEMANN_ISOTHERMAL._replace(correction_ramp=ramp),
        progress_bar=False,
    )


def _rough_state(config, registered_variables, seed=3):
    """Smooth modes plus noise in velocity and density, a divergence-free field with a noisy vector potential."""
    x = (np.arange(N) + 0.5) / N
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    s, c = (lambda a: np.sin(2 * np.pi * a)), (lambda a: np.cos(2 * np.pi * a))
    half, dx, shape = 0.5 / N, 1.0 / N, (N,) * 3
    density = 1.0 + 0.2 * s(X + 0.07) * c(Y + 0.13) + 0.1 * s(Z + 0.11)
    velocity = [0.3 * s(Y + 0.21) * c(Z + 0.03) + 0.08 * s(X + 0.17),
                0.25 * s(Z + 0.41) * c(X + 0.09) + 0.08 * s(Y + 0.57),
                0.2 * s(X + 0.29) * c(Y + 0.19) + 0.08 * c(Z + 0.23)]
    faces = [0.45 + 0.15 * s(Y + 0.12) * c(Z + 0.04) + 0.06 * s(X + half + 0.37) * c(Y + 0.27),
             0.2 + 0.15 * s(Z + 0.33) * c(X + 0.06) - 0.06 * c(X + 0.37) * s(Y + half + 0.27),
             0.1 + 0.15 * s(X + 0.71) * c(Y + 0.08)]
    keys = jax.random.split(jax.random.key(seed), 8)
    density = density * 10.0 ** jax.random.uniform(keys[0], shape, minval=-0.3, maxval=0.3)
    velocity = [v + 0.2 * jax.random.normal(k, shape) for v, k in zip(velocity, keys[1:4])]
    a_x, a_y, a_z = (0.2 * dx * jax.random.normal(k, shape) for k in keys[5:8])
    faces = [jnp.asarray(f) for f in faces]
    faces = (faces[0] + (finite_difference_int6(a_z, 1) - finite_difference_int6(a_y, 2)) / dx,
             faces[1] + (finite_difference_int6(a_x, 2) - finite_difference_int6(a_z, 0)) / dx,
             faces[2] + (finite_difference_int6(a_y, 0) - finite_difference_int6(a_x, 1)) / dx)
    primitive = construct_primitive_state(
        config=config, registered_variables=registered_variables, density=jnp.asarray(density),
        velocity_x=velocity[0], velocity_y=velocity[1], velocity_z=velocity[2],
        magnetic_field_x=interp_face_to_center(faces[0], 0), magnetic_field_y=interp_face_to_center(faces[1], 1),
        magnetic_field_z=interp_face_to_center(faces[2], 2),
        interface_magnetic_field_x=faces[0], interface_magnetic_field_y=faces[1], interface_magnetic_field_z=faces[2],
    ).astype(jnp.float64)
    start = registered_variables.interface_magnetic_field_index.x
    conserved = conserved_state_from_primitive_isothermal(primitive[:start], config, registered_variables)
    return conserved, tuple(primitive[registered_variables.interface_magnetic_field_index[k]] for k in range(3))


def test_the_falls_read_at_the_shard_edges_equal_those_of_the_whole_grid(monkeypatch):
    """The standard scheme (ramped correction weight; the smoothness switch reads no falls)."""
    native = _config(NATIVE_JAX, True)
    registered_variables = get_registered_variables(native)
    conserved, fields = _rough_state(native, registered_variables)
    native = finalize_config(native, conserved.shape)
    pallas = finalize_config(_config(PALLAS, True), conserved.shape)
    assert padded_stage.reads_velocity_fall(pallas)

    rebuilt = update_cell_center_fields(conserved, *fields, native, registered_variables, PARAMS)
    whole = np.asarray(padded_stage.velocity_fall(rebuilt, PARAMS, native, registered_variables)[0])

    captured = {}
    original = padded_stage.velocity_fall

    def capturing(state, parameters, config, variables):
        falls = original(state, parameters, config, variables)
        jax.debug.callback(lambda i, f: captured.__setitem__(int(i), np.asarray(f)),
                           jax.lax.axis_index("x"), falls[0])
        return falls

    monkeypatch.setattr(padded_stage, "velocity_fall", capturing)
    mesh = jax.make_mesh((2,), ("x",), axis_types=(AxisType.Auto,), devices=jax.devices()[:2])
    spec = PartitionSpec(None, "x")
    dx = 1.0 / N
    speed = float(jnp.max(jnp.abs(conserved[registered_variables.momentum_index.x]
                                  / conserved[registered_variables.density_index])))
    dt = 0.5 * dx / (speed + 1.0)
    with mesh, pallas_mesh_context(mesh, spec):
        sharded = jax.device_put(conserved, NamedSharding(mesh, spec))
        sharded_fields = tuple(jax.device_put(f, NamedSharding(mesh, PartitionSpec("x"))) for f in fields)
        assert padded_stage.padded_stage_supported(sharded, pallas)
        jax.block_until_ready(jax.jit(
            lambda q, b: padded_stage.riemann_flux_stage_on_padded_shards(
                q, b, dt, dx, PARAMS, pallas, registered_variables)
        )(sharded, sharded_fields))

    assert sorted(captured) == [0, 1]
    for shard, falls in captured.items():
        margin = (falls.shape[0] - SHARD) // 2
        for offset in READ_OFFSETS:
            local = falls[margin + offset]
            reference = whole[(shard * SHARD + offset) % N]
            difference = float(np.max(np.abs(local - reference)))
            assert difference < TOLERANCE, (
                f"shard {shard}, cell {offset:+d} from its first cell: fall differs from the whole grid's by "
                f"{difference:.2e} (halo {padded_stage._stage_halo(pallas)})")
