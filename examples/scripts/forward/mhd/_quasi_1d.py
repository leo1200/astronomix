"""Quasi-one-dimensional isothermal MHD runs of the schemes of the paper.

The isothermal test problems of ``examples/scripts/forward/mhd``
(``isothermal_shock_tube.py``, ``colliding_stream_slab.py``) vary along x
only. R5-FD solves MHD in three dimensions, so every scheme runs the problem
on ``(N, 1, 1)`` cells, uniform and periodic along y and z:

    R5-FD     ``FD_RIEMANN_ISOTHERMAL`` (HLLEM-T Riemann flux, flux-form
              constrained transport, SSPRK(3,3)), isothermal, C_cfl = 1.0
    VL2-FV    ``ATHENAPK_VL2`` (VL2, van Leer slopes, HLLD, GLM, first-order
              flux correction), C_cfl = 0.3; the isothermal gas is emulated
              with gamma = 1.0001 and p = rho c^2 / gamma
    HOW-MHD   ``FD_PAPER`` without the upwind term of the constrained
              transport (WENO-Z flux splitting, SSPRK(5,4), as published),
              isothermal, C_cfl = 0.75; with the positivity-preserving WENO
              where a test needs it

The finite-difference schemes take ``dt = C_cfl dx / (sum of the largest
signal speeds of the three axes)``, the finite-volume scheme ``dt = C_cfl dx /
(largest signal speed)``. The reference solutions are runs of the isothermal
finite-volume scheme (VL2 with the HLL flux) on a much finer one-dimensional
grid (``REFERENCE``).
"""

# general
from typing import NamedTuple

# jax
import jax.numpy as jnp

# numerics
import numpy as np

# astronomix constants
from astronomix.option_classes.presets import (
    ATHENAPK_VL2,
    FD_PAPER,
    FD_RIEMANN_ISOTHERMAL,
)
from astronomix.option_classes.simulation_config import (
    FINITE_DIFFERENCE,
    FINITE_VOLUME,
    HLL,
    IDEAL_GAS,
    ISOTHERMAL,
    PERIODIC_BOUNDARY,
    POSITIVITY_HARD_FLOOR,
)

# astronomix containers
from astronomix.option_classes.simulation_config import (
    BoundarySettings,
    BoundarySettings1D,
    PositivityConfig,
    SimulationConfig,
    SnapshotSettings,
    StaticFloatVector,
    StaticIntVector,
)
from astronomix.option_classes.simulation_params import SimulationParams

# astronomix functions
from astronomix.initial_condition_generation.construct_primitive_state import (
    construct_primitive_state,
)
from astronomix.option_classes.simulation_config import finalize_config
from astronomix.time_stepping.time_integration import time_integration
from astronomix.variable_registry.registered_variables import get_registered_variables


#: The adiabatic index with which VL2-FV emulates the isothermal gas.
NEARLY_ISOTHERMAL_GAMMA = 1.0001


class Scheme(NamedTuple):
    """A scheme of the comparison with its settings and its look in the figures."""

    label: str
    color: str
    solver_mode: int
    solver_config: NamedTuple
    equation_of_state: int
    cfl: float


R5_FD = "r5-fd"
VL2_FV = "vl2-fv"
HOW_MHD = "how-mhd"
REFERENCE = "reference"

SCHEMES = {
    R5_FD: Scheme("R5-FD", "tab:red", FINITE_DIFFERENCE, FD_RIEMANN_ISOTHERMAL, ISOTHERMAL, 1.0),
    VL2_FV: Scheme("VL2-FV", "tab:orange", FINITE_VOLUME, ATHENAPK_VL2, IDEAL_GAS, 0.3),
    HOW_MHD: Scheme(
        "HOW-MHD", "tab:blue", FINITE_DIFFERENCE, FD_PAPER._replace(ct_upwind_dissipation=False), ISOTHERMAL, 0.75
    ),
    REFERENCE: Scheme(
        "reference", "black", FINITE_VOLUME, ATHENAPK_VL2._replace(riemann_solver=HLL), ISOTHERMAL, 0.3
    ),
}


def run_quasi_1d(
    scheme,
    profiles,
    box_length,
    sound_speed,
    end_time,
    boundary=PERIODIC_BOUNDARY,
    num_snapshots=2,
    mhd=True,
    positivity_preserving=False,
):
    """
    Run a problem that varies along x only.

    Args:
        scheme: A key of ``SCHEMES``. ``REFERENCE`` runs on a one-dimensional
            grid, the other schemes on ``(N, 1, 1)`` cells.
        profiles: The initial profiles along x as a dictionary of arrays of
            ``N`` cells with the keys ``density``, ``velocity_x`` and, where
            they are not zero, ``velocity_y``, ``velocity_z``,
            ``magnetic_field_x``, ``magnetic_field_y``, ``magnetic_field_z``.
        box_length: The length of the box along x.
        sound_speed: The isothermal sound speed.
        end_time: The end time of the run.
        boundary: The boundary condition along x.
        num_snapshots: The number of snapshots, equally spaced from the start
            to the end time.
        mhd: Whether to solve MHD (``False``: hydrodynamics; the magnetic
            profiles are then not read).
        positivity_preserving: HOW-MHD with the positivity-preserving WENO.

    Returns:
        (times, snapshots, steps): the snapshot times, the profiles at these
        times as a dictionary of arrays of shape ``(num_snapshots, N)`` with
        the keys of ``profiles``, and the number of time steps.
    """
    settings = SCHEMES[scheme]
    num_cells = len(profiles["density"])
    one_dimensional = scheme == REFERENCE
    side = BoundarySettings1D(boundary, boundary)
    periodic = BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY)
    if one_dimensional:
        shape = (num_cells,)
        geometry = dict(dimensionality=1, num_cells=num_cells, box_size=box_length, boundary_settings=side)
    else:
        shape = (num_cells, 1, 1)
        cell_size = box_length / num_cells
        geometry = dict(
            dimensionality=3,
            num_cells=StaticIntVector(num_cells, 1, 1),
            box_size=StaticFloatVector(box_length, cell_size, cell_size),
            boundary_settings=BoundarySettings(side, periodic, periodic),
        )
    solver_config = settings.solver_config
    if scheme == HOW_MHD:
        solver_config = solver_config._replace(weno_positivity_preserving=positivity_preserving)
    finite_volume = settings.solver_mode == FINITE_VOLUME
    positivity_config = PositivityConfig(per_step_mode=POSITIVITY_HARD_FLOOR) if finite_volume else PositivityConfig()
    config = SimulationConfig(
        mhd=mhd,
        solver_mode=settings.solver_mode,
        solver_config=solver_config,
        equation_of_state=settings.equation_of_state,
        positivity_config=positivity_config,
        progress_bar=False,
        **geometry,
    )
    registered_variables = get_registered_variables(config)

    def on_grid(key):
        values = np.asarray(profiles.get(key, np.zeros(num_cells)), dtype=np.float64)
        return jnp.asarray(np.broadcast_to(values.reshape(shape[:1] + (1,) * (len(shape) - 1)), shape).copy())

    names = ["density", "velocity_x"]
    if mhd or not one_dimensional:
        names += ["velocity_y", "velocity_z"]
    if mhd:
        names += ["magnetic_field_x", "magnetic_field_y", "magnetic_field_z"]
    fields = {name: on_grid(name) for name in names}
    if mhd and not finite_volume:
        fields.update({f"interface_{name}": fields[name] for name in names if name.startswith("magnetic")})
    if settings.equation_of_state == IDEAL_GAS:
        fields["gas_pressure"] = sound_speed ** 2 * fields["density"] / NEARLY_ISOTHERMAL_GAMMA
    state = construct_primitive_state(config=config, registered_variables=registered_variables, **fields)
    config = finalize_config(config, state.shape)
    config = config._replace(
        return_snapshots=True,
        num_snapshots=num_snapshots,
        snapshot_settings=SnapshotSettings(return_states=True, return_final_state=True),
    )
    params = SimulationParams(
        C_cfl=settings.cfl,
        t_end=end_time,
        isothermal_sound_speed=sound_speed,
        gamma=NEARLY_ISOTHERMAL_GAMMA,
        minimum_density=1e-10,
        minimum_pressure=1e-12,
    )
    result = time_integration(state, config, params, registered_variables)
    states = np.asarray(result.states).reshape(num_snapshots, -1, num_cells)

    velocity_index = registered_variables.velocity_index
    rows = {"density": registered_variables.density_index}
    if mhd or not one_dimensional:
        rows.update(velocity_x=velocity_index.x, velocity_y=velocity_index.y, velocity_z=velocity_index.z)
    else:
        rows.update(velocity_x=velocity_index)
    if mhd:
        magnetic_index = registered_variables.magnetic_index
        rows.update(
            magnetic_field_x=magnetic_index.x, magnetic_field_y=magnetic_index.y, magnetic_field_z=magnetic_index.z
        )
    snapshots = {name: states[:, row] for name, row in rows.items()}
    return np.asarray(result.time_points), snapshots, int(result.num_iterations)


def cell_averages(fine_profile, factor):
    """
    Average a profile on a finer grid over the cells of a coarser grid.

    Args:
        fine_profile: The profile on the fine grid (last axis along x).
        factor: The number of fine cells per coarse cell.

    Returns:
        The cell averages on the coarse grid.
    """
    fine_profile = np.asarray(fine_profile)
    return fine_profile.reshape(fine_profile.shape[:-1] + (-1, factor)).mean(axis=-1)
