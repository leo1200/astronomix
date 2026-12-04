"""Double blast-wave problem (Woodward & Colella 1984) — paper figure.

Generates ``figures/double_blast.pdf`` (and a ``.png`` copy): the gas density
at t = 0.038 for the two schemes of the paper in their standard configurations,

    - VL2-FV   at   400 cells
    - R5-FD    at   400 cells
    - VL2-FV   at 10000 cells   (reference)

VL2-FV is the finite-volume scheme of AthenaPK (preset ``ATHENAPK_VL2`` with the
HLLC Riemann solver: van Leer predictor-corrector, PLM with van Leer slopes,
first-order flux correction) at AthenaPK's one-dimensional C_cfl = 0.5; R5-FD
is the fifth-order finite-difference scheme with a Riemann solver (preset
``FD_RIEMANN_IDEAL_GAS``: HLLC flux with bounded outer speeds, SSPRK(5,4)) at
C_cfl = 1.0, without floors. The 10000-cell run serves as a converged
reference; the two 400-cell runs show how the schemes resolve the
colliding-blast structure at coarse resolution. The script prints, for both,
the L1 density error against the reference (the mean absolute difference, on
the whole domain and on the plotted interval), the peak density, the number of
steps and the wall time; all runs are in double precision.

Run with the repo on PYTHONPATH (GPU picked via autocvd):

    PYTHONPATH=$(git rev-parse --show-toplevel) python examples/scripts/forward/hydro/double_blast.py [--rerun]
"""

# ==== GPU selection ====
from autocvd import autocvd
autocvd(num_gpus=1)
# ruff: noqa: E402
# =======================

# general
import time

# jax
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

# numerics
import numpy as np

# plotting
import matplotlib.pyplot as plt

# astronomix constants
from astronomix import (
    CARTESIAN,
    REFLECTIVE_BOUNDARY,
    FINITE_DIFFERENCE,
    FINITE_VOLUME,
    HLLC,
)
from astronomix.option_classes.presets import (
    ATHENAPK_VL2,
    FD_RIEMANN_IDEAL_GAS,
)
from astronomix.plotting_helpers.paper_style import TEXT_WIDTH, TWO_COLUMN, SINGLE_PANEL_WIDTH, layout_path

# astronomix containers
from astronomix import (
    SimulationConfig,
    SimulationParams,
    BoundarySettings1D,
    SnapshotSettings,
)

# astronomix functions
from astronomix import (
    finalize_config,
    get_helper_data,
    get_registered_variables,
    time_integration,
    construct_primitive_state,
)
from astronomix.plotting_helpers.paper_style import (
    figure_legend,
    use_paper_style,
)


# shared hydro-figure helpers
from _common import (
    DATA_DIR,
    EXACT_COLOR,
    FIG_DIR,
    R5FD_COLOR,
    R5FD_LABEL,
    VL2FV_COLOR,
    VL2FV_LABEL,
    rerun_requested,
)

BOX_SIZE = 1.0
T_END = 0.038
GAMMA = 1.4

# VL2-FV runs at AthenaPK's one-dimensional CFL number, R5-FD at its standard
# C_cfl = 1.0.
FINITE_VOLUME_CFL = 0.5
FINITE_DIFFERENCE_CFL = 1.0

CACHE = DATA_DIR / "double_blast.npz"

# One entry per curve in the figure, as
# (key, label, solver_mode, num_cells, color, style).
RUNS = [
    ("vl2fv_400", f"{VL2FV_LABEL}, 400", FINITE_VOLUME, 400, VL2FV_COLOR, "marker"),
    ("r5fd_400", f"{R5FD_LABEL}, 400", FINITE_DIFFERENCE, 400, R5FD_COLOR, "marker"),
    ("vl2fv_10000", f"{VL2FV_LABEL}, 10000 (reference)", FINITE_VOLUME, 10000, EXACT_COLOR, "line"),
]


def simulate(solver_mode, num_cells):
    """Run one double-blast simulation and return its final density profile.

    Args:
        solver_mode: The scheme: FINITE_VOLUME (VL2-FV) or FINITE_DIFFERENCE
            (R5-FD).
        num_cells: The number of grid cells along the 1D domain.

    Returns:
        A tuple ``(positions, density, steps, wall_time)``: the cell-centre
        positions and the final gas density at ``T_END`` as numpy arrays, the
        number of time steps and the wall time in seconds (with compilation).
    """
    is_finite_difference = solver_mode == FINITE_DIFFERENCE
    common_settings = dict(
        geometry=CARTESIAN,
        solver_mode=solver_mode,
        boundary_settings=BoundarySettings1D(
            left_boundary=REFLECTIVE_BOUNDARY,
            right_boundary=REFLECTIVE_BOUNDARY,
        ),
        box_size=BOX_SIZE,
        num_cells=num_cells,
        dimensionality=1,
        mhd=False,
        # Return the step count with the final state.
        return_snapshots=True,
        snapshot_settings=SnapshotSettings(return_final_state=True),
    )
    if is_finite_difference:
        config = SimulationConfig(
            solver_config=FD_RIEMANN_IDEAL_GAS,
            **common_settings,
        )
        cfl = FINITE_DIFFERENCE_CFL
    else:
        config = SimulationConfig(
            solver_config=ATHENAPK_VL2._replace(riemann_solver=HLLC),
            **common_settings,
        )
        cfl = FINITE_VOLUME_CFL

    helper_data = get_helper_data(config)
    registered_variables = get_registered_variables(config)

    # Woodward & Colella initial condition: uniform density at rest with two
    # high-pressure regions near the reflecting walls, quiescent in between.
    positions = helper_data.geometric_centers
    density = jnp.ones_like(positions)
    velocity_x = jnp.zeros_like(positions)
    gas_pressure = jnp.where(
        positions > 0.9, 100.0, jnp.where(positions < 0.1, 1000.0, 0.01)
    )

    initial_state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=density,
        velocity_x=velocity_x,
        gas_pressure=gas_pressure,
    )

    config = finalize_config(config, initial_state.shape)
    params = SimulationParams(t_end=T_END, gamma=GAMMA, C_cfl=cfl)

    start = time.time()
    result = time_integration(initial_state, config, params, registered_variables)
    final_state = result.final_state
    wall_time = time.time() - start
    steps = int(result.num_iterations)
    final_density = final_state[registered_variables.density_index]
    final_pressure = final_state[registered_variables.pressure_index]
    print(
        f"  C_cfl {cfl}, {steps} steps, wall time with compilation {wall_time:.1f} s, "
        f"{final_state.dtype}; min density {float(jnp.min(final_density)):.3e}, "
        f"min pressure {float(jnp.min(final_pressure)):.3e}, "
        f"finite: {bool(jnp.all(jnp.isfinite(final_state)))}"
    )
    return np.asarray(positions), np.asarray(final_density), steps, wall_time


def run_and_cache():
    """Run every configuration in ``RUNS``, cache the profiles and return them.

    Returns:
        A dict of numpy arrays keyed ``<key>_r`` / ``<key>_rho`` /
        ``<key>_steps`` / ``<key>_wall_time`` per run, as stored in the
        ``.npz`` cache.
    """
    cached_profiles = {}
    for key, label, solver_mode, num_cells, _, _ in RUNS:
        print(f"running {label} ...")
        positions, density, steps, wall_time = simulate(solver_mode, num_cells)
        cached_profiles[f"{key}_r"] = positions
        cached_profiles[f"{key}_rho"] = density
        cached_profiles[f"{key}_steps"] = steps
        cached_profiles[f"{key}_wall_time"] = wall_time
    np.savez(CACHE, **cached_profiles)
    print(f"cached -> {CACHE}")
    return cached_profiles


def print_reference_errors(data):
    """
    Print, for every coarse run, its L1 density error against the reference
    run (the mean absolute difference from the reference interpolated to the
    coarse cell centres) on the whole domain and on the plotted interval
    0.4 <= x <= 1, and its peak density there against the reference peak.

    Args:
        data: The dict of cached profiles (see :func:`run_and_cache`).
    """
    reference_key = RUNS[-1][0]
    reference_positions = data[f"{reference_key}_r"]
    reference_density = data[f"{reference_key}_rho"]
    in_window = reference_positions >= 0.4
    print(f"reference peak density {reference_density[in_window].max():.3f}")
    for key, label, _, _, _, style in RUNS:
        if style != "marker":
            continue
        positions = data[f"{key}_r"]
        density = data[f"{key}_rho"]
        in_window = positions >= 0.4
        reference_at_positions = np.interp(positions, reference_positions, reference_density)
        difference = np.abs(density - reference_at_positions)
        print(
            f"{label}: mean |rho - rho_ref| = {np.mean(difference):.4f} on the whole domain, "
            f"{np.mean(difference[in_window]):.4f} on x >= 0.4; "
            f"peak density {density[in_window].max():.3f}; "
            f"{int(data[f'{key}_steps'])} steps, wall time {float(data[f'{key}_wall_time']):.1f} s"
        )


def plot(data):
    """Draw the double-blast density figure from cached profiles.

    Args:
        data: The dict of cached profiles (see :func:`run_and_cache`).
    """
    use_paper_style()
    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_PANEL_WIDTH if TWO_COLUMN else 0.75 * TEXT_WIDTH, 3.2), layout="constrained")

    for key, label, _, _, color, style in RUNS:
        positions = data[f"{key}_r"]
        density = data[f"{key}_rho"]
        # The coarse 400-cell runs are drawn as scatter markers so individual
        # cells stay visible; the 10000-cell reference is drawn as a line.
        if style == "marker":
            ax.plot(
                positions,
                density,
                label=label,
                color=color,
                marker=".",
                markersize=3,
                linestyle="None",
            )
        else:
            ax.plot(positions, density, label=label, color=color, linewidth=1.0)

    ax.set_xlabel("$x$")
    ax.set_ylabel("density")
    figure_legend(fig, ncols=1 if TWO_COLUMN else 2, markerscale=2)
    ax.set_xlim(0.4, 1.0)
    ax.set_ylim(0, 7)

    out = layout_path(FIG_DIR / "double_blast.pdf")
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    if rerun_requested() or not CACHE.exists():
        data = run_and_cache()
    else:
        data = dict(np.load(CACHE))
    print_reference_errors(data)
    plot(data)
