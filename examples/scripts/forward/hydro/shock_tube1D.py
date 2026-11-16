"""1D Sod shock-tube — paper figure (``shock_tube1D_test.svg``).

Runs the Sod shock tube at 200 cells to t = 0.2 with the two schemes of the
paper in their standard configurations,

    R5-FD     the fifth-order finite-difference scheme with a Riemann solver
              (preset ``FD_RIEMANN_IDEAL_GAS``: HLLC flux with bounded outer
              speeds, SSPRK(5,4)) at C_cfl = 1.0
    VL2-FV    the finite-volume scheme of AthenaPK (preset ``ATHENAPK_VL2``
              with the HLLC Riemann solver: van Leer predictor-corrector,
              PLM with van Leer slopes) at C_cfl = 0.5 as AthenaPK's Sod

overlays each on the analytic Riemann solution and writes
``figures/shock_tube1D_test.svg`` (density / velocity / pressure with a zoomed
inset around the contact discontinuity). The exact density decreases
monotonically from left to right, so every rise of the numerical density
between neighbouring cells is a spurious oscillation; for every scheme the
script prints the largest such rise and their sum, the mean absolute density
error against the exact solution, the number of cells across the contact
discontinuity, the number of steps and the wall time.

The same problem runs as a fast correctness check in
``pytests/hydrodynamics/test_shock_tube_1d.py``; this script is the figure generator.

    PYTHONPATH=$(git rev-parse --show-toplevel) python examples/scripts/forward/hydro/shock_tube1D.py
"""

# ==== GPU selection ====
from autocvd import autocvd
autocvd(num_gpus=1)
# ruff: noqa: E402
# =======================

# general
import time

# numerics
import numpy as np

# plotting
import matplotlib.pyplot as plt

# astronomix constants
from astronomix import (
    FINITE_DIFFERENCE,
    FINITE_VOLUME,
    HLLC,
)
from astronomix.option_classes.presets import (
    ATHENAPK_VL2,
    FD_RIEMANN_IDEAL_GAS,
)
from astronomix.plotting_helpers.paper_style import (
    REFERENCE_COLOR,
    TEXT_WIDTH,
)

# astronomix containers
from astronomix import (
    SimulationConfig,
    SimulationParams,
    SnapshotSettings,
)

# astronomix functions
from astronomix import (
    get_helper_data,
    time_integration,
    get_registered_variables,
)
from astronomix.plotting_helpers.inset_box import add_inset_box
from astronomix.plotting_helpers.paper_style import (
    figure_legend,
    layout_path,
    use_paper_style,
)
from astronomix.test_setups.hydrodynamics.shock_tube1D import (
    setup_sod_shock_tube,
    sod_shock_tube_solution,
)


# shared figure helpers
from _common import (
    FIG_DIR,
    R5FD_COLOR,
    R5FD_LABEL,
    VL2FV_COLOR,
    VL2FV_LABEL,
)

NUM_CELLS = 200

# The line colors of the two schemes, those of all figures of the paper.
COLORS = {
    VL2FV_LABEL: VL2FV_COLOR,
    R5FD_LABEL: R5FD_COLOR,
}

# The time loop returns the step count with the final state.
RESULT_OPTIONS = dict(
    return_snapshots=True,
    snapshot_settings=SnapshotSettings(return_final_state=True),
)

# The two schemes in their standard configurations, as (legend label,
# configuration, CFL number).
RUNS = [
    (
        VL2FV_LABEL,
        SimulationConfig(
            solver_mode=FINITE_VOLUME,
            solver_config=ATHENAPK_VL2._replace(riemann_solver=HLLC),
            num_cells=NUM_CELLS,
            **RESULT_OPTIONS,
        ),
        0.5,
    ),
    (
        R5FD_LABEL,
        SimulationConfig(
            solver_mode=FINITE_DIFFERENCE,
            solver_config=FD_RIEMANN_IDEAL_GAS,
            num_cells=NUM_CELLS,
            **RESULT_OPTIONS,
        ),
        1.0,
    ),
]

# The contact discontinuity of the exact solution at t = 0.2 separates the
# densities 0.4263 (left) and 0.2656 (right); the cells strictly between these
# values (with a margin of 5 % of the jump) measure its numerical width.
CONTACT_WINDOW = (0.55, 0.80)
CONTACT_DENSITIES = (0.42632, 0.26557)


def density_rises(density):
    """
    Rises of the density between neighbouring cells, which the monotonically
    decreasing exact Sod density does not have.

    Args:
        density: The numerical density on the cell centres.

    Returns:
        A tuple ``(largest_rise, total_rise)``: the largest increase of the
        density from one cell to its right neighbour and the sum of all
        increases (both >= 0).
    """
    rises = np.maximum(np.diff(density), 0.0)
    return rises.max(), rises.sum()


def contact_width(positions, density):
    """
    The number of cells across the numerical contact discontinuity.

    Args:
        positions: The cell centres.
        density: The numerical density on the cell centres.

    Returns:
        The number of cells inside ``CONTACT_WINDOW`` whose density lies between
        the two exact plateau densities, 5 % of the jump away from either.
    """
    left, right = CONTACT_DENSITIES
    margin = 0.05 * (left - right)
    window = (positions > CONTACT_WINDOW[0]) & (positions < CONTACT_WINDOW[1])
    return int(np.sum(window & (density < left - margin) & (density > right + margin)))


def run_shock_tube1D():
    """Run every configuration and write the Sod shock-tube overview figure."""

    # -------------------------------------------------------------
    # =========== ↓ High-resolution reference solution ↓ ==========
    # -------------------------------------------------------------

    use_paper_style()
    fig, (ax_density, ax_velocity, ax_pressure) = plt.subplots(
        1,
        3,
        figsize=(TEXT_WIDTH, 2.4),
        layout="constrained",
    )

    # A finely resolved analytic solution serves as the visual reference the
    # coarser runs are plotted against.
    config_high_res = SimulationConfig(
        dimensionality=1,
        num_cells=1000,
    )

    registered_variables = get_registered_variables(config_high_res)
    helper_data_high_res = get_helper_data(config_high_res)
    _, config_high_res, params_high_res = setup_sod_shock_tube(
        config_high_res,
        registered_variables,
        SimulationParams(),
        helper_data_high_res,
    )
    reference_solution_high_res = sod_shock_tube_solution(
        config_high_res,
        registered_variables,
        params_high_res,
        helper_data_high_res,
    )

    ax_density.plot(
        helper_data_high_res.geometric_centers,
        reference_solution_high_res[registered_variables.density_index],
        label="exact solution",
        color=REFERENCE_COLOR,
    )
    ax_velocity.plot(
        helper_data_high_res.geometric_centers,
        reference_solution_high_res[registered_variables.velocity_index],
        label="exact solution",
        color=REFERENCE_COLOR,
    )
    ax_pressure.plot(
        helper_data_high_res.geometric_centers,
        reference_solution_high_res[registered_variables.pressure_index],
        label="exact solution",
        color=REFERENCE_COLOR,
    )
    for axis, quantity in ((ax_density, "density"), (ax_velocity, "velocity"), (ax_pressure, "pressure")):
        axis.set_xlabel("$x$")
        axis.set_ylabel(quantity)

    # -------------------------------------------------------------
    # =========== ↑ High-resolution reference solution ↑ ==========
    # -------------------------------------------------------------

    # -------------------------------------------------------------
    # ============ ↓ Per-configuration run and plot ↓ =============
    # -------------------------------------------------------------

    for label, config, cfl in RUNS:
        registered_variables = get_registered_variables(config)
        helper_data = get_helper_data(config)

        initial_state, config, params = setup_sod_shock_tube(
            config,
            registered_variables,
            SimulationParams(C_cfl=cfl),
            helper_data,
        )

        start = time.time()
        result = time_integration(
            initial_state,
            config,
            params,
            registered_variables,
        )
        final_state = result.final_state
        wall_time = time.time() - start

        density = np.asarray(final_state[registered_variables.density_index])
        positions = np.asarray(helper_data.geometric_centers).ravel()
        exact_density = np.asarray(
            sod_shock_tube_solution(config, registered_variables, params, helper_data)[
                registered_variables.density_index
            ]
        )
        largest_rise, total_rise = density_rises(density)
        print(
            f"{label}: C_cfl {cfl}, {int(result.num_iterations)} steps, "
            f"wall time with compilation {wall_time:.1f} s, "
            f"{final_state.dtype}; largest density rise between neighbouring cells "
            f"{largest_rise:.3e}, sum of the rises {total_rise:.3e}; mean |density - exact| "
            f"{np.mean(np.abs(density - exact_density)):.4e}; cells across the contact "
            f"{contact_width(positions, density)}"
        )

        ax_density.plot(
            helper_data.geometric_centers,
            final_state[registered_variables.density_index],
            label=label,
            color=COLORS[label],
        )
        ax_velocity.plot(
            helper_data.geometric_centers,
            final_state[registered_variables.velocity_index],
            label=label,
            color=COLORS[label],
        )
        ax_pressure.plot(
            helper_data.geometric_centers,
            final_state[registered_variables.pressure_index],
            label=label,
            color=COLORS[label],
        )

    # -------------------------------------------------------------
    # ============ ↑ Per-configuration run and plot ↑ =============
    # -------------------------------------------------------------

    # A zoomed inset around the contact discontinuity highlights how the
    # schemes differ where the solutions are hardest to resolve.
    add_inset_box(ax_density, x1=0.62, x2=0.72, y1=0.20, y2=0.30, connect_loc1=1)

    figure_legend(fig)

    out = layout_path(FIG_DIR / "shock_tube1D_test.svg")
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    run_shock_tube1D()
