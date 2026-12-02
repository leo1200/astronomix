"""Orszag-Tang vortex (2D MHD) — paper figure (``orszag_tang.svg``).

Left panel:  density of R5-FD at t = 3.0 on 1024^2 cells.
Right panel: density profile along the cut y = 0.625 pi for VL2-FV and R5-FD
             at 200^2 against the R5-FD 1024^2 result.

Both schemes run in their standard configuration, in double precision, in a
periodic box of size 2 pi (Pang & Wu 2024, Example 5.2):

    VL2-FV    the finite-volume scheme of AthenaPK (preset ``ATHENAPK_VL2``:
              van Leer predictor-corrector, PLM with van Leer slopes, HLLD,
              GLM divergence cleaning, first-order flux correction) on the 2D
              grid at C_cfl = 0.4, AthenaPK's value for this problem
    R5-FD     the fifth-order finite-difference scheme with a Riemann solver
              (preset ``FD_RIEMANN_IDEAL_GAS``), C_cfl = 1.0

R5-FD serves MHD in three dimensions only, so it runs the problem on a grid
of N x N x 4 cells with a periodic third axis of four cell widths, on which
the initial condition does not depend. The script stores the first layer and
prints how far the other layers deviate from it at the end (the solution
stays independent of the third axis). The compiled kernels of R5-FD exist in
single precision only; in this double-precision test it runs its array form.

Final states are cached under ``data/`` so the figure can be re-styled
without re-running.

    PYTHONPATH=$(git rev-parse --show-toplevel) python examples/scripts/forward/mhd/orszag_tang.py [--rerun]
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
    FINITE_VOLUME,
    FINITE_DIFFERENCE,
    PALLAS,
    PERIODIC_BOUNDARY,
)
from astronomix.option_classes.presets import (
    ATHENAPK_VL2,
    FD_RIEMANN_IDEAL_GAS,
)
from astronomix.plotting_helpers.paper_style import (
    TEXT_WIDTH,
    layout_path,
)

# astronomix containers
from astronomix import (
    SimulationConfig,
    SimulationParams,
    BoundarySettings,
    BoundarySettings1D,
    BackendConfig,
    SnapshotSettings,
)
from astronomix.option_classes.simulation_config import (
    StaticFloatVector,
    StaticIntVector,
)

# astronomix functions
from astronomix import (
    get_registered_variables,
    finalize_config,
    time_integration,
    initialize_interface_fields,
    construct_primitive_state,
)
from astronomix.plotting_helpers.paper_style import (
    attach_colorbar,
    figure_legend,
    use_paper_style,
)

# shared figure helpers
from _common import DATA_DIR
from _common import FIG_DIR
from _common import rerun_requested
from _common import R5FD_COLOR
from _common import R5FD_LABEL
from _common import REFERENCE_COLOR
from _common import VL2FV_COLOR
from _common import VL2FV_LABEL


GAMMA = 5.0 / 3.0
BOX_SIZE = 2.0 * np.pi
RES_LOW = 200
RES_HIGH = 1024
T_END = 3.0
Y_CUT = 0.625 * np.pi

# VL2-FV runs at the C_cfl = 0.4 of AthenaPK's 2D Orszag-Tang problem, R5-FD
# at its standard C_cfl = 1.0.
FINITE_VOLUME_CFL = 0.4
FINITE_DIFFERENCE_CFL = 1.0

# R5-FD serves MHD in three dimensions only: the number of cells of its
# periodic third axis (of the same cell width as the other two).
THIN_AXIS_CELLS = 4

#: The runs of the figure: cache label, legend label, solver mode.
VL2FV_RUN = ("vl2fv", VL2FV_LABEL, FINITE_VOLUME)
R5FD_RUN = ("r5fd", R5FD_LABEL, FINITE_DIFFERENCE)

PERIODIC_AXIS = BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY)
PERIODIC_2D = BoundarySettings(PERIODIC_AXIS, PERIODIC_AXIS)
PERIODIC_3D = BoundarySettings(PERIODIC_AXIS, PERIODIC_AXIS, PERIODIC_AXIS)


def make_config(solver_mode, num_cells):
    """Build the Orszag-Tang configuration of one scheme.

    Args:
        solver_mode: The solver mode (FINITE_VOLUME: VL2-FV on the 2D grid;
            FINITE_DIFFERENCE: R5-FD on N x N x ``THIN_AXIS_CELLS`` cells).
        num_cells: The per-dimension resolution of the square grid.

    Returns:
        The (not yet finalized) simulation configuration.
    """
    # The Pallas block must divide the grid; (8, 8, 1) divides 200 and 1024
    # and any third axis.
    common_settings = dict(
        mhd=True,
        solver_mode=solver_mode,
        progress_bar=True,
        print_elapsed_time=True,
        return_snapshots=True,
        snapshot_settings=SnapshotSettings(return_final_state=True),
        backend_config=BackendConfig(
            backend=PALLAS,
            pallas_block_shape=(8, 8, 1),
        ),
    )
    if solver_mode == FINITE_DIFFERENCE:
        return SimulationConfig(
            solver_config=FD_RIEMANN_IDEAL_GAS,
            dimensionality=3,
            box_size=StaticFloatVector(BOX_SIZE, BOX_SIZE, THIN_AXIS_CELLS * BOX_SIZE / num_cells),
            num_cells=StaticIntVector(num_cells, num_cells, THIN_AXIS_CELLS),
            boundary_settings=PERIODIC_3D,
            **common_settings,
        )
    return SimulationConfig(
        solver_config=ATHENAPK_VL2,
        dimensionality=2,
        box_size=BOX_SIZE,
        num_cells=num_cells,
        boundary_settings=PERIODIC_2D,
        **common_settings,
    )


def simulate(solver_mode, num_cells):
    """Run the Orszag-Tang vortex at ``num_cells``^2 with the given solver.

    Sets up the standard Orszag-Tang initial condition in a periodic box of
    size ``2*pi`` and evolves it to ``T_END``.

    Args:
        solver_mode: The solver mode (FINITE_VOLUME or FINITE_DIFFERENCE).
        num_cells: The per-dimension resolution of the square grid.

    Returns:
        A dictionary with the final density on the 2D grid (``density``, for
        R5-FD the first layer of the third axis), the 1D cell-centre
        coordinates ``x``, the largest deviation of any layer of the third
        axis from the first one over all variables (``layer_deviation``, zero
        for the 2D run) and the run statistics.
    """
    config = make_config(solver_mode, num_cells)
    registered_variables = get_registered_variables(config)
    is_finite_difference = solver_mode == FINITE_DIFFERENCE

    # -------------------------------------------------------------
    # ============= ↓ Orszag-Tang initial condition ↓ ============
    # -------------------------------------------------------------

    dx = BOX_SIZE / num_cells
    x = jnp.linspace(dx / 2, BOX_SIZE - dx / 2, num_cells)
    if is_finite_difference:
        # the initial condition does not depend on the third axis
        z = dx * (jnp.arange(THIN_AXIS_CELLS) + 0.5)
        X, Y, _ = jnp.meshgrid(x, x, z, indexing="ij")
    else:
        X, Y = jnp.meshgrid(x, x, indexing="ij")

    rho = jnp.ones_like(X) * GAMMA**2
    P = jnp.ones_like(X) * GAMMA
    V_x = -jnp.sin(Y)
    V_y = jnp.sin(X)
    # the 2D state of VL2-FV takes no velocity along the third axis
    V_z = jnp.zeros_like(X) if is_finite_difference else None
    B_x = -jnp.sin(Y)
    B_y = jnp.sin(2 * X)
    B_z = jnp.zeros_like(X)

    # The finite-difference (constrained-transport) solver additionally needs
    # the staggered interface magnetic fields; the finite-volume VL2 scheme
    # keeps cell-centred fields and cleans their divergence (GLM).
    if is_finite_difference:
        bxb, byb, bzb = initialize_interface_fields(
            B_x,
            B_y,
            B_z,
            config.dimensionality,
        )
    else:
        bxb, byb, bzb = None, None, None

    initial_state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=rho,
        velocity_x=V_x,
        velocity_y=V_y,
        velocity_z=V_z,
        magnetic_field_x=B_x,
        magnetic_field_y=B_y,
        magnetic_field_z=B_z,
        interface_magnetic_field_x=bxb,
        interface_magnetic_field_y=byb,
        interface_magnetic_field_z=bzb,
        gas_pressure=P,
    )

    config = finalize_config(config, initial_state.shape)
    C_cfl = FINITE_DIFFERENCE_CFL if is_finite_difference else FINITE_VOLUME_CFL
    params = SimulationParams(
        t_end=T_END,
        C_cfl=C_cfl,
        gamma=GAMMA,
    )

    # -------------------------------------------------------------
    # ============= ↑ Orszag-Tang initial condition ↑ ============
    # -------------------------------------------------------------

    start = time.perf_counter()
    integration = time_integration(initial_state, config, params, registered_variables)
    final_state = jax.block_until_ready(integration.final_state)
    wall_time = time.perf_counter() - start

    if is_finite_difference:
        # how far the layers of the third axis deviate from the first one
        layer_deviation = float(jnp.max(jnp.abs(final_state - final_state[..., :1])))
        final_state = final_state[..., 0]
    else:
        layer_deviation = 0.0
    density = final_state[registered_variables.density_index]
    pressure = final_state[registered_variables.pressure_index]
    return dict(
        density=np.asarray(density),
        x=np.asarray(x),
        layer_deviation=layer_deviation,
        minimum_density=float(jnp.min(density)),
        minimum_pressure=float(jnp.min(pressure)),
        all_finite=bool(jnp.all(jnp.isfinite(final_state))),
        num_iterations=int(integration.num_iterations),
        runtime=float(integration.runtime),
        wall_time=wall_time,
        C_cfl=C_cfl,
        precision=str(final_state.dtype),
    )


def cache_path(name, num_cells):
    """Return the cache path for the run labelled ``name`` at ``num_cells``^2."""
    return DATA_DIR / f"orszag_tang_{name}_{num_cells}.npz"


def get_run(run, num_cells, rerun):
    """Return an Orszag-Tang run, from cache or by (re-)running, and print its statistics.

    Args:
        run: The run (cache label, legend label, solver mode), ``VL2FV_RUN``
            or ``R5FD_RUN``.
        num_cells: The per-dimension resolution of the run.
        rerun: When True, ignore any cache and re-run the simulation.

    Returns:
        A tuple ``(density, x)`` of the final density field and coordinate
        array.
    """
    name, label, solver_mode = run
    path = cache_path(name, num_cells)
    if not path.exists() or rerun:
        print(f"running Orszag-Tang {name} at {num_cells}^2 ...")
        np.savez(path, **simulate(solver_mode, num_cells))
        print(f"  cached -> {path}")
    cached = np.load(path)
    grid = f"{num_cells}^2" if solver_mode == FINITE_VOLUME else f"{num_cells}^2 x {THIN_AXIS_CELLS}"
    print(
        f"{label} at {grid}: C_cfl {float(cached['C_cfl']):.1f}, {int(cached['num_iterations'])} steps, "
        f"time loop {float(cached['runtime']):.1f} s, wall time with compilation "
        f"{float(cached['wall_time']):.1f} s, {cached['precision']}; "
        f"min density {float(cached['minimum_density']):.4f}, "
        f"min pressure {float(cached['minimum_pressure']):.4f}, finite {bool(cached['all_finite'])}, "
        f"largest deviation between the layers of the third axis {float(cached['layer_deviation']):.3e}"
    )
    return cached["density"], cached["x"]


def plot(rerun):
    """Render the Orszag-Tang two-panel figure.

    The left panel shows the high-resolution R5-FD density field; the right
    panel compares the density profile along the cut ``Y_CUT`` for VL2-FV and
    R5-FD at ``RES_LOW`` against the R5-FD ``RES_HIGH`` result. Saves
    ``orszag_tang.svg`` (and a ``.png`` copy).

    Args:
        rerun: When True, force the underlying simulations to be re-run.
    """

    # -------------------------------------------------------------
    # ================= ↓ Load / run the states ↓ ================
    # -------------------------------------------------------------

    fv_lo, x_fv = get_run(VL2FV_RUN, RES_LOW, rerun)
    fd_lo, x_lo = get_run(R5FD_RUN, RES_LOW, rerun)
    fd_hi, x_hi = get_run(R5FD_RUN, RES_HIGH, rerun)

    def cut(density, x):
        """Return the density profile along the horizontal cut ``Y_CUT``."""
        y_index = int(np.argmin(np.abs(x - Y_CUT)))
        return density[:, y_index]

    # The mean absolute difference of each 200^2 cut from the 1024^2 cut
    # (interpolated to the coarse cell centres) quantifies which scheme is
    # closer to the high-resolution solution.
    reference_cut = np.interp(x_lo, x_hi, cut(fd_hi, x_hi))
    for label, density, x in (
        (VL2FV_LABEL, fv_lo, x_fv),
        (R5FD_LABEL, fd_lo, x_lo),
    ):
        cut_difference = np.mean(np.abs(cut(density, x) - reference_cut))
        largest_difference = np.max(np.abs(cut(density, x) - reference_cut))
        print(
            f"{label}, {RES_LOW}: mean |cut - {RES_HIGH} cut| = {cut_difference:.4f}, "
            f"largest {largest_difference:.4f}"
        )

    # -------------------------------------------------------------
    # ================= ↑ Load / run the states ↑ ================
    # -------------------------------------------------------------

    use_paper_style()
    fig, axs = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 3.0))

    # -------------------------------------------------------------
    # =========== ↓ Left: high-resolution R5-FD field ↓ ==========
    # -------------------------------------------------------------

    # Rasterize the image to keep the resulting SVG small.
    image = axs[0].imshow(
        fd_hi.T,
        origin="lower",
        extent=(0, BOX_SIZE, 0, BOX_SIZE),
        cmap="viridis",
        rasterized=True,
    )
    axs[0].set_xlabel("$x$")
    axs[0].set_ylabel("$y$")
    axs[0].set_aspect("equal", adjustable="box")
    axs[0].grid(False)
    attach_colorbar(fig, image, axs[0], label="density")

    # Mark where the profile cut is taken.
    axs[0].axhline(Y_CUT, color="white", ls="--", lw=1.0, alpha=0.8)

    # -------------------------------------------------------------
    # =========== ↑ Left: high-resolution R5-FD field ↑ ==========
    # -------------------------------------------------------------

    # -------------------------------------------------------------
    # =========== ↓ Right: density-cut comparison ↓ ==============
    # -------------------------------------------------------------

    # VL2-FV and R5-FD at 200^2 against the R5-FD 1024^2 reference.
    axs[1].plot(
        x_hi,
        cut(fd_hi, x_hi),
        color=REFERENCE_COLOR,
        linewidth=1.2,
        label=f"reference ({R5FD_LABEL}, ${RES_HIGH}^2$)",
    )
    axs[1].plot(
        x_fv,
        cut(fv_lo, x_fv),
        color=VL2FV_COLOR,
        label=VL2FV_LABEL,
    )
    axs[1].plot(
        x_lo,
        cut(fd_lo, x_lo),
        color=R5FD_COLOR,
        linestyle="--",
        label=R5FD_LABEL,
    )

    axs[1].set_xlabel("$x$")
    axs[1].set_ylabel("density")
    figure_legend(fig, ncols=3)

    # -------------------------------------------------------------
    # =========== ↑ Right: density-cut comparison ↑ ==============
    # -------------------------------------------------------------

    out = layout_path(FIG_DIR / "orszag_tang.svg")
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    plot(rerun_requested())
