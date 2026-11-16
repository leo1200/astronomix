"""3D MHD blast-wave test 1 (Seo & Ryu 2023, Sec. 3.7) — paper figure.

Generates ``figures/mhd_blast_test1_<N>cells.png`` from blast-wave simulations
cached under ``data/`` (pass ``--rerun`` to force a recompute even when a cache
exists): the R5-FD result at ``N``^3 in the first two columns (density, v^2,
B^2 and pressure slices through the box centre) and, in the third column, the
B^2 and pressure profiles along the box diagonal of R5-FD and VL2-FV at the
same resolution.

Both schemes run in their standard configuration, in single precision:

* R5-FD, the fifth-order finite-difference scheme with a Riemann solver
  (preset ``FD_RIEMANN_IDEAL_GAS``: HLLD flux with bounded speeds, flux-form
  constrained transport, SSPRK(5,4)) at C_cfl = 1.0, without floors. On a GPU
  it runs its Pallas kernels.
* VL2-FV, the scheme of AthenaPK (preset ``ATHENAPK_VL2``: van Leer
  predictor-corrector, PLM with van Leer slopes, HLLD, GLM divergence
  cleaning, first-order flux correction) at C_cfl = 0.3 with AthenaPK's
  density and pressure floors.

Besides the figure the script prints, per scheme and resolution, the number of
steps, the wall time, the extrema of the final state, the pressure peak and
the B^2 minimum of the central slice.

Run with the repo on PYTHONPATH (the paper figure uses ``--res 128 256``; the
figure shows the last resolution):

    PYTHONPATH=$(git rev-parse --show-toplevel) python examples/scripts/forward/mhd/mhd_blast.py [--res 128 256] [--rerun]
"""

# ==== GPU selection ====
from autocvd import autocvd
autocvd(num_gpus=1)
# ruff: noqa: E402
# =======================

# general
import sys
import time

# jax
import jax
# The blast is heavy at high resolution; single precision roughly halves
# compute and memory.
jax.config.update("jax_enable_x64", False)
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
from astronomix.option_classes.simulation_config import POSITIVITY_HARD_FLOOR
from astronomix.plotting_helpers.paper_style import (
    SEQUENTIAL_COLORMAP,
    TEXT_WIDTH,
    layout_path,
)

# astronomix containers
from astronomix import (
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    PositivityConfig,
    SimulationConfig,
    SimulationParams,
    SnapshotSettings,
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
    use_paper_style,
)

# shared figure helpers
from _common import DATA_DIR
from _common import FIG_DIR
from _common import rerun_requested
from _common import R5FD_COLOR
from _common import R5FD_LABEL
from _common import VL2FV_COLOR
from _common import VL2FV_LABEL


# -------------------------------------------------------------
# ================= ↓ Test-wide constants ↓ ==================
# -------------------------------------------------------------

BOX_SIZE = 1.0        # periodic box of size 1.0 (Seo & Ryu setup)
T_END = 0.02          # end time of the blast-wave test
B0 = 10.0             # background field strength, B = (B0/√2, B0/√2, 0)
R0 = 0.125            # inner blast radius (p = 100 inside)
R1 = 1.1 * R0         # outer blast radius (linear pressure ramp between R0/R1)

# Resolutions to run. Default is the lighter [64, 128]; pass ``--res 128 256``
# for the paper (the figure shows the last one, the printed numbers both).
if "--res" in sys.argv:
    first_resolution_index = sys.argv.index("--res") + 1
    RESOLUTIONS = [
        int(argument) for argument in sys.argv[first_resolution_index:] if argument.isdigit()
    ] or [64, 128]
else:
    RESOLUTIONS = [64, 128]

# AthenaPK's density and pressure floors (dfloor / pfloor) for VL2-FV; far
# below the ambient density and pressure of 1.
DENSITY_FLOOR = 1e-6
PRESSURE_FLOOR = 1e-6

# The two schemes: cache/config name -> plot label.
CONFIGS = [
    ("r5fd", R5FD_LABEL),
    ("vl2fv", VL2FV_LABEL),
]

# Per-scheme solver settings: ``config`` holds SimulationConfig overrides and
# ``params`` holds SimulationParams overrides. VL2-FV runs at AthenaPK's 3D
# CFL number with AthenaPK's floors (hard floors after every step), R5-FD at
# its standard C_cfl = 1.0 without floors.
SCHEME_CONFIGS = {
    "r5fd": {
        "config": dict(
            solver_mode=FINITE_DIFFERENCE,
            solver_config=FD_RIEMANN_IDEAL_GAS,
        ),
        "params": dict(C_cfl=1.0),
    },
    "vl2fv": {
        "config": dict(
            solver_mode=FINITE_VOLUME,
            solver_config=ATHENAPK_VL2,
            positivity_config=PositivityConfig(per_step_mode=POSITIVITY_HARD_FLOOR),
        ),
        "params": dict(
            C_cfl=0.3,
            minimum_density=DENSITY_FLOOR,
            minimum_pressure=PRESSURE_FLOOR,
        ),
    },
}

# 3D periodic boundaries; ``finalize_config`` promotes this to the faster
# PERIODIC_ROLL handling automatically for a fully-periodic 3D box.
PERIODIC_3D = BoundarySettings(
    BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY),
    BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY),
    BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY),
)


def make_config(config_name, num_cells):
    """Build the (not yet finalized) configuration of one scheme.

    Args:
        config_name: The scheme key, a key of ``SCHEME_CONFIGS``.
        num_cells: The per-dimension resolution of the run.

    Returns:
        The simulation configuration.
    """
    scheme_settings = dict(backend_config=BackendConfig(backend=PALLAS))
    scheme_settings.update(SCHEME_CONFIGS[config_name]["config"])
    return SimulationConfig(
        mhd=True,
        dimensionality=3,
        box_size=BOX_SIZE,
        num_cells=num_cells,
        boundary_settings=PERIODIC_3D,
        progress_bar=True,
        # Return the step count and the runtime with the final state.
        print_elapsed_time=True,
        return_snapshots=True,
        snapshot_settings=SnapshotSettings(return_final_state=True),
        **scheme_settings,
    )


def registered_variables_for(config_name):
    """Return the variable registry of a scheme's state layout.

    The layouts differ: the R5-FD state carries the interface magnetic field,
    the VL2-FV state the divergence-cleaning scalar psi.

    Args:
        config_name: The scheme key, a key of ``SCHEME_CONFIGS``.

    Returns:
        The RegisteredVariables of that scheme.
    """
    return get_registered_variables(make_config(config_name, RESOLUTIONS[-1]))


# -------------------------------------------------------------
# ================= ↑ Test-wide constants ↑ ==================
# -------------------------------------------------------------


def run_and_cache(config_name, num_cells):
    """Run the blast-wave test for one scheme and cache its central slice.

    Builds the Seo & Ryu blast initial condition at ``num_cells``^3, configures
    the solver according to ``SCHEME_CONFIGS[config_name]``, evolves it to
    ``T_END`` and writes the central ``z`` slice of the final state (all the
    figure shows) together with the extrema of the whole final state, the
    number of steps and the wall time to
    ``data/mhd_blast_<config_name>_<N>cells.npz``.

    Args:
        config_name: The scheme key (e.g. ``"r5fd"``), a key of
            ``SCHEME_CONFIGS``.
        num_cells: The per-dimension resolution of the run.

    Returns:
        The central slice ``final_state[:, :, :, num_cells // 2]`` as a numpy
        array.
    """

    # -------------------------------------------------------------
    # =============== ↓ Solver configuration ↓ ===================
    # -------------------------------------------------------------

    scheme = SCHEME_CONFIGS[config_name]
    config = make_config(config_name, num_cells)
    registered_variables = get_registered_variables(config)

    # -------------------------------------------------------------
    # =============== ↑ Solver configuration ↑ ===================
    # -------------------------------------------------------------

    # -------------------------------------------------------------
    # ============ ↓ Blast-wave initial condition ↓ ==============
    # -------------------------------------------------------------

    # Cell-centre coordinates of the periodic box and the radial distance from
    # the box centre.  (helper_data.r is only populated for curvilinear
    # geometries, so the radius is built explicitly here.)
    dx = BOX_SIZE / num_cells
    x = jnp.linspace(dx / 2, BOX_SIZE - dx / 2, num_cells)
    X, Y, Z = jnp.meshgrid(x, x, x, indexing="ij")
    centre = BOX_SIZE / 2
    r = jnp.sqrt((X - centre) ** 2 + (Y - centre) ** 2 + (Z - centre) ** 2)

    rho = jnp.ones_like(r)
    P = jnp.ones_like(r)
    P = jnp.where(r <= R0, 100.0, P)
    P = jnp.where((r > R0) & (r <= R1), 1.0 + 99.0 * (R1 - r) / (R1 - R0), P)
    P = jnp.where(r > R1, 1.0, P)

    V_x = jnp.zeros_like(r)
    V_y = jnp.zeros_like(r)
    V_z = jnp.zeros_like(r)

    B_x = jnp.ones_like(r) * (B0 / jnp.sqrt(2))
    B_y = jnp.ones_like(r) * (B0 / jnp.sqrt(2))
    B_z = jnp.zeros_like(r)

    # R5-FD (constrained transport) additionally needs the staggered
    # interface magnetic fields; VL2-FV does not.
    if config.solver_mode == FINITE_DIFFERENCE:
        bxb, byb, bzb = initialize_interface_fields(
            B_x, B_y, B_z, config.dimensionality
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
    params = SimulationParams(t_end=T_END, **scheme["params"])

    # -------------------------------------------------------------
    # ============ ↑ Blast-wave initial condition ↑ ==============
    # -------------------------------------------------------------

    print(f"running MHD blast {config_name} at {num_cells}^3 ...")
    start = time.time()
    result = time_integration(initial_state, config, params, registered_variables)
    final_state = result.final_state
    wall_time = time.time() - start
    num_iterations = int(result.num_iterations)
    runtime = float(result.runtime)
    minimum_density = float(jnp.min(final_state[registered_variables.density_index]))
    minimum_pressure = float(jnp.min(final_state[registered_variables.pressure_index]))
    all_finite = bool(jnp.all(jnp.isfinite(final_state)))
    print(
        f"  C_cfl {float(params.C_cfl)}, {num_iterations} steps, time loop {runtime:.1f} s, "
        f"wall time with compilation {wall_time:.1f} s, {final_state.dtype}; "
        f"min density {minimum_density:.3e}, min pressure {minimum_pressure:.3e}, "
        f"finite: {all_finite}"
    )
    central_slice = np.asarray(final_state[..., num_cells // 2])
    path = DATA_DIR / f"mhd_blast_{config_name}_{num_cells}cells.npz"
    np.savez(
        path,
        central_slice=central_slice,
        minimum_density=minimum_density,
        minimum_pressure=minimum_pressure,
        all_finite=all_finite,
        num_iterations=num_iterations,
        runtime=runtime,
        wall_time=wall_time,
        C_cfl=float(params.C_cfl),
        precision=str(final_state.dtype),
    )
    print(f"  cached -> {path}")
    return central_slice


def load_central_slice(config_name, num_cells):
    """Return the central slice of a blast-wave final state, from cache or by
    running the simulation.

    Args:
        config_name: The scheme key (e.g. ``"r5fd"``).
        num_cells: The per-dimension resolution of the run.

    Returns:
        The central slice of the final state, shape ``(num_vars, N, N)``.
    """
    path = DATA_DIR / f"mhd_blast_{config_name}_{num_cells}cells.npz"
    if path.exists():
        return np.load(path)["central_slice"]
    return run_and_cache(config_name, num_cells)


def central_slice_fields(central_slice, registered_variables):
    """Return the (density, pressure, B^2, v^2) fields of a central slice.

    Args:
        central_slice: The central slice of a final state, shape
            ``(num_vars, N, N)``.
        registered_variables: The variable registry of the scheme.

    Returns:
        The density, the pressure, B^2 and v^2 on the slice.
    """
    magnetic_index = registered_variables.magnetic_index
    velocity_index = registered_variables.velocity_index
    density = central_slice[registered_variables.density_index]
    pressure = central_slice[registered_variables.pressure_index]
    b_sq = (
        central_slice[magnetic_index.x] ** 2
        + central_slice[magnetic_index.y] ** 2
        + central_slice[magnetic_index.z] ** 2
    )
    v_sq = (
        central_slice[velocity_index.x] ** 2
        + central_slice[velocity_index.y] ** 2
        + central_slice[velocity_index.z] ** 2
    )
    return density, pressure, b_sq, v_sq


def report_runs():
    """
    Print, per resolution and scheme, the steps and the wall time of the run
    and the numbers the text quotes: the pressure peak and the B^2 minimum of
    the central slice (and along its diagonal, the profile the figure shows)
    and the density range of the slice.
    """
    for num_cells in RESOLUTIONS:
        diagonal = np.arange(num_cells)
        for config_name, label in CONFIGS:
            cache = np.load(DATA_DIR / f"mhd_blast_{config_name}_{num_cells}cells.npz")
            density, pressure, b_sq, _ = central_slice_fields(
                cache["central_slice"], registered_variables_for(config_name)
            )
            print(
                f"{label} at {num_cells}^3: C_cfl {float(cache['C_cfl'])}, "
                f"{int(cache['num_iterations'])} steps, time loop {float(cache['runtime']):.1f} s, "
                f"wall time with compilation {float(cache['wall_time']):.1f} s, {cache['precision']}; "
                f"finite {bool(cache['all_finite'])}, "
                f"min density {float(cache['minimum_density']):.4f}, "
                f"min pressure {float(cache['minimum_pressure']):.4f}; central slice: "
                f"pressure peak {pressure.max():.2f} (diagonal {pressure[diagonal, diagonal].max():.2f}), "
                f"B^2 minimum {b_sq.min():.2f} (diagonal {b_sq[diagonal, diagonal].min():.2f}), "
                f"B^2 maximum {b_sq.max():.2f}, "
                f"density range [{density.min():.4f}, {density.max():.4f}]"
            )


def make_fd_with_profiles(num_cells):
    """Build the R5-FD slices + diagonal-profile figure.

    Columns 0-1 show the R5-FD result at ``num_cells``^3 (density, v^2, B^2
    and pressure slices through the box centre). Column 2 shows the B^2 and
    pressure profiles along the box diagonal of R5-FD and VL2-FV. Saves
    ``mhd_blast_test1_{num_cells}cells.png``.

    Args:
        num_cells: The per-dimension resolution of the runs to plot.
    """

    # -------------------------------------------------------------
    # ============ ↓ Load states and extract slices ↓ ============
    # -------------------------------------------------------------

    extent = (0, BOX_SIZE, 0, BOX_SIZE)

    density, pressure, b_sq, v_sq = central_slice_fields(
        load_central_slice("r5fd", num_cells),
        registered_variables_for("r5fd"),
    )
    _, fv_pressure_slice, fv_b_sq, _ = central_slice_fields(
        load_central_slice("vl2fv", num_cells),
        registered_variables_for("vl2fv"),
    )

    # -------------------------------------------------------------
    # ============ ↑ Load states and extract slices ↑ ============
    # -------------------------------------------------------------

    use_paper_style()
    # The panels are placed explicitly (in inches): two columns of square
    # slices, each with its colour bar, and a column with the two diagonal
    # profiles, which share their axis; the slices share the box of the setup
    # and carry no axis ticks, their field is the panel title.
    figure_height = 4.6
    fig = plt.figure(figsize=(TEXT_WIDTH, figure_height))
    slice_size = 1.6
    slice_box_width = 1.1 * slice_size  # slice, colour-bar gap and colour bar
    colorbar_labels = 0.32
    row_bottoms = (0.8 + slice_size + 0.32, 0.8)
    column_lefts = (0.08, 0.08 + slice_box_width + colorbar_labels + 0.15)
    profile_left = column_lefts[1] + slice_box_width + colorbar_labels + 0.62
    profile_width = TEXT_WIDTH - 0.06 - profile_left

    def axes_at(left, bottom, width, height):
        """An axes at a position given in inches."""
        return fig.add_axes(
            [left / TEXT_WIDTH, bottom / figure_height, width / TEXT_WIDTH, height / figure_height]
        )

    axs = np.empty((2, 3), dtype=object)
    for row, bottom in enumerate(row_bottoms):
        for column, left in enumerate(column_lefts):
            axs[row, column] = axes_at(left, bottom, slice_box_width, slice_size)
        axs[row, 2] = axes_at(profile_left, bottom, profile_width, slice_size)
    axs[0, 2].sharex(axs[1, 2])

    def imshow_panel(ax, field, label):
        """Draw one field slice as an image panel with an attached colour bar."""
        image = ax.imshow(field.T, origin="lower", extent=extent, cmap=SEQUENTIAL_COLORMAP)
        attach_colorbar(fig, image, ax)
        ax.set_title(label)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)

    # -------------------------------------------------------------
    # ============ ↓ Columns 0-1: R5-FD slices ↓ =================
    # -------------------------------------------------------------

    imshow_panel(axs[0, 0], density, "density")
    imshow_panel(axs[0, 1], v_sq, r"$v^2$")
    imshow_panel(axs[1, 0], b_sq, r"$B^2$")
    imshow_panel(axs[1, 1], pressure, "pressure")

    # -------------------------------------------------------------
    # ============ ↑ Columns 0-1: R5-FD slices ↑ =================
    # -------------------------------------------------------------

    # -------------------------------------------------------------
    # ===== ↓ Column 2: diagonal profiles, R5-FD and VL2-FV ↓ =====
    # -------------------------------------------------------------

    diagonal = np.arange(num_cells)
    r_diagonal = np.sqrt(2.0) * diagonal * (BOX_SIZE / num_cells)

    for ax, r5fd_field, vl2fv_field, ylabel in (
        (axs[0, 2], b_sq, fv_b_sq, r"$B^2$"),
        (axs[1, 2], pressure, fv_pressure_slice, "pressure"),
    ):
        ax.plot(
            r_diagonal,
            vl2fv_field[diagonal, diagonal],
            color=VL2FV_COLOR,
            label=VL2FV_LABEL,
        )
        ax.plot(
            r_diagonal,
            r5fd_field[diagonal, diagonal],
            color=R5FD_COLOR,
            linestyle="--",
            label=R5FD_LABEL,
        )
        ax.set_ylabel(ylabel)
    axs[0, 2].tick_params(labelbottom=False)
    axs[1, 2].set_xlabel("diagonal")
    # The panels are placed explicitly, so the legend goes below them directly
    # (``figure_legend`` would rearrange them with the tight layout).
    handles, labels = axs[1, 2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=2, bbox_to_anchor=(0.5, 0.0))

    # -------------------------------------------------------------
    # ===== ↑ Column 2: diagonal profiles, R5-FD and VL2-FV ↑ =====
    # -------------------------------------------------------------

    out = layout_path(FIG_DIR / f"mhd_blast_test1_{num_cells}cells.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    # Run each simulation once, before the report and the figure read the caches.
    for num_cells in RESOLUTIONS:
        for config_name, _ in CONFIGS:
            cache = DATA_DIR / f"mhd_blast_{config_name}_{num_cells}cells.npz"
            if rerun_requested() or not cache.exists():
                run_and_cache(config_name, num_cells)
    report_runs()
    make_fd_with_profiles(RESOLUTIONS[-1])
