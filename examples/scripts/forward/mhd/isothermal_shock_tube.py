"""Isothermal MHD shock tube — paper figure (``isothermal_shock_tube.svg``).

Test 2 of Table 1 of Mignone (2007, J. Comput. Phys. 225, 1427), from Kim,
Ryu, Jones & Hong (1999, ApJ 514, 506): an isothermal gas of sound speed 1 with

    left  (x < 0.5): rho = 1.08, v = (1.2, 0.01, 0.5), H = (2, 3.6, 2)
    right (x > 0.5): rho = 1,    v = (0, 0, 0),        H = (2, 4, 2)

and B = H / sqrt(4 pi), on [0, 1] until t = 0.2. The solution has three pairs
of waves: two fast shocks, two rotational discontinuities and two slow shocks
(the isothermal gas has no contact discontinuity).

The two schemes of the paper run the tube on quasi-one-dimensional grids
(``_quasi_1d.py``): R5-FD (C_cfl = 1.0) and VL2-FV (C_cfl = 0.3, gamma =
1.0001). The tube is the middle third of a periodic box of three tube lengths
on ``(3 N, 1, 1)`` cells with the left state on [0, 1.5) and the right state
beyond: the waves of the second jump (at the periodic boundary) stay outside
the middle third until t = 0.2, and the periodic box needs no ghost layers
along the one-cell axes. The reference is the isothermal finite-volume scheme
(VL2, HLL) on 32768 cells of the tube with open boundaries.

The script writes ``figures/isothermal_shock_tube.svg`` (the profiles at N =
256 cells of the tube for x > 0.25, where all waves are) and prints, for N =
256, 512 and 1024, the number of time steps, the L1 errors
mean_i |q_i - <q_ref>_i| of rho, v and the transverse field against the cell
averages of the reference, and the overshoots: by how much each profile leaves
the range that the reference takes within four cells.

    PYTHONPATH=$(git rev-parse --show-toplevel) python examples/scripts/forward/mhd/isothermal_shock_tube.py
"""

# ==== GPU selection ====
from autocvd import autocvd
autocvd(num_gpus=1)
# ruff: noqa: E402
# =======================

# jax
import jax

jax.config.update("jax_enable_x64", True)

# numerics
import numpy as np

# plotting
import matplotlib.pyplot as plt

# astronomix constants
from astronomix.option_classes.simulation_config import OPEN_BOUNDARY
from astronomix.plotting_helpers.paper_style import (
    REFERENCE_COLOR,
    TEXT_WIDTH,
)

# astronomix functions
from astronomix.plotting_helpers.paper_style import (
    figure_legend,
    layout_path,
    use_paper_style,
)

# local helpers
from _common import DATA_DIR, FIG_DIR, rerun_requested
from _quasi_1d import R5_FD, REFERENCE, SCHEMES, VL2_FV, cell_averages, run_quasi_1d


CACHE = DATA_DIR / "isothermal_shock_tube.npz"

FIELD_SCALE = 1.0 / np.sqrt(4.0 * np.pi)
LEFT_STATE = dict(
    density=1.08,
    velocity_x=1.2,
    velocity_y=0.01,
    velocity_z=0.5,
    magnetic_field_x=2.0 * FIELD_SCALE,
    magnetic_field_y=3.6 * FIELD_SCALE,
    magnetic_field_z=2.0 * FIELD_SCALE,
)
RIGHT_STATE = dict(
    density=1.0,
    velocity_x=0.0,
    velocity_y=0.0,
    velocity_z=0.0,
    magnetic_field_x=2.0 * FIELD_SCALE,
    magnetic_field_y=4.0 * FIELD_SCALE,
    magnetic_field_z=2.0 * FIELD_SCALE,
)
SOUND_SPEED = 1.0
END_TIME = 0.2

TUBE_SCHEMES = (VL2_FV, R5_FD)
RESOLUTIONS = (256, 512, 1024)
FIGURE_RESOLUTION = 256
REFERENCE_RESOLUTION = 32768
OVERSHOOT_CELLS = 4  # half width of the neighbourhood of the overshoot measure, in cells

# The compared profiles and their panel labels (the normal field is constant).
PANELS = (
    ("density", r"$\rho$"),
    ("magnetic_field_y", "$B_y$"),
    ("magnetic_field_z", "$B_z$"),
    ("velocity_x", "$v_x$"),
    ("velocity_y", "$v_y$"),
    ("velocity_z", "$v_z$"),
)


def jump_profiles(positions, jump_position):
    """
    Build the initial profiles of the tube.

    Args:
        positions: The cell centres.
        jump_position: The position of the initial jump.

    Returns:
        The profiles as a dictionary of arrays: the left state below the jump
        position, the right state above.
    """
    return {name: np.where(positions < jump_position, LEFT_STATE[name], RIGHT_STATE[name]) for name in LEFT_STATE}


def run_tube(scheme, num_cells):
    """
    Run the tube in the middle third of the periodic box of three tube lengths.

    Args:
        scheme: The scheme (a key of ``SCHEMES``).
        num_cells: The number of cells of the tube.

    Returns:
        (profiles, steps): the final profiles on the cells of the tube and the
        number of time steps.
    """
    positions = (np.arange(3 * num_cells) + 0.5) / num_cells
    _, snapshots, steps = run_quasi_1d(scheme, jump_profiles(positions, 1.5), 3.0, SOUND_SPEED, END_TIME)
    return {name: profile[-1, num_cells : 2 * num_cells] for name, profile in snapshots.items()}, steps


def run_reference():
    """
    Run the reference on the tube with open boundaries.

    Returns:
        The final profiles on the cells of the reference grid.
    """
    positions = (np.arange(REFERENCE_RESOLUTION) + 0.5) / REFERENCE_RESOLUTION
    _, snapshots, _ = run_quasi_1d(
        REFERENCE, jump_profiles(positions, 0.5), 1.0, SOUND_SPEED, END_TIME, boundary=OPEN_BOUNDARY
    )
    return {name: profile[-1] for name, profile in snapshots.items()}


def run_and_cache():
    """
    Run the reference and both schemes at all resolutions and cache the profiles.

    Returns:
        The cached data: ``reference_<field>``, ``<scheme>_<N>_<field>`` and
        ``<scheme>_<N>_steps``.
    """
    data = {}
    for num_cells in RESOLUTIONS:
        for scheme in TUBE_SCHEMES:
            profiles, steps = run_tube(scheme, num_cells)
            data[f"{scheme}_{num_cells}_steps"] = steps
            data.update({f"{scheme}_{num_cells}_{name}": profiles[name] for name, _ in PANELS})
            print(f"{SCHEMES[scheme].label}, N = {num_cells}: {steps} steps", flush=True)
    reference = run_reference()
    data.update({f"reference_{name}": reference[name] for name, _ in PANELS})
    np.savez(CACHE, **data)
    print(f"cached -> {CACHE}")
    return data


def reference_envelope(reference, factor):
    """
    Find the range of the reference around each cell of a coarser grid.

    Args:
        reference: The profile of the reference.
        factor: The number of cells of the reference per cell of the coarser grid.

    Returns:
        (lowest, highest): the smallest and the largest value of the reference
        within ``OVERSHOOT_CELLS`` cells of each centre of a coarse cell.
    """
    half_width = OVERSHOOT_CELLS * factor
    padded = np.pad(reference, half_width, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * half_width + 1)[factor // 2 :: factor]
    return windows.min(axis=1), windows.max(axis=1)


def report(data):
    """
    Print the errors and overshoots of both schemes against the reference.

    Args:
        data: The cached data (see :func:`run_and_cache`).
    """
    names = [name for name, _ in PANELS]
    print("L1 errors against the cell averages of the reference (" + ", ".join(names) + ", sum, order of the sum)")
    for scheme in TUBE_SCHEMES:
        previous = None
        for num_cells in RESOLUTIONS:
            factor = REFERENCE_RESOLUTION // num_cells
            errors = [
                np.mean(np.abs(data[f"{scheme}_{num_cells}_{name}"] - cell_averages(data[f"reference_{name}"], factor)))
                for name in names
            ]
            total = sum(errors)
            order = f"{np.log2(previous / total):.2f}" if previous else "    "
            previous = total
            steps = int(data[f"{scheme}_{num_cells}_steps"])
            print(
                f"  {SCHEMES[scheme].label:7s} N = {num_cells:5d}  steps {steps:5d}  "
                + "  ".join(f"{error:.2e}" for error in errors)
                + f"  sum {total:.2e}  order {order}"
            )
    print(f"largest overshoot above / below the range of the reference within {OVERSHOOT_CELLS} cells (at x)")
    for scheme in TUBE_SCHEMES:
        for num_cells in RESOLUTIONS:
            positions = (np.arange(num_cells) + 0.5) / num_cells
            overshoots = []
            for name in names:
                profile = data[f"{scheme}_{num_cells}_{name}"]
                lowest, highest = reference_envelope(data[f"reference_{name}"], REFERENCE_RESOLUTION // num_cells)
                above, below = int(np.argmax(profile - highest)), int(np.argmax(lowest - profile))
                overshoots.append(
                    f"{name} +{max(profile[above] - highest[above], 0.0):.1e} ({positions[above]:.3f}) "
                    f"/ -{max(lowest[below] - profile[below], 0.0):.1e} ({positions[below]:.3f})"
                )
            print(f"  {SCHEMES[scheme].label:7s} N = {num_cells:5d}  " + ", ".join(overshoots))


def plot(data):
    """
    Draw the profiles of both schemes over the reference.

    Args:
        data: The cached data (see :func:`run_and_cache`).
    """
    use_paper_style()
    # Six panels: a figure of the full text width in both layouts.
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH, 3.9), layout="constrained", sharex=True)

    reference_positions = (np.arange(REFERENCE_RESOLUTION) + 0.5) / REFERENCE_RESOLUTION
    positions = (np.arange(FIGURE_RESOLUTION) + 0.5) / FIGURE_RESOLUTION
    for axis, (name, label) in zip(axes.flat, PANELS):
        reference = data[f"reference_{name}"]
        axis.plot(reference_positions, reference, color=REFERENCE_COLOR, linewidth=0.8, label="reference")
        # The markers of the first scheme are larger, so that both show where the profiles agree.
        for scheme, marker_size in zip(TUBE_SCHEMES, (2.6, 1.3)):
            axis.plot(
                positions,
                data[f"{scheme}_{FIGURE_RESOLUTION}_{name}"],
                color=SCHEMES[scheme].color,
                marker="o",
                markeredgewidth=0.0,
                markersize=marker_size,
                linestyle="None",
                label=SCHEMES[scheme].label,
            )
        axis.set_ylabel(label)
        axis.set_xlim(0.25, 1.0)
    for axis in axes[-1]:
        axis.set_xlabel("$x$")
    figure_legend(fig, markerscale=2)

    out = layout_path(FIG_DIR / "isothermal_shock_tube.svg")
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    if rerun_requested() or not CACHE.exists():
        data = run_and_cache()
    else:
        data = dict(np.load(CACHE))
    report(data)
    plot(data)
