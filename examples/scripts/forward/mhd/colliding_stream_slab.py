"""Mach-10 colliding-stream slab — paper figure (``colliding_stream_slab.svg``).

A periodic box of N = 64 cells of size 1 with an isothermal gas of sound
speed c = V / 10, rho = 1 and

    v_x = V sin(2 pi x / N) + U,      B_x = 1e-8,      V = 1.

The gas converges on x = N / 2 + U t. Two shocks form at t = N / (2 pi V) and
bound a slab of about 36 times the initial density, 1.2 cells wide at
t = 0.4 N / V, which drifts through the grid at the speed U. The slab is fed
from both sides by Mach-10 streams, the configuration of the dense sheets of
supersonic isothermal turbulence.

Three schemes run the problem on ``(N, 1, 1)`` cells (``_quasi_1d.py``): R5-FD
(C_cfl = 1.0), VL2-FV (C_cfl = 0.3, gamma = 1.0001) and HOW-MHD (C_cfl = 0.75,
as published; the problem does not need the positivity-preserving WENO).
The reference is the isothermal finite-volume scheme (VL2, HLL, hydrodynamics)
on a 64 times finer one-dimensional grid, averaged over the cells of the
coarse grid (the velocity weighted by mass); its slab stays within 0.04 cells
of N / 2 + U t (a 32 times finer grid is not enough at U = 0.1 V).

The script writes ``figures/colliding_stream_slab.svg`` (the density around
the slab at t = 0.4 N / V for U = 0 and U = 0.5 V) and prints, for U / V = 0,
0.1, 0.5 and 1,

    the shock width: the 10-90 % width (in cells) of the largest compression
        of the velocity profile, the median over the snapshots from
        t = 0.2 N / V (0.8 for a jump at one interface),
    the peak density relative to the peak of the cell-averaged reference
        (the medians over the same snapshots, and the last snapshot),
    the position of the slab at the last snapshot relative to N / 2 + U t
        (in cells; the centroid of the density above the initial density).

    PYTHONPATH=$(git rev-parse --show-toplevel) python examples/scripts/forward/mhd/colliding_stream_slab.py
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
from astronomix.plotting_helpers.paper_style import (
    REFERENCE_COLOR,
    SINGLE_PANEL_WIDTH,
    TEXT_WIDTH,
    TWO_COLUMN,
)

# astronomix functions
from astronomix.plotting_helpers.paper_style import (
    figure_legend,
    layout_path,
    use_paper_style,
)

# local helpers
from _common import DATA_DIR, FIG_DIR, rerun_requested
from _quasi_1d import HOW_MHD, R5_FD, REFERENCE, SCHEMES, VL2_FV, cell_averages, run_quasi_1d


CACHE = DATA_DIR / "colliding_stream_slab.npz"

NUM_CELLS = 64
MACH_NUMBER = 10.0
STREAM_SPEED = 1.0
DRIFT_SPEEDS = (0.0, 0.1, 0.5, 1.0)  # U / V
FIGURE_DRIFT_SPEEDS = (0.0, 0.5)
REFINEMENT = 64  # cells of the reference per cell
NUM_SNAPSHOTS = 41
END_TIME = 0.4  # in units of N / V
MEASURED_FROM = 0.2  # start of the measurement window, in units of N / V

SLAB_SCHEMES = (HOW_MHD, VL2_FV, R5_FD)


def initial_profiles(drift_speed, refinement=1):
    """
    Build the initial profiles of the colliding streams.

    Args:
        drift_speed: The drift speed U of the slab.
        refinement: The number of cells per cell of size 1.

    Returns:
        The profiles as a dictionary of arrays.
    """
    num_cells = NUM_CELLS * refinement
    positions = (np.arange(num_cells) + 0.5) / refinement
    return dict(
        density=np.ones(num_cells),
        velocity_x=STREAM_SPEED * np.sin(2.0 * np.pi * positions / NUM_CELLS) + drift_speed,
        magnetic_field_x=np.full(num_cells, 1e-8),
    )


def run_slab(scheme, drift_speed):
    """
    Run the colliding streams with one scheme.

    Args:
        scheme: The scheme (a key of ``SCHEMES``); the reference runs on the
            refined grid and is averaged over the cells of size 1.
        drift_speed: The drift speed U of the slab.

    Returns:
        (times, density, velocity): the snapshot times in units of N / V and
        the profiles of the snapshots on the cells of size 1.
    """
    refinement = REFINEMENT if scheme == REFERENCE else 1
    times, snapshots, _ = run_quasi_1d(
        scheme,
        initial_profiles(drift_speed, refinement),
        float(NUM_CELLS),
        STREAM_SPEED / MACH_NUMBER,
        END_TIME * NUM_CELLS / STREAM_SPEED,
        num_snapshots=NUM_SNAPSHOTS,
        mhd=scheme != REFERENCE,
    )
    density = cell_averages(snapshots["density"], refinement)
    velocity = cell_averages(snapshots["density"] * snapshots["velocity_x"], refinement) / density
    return times * STREAM_SPEED / NUM_CELLS, density, velocity


def run_and_cache():
    """
    Run the reference and the three schemes at all drift speeds and cache the profiles.

    Returns:
        The cached data, per run: ``<scheme>_U<drift speed>_times`` (the times
        of the snapshots, which are taken at the end of time steps) and
        ``..._density``, ``..._velocity`` of shape (snapshots, cells).
    """
    data = {}
    for drift_speed in DRIFT_SPEEDS:
        for scheme in (REFERENCE,) + SLAB_SCHEMES:
            times, density, velocity = run_slab(scheme, drift_speed)
            data[f"{scheme}_U{drift_speed:g}_times"] = times
            data[f"{scheme}_U{drift_speed:g}_density"] = density
            data[f"{scheme}_U{drift_speed:g}_velocity"] = velocity
            finite = bool(np.isfinite(density).all())
            print(f"{SCHEMES[scheme].label}, U = {drift_speed:g} V: finite {finite}", flush=True)
    np.savez(CACHE, **data)
    print(f"cached -> {CACHE}")
    return data


def shock_width(velocity):
    """
    Measure the width of the largest compression of a periodic velocity profile.

    A compression is a run of neighbouring interfaces across which the velocity
    falls; the velocity is taken to fall linearly across each of them.

    Args:
        velocity: The velocity profile.

    Returns:
        The length, in cells, over which the compression with the largest
        velocity drop passes from 10 % to 90 % of its drop.
    """
    drops = velocity - np.roll(velocity, -1)
    drops = np.roll(drops, -int(np.argmin(drops)))  # start at an expanding interface
    largest_drop, width = 0.0, np.nan
    run = []
    for drop in list(drops) + [0.0]:
        if drop > 0:
            run.append(drop)
        elif run:
            share = np.array(run) / sum(run)
            passed = np.cumsum(share)
            inside = np.clip(np.minimum(passed, 0.9) - np.maximum(passed - share, 0.1), 0.0, None)
            if sum(run) > largest_drop:
                largest_drop, width = sum(run), float(np.sum(inside / share))
            run = []
    return width


def slab_offset(density, exact_position):
    """
    Locate the slab relative to its exact position.

    Args:
        density: The density profile on the cells of size 1.
        exact_position: The exact position of the slab.

    Returns:
        The centroid of the density above the initial density 1, as a
        distance (in cells) from the exact position on the periodic box.
    """
    offsets = (np.arange(NUM_CELLS) + 0.5 - exact_position + 0.5 * NUM_CELLS) % NUM_CELLS - 0.5 * NUM_CELLS
    excess = np.clip(density - 1.0, 0.0, None)
    return float(np.sum(excess * offsets) / np.sum(excess))


def report(data):
    """
    Print the shock widths, the peak densities and the slab positions of all runs.

    Args:
        data: The cached data (see :func:`run_and_cache`).
    """

    def measured(scheme, drift_speed):
        return data[f"{scheme}_U{drift_speed:g}_times"] >= MEASURED_FROM - 1e-9

    print("shock width in cells (median from t = 0.2 N / V) for U / V = " + ", ".join(f"{u:g}" for u in DRIFT_SPEEDS))
    for scheme in (REFERENCE,) + SLAB_SCHEMES:
        widths = [
            np.median(
                [
                    shock_width(profile)
                    for profile in data[f"{scheme}_U{drift_speed:g}_velocity"][measured(scheme, drift_speed)]
                ]
            )
            for drift_speed in DRIFT_SPEEDS
        ]
        print(f"  {SCHEMES[scheme].label:9s} " + "  ".join(f"{width:5.2f}" for width in widths))
    print("peak density / peak density of the reference: medians from t = 0.2 N / V (last snapshot)")
    for scheme in SLAB_SCHEMES:
        ratios = []
        for drift_speed in DRIFT_SPEEDS:
            peaks = data[f"{scheme}_U{drift_speed:g}_density"].max(axis=1)
            reference_peaks = data[f"{REFERENCE}_U{drift_speed:g}_density"].max(axis=1)
            late, late_reference = measured(scheme, drift_speed), measured(REFERENCE, drift_speed)
            ratio = np.median(peaks[late]) / np.median(reference_peaks[late_reference])
            ratios.append(f"{ratio:5.2f} ({peaks[-1] / reference_peaks[-1]:5.2f})")
        print(f"  {SCHEMES[scheme].label:9s} " + "  ".join(ratios))
    print("position of the slab relative to N / 2 + U t at the last snapshot, in cells")
    for scheme in (REFERENCE,) + SLAB_SCHEMES:
        offsets = [
            slab_offset(
                data[f"{scheme}_U{drift_speed:g}_density"][-1],
                0.5 * NUM_CELLS + drift_speed * data[f"{scheme}_U{drift_speed:g}_times"][-1] * NUM_CELLS,
            )
            for drift_speed in DRIFT_SPEEDS
        ]
        print(f"  {SCHEMES[scheme].label:9s} " + "  ".join(f"{offset:+5.2f}" for offset in offsets))


def plot(data):
    """
    Draw the density around the slab at the last snapshot for two drift speeds.

    Args:
        data: The cached data (see :func:`run_and_cache`).
    """
    use_paper_style()
    if TWO_COLUMN:
        rows, columns, size = 2, 1, (SINGLE_PANEL_WIDTH, 4.6)
    else:
        rows, columns, size = 1, 2, (TEXT_WIDTH, 2.9)
    fig, axes = plt.subplots(rows, columns, figsize=size, layout="constrained", sharex=True, sharey=True)

    positions = np.arange(NUM_CELLS) + 0.5
    for axis, drift_speed in zip(axes, FIGURE_DRIFT_SPEEDS):
        # Positions relative to the exact position of the slab.
        slab_position = 0.5 * NUM_CELLS + drift_speed * END_TIME * NUM_CELLS
        offsets = (positions - slab_position + 0.5 * NUM_CELLS) % NUM_CELLS - 0.5 * NUM_CELLS
        order = np.argsort(offsets)
        axis.step(
            offsets[order],
            data[f"{REFERENCE}_U{drift_speed:g}_density"][-1][order],
            where="mid",
            color=REFERENCE_COLOR,
            linewidth=1.0,
            label="reference",
        )
        for scheme in SLAB_SCHEMES:
            axis.plot(
                offsets[order],
                data[f"{scheme}_U{drift_speed:g}_density"][-1][order],
                color=SCHEMES[scheme].color,
                marker="o",
                # Larger markers for VL2-FV, which R5-FD covers where the two agree.
                markersize=4.0 if scheme == VL2_FV else 2.5,
                linewidth=0.8,
                label=SCHEMES[scheme].label,
            )
        axis.set_yscale("log")
        axis.set_xlim(-8, 8)
        panel_label = "$U = 0$" if drift_speed == 0 else f"$U = {drift_speed:g}\\,V$"
        axis.text(0.04, 0.93, panel_label, transform=axis.transAxes, va="top")
    for axis in axes if not TWO_COLUMN else axes[-1:]:
        axis.set_xlabel("distance from the slab [cells]")
    for axis in axes[:1] if not TWO_COLUMN else axes:
        axis.set_ylabel("density")
    figure_legend(fig, ncols=2 if TWO_COLUMN else 4)

    out = layout_path(FIG_DIR / "colliding_stream_slab.svg")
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
