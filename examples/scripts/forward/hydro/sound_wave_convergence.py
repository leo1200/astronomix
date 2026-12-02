"""3D linear sound-wave convergence — paper figure (``sound_wave3D_convergence.svg``).

Runs the L1-convergence + runtime sweep over N = 8..128 (grid 2N x N x N) for
the two schemes of the paper in their standard hydrodynamic configuration
against the analytic linear sound-wave solution, in double precision:

    VL2-FV    the finite-volume scheme of AthenaPK (preset ``ATHENAPK_VL2``
              with the HLLC Riemann solver: van Leer predictor-corrector, PLM
              with van Leer slopes), C_cfl = 0.3 as AthenaPK in 3D
    R5-FD     the fifth-order finite-difference scheme with a Riemann solver
              (preset ``FD_RIEMANN_IDEAL_GAS``: HLLC flux with bounded outer
              speeds, SSPRK(5,4)), C_cfl = 1.0

and writes

    figures/sound_wave3D_convergence.svg   (average L1 error vs N, paper figure,
                                            in the common style of the paper)
    figures/sound_wave3D_runtime.svg        (error/runtime diagnostics)

Both schemes run on the default backend. The compiled Pallas kernels of R5-FD
exist in single precision only, so in this double-precision test R5-FD runs
its array form; its runtimes here are not those of the kernels.

The fast correctness version (single low resolution) lives in
``pytests/hydrodynamics/test_sound_wave_3d.py``; this script is the full sweep that
produces the paper figure. It reuses the shared benchmark harness in
``pytests/_benchmark_utils.py``.

    PYTHONPATH=$(git rev-parse --show-toplevel) python examples/scripts/forward/hydro/sound_wave_convergence.py

``--plot-only`` redraws the figures from the cached per-benchmark NPZs.
``--amplitude EPS`` runs the sweep with the wave amplitude ``EPS`` instead of
the 1e-6 of the paper figure and only prints the errors and orders (cached
under its own name); it shows how the error floor of the nonlinear terms
depends on the amplitude.
"""

# ==== GPU selection ====
import sys as _sys
if "--plot-only" not in _sys.argv:
    from autocvd import autocvd
    autocvd(num_gpus=1)
# ruff: noqa: E402
# =======================

# general
import functools
import math
import sys
from pathlib import Path

# jax
import jax

# numerics
import numpy as np

# plotting
import matplotlib.pyplot as plt
from matplotlib import ticker

# The tiny perturbation amplitudes of a linear sound wave need double precision
# to stay above float rounding noise.
jax.config.update("jax_enable_x64", True)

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
    GUIDE_COLOR,
    SINGLE_PANEL_WIDTH,
    TWO_COLUMN,
    layout_path,
)

# astronomix containers
from astronomix import (
    SimulationConfig,
    SnapshotSettings,
)
from astronomix.option_classes.simulation_config import StaticFloatVector

# astronomix functions
from astronomix.plotting_helpers.paper_style import (
    figure_legend,
    use_paper_style,
)
from astronomix.test_setups.hydrodynamics.sound_wave3D import (
    SoundWave3DSettings,
    setup_sound_wave,
    sound_wave_solution,
)

# shared figure helpers
from _common import (
    R5FD_COLOR,
    R5FD_LABEL,
    VL2FV_COLOR,
    VL2FV_LABEL,
)


# The shared benchmark harness lives in pytests/_benchmark_utils.py; put the
# pytests directory on the path so this example can reuse the exact sweep driver
# that the fast correctness test also builds on.
_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[3]
_PYTESTS_DIR = str(_REPO / "pytests")
if _PYTESTS_DIR not in sys.path:
    sys.path.insert(0, _PYTESTS_DIR)

from _benchmark_utils import (  # noqa: E402
    BenchmarkSpec,
    _slug,
    plot_convergence_and_runtime,
    run_convergence_and_runtime,
)

DATA_DIR = str(_HERE / "data" / "sound_wave3D")
FIG_DIR = str(_HERE / "figures")

# The resolution sweep for the convergence figure.
N_VALUES = [8, 16, 32, 64, 128]

# The wave amplitude of the paper figure, and the one of this run
# (``--amplitude EPS``).
PAPER_AMPLITUDE = 1.0e-6
if "--amplitude" in sys.argv:
    AMPLITUDE = float(sys.argv[sys.argv.index("--amplitude") + 1])
else:
    AMPLITUDE = PAPER_AMPLITUDE
IS_PAPER_RUN = AMPLITUDE == PAPER_AMPLITUDE
# The name of the sweep in the cache and overview-figure file names.
SWEEP_NAME = "sound_wave3D" if IS_PAPER_RUN else f"sound_wave3D_eps{AMPLITUDE:.0e}"
WAVE_SETTINGS = SoundWave3DSettings(eps=AMPLITUDE)

# Options shared by both benchmark configurations; only the scheme and the CFL
# number differ between them.
_common_kwargs = dict(
    box_size=StaticFloatVector(3.0, 1.5, 1.5),
    mhd=False,
    dimensionality=3,
    progress_bar=False,
    memory_analysis=True,
    print_elapsed_time=True,
    return_snapshots=True,
    snapshot_settings=SnapshotSettings(return_final_state=True),
)

BENCHMARKS = [
    # VL2-FV: AthenaPK's VL2 with its default hydrodynamics Riemann solver;
    # C_cfl = 0.3 is the value AthenaPK uses in 3D.
    BenchmarkSpec(
        label=VL2FV_LABEL,
        base_config=SimulationConfig(
            solver_mode=FINITE_VOLUME,
            solver_config=ATHENAPK_VL2._replace(riemann_solver=HLLC),
            **_common_kwargs,
        ),
        cfl=0.3,
    ),
    # R5-FD at its standard C_cfl = 1.0.
    BenchmarkSpec(
        label=R5FD_LABEL,
        base_config=SimulationConfig(
            solver_mode=FINITE_DIFFERENCE,
            solver_config=FD_RIEMANN_IDEAL_GAS,
            **_common_kwargs,
        ),
        cfl=1.0,
    ),
]


def _error_indices(registered_variables):
    """State indices whose L1 error the convergence sweep tracks."""
    return (
        registered_variables.density_index,
        registered_variables.velocity_index.x,
        registered_variables.velocity_index.y,
        registered_variables.velocity_index.z,
        registered_variables.pressure_index,
    )


def print_convergence_orders(results, N_values):
    """
    Print the errors, the measured convergence order between successive
    resolutions, ``log(L1(N) / L1(2N)) / log 2``, the steps and the runtimes
    of every benchmark.

    Args:
        results: The sweep results keyed by benchmark label, as returned by
            ``run_convergence_and_runtime``.
        N_values: The swept resolutions.
    """
    for label, record in results.items():
        errors = record["l1"]
        orders = [
            math.log(errors[index] / errors[index + 1])
            / math.log(N_values[index + 1] / N_values[index])
            for index in range(len(N_values) - 1)
        ]
        formatted_orders = ", ".join(f"{order:.2f}" for order in orders)
        formatted_errors = ", ".join(f"{error:.3e}" for error in errors)
        formatted_steps = ", ".join(str(int(steps)) for steps in record["iterations"])
        formatted_runtimes = ", ".join(f"{runtime:.2f}" for runtime in record["runtime"])
        print(
            f"[{SWEEP_NAME}] {label}, amplitude {AMPLITUDE:.0e}: L1 errors {formatted_errors}; "
            f"orders {formatted_orders}; steps {formatted_steps}; "
            f"runtimes [s] {formatted_runtimes}"
        )


def plot_paper_figure(results):
    """
    Draw the paper figure: the average L1 error of both schemes against N,
    with second- and fifth-order guide lines.

    Args:
        results: The sweep results keyed by benchmark label.
    """
    use_paper_style()
    figure, axis = plt.subplots(figsize=(SINGLE_PANEL_WIDTH, 3.1), layout="constrained")

    curve_styles = {
        VL2FV_LABEL: dict(color=VL2FV_COLOR, marker="s", label=VL2FV_LABEL),
        R5FD_LABEL: dict(color=R5FD_COLOR, marker="o", label=R5FD_LABEL),
    }
    for label, style in curve_styles.items():
        axis.loglog(N_VALUES, results[label]["l1"], **style)

    # The guide lines start at the coarsest-grid error of the scheme whose
    # order they show.
    resolutions = np.array(N_VALUES, dtype=float)
    second_order_start = results[VL2FV_LABEL]["l1"][0]
    fifth_order_start = results[R5FD_LABEL]["l1"][0]
    axis.loglog(
        resolutions,
        second_order_start * (resolutions / resolutions[0]) ** -2.0,
        color=GUIDE_COLOR,
        linestyle="--",
        linewidth=1.0,
        label=r"$\propto N^{-2}$",
    )
    axis.loglog(
        resolutions,
        fifth_order_start * (resolutions / resolutions[0]) ** -5.0,
        color=GUIDE_COLOR,
        linestyle=":",
        linewidth=1.0,
        label=r"$\propto N^{-5}$",
    )

    axis.set_xscale("log")
    axis.xaxis.set_major_locator(ticker.FixedLocator(N_VALUES))
    axis.xaxis.set_major_formatter(ticker.FixedFormatter([str(resolution) for resolution in N_VALUES]))
    axis.xaxis.set_minor_locator(ticker.NullLocator())
    axis.set_xlabel(r"$N$ (grid $2N \times N \times N$)")
    axis.set_ylabel(r"average $L_1$ error")
    figure_legend(figure, ncols=2)

    Path(FIG_DIR).mkdir(parents=True, exist_ok=True)
    out = layout_path(Path(FIG_DIR) / "sound_wave3D_convergence.svg")
    figure.savefig(out)
    figure.savefig(out.with_suffix(".png"))
    plt.close(figure)


def load_results():
    """Return the cached sweep results of every benchmark, keyed by label."""
    results = {}
    for spec in BENCHMARKS:
        cached = np.load(Path(DATA_DIR) / f"{SWEEP_NAME}_convergence_{_slug(spec.label)}.npz")
        results[spec.label] = {
            "N": list(cached["N_values"]),
            "l1": list(cached["l1_errors"]),
            "runtime": list(cached["runtimes"]),
            "iterations": list(cached["iterations"]),
        }
    return results


if __name__ == "__main__" and "--plot-only" in sys.argv:
    results = load_results()
    # The overview figure is single-column only (it writes to the same file
    # name as the paper figure of the single-column layout, which follows).
    if not TWO_COLUMN:
        plot_convergence_and_runtime(
            results,
            N_VALUES,
            name=SWEEP_NAME,
            title="3D linear sound wave",
            figure_dir=FIG_DIR,
        )
    if IS_PAPER_RUN:
        plot_paper_figure(results)
    print_convergence_orders(results, N_VALUES)
elif __name__ == "__main__":
    results = run_convergence_and_runtime(
        BENCHMARKS,
        N_values=N_VALUES,
        setup_fn=functools.partial(setup_sound_wave, settings=WAVE_SETTINGS),
        analytic_fn=functools.partial(sound_wave_solution, settings=WAVE_SETTINGS),
        error_var_indices_fn=_error_indices,
        name=SWEEP_NAME,
        title="3D linear sound wave",
        data_dir=DATA_DIR,
        figure_dir=FIG_DIR,
    )
    if IS_PAPER_RUN:
        plot_paper_figure(results)
    print_convergence_orders(results, N_VALUES)
