"""
Single-GPU performance on the 3D circularly polarized Alfvén wave: the two core
schemes of astronomix against AthenaPK, in single and in double precision.

For R5-FD (preset ``FD_RIEMANN_IDEAL_GAS``, C_cfl = 1) and VL2-FV (preset
``ATHENAPK_VL2``, C_cfl = 0.3), each in its standard configuration with the
default backend, this script runs the wave on the grid 2N x N x N to t = 5 and
records the wall-clock time without compilation, the number of steps and the
average L1 error; at resolutions where a full run is too long it times a few
steps only. It draws the single-GPU performance figure of the methods paper:

* left: the L1 error against the runtime in double precision,
* right: the cell updates per second against N in both precisions,

with AthenaPK (VL2 + PLM, cfl 0.3, one meshblock) as the external reference.

The kernels of R5-FD exist in single precision only; in double precision the
default backend runs the array form. Every record states what ran: the number
of Pallas kernel calls in the program and, for R5-FD, whether the Riemann-flux
kernels accept the run.

How a point is measured (as in ``scaling/pallas_speedup.py``): the program is
the one ``time_integration`` compiles, compiled once ahead of time with the end
time as an argument, so compilation is never timed. A run of a single step
loads the program; then the run is executed and timed, at least twice where an
execution is shorter than ``SINGLE_EXECUTION_SECONDS``, and the fastest
execution is reported together with the slowest.

Usage (one precision per process; the data files are resumed):
    python alfven_spdp_runtime.py --dp [--resolutions 16 ... 256] [--short-resolutions 384]
    python alfven_spdp_runtime.py --sp [--resolutions 16 ... 256] [--short-resolutions 384 512]
    # AthenaPK at resolutions the stored references lack (through jupiter_athenapk.sh)
    python alfven_spdp_runtime.py --athenapk 256
    # anywhere: the figure and the numbers of the text
    python alfven_spdp_runtime.py --plot

The stored AthenaPK references are those of
``validation/athenapk_vl2/athenapk_alfven_reference.py`` (full runs, N <= 128)
and ``validation/athenapk_vl2/benchmark.py`` (time per step, N <= 256).
"""

# general
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[3]
VALIDATION = REPOSITORY / "examples" / "scripts" / "validation" / "athenapk_vl2"


def parse_arguments() -> argparse.Namespace:
    """The command-line arguments (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dp", action="store_true", help="measure in double precision")
    mode.add_argument("--sp", action="store_true", help="measure in single precision")
    mode.add_argument("--athenapk", nargs="+", type=int, metavar="N", help="measure AthenaPK (double) at these N")
    mode.add_argument("--plot", action="store_true", help="draw the figure and print the numbers")
    parser.add_argument("--schemes", nargs="+", default=["VL2-FV", "R5-FD"])
    parser.add_argument("--resolutions", nargs="*", type=int, default=[16, 32, 64, 128, 256], help="full runs")
    parser.add_argument("--short-resolutions", nargs="*", type=int, default=[], help="time per step only")
    parser.add_argument("--rerun", action="store_true", help="measure stored points again")
    parser.add_argument("--node", default="gh200", help="GPU tag of the stored AthenaPK references")
    parser.add_argument("--data-dir", type=Path, default=None, help="directory of the data files")
    parser.add_argument("--figure-dir", type=Path, default=None, help="directory of the figure files")
    return parser.parse_args()


ARGUMENTS = parse_arguments()
MEASURE = ARGUMENTS.dp or ARGUMENTS.sp

# The precision is fixed before JAX is imported, so that the module-level
# arrays of the test setup have it as well. Plotting and the AthenaPK driver
# open no GPU context.
if MEASURE:
    os.environ["JAX_ENABLE_X64"] = "1" if ARGUMENTS.dp else "0"
    if os.environ.get("CUDA_VISIBLE_DEVICES") is None:
        from autocvd import autocvd

        autocvd(num_gpus=1)
else:
    os.environ["JAX_PLATFORMS"] = "cpu"

# jax
import jax  # noqa: E402
from jax.extend.core import ClosedJaxpr, Jaxpr  # noqa: E402

# numerics
import numpy as np  # noqa: E402

# plotting
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator  # noqa: E402

# astronomix constants
from astronomix.option_classes.simulation_config import FINITE_DIFFERENCE, FINITE_VOLUME, PALLAS  # noqa: E402
from astronomix.option_classes.presets import ATHENAPK_VL2, FD_RIEMANN_IDEAL_GAS  # noqa: E402
from astronomix.plotting_helpers.paper_style import (  # noqa: E402
    COLUMN_WIDTH,
    FV_COLOR,
    TEXT_WIDTH,
    TWO_COLUMN,
    layout_path,
)

# astronomix containers
from astronomix import SimulationConfig, SimulationParams, SnapshotSettings  # noqa: E402

# astronomix functions
from astronomix import get_helper_data, get_registered_variables, time_integration  # noqa: E402
from astronomix.time_stepping.time_integration import _compiler_options  # noqa: E402
from astronomix.test_setups.mhd.alfven_wave3D import cp_alfven_wave_solution, setup_cp_alfven_wave  # noqa: E402
from astronomix._finite_volume._timestep import _cfl_time_step  # noqa: E402
from astronomix._finite_difference._timestep import _cfl_time_step_fd  # noqa: E402
from astronomix._finite_difference._interface_fluxes._riemann_flux_pallas import (  # noqa: E402
    _riemann_flux_pallas_supported,
)
from astronomix.plotting_helpers.paper_style import figure_legend, use_paper_style, variant_style  # noqa: E402

# The shared benchmark helpers live under pytests/ (grid and error conventions).
sys.path.insert(0, str(REPOSITORY / "pytests"))
from _benchmark_utils import _mean_l1_error, grid_shape_3d  # noqa: E402


# -------------------------------------------------------------
# ===================== ↓ Settings ↓ ==========================
# -------------------------------------------------------------

DATA_DIRECTORY = ARGUMENTS.data_dir or REPOSITORY / "pytests" / "mhd" / "data" / "astronomix" / ARGUMENTS.node
FIGURE_DIRECTORY = ARGUMENTS.figure_dir or REPOSITORY / "pytests" / "mhd" / "figures" / ARGUMENTS.node
ATHENAPK_REFERENCES = REPOSITORY / "pytests" / "mhd" / "data" / "athenapk" / ARGUMENTS.node
ATHENAPK_BENCHMARKS = VALIDATION / "results"
FIGURE_NAME = "alfven_wave3D_dp_runtime"

#: The two schemes in their standard configuration (legend names of the paper)
#: and their CFL numbers; the backend is the default of the library.
SCHEME_OPTIONS = {
    "R5-FD": dict(solver_mode=FINITE_DIFFERENCE, solver_config=FD_RIEMANN_IDEAL_GAS),
    "VL2-FV": dict(solver_mode=FINITE_VOLUME, solver_config=ATHENAPK_VL2),
}
SCHEME_CFL = {"R5-FD": 1.0, "VL2-FV": 0.3}

#: Timed executions of a run: one if it takes longer than this, else at least
#: two and on until they add up to the target.
SINGLE_EXECUTION_SECONDS = 60.0
TARGET_TIMED_SECONDS = 1.0
MAXIMUM_EXECUTIONS = 10
#: Steps of a run that only measures the time per step.
SHORT_RUN_STEPS = 10

#: Plot style: the code by colour and marker, the precision by the line
#: (single: solid with filled markers, double: dashed with open markers).
CODE_STYLE = {
    "R5-FD": dict(color="tab:red", marker="o"),
    "VL2-FV": dict(color=FV_COLOR, marker="o"),
    "AthenaPK": dict(color="0.25", marker="s"),
}
PRECISION_NAME = {"sp": "single precision", "dp": "double precision"}
#: The runtime at which the errors of the schemes are compared in the text.
COMPARISON_RUNTIME_SECONDS = 10.0

# -------------------------------------------------------------
# ===================== ↑ Settings ↑ ==========================
# -------------------------------------------------------------


# -------------------------------------------------------------
# ==================== ↓ Measurement ↓ ========================
# -------------------------------------------------------------


def error_indices(registered_variables) -> tuple:
    """State-array indices entered into the L1 error norm (rho, v, p, B)."""
    return (
        registered_variables.density_index,
        registered_variables.velocity_index.x,
        registered_variables.velocity_index.y,
        registered_variables.velocity_index.z,
        registered_variables.pressure_index,
        registered_variables.magnetic_index.x,
        registered_variables.magnetic_index.y,
        registered_variables.magnetic_index.z,
    )


def count_pallas_calls(jaxpr: Jaxpr) -> int:
    """The number of ``pallas_call`` equations in a jaxpr and all its sub-jaxprs."""
    number_of_calls = 0
    for equation in jaxpr.eqns:
        if equation.primitive.name == "pallas_call":
            number_of_calls += 1
        for parameter in equation.params.values():
            candidates = parameter if isinstance(parameter, (tuple, list)) else (parameter,)
            for candidate in candidates:
                if isinstance(candidate, ClosedJaxpr):
                    number_of_calls += count_pallas_calls(candidate.jaxpr)
                elif isinstance(candidate, Jaxpr):
                    number_of_calls += count_pallas_calls(candidate)
    return number_of_calls


def initial_time_step(primitive_state, config, params, registered_variables) -> float:
    """The CFL time step of a state, from the estimator the time loop uses."""
    if config.solver_mode == FINITE_VOLUME:
        return float(_cfl_time_step(primitive_state, config, params, registered_variables))
    return float(
        _cfl_time_step_fd(
            primitive_state,
            config.grid_spacing,
            params.dt_max,
            params.gamma,
            config,
            params,
            registered_variables,
            params.C_cfl,
        )
    )


def measure_point(scheme: str, resolution: int, full_run: bool) -> dict:
    """
    Run one scheme at one resolution: the full run to t = 5 (runtime, steps,
    L1 error) or ``SHORT_RUN_STEPS`` steps (time per step only).

    Args:
        scheme: ``R5-FD`` or ``VL2-FV``.
        resolution: N (grid 2N x N x N).
        full_run: Run to t = 5; otherwise a few steps.

    Returns:
        The record of the point: what ran (backend, Pallas calls), the steps,
        the fastest and the slowest timed execution, the time per step, the
        cell updates per second, the compiled memory and, for a full run, the
        L1 error. The Pallas calls and the memory are ``None`` for a run that
        cannot be compiled ahead of time (a run the library compiles with an
        XLA option, ``time_integration._compiler_options``: R5-FD in float64
        on a GPU where its flux runs in the array form; with the kernels the
        float64 run is compiled ahead of time like the others).
    """
    base_config = SimulationConfig(
        mhd=True,
        dimensionality=3,
        num_cells=grid_shape_3d(resolution),
        donate_state=True,
        return_snapshots=True,
        num_snapshots=2,
        snapshot_settings=SnapshotSettings(return_final_state=True),
        progress_bar=False,
        **SCHEME_OPTIONS[scheme],
    )
    # The initial state is built on the host; every execution gets a fresh
    # device copy, since the state is donated.
    with jax.default_device(jax.devices("cpu")[0]):
        state, config, params = setup_cp_alfven_wave(base_config, SimulationParams(C_cfl=SCHEME_CFL[scheme]))
        registered_variables = get_registered_variables(config)
        time_step = initial_time_step(state, config, params, registered_variables)
        host_state = np.asarray(state)
    del state
    device = jax.devices()[0]
    end_time = float(params.t_end)

    def with_end_time(time_value: float):
        """The parameters of a run to the given time."""
        return params._replace(t_end=float(time_value))

    plain_config = config._replace(memory_analysis=False, print_elapsed_time=False)

    def integrate(primitive_state, simulation_params):
        return time_integration(primitive_state, plain_config, simulation_params, registered_variables)

    # The program is compiled ahead of time, which gives its kernel calls and its memory. The exception is a run the
    # library compiles with an XLA option (R5-FD in float64 on a GPU where its flux runs in the array form, see
    # time_integration._compiler_options; with the kernels there is none): JAX accepts such an option on the
    # outermost jit only, so that run goes through the library call itself and is compiled by its first execution.
    ahead_of_time = _compiler_options(plain_config, host_state, params) is None
    compile_start = time.perf_counter()
    if ahead_of_time:
        traced = jax.jit(integrate, donate_argnums=0).trace(
            jax.ShapeDtypeStruct(host_state.shape, host_state.dtype),
            with_end_time(end_time),
        )
        pallas_calls = count_pallas_calls(traced.jaxpr.jaxpr)
        program = traced.lower().compile()
        memory = program.memory_analysis()
        total_bytes = int(
            memory.temp_size_in_bytes
            + memory.argument_size_in_bytes
            + memory.output_size_in_bytes
            - memory.alias_size_in_bytes
        )
    else:
        program, pallas_calls, total_bytes = integrate, None, None

    def execute(simulation_params):
        """One execution from a fresh device copy of the initial state."""
        device_state = jax.device_put(host_state, device)
        device_state.block_until_ready()
        start = time.perf_counter()
        result = program(device_state, simulation_params)
        jax.block_until_ready(result)
        return time.perf_counter() - start, result

    # One step loads the program (the time step is cut to the end time).
    execute(with_end_time(0.5 * time_step))
    compile_seconds = time.perf_counter() - compile_start

    run_params = with_end_time(end_time if full_run else (SHORT_RUN_STEPS - 0.5) * time_step)
    timed_seconds = []
    while True:
        seconds, result = execute(run_params)
        timed_seconds.append(seconds)
        enough = len(timed_seconds) >= 2 and sum(timed_seconds) >= TARGET_TIMED_SECONDS
        if timed_seconds[0] > SINGLE_EXECUTION_SECONDS or enough or len(timed_seconds) >= MAXIMUM_EXECUTIONS:
            break
        del result
    iterations = int(result.num_iterations)
    runtime = min(timed_seconds)

    record = dict(
        scheme=scheme,
        resolution=resolution,
        precision="dp" if jax.config.jax_enable_x64 else "sp",
        full_run=full_run,
        device=device.device_kind,
        backend="pallas" if config.backend_config.backend == PALLAS else "jax",
        pallas_calls=pallas_calls,
        iterations=iterations,
        runtime=runtime,
        runtime_slowest=max(timed_seconds),
        executions=len(timed_seconds),
        time_per_step=runtime / iterations,
        cell_updates_per_second=2 * resolution**3 * iterations / runtime,
        compiled_ahead_of_time=ahead_of_time,
        compile_seconds=compile_seconds,
        total_bytes=total_bytes,
        state_dtype=str(host_state.dtype),
    )
    if scheme == "R5-FD":
        record["riemann_flux_kernels"] = bool(_riemann_flux_pallas_supported(host_state, config))
    if full_run:
        helper_data = get_helper_data(config)
        true_state = cp_alfven_wave_solution(config, registered_variables, params, helper_data)
        record["l1_error"] = _mean_l1_error(result.final_state, true_state, error_indices(registered_variables))
        record["end_time"] = end_time
    return record


def data_path(precision: str) -> Path:
    """The data file of one precision (``sp`` or ``dp``)."""
    return DATA_DIRECTORY / f"alfven_wave3D_performance_{precision}.json"


def load_records(path: Path) -> list:
    """The records of a data file (empty if it does not exist)."""
    if not path.exists():
        return []
    with open(path) as data_file:
        return json.load(data_file)


def save_records(path: Path, records: list) -> None:
    """Write the records, through a temporary file so a killed job never leaves a torn file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    with open(temporary_path, "w") as data_file:
        json.dump(records, data_file, indent=1)
    os.replace(temporary_path, path)


def measure() -> None:
    """Measure the requested points of one precision, resuming from the data file."""
    path = data_path("dp" if ARGUMENTS.dp else "sp")
    records = {(record["scheme"], record["resolution"], record["full_run"]): record for record in load_records(path)}
    points = [(resolution, True) for resolution in ARGUMENTS.resolutions]
    points += [(resolution, False) for resolution in ARGUMENTS.short_resolutions]
    for resolution, full_run in sorted(points):
        for scheme in ARGUMENTS.schemes:
            key = (scheme, resolution, full_run)
            if key in records and not ARGUMENTS.rerun:
                continue
            jax.clear_caches()
            try:
                record = measure_point(scheme, resolution, full_run)
            except Exception as error:  # noqa: BLE001 (a failed point is reported, the sweep goes on)
                print(f"[alfven] {scheme} N={resolution}: FAILED: {repr(error)[:400]}", flush=True)
                continue
            records[key] = record
            save_records(path, sorted(records.values(), key=lambda entry: (entry["scheme"], entry["resolution"])))
            print(
                f"[alfven] {scheme} N={resolution} {record['precision']} ({'full' if full_run else 'short'}): "
                f"{record['iterations']} steps, {record['runtime']:.4g} s "
                f"(slowest {record['runtime_slowest']:.4g} s of {record['executions']}), "
                f"{1e3 * record['time_per_step']:.4g} ms/step, "
                f"{1e-6 * record['cell_updates_per_second']:.4g} M cell updates/s, "
                f"L1 {record.get('l1_error', float('nan')):.4e}, backend {record['backend']}, "
                f"pallas calls {record['pallas_calls']}, kernels {record.get('riemann_flux_kernels', '-')}, "
                f"compile {record['compile_seconds']:.0f} s",
                flush=True,
            )


def measure_athenapk() -> None:
    """Run AthenaPK (VL2 + PLM, double precision) to t = 5 at the requested N and store the results."""
    sys.path.insert(0, str(VALIDATION))
    from athenapk_alfven_reference import SETUPS, measure_resolution

    path = DATA_DIRECTORY / "athenapk_alfven_wave3D_dp.json"
    records = {record["resolution"]: record for record in load_records(path)}
    for resolution in ARGUMENTS.athenapk:
        result = measure_resolution(resolution, SETUPS["vl2_plm"], single_precision=False)
        result["per_variable_errors"] = np.asarray(result["per_variable_errors"], dtype=float).tolist()
        records[resolution] = dict(resolution=resolution, **result)
        save_records(path, [records[key] for key in sorted(records)])
        print(
            f"[alfven] AthenaPK N={resolution}: {result['iterations']} cycles, {result['runtimes']:.4g} s, "
            f"{result['milliseconds_per_cycle']:.4g} ms/cycle, L1 {result['l1_errors_primitive']:.4e}",
            flush=True,
        )


# -------------------------------------------------------------
# ==================== ↑ Measurement ↑ ========================
# -------------------------------------------------------------


# -------------------------------------------------------------
# ================= ↓ Figure and numbers ↓ ====================
# -------------------------------------------------------------


def astronomix_series(precision: str, scheme: str, full_runs_only: bool) -> dict:
    """
    The records of one scheme and precision by resolution; where a resolution
    has a full and a short run, the full run.

    Args:
        precision: ``sp`` or ``dp``.
        scheme: ``R5-FD`` or ``VL2-FV``.
        full_runs_only: Leave out the runs of a few steps.

    Returns:
        The records by resolution, ascending.
    """
    series = {}
    for record in sorted(load_records(data_path(precision)), key=lambda entry: entry["full_run"]):
        if record["scheme"] == scheme and (record["full_run"] or not full_runs_only):
            series[record["resolution"]] = record
    return dict(sorted(series.items()))


def athenapk_full_runs() -> dict:
    """
    AthenaPK's full runs in double precision by resolution: the stored
    references and the runs of ``--athenapk``.

    Returns:
        By resolution: ``l1_error``, ``runtime``, ``iterations``, ``source``.
    """
    series = {}
    stored_path = ATHENAPK_REFERENCES / "cfl03_teams256_singleblock" / "athenapk_alfven_convergence.npz"
    if stored_path.exists():
        stored = np.load(stored_path, allow_pickle=True)
        for index, resolution in enumerate(stored["N_values"]):
            series[int(resolution)] = dict(
                l1_error=float(stored["l1_errors_primitive"][index]),
                runtime=float(stored["runtimes"][index]),
                iterations=int(stored["iterations"][index]),
                source="stored",
            )
    for record in load_records(DATA_DIRECTORY / "athenapk_alfven_wave3D_dp.json"):
        series[record["resolution"]] = dict(
            l1_error=record["l1_errors_primitive"],
            runtime=record["runtimes"],
            iterations=record["iterations"],
            source="new",
        )
    return dict(sorted(series.items()))


def athenapk_time_per_step(precision: str) -> dict:
    """
    AthenaPK's stored time per step on one meshblock by resolution.

    Args:
        precision: ``sp`` or ``dp``.

    Returns:
        By resolution: the seconds per step.
    """
    name = {"sp": "single", "dp": "double"}[precision]
    path = ATHENAPK_BENCHMARKS / f"benchmark_{ARGUMENTS.node}_{name}.json"
    if not path.exists():
        return {}
    with open(path) as data_file:
        records = json.load(data_file)
    return {
        record["resolution"]: 1e-3 * record["milliseconds_per_step"]
        for record in sorted(records, key=lambda entry: entry["resolution"])
        if record["code"] == "AthenaPK" and record.get("meshblocks", 1) == 1
    }


def series_style(code: str, precision: str) -> dict:
    """The line style of one code and precision (see ``CODE_STYLE``)."""
    style = CODE_STYLE[code]
    if precision == "dp":
        return dict(marker=style["marker"], **variant_style(style["color"]))
    return dict(marker=style["marker"], color=style["color"], linestyle="-")


def error_at_runtime(runtimes, errors, runtime: float) -> float:
    """
    The error of a scheme at a given runtime: linear interpolation of
    log(error) in log(runtime) between the two resolutions that bracket it.

    Args:
        runtimes: The runtimes of the resolutions, ascending.
        errors: Their errors.
        runtime: The runtime of the comparison.

    Returns:
        The interpolated error (NaN outside the measured range).
    """
    if not len(runtimes) or not runtimes[0] <= runtime <= runtimes[-1]:
        return float("nan")
    return float(np.exp(np.interp(np.log(runtime), np.log(runtimes), np.log(errors))))


def print_numbers() -> None:
    """Print the measurements as a Markdown table and the ratios the text of the paper quotes."""
    print(
        "\n| code | precision | N | run | backend (what ran) | steps | runtime s (slowest) | ms/step | M upd/s | L1 |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for scheme in SCHEME_OPTIONS:
        for precision in ("sp", "dp"):
            for resolution, record in astronomix_series(precision, scheme, full_runs_only=False).items():
                kernels = record["riemann_flux_kernels"] if scheme == "R5-FD" else record["pallas_calls"] > 0
                calls = "calls not counted" if record["pallas_calls"] is None else f"{record['pallas_calls']} calls"
                print(
                    f"| {scheme} | {precision} | {resolution} | {'full' if record['full_run'] else 'short'} | "
                    f"{record['backend']} ({'kernels' if kernels else 'array form'}, {calls}) | "
                    f"{record['iterations']} | {record['runtime']:.4g} ({record['runtime_slowest']:.4g}, "
                    f"{record['executions']}x) | {1e3 * record['time_per_step']:.4g} | "
                    f"{1e-6 * record['cell_updates_per_second']:.4g} | {record.get('l1_error', float('nan')):.4e} |"
                )
    for resolution, record in athenapk_full_runs().items():
        updates_per_second = 2 * resolution**3 * record["iterations"] / record["runtime"]
        print(
            f"| AthenaPK ({record['source']}) | dp | {resolution} | full | - | {record['iterations']} | "
            f"{record['runtime']:.4g} | {1e3 * record['runtime'] / record['iterations']:.4g} | "
            f"{1e-6 * updates_per_second:.4g} | {record['l1_error']:.4e} |"
        )
    for precision in ("sp", "dp"):
        for resolution, seconds in athenapk_time_per_step(precision).items():
            print(
                f"| AthenaPK (stored benchmark) | {precision} | {resolution} | short | - | - | - "
                f"| {1e3 * seconds:.4g} | "
                f"{1e-6 * 2 * resolution**3 / seconds:.4g} | - |"
            )

    print("\nratios of the time per step:")
    series = {
        (scheme, precision): astronomix_series(precision, scheme, full_runs_only=False)
        for scheme in SCHEME_OPTIONS
        for precision in ("sp", "dp")
    }
    athenapk = {precision: athenapk_time_per_step(precision) for precision in ("sp", "dp")}
    for resolution in sorted(set().union(*[set(entries) for entries in series.values()])):
        step = {key: entries[resolution]["time_per_step"] for key, entries in series.items() if resolution in entries}
        parts = []
        for precision in ("sp", "dp"):
            if ("VL2-FV", precision) in step and resolution in athenapk[precision]:
                ratio = athenapk[precision][resolution] / step["VL2-FV", precision]
                parts.append(f"AthenaPK/VL2-FV {precision} {ratio:.2f}")
            if ("R5-FD", precision) in step and ("VL2-FV", precision) in step:
                parts.append(f"R5-FD/VL2-FV {precision} {step['R5-FD', precision] / step['VL2-FV', precision]:.2f}")
        for scheme in SCHEME_OPTIONS:
            if (scheme, "sp") in step and (scheme, "dp") in step:
                parts.append(f"{scheme} dp/sp {step[scheme, 'dp'] / step[scheme, 'sp']:.2f}")
        if resolution in athenapk["sp"] and resolution in athenapk["dp"]:
            parts.append(f"AthenaPK dp/sp {athenapk['dp'][resolution] / athenapk['sp'][resolution]:.2f}")
        print(f"  N={resolution}: " + ", ".join(parts))

    print(f"\nL1 error at a runtime of {COMPARISON_RUNTIME_SECONDS:g} s (log-log interpolation between resolutions):")
    curves = {
        f"{scheme} {precision}": list(astronomix_series(precision, scheme, full_runs_only=True).values())
        for precision in ("sp", "dp")
        for scheme in SCHEME_OPTIONS
    }
    curves["AthenaPK dp"] = list(athenapk_full_runs().values())
    for name, records in curves.items():
        error = error_at_runtime(
            [record["runtime"] for record in records],
            [record["l1_error"] for record in records],
            COMPARISON_RUNTIME_SECONDS,
        )
        print(f"  {name}: {error:.3e}")


def plot() -> None:
    """
    The single-GPU performance figure: the L1 error against the runtime in
    double precision (left) and the cell updates per second against N in both
    precisions (right) for R5-FD, VL2-FV and AthenaPK.
    """
    use_paper_style()
    # Side by side in the single-column layout, stacked in the two-column layout.
    figure, (axis_error, axis_speed) = plt.subplots(
        2 if TWO_COLUMN else 1,
        1 if TWO_COLUMN else 2,
        figsize=(COLUMN_WIDTH, 5.0) if TWO_COLUMN else (TEXT_WIDTH, 2.7),
        layout="constrained",
    )

    # --------------- ↓ Error against runtime ↓ ----------------
    for scheme in SCHEME_OPTIONS:
        records = list(astronomix_series("dp", scheme, full_runs_only=True).values())
        axis_error.loglog(
            [record["runtime"] for record in records],
            [record["l1_error"] for record in records],
            **series_style(scheme, "dp"),
        )
    records = [record for resolution, record in athenapk_full_runs().items() if resolution >= 16]
    axis_error.loglog(
        [record["runtime"] for record in records],
        [record["l1_error"] for record in records],
        **series_style("AthenaPK", "dp"),
    )
    axis_error.set_xlabel("runtime (s)")
    axis_error.set_ylabel(r"average $L_1$ error")
    # --------------- ↑ Error against runtime ↑ ----------------

    # --------------- ↓ Cell updates per second ↓ ----------------
    plotted_resolutions = set()
    for precision in ("sp", "dp"):
        for scheme in SCHEME_OPTIONS:
            series = astronomix_series(precision, scheme, full_runs_only=False)
            plotted_resolutions |= set(series)
            axis_speed.loglog(
                list(series),
                [record["cell_updates_per_second"] for record in series.values()],
                **series_style(scheme, precision),
            )
        series = athenapk_time_per_step(precision)
        plotted_resolutions |= set(series)
        axis_speed.loglog(
            list(series),
            [2 * resolution**3 / seconds for resolution, seconds in series.items()],
            **series_style("AthenaPK", precision),
        )
    ticks = sorted(plotted_resolutions)
    axis_speed.xaxis.set_major_locator(FixedLocator(ticks))
    # Labels at the powers of two only (384 and 512 are too close for two labels).
    labels = [str(tick) if tick & (tick - 1) == 0 else "" for tick in ticks]
    axis_speed.xaxis.set_major_formatter(FixedFormatter(labels))
    axis_speed.xaxis.set_minor_locator(NullLocator())
    axis_speed.set_xlabel(r"$N$ (grid $2N \times N \times N$)")
    axis_speed.set_ylabel("cell updates per second")
    # --------------- ↑ Cell updates per second ↑ ----------------

    handles = [Line2D([], [], label=code, linestyle="-", **style) for code, style in CODE_STYLE.items()]
    handles += [
        Line2D([], [], label=PRECISION_NAME["sp"], color="black", marker="o", linestyle="-"),
        Line2D([], [], label=PRECISION_NAME["dp"], marker="o", **variant_style("black")),
    ]
    figure_legend(figure, handles, [handle.get_label() for handle in handles], ncols=2 if TWO_COLUMN else 5,
                  handlelength=3.0)

    FIGURE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for extension in ("svg", "pdf", "png"):
        figure.savefig(layout_path(FIGURE_DIRECTORY / f"{FIGURE_NAME}.{extension}"))
    plt.close(figure)
    print(f"[alfven] wrote {FIGURE_DIRECTORY / FIGURE_NAME}.{{svg,pdf,png}}")


# -------------------------------------------------------------
# ================= ↑ Figure and numbers ↑ ====================
# -------------------------------------------------------------


if __name__ == "__main__":
    if MEASURE:
        measure()
    elif ARGUMENTS.athenapk:
        measure_athenapk()
    else:
        plot()
        print_numbers()
