"""
Checkpoint scaling benchmark.

Sweeps ``num_checkpoints`` of the reverse-mode (BACKWARDS) time integration
with adaptive time steps and records, for each solver configuration:

  1. the runtime of one gradient evaluation (forward + backward),
  2. its compiled memory (XLA ``memory_analysis``),
  3. the theoretical number of recomputed forward steps of optimal binomial
     checkpointing, for the actual number of time steps N of the run.

The configurations are the finite-difference scheme with a Riemann flux
(``FD_RIEMANN_IDEAL_GAS``: characteristic WENO faces, HLLC, SSPRK(5,4)), the
finite-difference WENO-Z flux-splitting scheme it replaced and the
finite-volume VL2 scheme (AthenaPK's van Leer integrator, PLM, HLLC), each on
the native-JAX and the Pallas backend. On the Pallas backend the forward
steps run the Pallas kernels while the derivatives go through the native-JAX
tangent (``diffable_pallas_call``), so the backward pass is a native-JAX one.

The kernels of the Riemann-flux scheme are compiled for single precision only
(in double precision its "Pallas" configuration runs the array form), so the
benchmark has two precisions: ``--precision float64`` with a perturbation
amplitude of 1e-6 and ``--precision float32`` with 1e-3, which keeps the
gradient signal above single-precision rounding (the wave is still linear: it
steepens after about 30 time units, the run ends at 1.5).

The differentiable testbed is the 1D linear acoustic wave of
``examples/scripts/differentiability/sensitivity.py`` (sine-wave density
perturbation in a periodic box, gradient of
``J = 0.5 * sum(rho_P^2 + v^2) * dV`` with respect to the initial
perturbations), mirrored here so the benchmark is self-contained.

Run with ``--plot-only`` to redraw the figure from the stored JSON.
"""

# general
import argparse
import json
import math
import os
from timeit import default_timer as timer

# typing
from typing import NamedTuple

# ==== GPU selection ====
import sys as _sys

# A scheduler that already pinned a device (CUDA_VISIBLE_DEVICES) is respected.
if "--plot-only" not in _sys.argv and "CUDA_VISIBLE_DEVICES" not in os.environ:
    from autocvd import autocvd

    autocvd(num_gpus=1)
# ruff: noqa: E402
# =======================

# jax
import jax
import jax.numpy as jnp

# The precision has to be fixed before the first array is made.
_precision_parser = argparse.ArgumentParser(add_help=False)
_precision_parser.add_argument("--precision", choices=("float64", "float32"), default="float64")
PRECISION = _precision_parser.parse_known_args()[0].precision if __name__ == "__main__" else "float64"
jax.config.update("jax_enable_x64", PRECISION == "float64")

# numerics
import numpy as np

# plotting
import matplotlib.pyplot as plt

# astronomix constants
from astronomix import (
    BACKWARDS,
    CARTESIAN,
    FINITE_DIFFERENCE,
    FINITE_VOLUME,
    FORWARDS,
    HLLC,
    NATIVE_JAX,
    PALLAS,
    PERIODIC_BOUNDARY,
    VL2,
)
from astronomix.option_classes.presets import FD_RIEMANN_IDEAL_GAS
from astronomix.option_classes.simulation_config import PERIODIC_ROLL
from astronomix.plotting_helpers.paper_style import (
    FD_COLOR,
    FV_COLOR,
    GUIDE_COLOR,
    REFERENCE_COLOR,
    TEXT_WIDTH,
)

# astronomix containers
from astronomix import (
    BackendConfig,
    BoundarySettings1D,
    FDSolverConfig,
    FVSolverConfig,
    SimulationConfig,
    SimulationParams,
)

# astronomix functions
from astronomix import (
    construct_primitive_state,
    finalize_config,
    get_helper_data,
    get_registered_variables,
    time_integration,
)
from astronomix.plotting_helpers.paper_style import (
    figure_legend,
    use_paper_style,
    variant_style,
)


_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CHECKPOINT_COUNTS = (2, 4, 8, 14, 22, 32, 50, 80)
#: The perturbation amplitude per precision (see the module docstring).
DEFAULT_AMPLITUDE = {"float64": 1.0e-6, "float32": 1.0e-3}
#: A timed call that takes longer than this is measured once instead of ``repeats`` times.
SLOW_CALL_SECONDS = 30.0
#: The colour of the Riemann-flux finite-difference scheme in the figures of the paper.
RIEMANN_COLOR = "tab:red"


# -----------------------------------------------------------------------------
# Binomial checkpointing (Griewank '92): minimal recomputations as a function
# of c (checkpoints) for a fixed forward length N.
# -----------------------------------------------------------------------------
def _beta(c: int, r: int) -> int:
    """Return the binomial reach beta(c, r) = C(c + r, c) (Griewank '92)."""
    return math.comb(c + r, c)


def _repetition_number(c: int, N: int) -> int:
    """Return the smallest repetition number ``r`` with ``beta(c, r) >= N``."""
    r = 0
    while _beta(c, r) < N:
        r += 1
    return r


def _total_forward_evals(c: int, N: int) -> int:
    """Return the total forward evaluations of optimal binomial checkpointing."""
    r = _repetition_number(c, N)
    return r * N - math.comb(c + r, c + 1)


def recomputations(c: int, N: int) -> int:
    """Extra forward evaluations beyond the original N forward steps."""
    return max(0, _total_forward_evals(c, N) - N)


def _repetition_threshold(N: int, r_target: int, c_max: int):
    """Smallest ``c`` such that ``beta(c, r_target) >= N`` in ``[1, c_max]``."""
    for c in range(1, c_max + 1):
        if _beta(c, r_target) >= N:
            return c
    return None


# -----------------------------------------------------------------------------
# Linear-wave testbed (1D periodic acoustic eigenmode).
# -----------------------------------------------------------------------------
class _Problem(NamedTuple):
    """The 1D linear acoustic eigenmode used as the differentiable testbed.

    Attributes:
        rho_B: The background density.
        c_s: The background sound speed.
        gamma: The adiabatic index.
        eps: The perturbation amplitude of the density eigenmode.
        L: The box length.
        t_end: The integration end time.
        N: The number of cells.
    """
    rho_B: float = 1.0
    c_s: float = 2.0
    gamma: float = 5.0 / 3.0
    eps: float = 1.0e-6
    L: float = 1.0
    t_end: float = 1.5
    N: int = 64

    @property
    def P_B(self) -> float:
        """The background pressure implied by the sound speed and density."""
        return (self.c_s**2) * self.rho_B / self.gamma


class CheckpointSpec(NamedTuple):
    """A single solver configuration in the checkpoint sweep.

    Attributes:
        label: The human-readable label used in prints and plot legends.
        scheme: ``"riemann"`` (finite difference with a Riemann flux),
            ``"weno_z"`` (finite-difference WENO-Z flux splitting) or ``"vl2"``
            (finite volume).
        backend: The compute backend (native JAX or Pallas).
        cfl: The CFL number.
    """
    label: str
    scheme: str
    backend: int = NATIVE_JAX
    cfl: float = 0.4


# All schemes share the CFL number 0.4 and with it the number of steps and the
# recomputation curve. The Riemann-flux scheme is measured a second time at the
# CFL number of its preset, 1.0, where the same end time takes 0.4 times the steps.
ALL_CONFIGURATIONS = (
    CheckpointSpec("FD Riemann (JAX)", "riemann", NATIVE_JAX),
    CheckpointSpec("FD Riemann (Pallas)", "riemann", PALLAS),
    CheckpointSpec("FD WENO-Z (JAX)", "weno_z", NATIVE_JAX),
    CheckpointSpec("FD WENO-Z (Pallas)", "weno_z", PALLAS),
    CheckpointSpec("FV VL2 (JAX)", "vl2", NATIVE_JAX),
    CheckpointSpec("FV VL2 (Pallas)", "vl2", PALLAS),
    CheckpointSpec("FD Riemann, CFL 1 (JAX)", "riemann", NATIVE_JAX, 1.0),
    CheckpointSpec("FD Riemann, CFL 1 (Pallas)", "riemann", PALLAS, 1.0),
)
#: The curves of the figure of the paper; ``--draw`` selects others.
DEFAULT_DRAWN = ("FD Riemann (JAX)", "FD Riemann (Pallas)", "FV VL2 (JAX)", "FV VL2 (Pallas)")
#: The legend entries (the labels above are the keys of the stored results).
LEGEND_NAMES = {
    "FD Riemann (JAX)": "FD (JAX)",
    "FD Riemann (Pallas)": "FD (Pallas)",
    "FD Riemann, CFL 1 (JAX)": "FD, $C_\\mathrm{CFL} = 1$ (JAX)",
    "FD Riemann, CFL 1 (Pallas)": "FD, $C_\\mathrm{CFL} = 1$ (Pallas)",
    "FD WENO-Z (JAX)": "FD flux splitting (JAX)",
    "FD WENO-Z (Pallas)": "FD flux splitting (Pallas)",
}


def _base_config(problem: _Problem, spec: CheckpointSpec):
    """Build the simulation config and params for the linear-wave testbed.

    Args:
        problem: The linear acoustic eigenmode specification.
        spec: The solver configuration (scheme, backend and CFL number).

    Returns:
        A ``(config, params)`` tuple for the periodic 1D acoustic problem.
    """
    if spec.scheme == "vl2":
        solver_mode = FINITE_VOLUME
        solver_config = FVSolverConfig(time_integrator=VL2, riemann_solver=HLLC)
    elif spec.scheme == "weno_z":
        solver_mode = FINITE_DIFFERENCE
        solver_config = FDSolverConfig(weno_z=True)
    elif spec.scheme == "riemann":
        solver_mode = FINITE_DIFFERENCE
        solver_config = FD_RIEMANN_IDEAL_GAS
    else:
        raise ValueError(f"unknown scheme {spec.scheme!r}")

    config = SimulationConfig(
        solver_mode=solver_mode,
        geometry=CARTESIAN,
        progress_bar=False,
        boundary_handling=PERIODIC_ROLL,
        num_ghost_cells=0,
        mhd=False,
        dimensionality=1,
        box_size=problem.L,
        num_cells=problem.N,
        boundary_settings=BoundarySettings1D(
            left_boundary=PERIODIC_BOUNDARY,
            right_boundary=PERIODIC_BOUNDARY,
        ),
        return_snapshots=False,
        backend_config=BackendConfig(backend=spec.backend),
        solver_config=solver_config,
    )
    # In 1D the finite-difference and the VL2 time steps are both
    # C_cfl * dx / max(|v| + c_s), so solvers with one CFL number take the same
    # number of adaptive steps and share one recomputation curve.
    params = SimulationParams(
        C_cfl=spec.cfl,
        t_end=problem.t_end,
        gamma=problem.gamma,
        gravitational_constant=0.0,
    )
    return config, params


def _wave_ic(helper_data, problem: _Problem):
    """Return the initial density and velocity perturbations of the eigenmode.

    Args:
        helper_data: The helper data holding the geometric cell centers.
        problem: The linear acoustic eigenmode specification.

    Returns:
        A ``(rho_P0, v_P0)`` tuple of the density and velocity perturbations.
    """
    x = jnp.squeeze(helper_data.geometric_centers)
    k = 2.0 * jnp.pi * 2.0 / problem.L
    rho_P0 = problem.eps * jnp.sin(k * x)
    v_P0 = jnp.zeros_like(rho_P0)
    return rho_P0, v_P0


def _initial_state(rho_P0, v_P0, config, registered_variables, problem: _Problem):
    """Superimpose the perturbations on the uniform background state.

    The pressure perturbation follows the acoustic relation p' = c_s^2 rho'.

    Args:
        rho_P0: The initial density perturbation.
        v_P0: The initial velocity perturbation.
        config: The simulation configuration.
        registered_variables: The registered variables.
        problem: The linear acoustic eigenmode specification.

    Returns:
        The primitive initial state.
    """
    return construct_primitive_state(
        config,
        registered_variables,
        density=problem.rho_B + rho_P0,
        velocity_x=v_P0,
        gas_pressure=problem.P_B + (problem.c_s**2) * rho_P0,
    )


def _forward_and_cost(rho_P0, v_P0, config, params, problem: _Problem):
    """Integrate the wave forward and return the scalar cost ``J``.

    Args:
        rho_P0: The initial density perturbation.
        v_P0: The initial velocity perturbation.
        config: The simulation configuration.
        params: The simulation parameters.
        problem: The linear acoustic eigenmode specification.

    Returns:
        The scalar cost ``J = 0.5 * sum(rho_P^2 + v^2) * dV`` at ``t_end``.
    """
    registered_variables = get_registered_variables(config)
    dV = problem.L / problem.N
    initial_state = _initial_state(rho_P0, v_P0, config, registered_variables, problem)
    config_final = finalize_config(config, initial_state.shape)
    final = time_integration(initial_state, config_final, params, registered_variables)

    final_rho_P = final[registered_variables.density_index] - problem.rho_B
    final_v = final[registered_variables.velocity_index]
    return 0.5 * jnp.sum(final_rho_P**2 + final_v**2) * dV


def _time_call(function, arguments, repeats: int):
    """Mean wall time of ``function(*arguments)`` after one warm-up call.

    A call slower than ``SLOW_CALL_SECONDS`` is timed once instead of
    ``repeats`` times.

    Args:
        function: The compiled function.
        arguments: The tuple of its arguments.
        repeats: The number of timed calls.

    Returns:
        A ``(mean_runtime_s, result)`` tuple with the result of the last call.
    """
    start_time = timer()
    result = jax.block_until_ready(function(*arguments))
    warm_up = timer() - start_time
    times = []
    for _ in range(1 if warm_up > SLOW_CALL_SECONDS else repeats):
        start_time = timer()
        result = jax.block_until_ready(function(*arguments))
        times.append(timer() - start_time)
    return float(np.mean(times)), result


# -----------------------------------------------------------------------------
# Single forward run: the actual number of timesteps N and the forward runtime.
# -----------------------------------------------------------------------------
def _measure_forward(spec: CheckpointSpec, problem: _Problem, repeats: int):
    """Run the forward integration, return its step count and runtime.

    Args:
        spec: The solver configuration.
        problem: The linear acoustic eigenmode specification.
        repeats: The number of timed forward runs to average over.

    Returns:
        A ``(num_iterations, mean_runtime_s)`` tuple of the plain
        (non-differentiated, FORWARDS-mode) forward run.
    """
    jax.clear_caches()
    config, params = _base_config(problem, spec)
    config = config._replace(
        differentiation_mode=FORWARDS,
        return_snapshots=True,
        num_snapshots=1,
    )
    helper_data = get_helper_data(config)
    registered_variables = get_registered_variables(config)
    rho_P0, v_P0 = _wave_ic(helper_data, problem)
    initial_state = _initial_state(rho_P0, v_P0, config, registered_variables, problem)
    config = finalize_config(config, initial_state.shape)

    forward = jax.jit(lambda state: time_integration(state, config, params, registered_variables))
    num_iterations = int(forward(initial_state).num_iterations)
    runtime, _ = _time_call(forward, (initial_state,), repeats)
    return num_iterations, runtime


# -----------------------------------------------------------------------------
# Per-(config, c) gradient measurement.
# -----------------------------------------------------------------------------
def _measure_grad(spec: CheckpointSpec, problem: _Problem, num_checkpoints: int, repeats: int):
    """Measure the compiled memory and runtime of one gradient pass.

    Args:
        spec: The solver configuration.
        problem: The linear acoustic eigenmode specification.
        num_checkpoints: The number of binomial checkpoints for the backward
            pass.
        repeats: The number of timed gradient evaluations to average over.

    Returns:
        A ``(memory_MB, mean_runtime_s, compile_s, gradient_norm)`` tuple for
        the gradient pass; the norm is that of the gradient with respect to the
        density perturbation (a finite value shows that the pass is usable).
    """
    # Clear the caches so that every configuration is compiled and measured
    # independently of the previous ones.
    jax.clear_caches()
    config, params = _base_config(problem, spec)
    config = config._replace(
        differentiation_mode=BACKWARDS,
        num_checkpoints=num_checkpoints,
    )
    helper_data = get_helper_data(config)
    rho_P0, v_P0 = _wave_ic(helper_data, problem)

    def cost(rho_P0_in, v_P0_in):
        return _forward_and_cost(rho_P0_in, v_P0_in, config, params, problem)

    grad_fn = jax.jit(jax.grad(cost, argnums=(0, 1)))

    # Compile first and read the compiled memory footprint before timing, so the
    # reported memory reflects the same executable that the timed runs use.
    start_time = timer()
    compiled = grad_fn.lower(rho_P0, v_P0).compile()
    compile_time = timer() - start_time
    stats = compiled.memory_analysis()
    if stats is not None:
        total_bytes = (
            stats.temp_size_in_bytes
            + stats.argument_size_in_bytes
            + stats.output_size_in_bytes
            - stats.alias_size_in_bytes
        )
    else:
        total_bytes = 0
    memory_MB = total_bytes / (1024**2)

    runtime, gradient = _time_call(compiled, (rho_P0, v_P0), repeats)
    return memory_MB, runtime, compile_time, float(jnp.linalg.norm(gradient[0]))


# -----------------------------------------------------------------------------
# Sweep + plotting.
# -----------------------------------------------------------------------------
def run_sweep(
    checkpoint_counts,
    problem: _Problem = _Problem(),
    configurations=ALL_CONFIGURATIONS,
    repeats: int = 3,
    store=None,
) -> dict:
    """Sweep the checkpoint count for every configuration and collect results.

    Args:
        checkpoint_counts: The checkpoint counts ``c`` to sweep over.
        problem: The linear acoustic eigenmode specification.
        configurations: The solver configurations to benchmark.
        repeats: The number of timed evaluations to average over.
        store: Called with the results after every configuration (a sweep takes
            long, so partial results are kept).

    Returns:
        A dict mapping each configuration label to its recorded forward step
        count, forward runtime, checkpoint counts, gradient runtimes and
        memory footprints.
    """
    results = {}
    for spec in configurations:
        print(f"\n=== {spec.label} (scheme={spec.scheme}, backend={spec.backend}, C_cfl={spec.cfl}) ===", flush=True)
        N_iters, forward_runtime = _measure_forward(spec, problem, repeats)
        print(f"[{spec.label}] forward N = {N_iters} timesteps, forward runtime = {forward_runtime:.4f}s", flush=True)
        runtime_list, memory_list, compile_list, norm_list = [], [], [], []
        for c in checkpoint_counts:
            memory, runtime, compile_time, gradient_norm = _measure_grad(spec, problem, int(c), repeats)
            print(
                f"[{spec.label}] c={int(c):3d}: memory={memory:8.2f} MB, runtime={runtime:6.3f}s, "
                f"compilation={compile_time:6.1f}s, |dJ/drho|={gradient_norm:.6e}",
                flush=True,
            )
            runtime_list.append(runtime)
            memory_list.append(memory)
            compile_list.append(compile_time)
            norm_list.append(gradient_norm)
        results[spec.label] = dict(
            N_iters=N_iters,
            forward_runtime_s=forward_runtime,
            checkpoints=list(map(int, checkpoint_counts)),
            runtime_s=runtime_list,
            memory_MB=memory_list,
            compile_s=compile_list,
            gradient_norm=norm_list,
            scheme=spec.scheme,
            cfl=spec.cfl,
            precision=PRECISION,
            amplitude=problem.eps,
        )
        if store is not None:
            store(results)
    return results


def _curve_style(label):
    """The colours of the schemes in all figures of the paper: the Pallas runs
    as filled markers on solid lines on top of the native-JAX runs, which are
    the dashed, hollow variant, so that both stay visible where they overlap.
    """
    if label.startswith("FD Riemann"):
        color, marker = RIEMANN_COLOR, "o"
    elif label.startswith("FD"):
        color, marker = FD_COLOR, "^"
    else:
        color, marker = FV_COLOR, "s"
    if "CFL 1" in label:
        marker = "D"
    if "Pallas" in label:
        return dict(color=color, linestyle="-", marker=marker, zorder=3)
    return dict(marker=marker, markersize=7, zorder=2, **variant_style(color))


def plot_results(results, figure_path, drawn=DEFAULT_DRAWN):
    """Plot runtime, recomputation cost and memory versus checkpoint count.

    Args:
        results: The per-configuration results dict from :func:`run_sweep`.
        figure_path: The path to write the resulting SVG figure to.
        drawn: The labels of the configurations to draw.
    """
    use_paper_style()
    fig, axs = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 3.0), layout="constrained")
    ax_rt, ax_recomp, ax_mem = axs
    results = {label: results[label] for label in drawn if label in results}

    # -------------------------------------------------------------
    # ============== ↓ Measured runtime and memory ↓ ==============
    # -------------------------------------------------------------

    c_max_global = 0
    for label, data in results.items():
        checkpoint_array = np.array(data["checkpoints"])
        c_max_global = max(c_max_global, int(checkpoint_array.max()))
        style = _curve_style(label)
        name = LEGEND_NAMES.get(label, label)
        ax_rt.plot(checkpoint_array, data["runtime_s"], label=name, **style)
        ax_mem.plot(checkpoint_array, data["memory_MB"], label=name, **style)

    # -------------------------------------------------------------
    # ============== ↑ Measured runtime and memory ↑ ==============
    # -------------------------------------------------------------

    # -------------------------------------------------------------
    # =========== ↓ Theoretical recomputation curve ↓ =============
    # -------------------------------------------------------------

    # One recomputation curve per distinct forward length N (the solvers
    # normally share one; a differing N gets its own, labelled curve).
    N_values = sorted({data["N_iters"] for data in results.values()}, reverse=True)
    c_grid = np.arange(1, c_max_global + 1)
    for N, linestyle in zip(N_values, ("-", "--", ":", "-.")):
        recomp = np.array([recomputations(int(c), N) for c in c_grid])
        ax_recomp.plot(
            c_grid,
            recomp,
            color=REFERENCE_COLOR,
            marker="o",
            markersize=2,
            linewidth=1.0,
            linestyle=linestyle,
            label="minimal recomputations" + (f", $N = {N}$" if len(N_values) > 1 else ""),
        )

    # Mark where the repetition number drops to r <= 3 and r <= 2, the regimes
    # where binomial checkpointing becomes cheap.
    N = N_values[0]
    c_r3 = _repetition_threshold(N, 3, c_max_global)
    c_r2 = _repetition_threshold(N, 2, c_max_global)
    # With several forward lengths the thresholds are those of the longest one.
    of_length = f"$N = {N}$, " if len(N_values) > 1 else ""
    if c_r3 is not None:
        ax_recomp.axvline(
            c_r3,
            color=GUIDE_COLOR,
            linestyle=":",
            linewidth=1.0,
            label=f"repetition number $r \\leq 3$ ({of_length}$c \\geq {c_r3}$)",
        )
    if c_r2 is not None:
        ax_recomp.axvline(
            c_r2,
            color=GUIDE_COLOR,
            linestyle="-.",
            linewidth=1.0,
            label=f"repetition number $r \\leq 2$ ({of_length}$c \\geq {c_r2}$)",
        )

    # -------------------------------------------------------------
    # =========== ↑ Theoretical recomputation curve ↑ =============
    # -------------------------------------------------------------

    # -------------------------------------------------------------
    # ================== ↓ Axis formatting ↓ ======================
    # -------------------------------------------------------------

    ax_rt.set_yscale("log")
    ax_rt.set_xlabel("number of checkpoints $c$")
    ax_rt.set_ylabel("gradient runtime (s)")
    ax_rt.set_title("backward-pass runtime")

    ax_recomp.set_yscale("log")
    ax_recomp.set_xlabel("number of checkpoints $c$")
    ax_recomp.set_ylabel("recomputed forward steps")
    ax_recomp.set_title(f"recomputations ($N = {', '.join(str(value) for value in N_values)}$)")

    ax_mem.set_xlabel("number of checkpoints $c$")
    ax_mem.set_ylabel("gradient memory (MB)")
    ax_mem.set_title("backward-pass memory")

    # Three columns fit the text width up to eight entries.
    number_of_entries = sum(len(axis.get_legend_handles_labels()[0]) for axis in (ax_rt, ax_recomp))
    figure_legend(fig, ncols=3 if number_of_entries <= 8 else 2)
    fig.savefig(figure_path)
    fig.savefig(os.path.splitext(figure_path)[0] + ".png", dpi=200)
    plt.close(fig)
    print(f"\nSaved {figure_path}")

    # -------------------------------------------------------------
    # ================== ↑ Axis formatting ↑ ======================
    # -------------------------------------------------------------


def _flatten_for_npz(results):
    """Flatten the nested results dict into ``label_key`` arrays for ``savez``."""
    flat = {}
    for label, data in results.items():
        for k, v in data.items():
            flat[f"{label}_{k}"] = np.array(v)
    return flat


def _print_backend_ratios(results):
    """Print the Pallas-over-JAX ratios of runtime and memory per solver.

    Args:
        results: The per-configuration results dict from :func:`run_sweep`.
    """
    for solver_prefix in ("FD Riemann", "FD Riemann, CFL 1", "FD WENO-Z", "FV VL2"):
        jax_label, pallas_label = f"{solver_prefix} (JAX)", f"{solver_prefix} (Pallas)"
        if jax_label not in results or pallas_label not in results:
            continue
        runtime_ratio = np.array(results[jax_label]["runtime_s"]) / np.array(results[pallas_label]["runtime_s"])
        memory_ratio = np.array(results[jax_label]["memory_MB"]) / np.array(results[pallas_label]["memory_MB"])
        forward_ratio = results[jax_label]["forward_runtime_s"] / results[pallas_label]["forward_runtime_s"]
        print(
            f"{solver_prefix}: JAX / Pallas gradient runtime {runtime_ratio.min():.2f} - {runtime_ratio.max():.2f}, "
            f"memory {memory_ratio.min():.2f} - {memory_ratio.max():.2f}, forward runtime {forward_ratio:.2f}"
        )
    for label, data in results.items():
        gradient_over_forward = np.array(data["runtime_s"]) / data["forward_runtime_s"]
        print(
            f"{label}: gradient / forward runtime {gradient_over_forward.min():.1f} - "
            f"{gradient_over_forward.max():.1f}"
        )


def run_checkpoint_scaling(
    checkpoint_counts=DEFAULT_CHECKPOINT_COUNTS,
    plot_only=False,
    configurations=ALL_CONFIGURATIONS,
    amplitude=None,
    output_directory=_HERE,
    tag="",
    drawn=DEFAULT_DRAWN,
    repeats=3,
    figure_name=None,
):
    """Run the checkpoint sweep, plot the results and save the raw data.

    Args:
        checkpoint_counts: The checkpoint counts ``c`` to sweep over.
        plot_only: Redraw the figure from the saved JSON instead of measuring.
        configurations: The solver configurations to measure.
        amplitude: The perturbation amplitude (default: by precision).
        output_directory: Holds ``data/astronomix`` and ``figures``.
        tag: Appended to the names of the stored files.
        drawn: The labels of the configurations to draw.
        repeats: The number of timed evaluations to average over.
        figure_name: The name of the figure file without its extension
            (default: ``checkpoint_scaling`` and the tag).
    """
    data_directory = os.path.join(output_directory, "data", "astronomix")
    figure_directory = os.path.join(output_directory, "figures")
    os.makedirs(data_directory, exist_ok=True)
    os.makedirs(figure_directory, exist_ok=True)
    stem = "checkpoint_scaling" + tag
    results_json = os.path.join(data_directory, stem + ".json")

    def store(results):
        with open(results_json, "w") as results_file:
            json.dump(results, results_file, indent=1)

    if plot_only:
        with open(results_json) as results_file:
            results = json.load(results_file)
    else:
        problem = _Problem(eps=DEFAULT_AMPLITUDE[PRECISION] if amplitude is None else amplitude)
        results = run_sweep(checkpoint_counts, problem=problem, configurations=configurations, repeats=repeats, store=store)
        np.savez(os.path.join(data_directory, stem + ".npz"), **_flatten_for_npz(results))
    _print_backend_ratios(results)
    plot_results(results, os.path.join(figure_directory, (figure_name or stem) + ".svg"), drawn=drawn)


if __name__ == "__main__":
    labels = [spec.label for spec in ALL_CONFIGURATIONS]
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoints", type=int, nargs="+", default=list(DEFAULT_CHECKPOINT_COUNTS))
    parser.add_argument("--plot-only", action="store_true", help="redraw the figure from the saved JSON")
    parser.add_argument("--precision", choices=("float64", "float32"), default="float64")
    parser.add_argument("--amplitude", type=float, default=None, help="perturbation amplitude (default: by precision)")
    parser.add_argument("--configurations", nargs="+", choices=labels, default=labels, metavar="LABEL",
                        help="the configurations to measure (default: all); labels: " + "; ".join(labels))
    parser.add_argument("--draw", nargs="+", default=list(DEFAULT_DRAWN), metavar="LABEL",
                        help="the configurations to draw")
    parser.add_argument("--output-directory", default=_HERE, help="holds data/astronomix and figures")
    parser.add_argument("--tag", default="", help="appended to the names of the stored files")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--figure-name", default=None, help="name of the figure file without its extension")
    args = parser.parse_args()
    run_checkpoint_scaling(
        tuple(args.checkpoints),
        plot_only=args.plot_only,
        configurations=tuple(spec for spec in ALL_CONFIGURATIONS if spec.label in args.configurations),
        amplitude=args.amplitude,
        output_directory=args.output_directory,
        tag=args.tag,
        drawn=tuple(args.draw),
        repeats=args.repeats,
        figure_name=args.figure_name,
    )
