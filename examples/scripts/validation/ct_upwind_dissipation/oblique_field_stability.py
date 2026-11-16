"""
Stability of a uniform magnetic field oblique to the grid: the linear
stability of the constrained transport of HOW-MHD (with and without the upwind
dissipation of the edge EMFs, ``FDSolverConfig.ct_upwind_dissipation``), of
R5-FD and of VL2-FV.

A uniform isothermal state (rho = 1, |B| = 1 along ``--direction``, sound
speed sqrt(beta / 2)) with a random velocity of rms ``--noise`` is an exact
equilibrium whose perturbations are all neutral (no parametric decay without
a finite-amplitude pump), so any growth is a property of the discretisation.
The run prints, per chunk, max |v . b|, max |v_perp|, max |rho - 1| and
max |B - B0|, and at the end the e-folding rate of max |v . b| over the second
half and the dominant in-plane wavevectors of the perturbation; the history
goes to ``data/oblique_<label>.npz``.

Schemes (``--scheme``), each at its standard CFL number:

    how-mhd          WENO-Z flux splitting with the constrained transport of
                     Seo & Ryu (2023), as published (``FD_PAPER`` without the
                     upwind EMF term), C_cfl = 0.75
    how-mhd-upwind   the same with the upwind EMF term (``FD_PAPER``; strength
                     ``--ct-upwind``, 0.03 by default), C_cfl = 0.75
    r5-fd            ``FD_RIEMANN_ISOTHERMAL`` (HLLEM-T Riemann flux, flux-form
                     constrained transport, SSPRK(3,3)), C_cfl = 1.0
    vl2-fv           ``ATHENAPK_VL2`` (VL2, HLLD, GLM), C_cfl = 0.3; the
                     isothermal gas is emulated with gamma = 1.0001

A run stops when max |rho - 1| exceeds 0.9 (the perturbation is then no longer
linear). ``--positivity-preserving`` adds the positivity-preserving WENO to
the HOW-MHD runs: the seed then decays for longer before the same modes grow
(the first table of the README was measured with it). ``--plot`` draws
``figures/oblique_field_growth.svg`` from the cached histories of HOW-MHD,
R5-FD and VL2-FV for the directions (1, 1) and (2, 1) and prints their growth
rates.

    python oblique_field_stability.py --direction 1,1 --N 256 --chunks 100                  # HOW-MHD
    python oblique_field_stability.py --direction 1,1 --N 256 --chunks 100 --ct-upwind      # with the upwind EMFs
    python oblique_field_stability.py --direction 1,1 --N 256 --chunks 100 --scheme r5-fd
    python oblique_field_stability.py --plot
"""

# ==== GPU selection ====
import os
import sys
if not os.environ.get("CUDA_VISIBLE_DEVICES") and "--plot" not in sys.argv:
    from autocvd import autocvd
    autocvd(num_gpus=1)
# ruff: noqa: E402
# =======================

# general
import argparse
from pathlib import Path

# jax
import jax

# The growth rates are measured from perturbations of 1e-6 on a unit field,
# which float32 resolves only to a few units in the last place.
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

# numerics
import numpy as np

# plotting
import matplotlib.pyplot as plt

# astronomix constants
from astronomix.option_classes.presets import (
    ATHENAPK_VL2,
    FD_PAPER,
    FD_RIEMANN_ISOTHERMAL,
)
from astronomix.option_classes.simulation_config import (
    FINITE_DIFFERENCE,
    FINITE_VOLUME,
    IDEAL_GAS,
    ISOTHERMAL,
    PERIODIC_BOUNDARY,
)
from astronomix.plotting_helpers.paper_style import (
    SINGLE_PANEL_WIDTH,
    TEXT_WIDTH,
    TWO_COLUMN,
)

# astronomix containers
from astronomix.option_classes.simulation_config import (
    BoundarySettings,
    BoundarySettings1D,
    SimulationConfig,
    StaticFloatVector,
    StaticIntVector,
)
from astronomix.option_classes.simulation_params import SimulationParams

# astronomix functions
from astronomix.initial_condition_generation.construct_primitive_state import (
    construct_primitive_state,
)
from astronomix.option_classes.simulation_config import finalize_config
from astronomix.plotting_helpers.paper_style import (
    figure_legend,
    layout_path,
    use_paper_style,
)
from astronomix.time_stepping.time_integration import time_integration
from astronomix.variable_registry.registered_variables import get_registered_variables

DATA_DIR = Path(__file__).resolve().parent / "data"
FIG_DIR = Path(__file__).resolve().parent / "figures"

#: Cells of the periodic slab along z (the perturbation is three-dimensional
#: but the field lies in or near the x-y plane).
SLAB_CELLS = 8

#: The CFL number of each scheme.
SCHEME_CFL = {"how-mhd": 0.75, "how-mhd-upwind": 0.75, "r5-fd": 1.0, "vl2-fv": 0.3}

#: The adiabatic index with which VL2-FV emulates the isothermal gas.
NEARLY_ISOTHERMAL_GAMMA = 1.0001

#: The curves of the figure: (scheme, legend label, color).
FIGURE_SCHEMES = (
    ("how-mhd", "HOW-MHD", "tab:blue"),
    ("r5-fd", "R5-FD", "tab:red"),
    ("vl2-fv", "VL2-FV", "tab:orange"),
)

#: The field directions of the figure, one panel each.
FIGURE_DIRECTIONS = ("1,1", "2,1")


def parse_arguments():
    """Parse the command line (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scheme", choices=tuple(SCHEME_CFL), default="how-mhd")
    parser.add_argument("--direction", type=str, default="1,1", help="field direction bx,by[,bz]")
    parser.add_argument("--beta", type=float, default=1e-4, help="plasma beta 2 c_s^2 / B^2")
    parser.add_argument("--N", type=int, default=256, help="cells along x and y")
    parser.add_argument("--alfven-times", type=float, default=5.0, help="run time in box Alfven crossing times")
    parser.add_argument("--chunks", type=int, default=20)
    parser.add_argument("--noise", type=float, default=1e-6, help="rms of the random seed velocity")
    parser.add_argument("--cfl", type=float, default=None, help="C_cfl; by default that of the scheme")
    parser.add_argument("--ct-upwind", type=float, nargs="?", const=0.03, default=0.0,
                        help="HOW-MHD with FDSolverConfig.ct_upwind_dissipation at strength kappa "
                             "(ct_upwind_strength; the bare flag is the default 0.03, 0 = off)")
    parser.add_argument("--positivity-preserving", action="store_true",
                        help="HOW-MHD with the positivity-preserving WENO")
    parser.add_argument("--plot", action="store_true", help="draw the figure from the cached histories")
    args = parser.parse_args()
    if args.scheme == "how-mhd" and args.ct_upwind > 0.0:
        args.scheme = "how-mhd-upwind"
    if args.scheme == "how-mhd-upwind" and args.ct_upwind == 0.0:
        args.ct_upwind = 0.03
    if args.cfl is None:
        args.cfl = SCHEME_CFL[args.scheme]
    return args


def run_label(scheme, direction, beta, num_cells, ct_upwind=0.0, positivity_preserving=False):
    """The name of a run in the printed lines and in its history file."""
    label = f"{scheme}_d{direction.replace(',', '')}_beta{beta:g}_N{num_cells}"
    if scheme == "how-mhd-upwind":
        label += f"_ct{ct_upwind:g}"
    if positivity_preserving:
        label += "_pp"
    return label


def scheme_settings(args):
    """
    The solver settings of the requested scheme.

    Args:
        args: The parsed command-line arguments.

    Returns:
        The ``SimulationConfig`` fields ``solver_mode``, ``solver_config`` and
        ``equation_of_state`` as a dictionary.
    """
    if args.scheme == "vl2-fv":
        return dict(solver_mode=FINITE_VOLUME, solver_config=ATHENAPK_VL2, equation_of_state=IDEAL_GAS)
    if args.scheme == "r5-fd":
        return dict(solver_mode=FINITE_DIFFERENCE, solver_config=FD_RIEMANN_ISOTHERMAL, equation_of_state=ISOTHERMAL)
    solver_config = FD_PAPER._replace(
        weno_positivity_preserving=args.positivity_preserving,
        ct_upwind_dissipation=args.scheme == "how-mhd-upwind",
        ct_upwind_strength=args.ct_upwind if args.scheme == "how-mhd-upwind" else FD_PAPER.ct_upwind_strength,
    )
    return dict(solver_mode=FINITE_DIFFERENCE, solver_config=solver_config, equation_of_state=ISOTHERMAL)


def build_case(args, field_direction):
    """
    The configuration, parameters, registered variables and the perturbed
    uniform state.

    Args:
        args: The parsed command-line arguments.
        field_direction: The unit vector of the background field.

    Returns:
        (config, params, registered_variables, state)
    """
    grid_spacing = 1.0 / args.N
    periodic = BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY)
    config = SimulationConfig(
        mhd=True,
        dimensionality=3,
        num_cells=StaticIntVector(args.N, args.N, SLAB_CELLS),
        box_size=StaticFloatVector(1.0, 1.0, SLAB_CELLS * grid_spacing),
        boundary_settings=BoundarySettings(periodic, periodic, periodic),
        progress_bar=False,
        **scheme_settings(args),
    )
    sound_speed = float(np.sqrt(0.5 * args.beta))
    params = SimulationParams(
        C_cfl=args.cfl,
        minimum_density=1e-10,
        minimum_pressure=1e-12,
        isothermal_sound_speed=sound_speed,
        gamma=NEARLY_ISOTHERMAL_GAMMA,
    )
    registered_variables = get_registered_variables(config)
    shape = (args.N, args.N, SLAB_CELLS)
    keys = jax.random.split(jax.random.key(11), 3)
    velocity = [args.noise * jax.random.normal(key, shape) for key in keys]
    field = [jnp.full(shape, float(component)) for component in field_direction]
    fields = dict(
        density=jnp.ones(shape),
        velocity_x=velocity[0],
        velocity_y=velocity[1],
        velocity_z=velocity[2],
        magnetic_field_x=field[0],
        magnetic_field_y=field[1],
        magnetic_field_z=field[2],
    )
    if config.solver_mode == FINITE_DIFFERENCE:
        fields.update(
            interface_magnetic_field_x=field[0],
            interface_magnetic_field_y=field[1],
            interface_magnetic_field_z=field[2],
        )
    else:
        # The sound speed sqrt(gamma p / rho) of the nearly isothermal gas is
        # that of the isothermal runs.
        fields.update(gas_pressure=jnp.full(shape, sound_speed ** 2 / NEARLY_ISOTHERMAL_GAMMA))
    state = construct_primitive_state(config=config, registered_variables=registered_variables, **fields)
    config = finalize_config(config, state.shape)
    return config, params, registered_variables, state


def growth_rate(times, amplitudes):
    """
    The exponential rate of a history: the least-squares slope of
    log(amplitude). A history that grows by more than a factor 1e4 from its
    smallest amplitude is fitted between 30 times the smallest and one
    thirtieth of the largest amplitude, which excludes the decay of the seed
    and the saturation; any other history is fitted over its second half.

    Args:
        times: The sample times.
        amplitudes: The amplitude at the sample times.

    Returns:
        (rate, first time, last time) of the fit.
    """
    start = int(np.argmin(amplitudes))
    stop = start + int(np.argmax(amplitudes[start:]))
    selected = np.arange(len(times) // 2, len(times))
    if amplitudes[stop] > 1e4 * amplitudes[start]:
        window = np.arange(start, stop + 1)
        above_seed = amplitudes[window] > 30.0 * amplitudes[start]
        below_saturation = amplitudes[window] < amplitudes[stop] / 30.0
        selected = window[above_seed & below_saturation]
    rate = np.polyfit(times[selected], np.log(amplitudes[selected]), 1)[0]
    return rate, times[selected[0]], times[selected[-1]]


def plot_growth(args):
    """
    Draw max |v . b| over time for HOW-MHD, R5-FD and VL2-FV, one panel per
    field direction, from the cached histories, and print the growth rates.

    Args:
        args: The parsed command-line arguments (``N`` and ``beta`` select the runs).
    """
    use_paper_style()
    stacked = TWO_COLUMN
    figure, axes = plt.subplots(
        2 if stacked else 1,
        1 if stacked else 2,
        figsize=(SINGLE_PANEL_WIDTH, 4.6) if stacked else (TEXT_WIDTH, 2.7),
        layout="constrained",
        sharex=True,
        sharey=True,
    )
    for axis, direction in zip(axes, FIGURE_DIRECTIONS):
        for scheme, label, color in FIGURE_SCHEMES:
            name = run_label(scheme, direction, args.beta, args.N)
            history = np.load(DATA_DIR / f"oblique_{name}.npz")
            times, amplitudes = history["times"], history["history"][:, 0]
            axis.semilogy(times, amplitudes, color=color, label=label)
            if times[-1] < args.alfven_times - 1e-9:
                # The run stopped at a density perturbation of order one.
                axis.plot(times[-1], amplitudes[-1], marker="x", markersize=4, color=color)
            rate, first, last = growth_rate(times, amplitudes)
            print(f"[{name}] max|v.b| {amplitudes[0]:.2e} -> {amplitudes[-1]:.2e} (largest {amplitudes.max():.2e}), "
                  f"rate {rate:+.2f} per Alfven time (fit over t = {first:.2f} to {last:.2f}), "
                  f"run until t = {times[-1]:.2f}")
        axis.text(0.04, 0.93, f"field along ({direction.replace(',', ', ')})", transform=axis.transAxes, va="top")
        axis.set_xlim(0.0, args.alfven_times)
    for axis in axes if stacked else axes[:1]:
        axis.set_ylabel(r"$\max\,|\mathbf{v}\cdot\mathbf{b}|$")
    for axis in axes[-1:] if stacked else axes:
        axis.set_xlabel(r"$t\,/\,t_\mathrm{A}$")
    figure_legend(figure)
    FIG_DIR.mkdir(exist_ok=True)
    output = layout_path(FIG_DIR / "oblique_field_growth.svg")
    figure.savefig(output)
    figure.savefig(output.with_suffix(".png"))
    plt.close(figure)
    print(f"saved {output}")


def main():
    """Run one case and report the growth of the perturbation."""
    args = parse_arguments()
    if args.plot:
        plot_growth(args)
        return
    components = [float(value) for value in args.direction.split(",")]
    field_direction = np.asarray((components + [0.0, 0.0])[:3])
    field_direction = field_direction / np.linalg.norm(field_direction)
    config, params, registered_variables, state = build_case(args, field_direction)
    background_field = jnp.asarray(field_direction)[:, None, None, None]

    @jax.jit
    def perturbation_measures(state):
        density = state[registered_variables.density_index]
        velocity = jnp.stack([
            state[registered_variables.velocity_index.x],
            state[registered_variables.velocity_index.y],
            state[registered_variables.velocity_index.z],
        ])
        field = jnp.stack([
            state[registered_variables.magnetic_index.x],
            state[registered_variables.magnetic_index.y],
            state[registered_variables.magnetic_index.z],
        ])
        field_unit = field / jnp.maximum(jnp.sqrt(jnp.sum(field ** 2, axis=0)), 1e-30)
        field_aligned_velocity = jnp.sum(velocity * field_unit, axis=0)
        perpendicular_speed = jnp.sqrt(jnp.maximum(jnp.sum(velocity ** 2, axis=0) - field_aligned_velocity ** 2, 0.0))
        return jnp.stack([
            jnp.max(jnp.abs(field_aligned_velocity)),
            jnp.max(perpendicular_speed),
            jnp.max(jnp.abs(density - 1.0)),
            jnp.max(jnp.sqrt(jnp.sum((field - background_field) ** 2, axis=0))),
        ])

    label = run_label(args.scheme, args.direction, args.beta, args.N, args.ct_upwind, args.positivity_preserving)
    times, history = [0.0], [np.asarray(perturbation_measures(state))]
    for chunk in range(args.chunks):
        start = args.alfven_times * chunk / args.chunks
        end = args.alfven_times * (chunk + 1) / args.chunks
        state = time_integration(state, config, params._replace(t_start=start, t_end=end), registered_variables)
        measures = np.asarray(perturbation_measures(state))
        times.append(end)
        history.append(measures)
        print(
            f"[{label}] t={end:.2f} max|v.b|={measures[0]:.3e} max|v_perp|={measures[1]:.3e} "
            f"max|rho-1|={measures[2]:.3e} max|B-B0|={measures[3]:.3e}",
            flush=True,
        )
        if not np.all(np.isfinite(measures)) or measures[2] > 0.9:
            break
    times, history = np.asarray(times), np.asarray(history)
    half = len(times) // 2
    rate = np.log(history[-1, 0] / history[half, 0]) / (times[-1] - times[half])
    print(f"[{label}] RESULT max|v.b| {history[0, 0]:.2e} -> {history[-1, 0]:.2e}, max|rho-1| {history[-1, 2]:.2e}, "
          f"e-folding rate over the second half {rate:+.2f} per Alfven time", flush=True)

    # The dominant in-plane wavevectors of the perpendicular velocity
    # (slab-averaged): a growing mode near the Nyquist wavenumber shows here.
    velocity = np.stack([
        np.asarray(state[registered_variables.velocity_index.x]).mean(axis=2),
        np.asarray(state[registered_variables.velocity_index.y]).mean(axis=2),
    ])
    perpendicular_direction = np.array([-field_direction[1], field_direction[0]])
    if np.linalg.norm(perpendicular_direction) < 1e-6:
        perpendicular_direction = np.array([1.0, 0.0])
    perpendicular_velocity = np.einsum("i...,i->...", velocity, perpendicular_direction / np.linalg.norm(perpendicular_direction))
    power = np.abs(np.fft.fft2(perpendicular_velocity)) ** 2
    wavenumbers = np.fft.fftfreq(args.N, d=1.0 / args.N).astype(int)
    peaks = [np.unravel_index(index, power.shape) for index in np.argsort(power.ravel())[::-1][:4]]
    print(f"[{label}] dominant (kx, ky) of v_perp: " + ", ".join(f"({wavenumbers[i]}, {wavenumbers[j]})" for i, j in peaks),
          flush=True)

    DATA_DIR.mkdir(exist_ok=True)
    np.savez(
        DATA_DIR / f"oblique_{label}.npz",
        times=times,
        history=history,
        names=np.asarray(["max_v_par", "max_v_perp", "max_drho", "max_dB"]),
        rate=rate,
    )


if __name__ == "__main__":
    main()
