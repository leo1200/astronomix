"""
Cost of a backward pass through the finite-difference schemes in 3D.

The checkpointing benchmark (``checkpoint_scaling.py``) uses a 1D linear
acoustic eigenmode. This script measures the corresponding 3D numbers quoted in
the paper: a sinusoidal density perturbation (amplitude 1e-3, two wavelengths
per axis) on a 64^3 periodic grid in single precision, evolved to t = 1.5 with
c_s = 2. (An amplitude of 1e-6 sits at the rounding level of single precision;
runtime and memory are the same, but the gradient is then not meaningful.) The
scheme is the finite-difference scheme with a Riemann flux
(``--scheme riemann``, the preset ``FD_RIEMANN_IDEAL_GAS``) or the WENO-Z
flux-splitting scheme it replaced (``--scheme weno_z``). It prints the forward
runtime on the native-JAX and on the Pallas backend and, for the Pallas backend
with 10 binomial checkpoints, the runtime and the compiled memory of the
gradient of J = 1/2 sum(rho_P^2 + |v|^2) dV with respect to the initial
perturbations. ``--pallas-adjoint`` differentiates the flux with its Pallas
adjoint kernels (``BackendConfig.pallas_adjoint``) instead of the transposed
native tangent, ``--double`` runs in double precision.

    sbatch --export=ALL,RUN_DIR=examples/scripts/scaling \\
        pytests/runners/gpu1.sh python backward_pass_3d.py
"""

# general
import argparse
import json
import sys
from timeit import default_timer as timer

# jax
import jax
import jax.numpy as jnp

# double precision before the first array (``--double``)
if "--double" in sys.argv:
    jax.config.update("jax_enable_x64", True)

# astronomix constants
from astronomix import (
    BACKWARDS,
    CARTESIAN,
    FINITE_DIFFERENCE,
    FORWARDS,
    NATIVE_JAX,
    PALLAS,
    PERIODIC_BOUNDARY,
)
from astronomix.option_classes.presets import FD_RIEMANN_IDEAL_GAS

# astronomix containers
from astronomix import (
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    FDSolverConfig,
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

BACKGROUND_DENSITY = 1.0
SOUND_SPEED = 2.0
GAMMA = 5.0 / 3.0
BOX_LENGTH = 1.0
END_TIME = 1.5
REPETITIONS = 3
#: A timed call that takes longer than this is measured once instead of ``REPETITIONS`` times.
SLOW_CALL_SECONDS = 30.0
SOLVER_CONFIGS = {"riemann": FD_RIEMANN_IDEAL_GAS, "weno_z": FDSolverConfig(weno_z=True)}


def configuration(arguments, backend, differentiation_mode, num_checkpoints=1):
    """The configuration and parameters of the 3D acoustic test."""
    periodic = BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY)
    config = SimulationConfig(
        solver_mode=FINITE_DIFFERENCE,
        solver_config=SOLVER_CONFIGS[arguments.scheme],
        geometry=CARTESIAN,
        dimensionality=3,
        box_size=BOX_LENGTH,
        num_cells=arguments.resolution,
        boundary_settings=BoundarySettings(x=periodic, y=periodic, z=periodic),
        backend_config=BackendConfig(backend=backend, pallas_adjoint=arguments.pallas_adjoint),
        differentiation_mode=differentiation_mode,
        num_checkpoints=num_checkpoints,
        # The stages of a step are recomputed in the backward pass instead of stored.
        rematerialize_stages=arguments.rematerialize_stages,
        progress_bar=False,
    )
    params = SimulationParams(C_cfl=arguments.cfl, t_end=arguments.end_time, gamma=GAMMA)
    return config, params


def initial_state(density_perturbation, velocity_perturbation, config, registered_variables, helper_data):
    """The primitive state of the perturbed uniform background."""
    background_pressure = SOUND_SPEED**2 * BACKGROUND_DENSITY / GAMMA
    return construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=BACKGROUND_DENSITY + density_perturbation,
        velocity_x=velocity_perturbation,
        velocity_y=jnp.zeros_like(velocity_perturbation),
        velocity_z=jnp.zeros_like(velocity_perturbation),
        gas_pressure=background_pressure + SOUND_SPEED**2 * density_perturbation,
    )


def perturbation(helper_data, amplitude):
    """The initial density perturbation (two wavelengths along every axis) and zero velocity."""
    centers = helper_data.geometric_centers
    wavenumber = 2.0 * jnp.pi * 2.0 / BOX_LENGTH
    density = amplitude * jnp.sin(wavenumber * (centers[..., 0] + centers[..., 1] + centers[..., 2]))
    return density, jnp.zeros_like(density)


def timed(function, arguments):
    """The mean runtime of a compiled call after one warm-up call, and the last result.

    A call slower than ``SLOW_CALL_SECONDS`` is timed once instead of
    ``REPETITIONS`` times.
    """
    start = timer()
    result = jax.block_until_ready(function(*arguments))
    warm_up = timer() - start
    times = []
    for _ in range(1 if warm_up > SLOW_CALL_SECONDS else REPETITIONS):
        start = timer()
        result = jax.block_until_ready(function(*arguments))
        times.append(timer() - start)
    return sum(times) / len(times), result


def main():
    """Measure the forward runtimes and the cost of the gradient."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scheme", choices=sorted(SOLVER_CONFIGS), default="riemann")
    parser.add_argument("--cfl", type=float, default=0.4, help="CFL number (the Riemann-flux preset runs at up to 1.0)")
    parser.add_argument("--resolution", type=int, default=64)
    parser.add_argument("--checkpoints", type=int, default=10)
    parser.add_argument("--end-time", type=float, default=END_TIME,
                        help="a shorter run for the larger grids (the cost per step is what is compared)")
    parser.add_argument("--amplitude", type=float, default=1.0e-3)
    parser.add_argument("--rematerialize-stages", action="store_true",
                        help="recompute the stages of a step in the backward pass instead of storing them")
    parser.add_argument("--pallas-adjoint", action="store_true",
                        help="differentiate the flux with its Pallas adjoint kernels")
    parser.add_argument("--double", action="store_true", help="double precision")
    parser.add_argument("--skip-gradient", action="store_true")
    parser.add_argument("--output", default=None, help="append the results as one JSON line to this file")
    arguments = parser.parse_args()
    num_cells = arguments.resolution
    record = dict(vars(arguments))
    print(f"scheme {arguments.scheme}, C_cfl {arguments.cfl}, {num_cells}^3, amplitude {arguments.amplitude}", flush=True)

    # -------------------------------------------------------------
    # =============== ↓ Forward runtime per backend ↓ =============
    # -------------------------------------------------------------
    for backend, name in ((NATIVE_JAX, "native JAX"), (PALLAS, "Pallas")):
        jax.clear_caches()
        config, params = configuration(arguments, backend, FORWARDS)
        # The snapshot result carries the number of steps.
        config = config._replace(return_snapshots=True, num_snapshots=1)
        registered_variables = get_registered_variables(config)
        helper_data = get_helper_data(config)
        density, velocity = perturbation(helper_data, arguments.amplitude)
        state = initial_state(density, velocity, config, registered_variables, helper_data)
        config = finalize_config(config, state.shape)
        forward = jax.jit(lambda state: time_integration(state, config, params, registered_variables))
        try:
            steps = int(forward(state).num_iterations)
        except ValueError:
            # the array form in float64 on a GPU compiles with XLA options that JAX refuses in a nested jit
            def forward(state):
                return time_integration(state, config, params, registered_variables)

            steps = int(forward(state).num_iterations)
        runtime, _ = timed(forward, (state,))
        record["steps"] = steps
        record[f"forward_s_{name.replace(' ', '_')}"] = runtime
        print(f"forward, {name}: {steps} steps, {runtime:.3f} s", flush=True)
    # -------------------------------------------------------------
    # =============== ↑ Forward runtime per backend ↑ =============
    # -------------------------------------------------------------

    # -------------------------------------------------------------
    # ================= ↓ Gradient (Pallas backend) ↓ =============
    # -------------------------------------------------------------
    if not arguments.skip_gradient:
        jax.clear_caches()
        config, params = configuration(arguments, PALLAS, BACKWARDS, arguments.checkpoints)
        registered_variables = get_registered_variables(config)
        helper_data = get_helper_data(config)
        density, velocity = perturbation(helper_data, arguments.amplitude)
        config = finalize_config(
            config,
            initial_state(density, velocity, config, registered_variables, helper_data).shape,
        )
        cell_volume = (BOX_LENGTH / num_cells) ** 3

        def cost(density_perturbation, velocity_perturbation):
            state = initial_state(density_perturbation, velocity_perturbation, config, registered_variables, helper_data)
            final_state = time_integration(state, config, params, registered_variables)
            final_density_perturbation = final_state[registered_variables.density_index] - BACKGROUND_DENSITY
            final_speed_squared = sum(
                final_state[index] ** 2
                for index in (
                    registered_variables.velocity_index.x,
                    registered_variables.velocity_index.y,
                    registered_variables.velocity_index.z,
                )
            )
            return 0.5 * jnp.sum(final_density_perturbation**2 + final_speed_squared) * cell_volume

        gradient = jax.jit(jax.grad(cost, argnums=(0, 1)))
        start = timer()
        compiled = gradient.lower(density, velocity).compile()
        compile_time = timer() - start
        memory = compiled.memory_analysis()
        total_bytes = (
            memory.temp_size_in_bytes
            + memory.argument_size_in_bytes
            + memory.output_size_in_bytes
            - memory.alias_size_in_bytes
        )
        print(f"gradient compiled in {compile_time:.1f} s, compiled memory {total_bytes / 1e9:.2f} GB", flush=True)
        runtime, result = timed(compiled, (density, velocity))
        gradient_norm = float(jnp.linalg.norm(result[0]))
        record.update(gradient_s=runtime, gradient_compile_s=compile_time, gradient_memory_GB=total_bytes / 1e9,
                      gradient_norm=gradient_norm)
        print(
            f"gradient, Pallas forward / {'Pallas adjoint' if arguments.pallas_adjoint else 'native tangent'}, "
            f"{arguments.checkpoints} checkpoints: "
            f"{runtime:.2f} s, compiled memory {total_bytes / 1e9:.2f} GB, |dJ/drho| = {gradient_norm:.6e}",
            flush=True,
        )
    # -------------------------------------------------------------
    # ================= ↑ Gradient (Pallas backend) ↑ =============
    # -------------------------------------------------------------

    if arguments.output is not None:
        with open(arguments.output, "a") as output_file:
            output_file.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
