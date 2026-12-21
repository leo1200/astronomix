"""
Time integration of the fluid equations.

This module wires together everything needed to advance a primitive state in
time: it prepares the helper data and sharding, optionally compiles for memory
analysis or runtime debugging, and then drives the per-step update through the
generic loop driver (fixed-step / adaptive while / checkpointed). The snapshot
machinery that records diagnostics along the way also lives here. For the
available options see the simulation configuration and the simulation parameters.
"""

# general
import gc
import warnings
from contextlib import nullcontext
from timeit import default_timer as timer

# typing
from typing import (
    Any,
    NamedTuple,
    Union,
)
from types import NoneType

# jax
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec
from jax.experimental import checkify

# numerics
import numpy as np

# astronomix constants
from astronomix.option_classes.simulation_config import (
    BACKWARDS,
    FINITE_DIFFERENCE,
    FINITE_VOLUME,
    FORWARDS,
    GHOST_CELLS,
    IDEAL_GAS,
    MAXIMUM_STEP_RETRIES,
    ON_DEVICE,
    PALLAS,
    PERIODIC_ROLL,
    POSITIVITY_HARD_FLOOR,
    LSRK4,
    RIEMANN_FLUX,
    STATE_TYPE,
    TO_DISK,
)

# astronomix containers
from astronomix.option_classes.simulation_config import (
    SimulationConfig,
    get_solver_config,
)
from astronomix.data_classes.simulation_helper_data import HelperData
from astronomix.variable_registry.registered_variables import RegisteredVariables
from astronomix.option_classes.simulation_params import SimulationParams
from astronomix.data_classes.simulation_snapshot_data import SnapshotData
from astronomix.data_classes.simulation_state_struct import StateStruct

# astronomix functions
from astronomix._finite_volume._evolve_state import _evolve_state_fv
from astronomix._finite_difference._evolve_state import _evolve_state_fd
from astronomix._finite_volume._timestep import (
    _cfl_time_step,
    _source_term_aware_time_step,
)
from astronomix._finite_difference._timestep import (
    _cfl_time_step_fd,
    _cfl_time_step_fd_hydro,
)
from astronomix._fluid_equations._passive_scalars import _fill_scalar_ghost_cells
from astronomix._modules._per_step_updates import (
    _apply_density_floor,
    per_step_updates,
)
from astronomix._modules._turbulence_driving import (
    advance_turbulence_driving,
    init_turbulence_driving,
    update_interval,
    velocity_dispersion,
)
from astronomix._modules._sink_particles._sink_particle_formation import _form_sink_particles
from astronomix._modules._sink_particles._sink_particle_helpers import (
    _empty_sink_particles,
    _pad_sink_particles,
)
from astronomix._modules._sink_particles._sink_particle_accretion import _accrete_gas
from astronomix._modules._sink_particles._sink_particle_dynamics import (
    _drift,
    _kick,
    _sink_acceleration,
    _sink_potential,
    _sink_time_step,
)
from astronomix._snapshotting._snapshot_diagnostics import (
    build_snapshot_store,
    record_snapshot,
)
from astronomix.time_stepping._utils import (
    _pad,
    _unpad,
)
from astronomix.data_classes.simulation_helper_data import (
    _helper_data_requirements,
    _unpad_helper_data,
    get_helper_data,
)
from astronomix._geometry.boundaries import _boundary_handler
from astronomix._pallas_helpers import pallas_mesh_context
from astronomix._finite_difference._interface_fluxes._riemann_flux_pallas import _riemann_flux_pallas_supported

# progress bar
from astronomix.time_stepping._progress_bar import (
    _reset_progress_log,
    _show_progress,
)

# generic time-integration loop driver
from astronomix.time_stepping._time_loop import (
    ADAPTIVE_CHECKPOINTED,
    ADAPTIVE_WHILE,
    FIXED_STEP,
    SnapshotSpec,
    integrate,
    times_close,
)


class LoopState(NamedTuple):
    """The physics evolving-state threaded through the generic time-loop driver.

    The driver (``astronomix.time_stepping._time_loop.integrate``) treats this
    as an opaque pytree; only the closures here unpack it.

    Attributes:
        primitive_state: The (padded) primitive fluid state being evolved.
        driving_state: The ``TurbulenceDrivingState`` of the turbulence driving
            (mode amplitudes, pattern number, key; a few kilobytes), or
            ``None`` without driving.
        sink_particles: The sink particles, or ``None`` when sink particles
            are off.
    """
    primitive_state: Any
    driving_state: Any = None
    sink_particles: Any = None


def _compiler_options(config: SimulationConfig, primitive_state, params: SimulationParams) -> Union[dict, NoneType]:
    """
    The XLA options of the compiled time integration: the multi-output fusion
    pass off for the finite-difference scheme with a Riemann flux in float64 on
    a GPU. With the pass, XLA (jaxlib 0.9.2) builds a four-output loop kernel of
    the flux sweep that reads out of bounds (CUDA_ERROR_ILLEGAL_ADDRESS, seen
    with open boundaries on (N, 1, 1) cells, N >= 416).

    One rule: the option is returned only where the flux runs in the array
    form (the kernels not selected for the stage's grid: the native backend,
    or a grid with ghost cells that no block tiles) and ``time_integration``
    is the outermost ``jax.jit`` (neither the state nor the parameters are
    tracers): JAX takes compiler options on the outermost ``jax.jit`` only.
    So every float64 GPU path runs: the forward at the top level, under the
    caller's ``jax.jit``, ``jax.grad`` and ``jax.jit(jax.grad)``. The pass
    stays on with the kernels (no flux sweep in XLA) and under a caller's
    transformation, where the array form's out-of-bounds read of the open
    (N, 1, 1) case is not worked around.

    ``primitive_state`` is the state array or a :class:`StateStruct` holding
    it with the sink particles; the sinks count only in the check for tracers.
    """
    gas_state = primitive_state.primitive_state if isinstance(primitive_state, StateStruct) else primitive_state
    riemann_flux = config.solver_mode == FINITE_DIFFERENCE and config.solver_config.scheme == RIEMANN_FLUX
    if not (riemann_flux and gas_state.dtype == jnp.float64 and jax.default_backend() == "gpu"):
        return None
    if any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree_util.tree_leaves((primitive_state, params))):
        return None
    stage_state = gas_state
    if config.boundary_handling != PERIODIC_ROLL:
        stage_state = jax.eval_shape(lambda state: _pad(state, config), gas_state)
    if _riemann_flux_pallas_supported(stage_state, config):
        return None
    return {"xla_disable_hlo_passes": "multi_output_fusion"}


def _raise_with_time_integration_hint(error: Exception, config: SimulationConfig):
    """Re-raise a time-integration failure after printing actionable hints.

    JAX surfaces two failure modes that a user can usually fix by tweaking the
    configuration, but its raw error messages give no hint on which knob to turn:

    - Running out of device memory (a ``RESOURCE_EXHAUSTED`` / out-of-memory
      runtime error). We suggest the lower-storage options for the active
      solver mode: the 2N-storage LSRK4 integrator and the fused Pallas kernels
      on the finite-difference path, plus donating the input state buffers.
    - The solver going unstable and producing NaNs (caught by ``checkify`` when
      ``runtime_debugging`` is on). We suggest the stability knobs: the
      positivity-preserving WENO (finite difference), the MINMOD limiter
      (finite volume), and a smaller CFL number.

    The original error is always re-raised so callers and tracebacks are
    unchanged; the hints are printed alongside it as a convenience.

    Args:
        error: The exception raised by the JIT'd time integration.
        config: The (finalized) simulation configuration, used to tailor the
            hints to the active solver mode, backend and integrator.

    Raises:
        Exception: Always re-raises ``error`` unchanged.
    """
    message = str(error).lower()
    is_out_of_memory = (
        "resource_exhausted" in message
        or "out of memory" in message
        or "out_of_memory" in message
    )
    is_nan = "nan" in message

    hints = []
    if is_out_of_memory:
        hints.append(
            "The time integration ran out of device memory. Options to lower "
            "the memory footprint:"
        )
        if config.solver_mode == FINITE_DIFFERENCE:
            if config.solver_config.time_integrator != LSRK4:
                hints.append(
                    "  - set config.solver_config.time_integrator = LSRK4, the 2N-storage "
                    "low-memory RK4 integrator (one fewer full-state buffer)."
                )
            if config.backend_config.backend != PALLAS:
                hints.append(
                    "  - set config.backend_config.backend = PALLAS (or OPTIMAL_BACKEND on an "
                    "Ampere+ GPU); its fused kernels need far less temporary "
                    "memory than the native-JAX backend."
                )
        if not config.donate_state:
            hints.append(
                "  - set config.donate_state = True to reuse the input state "
                "buffers instead of allocating fresh ones."
            )
        hints.append(
            "  - reduce the resolution (num_cells) or shard the run across "
            "more GPUs."
        )
    elif is_nan:
        hints.append(
            "The time integration produced NaNs, i.e. the solver went unstable. "
            "Options to stabilize it:"
        )
        hints.append(
            "  - finite difference: enable the positivity-preserving WENO, "
            "config.solver_config.weno_positivity_preserving = True (provably positive for "
            "C_cfl <= 0.75 with SSPRK4)."
        )
        hints.append(
            "  - finite volume: use the most diffusive limiter, MINMOD "
            "(config.solver_config.limiter)."
        )
        hints.append(
            "  - reduce the CFL number (params.C_cfl) for smaller, safer time "
            "steps."
        )

    if hints:
        print("\n".join(["", *hints, ""]))

    raise error


def time_integration(
    primitive_state: Union[STATE_TYPE, StateStruct],
    config: SimulationConfig,
    params: SimulationParams,
    registered_variables: RegisteredVariables,
    snapshot_callable = None,
    sharding: Union[NoneType, jax.NamedSharding] = None,
    restart_state: Union[NoneType, "LoopState"] = None,
) -> Union[STATE_TYPE, StateStruct, SnapshotData]:
    """
    Integrate the fluid equations in time. For the options of
    the time integration see the simulation configuration and
    the simulation parameters.

    With sink particles on (``SinkParticleConfig``), the sinks move with a
    kick-drift-kick leapfrog around every hydro step, and adaptive steps are
    also limited so that no sink moves more than half a cell per step
    (Federrath et al. 2010, Eq. 22). Fixed-step runs do not apply that limit.

    Args:
        primitive_state: The primitive state array, or a
            :class:`StateStruct` wrapping it when ``config.state_struct``
            is set; ``finalize_state`` gives the right form for ``config``.
        config: The simulation configuration.
        params: The simulation parameters.
        registered_variables: The registered variables.
        snapshot_callable: A callable which is called at certain time points
            if config.activate_snapshot_callback is True. The callable must
            have the signature
                callable(
                    time: float,
                    state: STATE_TYPE,
                    registered_variables: RegisteredVariables,
                ) -> None
            and can be used to e.g. output the current state to disk or
            directly produce intermediate plots. Note that inside the callable,
            to pass data to memory, one must use
                jax.debug.callback(
                    function, args...
                )
            To avoid moving large amounts of data to the host, only pass
            the necessary data to the function in the jax.debug.callback call,
            e.g. only the slice or summary statistics you need.
            With sink particles on, the callable is also given the sinks,
            as the keyword argument ``sink_particles`` (a
            :class:`SinkParticles` with all ``max_num_sinks`` slots; empty
            slots have zero activation), so it must accept it.
        sharding: The sharding to use for the padded helper data. If None,
                  no sharding is applied.
        restart_state: An optional :class:`LoopState` providing the state of
            the turbulence driving and the sink particles to resume from
            (typically obtained from
            ``astronomix.setup_helpers.restart_from_latest_checkpoint``).
            Its ``primitive_state`` slot is ignored; pass the restored state as
            the ``primitive_state`` argument. Mainly used together with
            ``snapshot_storage_mode == TO_DISK`` and ``params.t_start``.

    Returns:
        Depending on the configuration (return_snapshots, num_snapshots)
        either the final state of the fluid after the time
        integration or snapshots of the time evolution. With
        ``config.state_struct`` set, the final state is a
        :class:`StateStruct` holding the primitive state and the sink
        particles.

    Warns:
        RuntimeWarning: If an adaptive run stops before ``params.t_end``
            because its time step can no longer advance the clock.
    """

    # Here we prepare everything for the actual time integration function,
    # _time_integration, which is jitted below. This includes setting up
    # runtime debugging via checkify if requested, printing the elapsed
    # time if requested, compiling the function for memory analysis if
    # requested, etc.

    # A configuration that did not pass through finalize_config may leave
    # solver_config unset: fill in the default container of the solver mode.
    config = config._replace(solver_config=get_solver_config(config))

    # Every run starts a fresh plain-text progress log.
    if config.progress_bar:
        _reset_progress_log()

    # depending on the boundary handling, we might need to pad the state
    #  - for periodic boundaries implicitly enforced by only rolling arrays
    #    this is not necessary
    # Only build the helper-data fields actually consumed by the
    # active subsystems; the unpadded variant needed for snapshot
    # diagnostics is recovered by slicing the padded one inside the
    # update step (see _unpad_helper_data).
    requirements = _helper_data_requirements(config)
    helper_data_pad = get_helper_data(
        config,
        sharding,
        padded = config.boundary_handling != PERIODIC_ROLL,
        requirements = requirements,
    )

    # When the user supplies a multi-device sharding, pjit dispatch needs
    # every JIT input leaf to carry a sharding compatible with the target
    # mesh. SimulationParams has both Python-scalar fields (gamma, t_end,
    # C_cfl, ...) and size-(0,) placeholder arrays (the default
    # ``fixed_boundary_state``); JAX converts those into numpy 0-d /
    # empty arrays for the JIT call and pjit cannot infer a sharding for
    # them on a multi-device mesh, surfacing as
    # ``AttributeError: 'UnspecifiedValue' object has no attribute
    # '_addressable_device_assignment'`` at dispatch time. Promote every
    # leaf of ``params`` onto a fully-replicated NamedSharding on the
    # supplied mesh so pjit always sees a concrete sharding.
    if sharding is not None:
        replicated = jax.NamedSharding(sharding.mesh, PartitionSpec())
        # jnp.asarray first: a cross-host replicated device_put asserts that
        # every process passed the same value, but it gathers each host's
        # value at the canonical fp32 and compares it to the raw fp64 Python
        # scalar (e.g. gamma = 5/3), failing on dtype alone.  Presenting an
        # fp32 array from every host keeps the assertion honest.
        params = jax.tree.map(
            lambda leaf: jax.device_put(jnp.asarray(leaf), replicated),
            params,
        )
        # Sink particles passed in are small jit inputs too: copy them to
        # every device in the same way, which is also the layout they keep
        # during the run.
        if config.state_struct and primitive_state.sink_particles is not None:
            primitive_state = primitive_state._replace(
                sink_particles=jax.tree.map(
                    lambda leaf: jax.device_put(jnp.asarray(leaf), replicated),
                    primitive_state.sink_particles,
                )
            )

    # Disk-checkpointing mode is driven on the host: it runs JIT'd segments
    # between snapshot times and streams each segment's loop carry to disk via
    # Orbax (sharding preserved per device). It reuses the helper data and the
    # promoted params built above.
    if config.snapshot_storage_mode == TO_DISK:
        try:
            return _time_integration_to_disk(
                primitive_state,
                config,
                params,
                registered_variables,
                helper_data_pad,
                snapshot_callable,
                sharding,
                restart_state,
            )
        except Exception as error:
            # Turn an opaque out-of-memory / NaN failure into an actionable one.
            _raise_with_time_integration_hint(error, config)

    compiler_options = _compiler_options(config, primitive_state, params)
    if config.donate_state:
        time_integration_jit = jax.jit(
            _time_integration,
            static_argnames=[
                "config",
                "registered_variables",
                "snapshot_callable"
            ],
            donate_argnames=["state"],
            compiler_options=compiler_options,
        )
    else:
        time_integration_jit = jax.jit(
            _time_integration,
            static_argnames=[
                "config",
                "registered_variables",
                "snapshot_callable"
            ],
            compiler_options=compiler_options,
        )

    if config.runtime_debugging:
        errors = (
            checkify.user_checks
            | checkify.index_checks
            | checkify.float_checks
            | checkify.nan_checks
            | checkify.div_checks
        )
        checked_integration = checkify.checkify(_time_integration, errors)

        try:
            err, final_state = checked_integration(
                primitive_state,
                config,
                params,
                registered_variables,
                helper_data_pad,
                snapshot_callable,
            )
            # ``err.throw()`` raises on the first tripped check (NaN, negative
            # pressure, ...); route it through the hint helper too.
            err.throw()
        except Exception as error:
            _raise_with_time_integration_hint(error, config)

    else:
        memory_stats = None
        # Activate the user-provided mesh for every trace/compile of
        # ``_time_integration`` so any inner ``with_sharding_constraint``
        # calls (used to pin auxiliary scalar outputs to replicated
        # sharding) have a mesh to bind to.
        mesh_ctx = sharding.mesh if sharding is not None else nullcontext()
        # Multi-GPU Pallas: the Pallas kernels (WENO, divergence, positivity)
        # are opaque to GSPMD, so on a sharded input XLA would otherwise
        # all-gather the full state on every device before each
        # ``pallas_call``, which removes any strong-scaling gain.
        # ``pallas_mesh_context`` flips them into a ``shard_map`` + ppermute
        # halo-exchange shape instead. The context only needs to be live
        # while the JIT body is traced; it is read by ``_pallas_call_sharded``
        # at trace time.
        pallas_mesh = sharding.mesh if sharding is not None else None
        pallas_spec = sharding.spec if sharding is not None else None
        if config.memory_analysis:
            with mesh_ctx, pallas_mesh_context(
                pallas_mesh,
                pallas_spec,
                config.backend_config.halo_exchange,
            ):
                compiled_step = time_integration_jit.lower(
                    primitive_state,
                    config,
                    params,
                    registered_variables,
                    helper_data_pad,
                    snapshot_callable,
                ).compile()
                compiled_stats = compiled_step.memory_analysis()
                if compiled_stats is not None:
                    # Calculate total memory usage including temporary storage,
                    # arguments, and outputs (but excluding aliases)
                    total = (
                        compiled_stats.temp_size_in_bytes
                        + compiled_stats.argument_size_in_bytes
                        + compiled_stats.output_size_in_bytes
                        - compiled_stats.alias_size_in_bytes
                    )
                    memory_stats = (
                        int(compiled_stats.temp_size_in_bytes),
                        int(compiled_stats.argument_size_in_bytes),
                        int(total),
                    )
                    print("=== Compiled memory usage PER DEVICE ===")
                    print(
                        f"Temp size: {compiled_stats.temp_size_in_bytes / (1024**2):.2f} MB"
                    )
                    print(
                        f"Argument size: "
                        f"{compiled_stats.argument_size_in_bytes / (1024**2):.2f} MB"
                    )
                    print(f"Total size: {total / (1024**2):.2f} MB")
                    print("========================================")

        if config.print_elapsed_time:
            if not config.memory_analysis:
                # compile the time integration function
                with mesh_ctx, pallas_mesh_context(
                    pallas_mesh,
                    pallas_spec,
                    config.backend_config.halo_exchange,
                ):
                    time_integration_jit.lower(
                        primitive_state,
                        config,
                        params,
                        registered_variables,
                        helper_data_pad,
                        snapshot_callable,
                    ).compile()

            start_time = timer()
            print("🚀 Starting simulation...")

        try:
            with mesh_ctx, pallas_mesh_context(
                pallas_mesh,
                pallas_spec,
                config.backend_config.halo_exchange,
            ):
                final_state = time_integration_jit(
                    primitive_state,
                    config,
                    params,
                    registered_variables,
                    helper_data_pad,
                    snapshot_callable,
                )
            # JAX dispatch is asynchronous, so an out-of-memory failure only
            # surfaces once the buffers are actually realized. Block here, inside
            # the guard, so the hint helper can annotate it.
            final_state = jax.block_until_ready(final_state)
        except Exception as error:
            # Turn an opaque out-of-memory / NaN failure into an actionable one.
            _raise_with_time_integration_hint(error, config)

        # For certain backend/size combinations (notably FD JAX at large
        # N with a multi-device mesh) pjit returns some scalar/auxiliary
        # output leaves with an ``UnspecifiedValue`` sharding. Their
        # device buffers are valid; the wrapper just never bound a
        # public Sharding, and every host-side accessor
        # (``is_fully_replicated``, ``is_fully_addressable``,
        # ``_value``) then crashes. Rebuild each such leaf as a regular
        # single-device array by going through its underlying per-device
        # buffer.
        if sharding is not None:
            from jax._src.sharding_impls import UnspecifiedValue as _Unspec

            def _force_concrete(leaf):
                # Tracers (``time_integration`` called inside an outer jit or
                # grad) carry no ``.sharding``, and there is nothing to repair:
                # the outer jit binds the output shardings.
                if isinstance(leaf, jax.core.Tracer):
                    return leaf
                if isinstance(leaf, jax.Array) and isinstance(leaf.sharding, _Unspec):
                    return jnp.asarray(leaf._arrays[0])
                return leaf

            final_state = jax.tree.map(_force_concrete, final_state)

        if config.print_elapsed_time:
            if config.return_snapshots and config.snapshot_settings.return_final_state:
                final_state.final_state.block_until_ready()
            else:
                final_state.block_until_ready()
            end_time = timer()
            print("🏁 Simulation finished!")
            print(f"⏱️ Time elapsed: {end_time - start_time:.2f} seconds")
            if config.return_snapshots:
                num_iterations = final_state.num_iterations
                print(f"🔄 Number of iterations: {num_iterations}")
                # print the time per iteration
                print(
                    f"⏱️ / 🔄 time per iteration: "
                    f"{(end_time - start_time) / num_iterations} seconds"
                )
                final_state = final_state._replace(runtime=end_time - start_time)

        if memory_stats is not None and config.return_snapshots:
            temp_b, arg_b, total_b = memory_stats
            final_state = final_state._replace(
                temporary_memory_bytes=temp_b,
                argument_memory_bytes=arg_b,
                total_memory_bytes=total_b,
            )

    return final_state


def _seed_internal_energy(primitive_state, params, registered_variables):
    """
    Initialise the dual-energy internal-energy density ``g = p / (gamma - 1)``.

    Accepts either a full state with the ``g`` slot present (overwritten) or a
    ``g``-less state with one row less (``g`` inserted at its registered index,
    in front of any passive scalars). This is restart-safe: ``g`` is re-synced
    to ``p / (gamma - 1)`` at the end of every step, so a checkpointed ``g``
    already equals ``p / (gamma - 1)`` and re-deriving it reproduces it.

    Args:
        primitive_state: The unpadded primitive state.
        params: The simulation parameters.
        registered_variables: The registered variables.

    Returns:
        The primitive state with the registered number of variables and an
        initialised ``g`` (unchanged when the dual energy is inactive).

    Raises:
        ValueError: If the state has neither the registered number of
            variables nor one less.
    """
    if not registered_variables.internal_energy_active:
        return primitive_state

    internal_energy_index = registered_variables.internal_energy_index
    initial_internal_energy_density = (
        primitive_state[registered_variables.pressure_index] / (params.gamma - 1.0)
    )
    num_vars = registered_variables.num_vars
    if primitive_state.shape[0] == num_vars:
        return primitive_state.at[internal_energy_index].set(initial_internal_energy_density)
    if primitive_state.shape[0] == num_vars - 1:
        return jnp.concatenate(
            [
                primitive_state[:internal_energy_index],
                initial_internal_energy_density[None, ...],
                primitive_state[internal_energy_index:],
            ],
            axis=0,
        )
    raise ValueError(
        f"the primitive state has {primitive_state.shape[0]} variables, but the "
        f"dual-energy layout needs {num_vars} (or {num_vars - 1} without the "
        "internal-energy slot, which is then inserted)"
    )


def _state_dtype(state, config: SimulationConfig):
    """The dtype of the primitive state, which ``state`` wraps in a
    :class:`StateStruct` when ``config.state_struct`` is set."""
    if config.state_struct:
        return jnp.result_type(state.primitive_state)
    return jnp.result_type(state)


def _fill_ghost_cells(primitive_state, config, params, registered_variables):
    """
    Fill the ghost cells of a padded primitive state via the boundary handler.

    The gas boundary handler must not touch the interface magnetic field that
    the FD MHD layout keeps behind the gas variables (the FD integrators fill
    its ghost cells before every stage); the VL2 GLM-MHD layout is cell centred
    throughout and handled as a whole (VL2 with constrained transport is
    periodic and never gets here).

    Args:
        primitive_state: The padded primitive state.
        config: The simulation configuration.
        params: The simulation parameters.
        registered_variables: The registered variables.

    Returns:
        The padded primitive state with filled ghost cells.
    """
    if config.mhd and config.solver_mode == FINITE_DIFFERENCE:
        # FD MHD layout: gas and cell-centred field, the interface field, then
        # the optional dual-energy g and passive scalars. The trailing rows
        # behind the interface field are scalars that keep their sign at a
        # reflective wall, so they get the passive-scalar boundary fill. For
        # open, periodic and reflective boundaries this gives g the same ghost
        # cells as deriving it from the filled pressure, as the step does.
        interface_field_start = registered_variables.interface_magnetic_field_index.x
        trailing_rows_start = interface_field_start + 3
        primitive_state = primitive_state.at[:interface_field_start, ...].set(
            _boundary_handler(
                primitive_state[:interface_field_start, ...],
                config,
                registered_variables,
                params,
            )
        )
        if primitive_state.shape[0] > trailing_rows_start:
            primitive_state = primitive_state.at[trailing_rows_start:, ...].set(
                _fill_scalar_ghost_cells(
                    primitive_state[trailing_rows_start:, ...],
                    config,
                )
            )
        return primitive_state

    return _boundary_handler(
        primitive_state,
        config,
        registered_variables,
        params,
    )


def _prepare_padded_state(primitive_state, config, params, registered_variables):
    """
    Pad the primitive state with ghost cells and fill them via the boundary
    handler, exactly as a cold start does.

    The boundary handler only writes ghost cells (a deterministic function of
    the interior and ``params``), so re-running it on an unpadded state restored
    from disk reproduces the ghost cells the loop would have held, keeping a
    disk restart consistent with an uninterrupted run. The dual-energy ``g``
    must already be initialised (:func:`_seed_internal_energy`).

    Args:
        primitive_state: The unpadded primitive state.
        config: The simulation configuration.
        params: The simulation parameters.
        registered_variables: The registered variables.

    Returns:
        The padded primitive state with filled ghost cells.
    """
    if config.boundary_handling != PERIODIC_ROLL:
        primitive_state = _pad(primitive_state, config)

    # The ghost cells are filled before the first time-step estimate, so that
    # active boundaries enter the CFL criterion.
    if config.boundary_handling == GHOST_CELLS:
        primitive_state = _fill_ghost_cells(
            primitive_state,
            config,
            params,
            registered_variables,
        )

    return primitive_state


def _warn_if_clock_stalled(final_time, end_time):
    """
    Host callback: warn when an adaptive run stopped before its end time.

    The adaptive loop stops early only when a step can no longer advance the
    clock (a collapsed time step, ``_time_loop.integrate``), so a final time
    below ``end_time`` means exactly that. Both
    arguments may carry a batch dimension (``time_integration`` under
    ``jax.vmap``).

    Args:
        final_time: The time the loop stopped at.
        end_time: The requested end time.
    """
    final_time = np.asarray(final_time)
    end_time = np.asarray(end_time)
    if np.any(final_time < end_time):
        warnings.warn(
            f"time_integration stopped at t = {np.min(final_time):.6g}, before "
            f"t_end = {np.max(end_time):.6g}: the time step can no longer advance "
            "the clock (dt collapsed to zero or below the float resolution of t), "
            "which usually means the run has become unstable. The returned state "
            "is the state at which the clock stopped.",
            RuntimeWarning,
        )


def _initial_driving_state(config, dtype):
    """The state of the turbulence driving before the first step of a fresh
    run (seeded from ``turbulence_driving_config.random_seed``), or ``None``
    without driving."""
    if not config.turbulence_driving_config.turbulence_driving:
        return None
    return init_turbulence_driving(config.turbulence_driving_config, dtype)


def _call_snapshot_callable(
    snapshot_callable,
    time,
    primitive_state,
    sink_particles,
    config: SimulationConfig,
    registered_variables: RegisteredVariables,
):
    """Invoke the user callable of ``activate_snapshot_callback`` on the padded
    state; with sink particles on, the sinks are passed as the keyword argument
    ``sink_particles``."""
    if config.sink_particle_config.sink_particles:
        snapshot_callable(time, primitive_state, registered_variables, sink_particles=sink_particles)
    else:
        snapshot_callable(time, primitive_state, registered_variables)


def _integrate_core(
    config: SimulationConfig,
    params: SimulationParams,
    registered_variables: RegisteredVariables,
    helper_data_pad: Union[HelperData, NoneType],
    snapshot_callable,
    initial_loop_state: "LoopState",
    original_shape,
):
    """Drive the time loop on an already-padded initial carry.

    Shared by the in-memory return path (:func:`_time_integration`) and the
    disk-checkpointing segment runner (:func:`_run_segment`). Returns
    ``(t_final, loop_state, snapshot_store, num_iterations)``; ``snapshot_store``
    is ``None`` when no snapshots are collected.

    Args:
        original_shape: The unpadded state shape, used to size the on-device
            snapshot buffers (ignored when snapshots are disabled).
    """

    # -------------------------------------------------------------
    # =============== ↓ Setup of the snapshot array ↓ =============
    # -------------------------------------------------------------

    # In case the user requests the fluid state (or given
    # statistics) at certain time points (and not only a
    # final state at the end), we have to set up the arrays
    # to store this data.

    # The maximum timestep is also limited by the number of
    # snapshots we want to take.
    if config.return_snapshots:
        params = params._replace(
            dt_max=jnp.minimum(
                params.dt_max,
                (params.t_end - params.t_start) / config.num_snapshots,
            )
        )

    if config.return_snapshots:
        snapshot_data = build_snapshot_store(
            config, config.num_snapshots, original_shape
        )
        # The sink particles get one buffer slot per snapshot, like the states.
        if config.sink_particle_config.sink_particles:
            snapshot_data = snapshot_data._replace(
                sink_particles=jax.tree.map(
                    lambda field: jnp.zeros(
                        (config.num_snapshots, *field.shape), dtype=field.dtype
                    ),
                    initial_loop_state.sink_particles,
                )
            )
    elif config.activate_snapshot_callback:
        snapshot_data = SnapshotData(current_checkpoint=0)

    # -------------------------------------------------------------
    # =============== ↑ Setup of the snapshot array ↑ =============
    # -------------------------------------------------------------

    # -------------------------------------------------------------
    # ================ ↓ step / record closures ↓ =================
    # -------------------------------------------------------------

    # The physics-specific pieces handed to the generic loop driver
    # (``astronomix.time_stepping._time_loop.integrate``): a ``step`` that
    # advances the state by one (adaptive) timestep, and — when snapshots are
    # requested — a recorder plus the predicate that decides when to record.

    def _step(time, state, snapshot_index, step_index):
        """Advance the state by one timestep.

        Estimates ``dt``, clamps it to land on the next snapshot time / the
        end time, runs the per-step modules and evolves the state.  With sink
        particles on, the sinks move with a kick-drift-kick leapfrog around
        the evolve, and then form and accrete from the updated gas.  Returns
        ``(dt, new_state)``; the driver advances the time.
        """
        primitive_state = state.primitive_state
        driving_state = state.driving_state
        driving = config.turbulence_driving_config.turbulence_driving
        sink_particles = state.sink_particles
        sinks_active = config.sink_particle_config.sink_particles

        # determine the time step size (a constant of the derivative unless config.differentiate_time_step)
        hold = (lambda value: value) if config.differentiate_time_step else jax.lax.stop_gradient
        if not config.fixed_timestep:
            if config.solver_mode == FINITE_VOLUME:
                if config.source_term_aware_timestep:
                    dt = hold(
                        _source_term_aware_time_step(
                            primitive_state,
                            config,
                            params,
                            helper_data_pad,
                            registered_variables,
                            time,
                        )
                    )
                else:
                    dt = hold(
                        _cfl_time_step(
                            primitive_state,
                            config,
                            params,
                            registered_variables,
                        )
                    )
            elif config.solver_mode == FINITE_DIFFERENCE:
                if config.mhd:
                    dt = hold(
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
                else:
                    dt = hold(
                        _cfl_time_step_fd_hydro(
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
        else:
            dt = params.t_end / config.num_timesteps

        # The turbulence driving limits the time step to half its update
        # interval, as FLASH does (TurbGen, plugins/flash/StirMain/Stir_computeDt.F90).
        if driving and not config.fixed_timestep:
            dt = jnp.minimum(
                dt,
                jax.lax.stop_gradient(
                    0.5 * update_interval(config.turbulence_driving_config, params.turbulence_driving_params)
                ),
            )

        # No sink may move more than half a cell in one step.
        if sinks_active and not config.fixed_timestep:
            dt = jnp.minimum(
                dt,
                jax.lax.stop_gradient(_sink_time_step(sink_particles, config)),
            )

        # make sure we exactly hit the snapshot time points
        if config.use_specific_snapshot_timepoints and (
            config.return_snapshots or config.activate_snapshot_callback
        ):
            dt = jnp.minimum(
                dt, params.snapshot_timepoints[snapshot_index] - time
            )

        # make sure we exactly hit the end time
        if config.exact_end_time and not config.use_specific_snapshot_timepoints:
            dt = jnp.minimum(dt, params.t_end - time)

        # The velocity dispersion for the automatic amplitude adjustment of
        # the driving, measured at the start of a step that ends in a new
        # pattern (zero otherwise, which the adjustment ignores).
        measured_dispersion = None
        if driving and config.turbulence_driving_config.amplitude_auto_adjust:
            interval = update_interval(config.turbulence_driving_config, params.turbulence_driving_params)
            measured_dispersion = jax.lax.stop_gradient(
                jax.lax.cond(
                    jnp.floor((time + dt) / interval) > driving_state.step,
                    lambda state: velocity_dispersion(state, config, registered_variables),
                    lambda state: jnp.zeros(config.turbulence_driving_config.dimensionality, state.dtype),
                    primitive_state,
                )
            )

        # The first kick of the sinks takes the acceleration from the gas and
        # the sinks at the start of the step. It does not depend on the step
        # size, so a retried step reuses it.
        if sinks_active:
            start_acceleration = _sink_acceleration(
                primitive_state,
                sink_particles,
                config,
                params,
                registered_variables,
            )

        def advance(step_size):
            """The per-step modules, the pattern of the driving at the end of
            the step and the evolve over ``step_size``, from the state, the
            driving state and the sinks at the start of the step. With sink
            particles on, the sinks get a half kick and a half drift before
            the per-step modules, so that the whole hydro update feels them at
            their mid-step positions, and a half drift and a half kick after
            the evolve, with the acceleration of the updated gas and the sinks
            at their end positions."""

            # --------------- ↓ First kick and half drift ↓ ----------------

            sink_potential = None
            if sinks_active:
                mid_step_sinks = _drift(
                    _kick(sink_particles, start_acceleration, 0.5 * step_size),
                    0.5 * step_size,
                    config,
                )
                # The sinks keep their mid-step positions for the whole hydro
                # update, so their potential is solved once for the step.
                sink_potential = _sink_potential(
                    mid_step_sinks,
                    primitive_state.shape[1:],
                    config,
                    params,
                )

            # --------------- ↑ First kick and half drift ↑ ----------------

            new_driving_state = None
            if driving:
                new_driving_state = advance_turbulence_driving(
                    driving_state,
                    time + step_size,
                    config.turbulence_driving_config,
                    params.turbulence_driving_params,
                    measured_dispersion,
                )
            new_state = per_step_updates(
                primitive_state,
                step_size,
                config,
                params,
                helper_data_pad,
                registered_variables,
                time + step_size,
            )
            if config.solver_mode == FINITE_VOLUME:
                new_state = _evolve_state_fv(
                    new_state,
                    step_size,
                    params.gamma,
                    config,
                    params,
                    helper_data_pad,
                    registered_variables,
                    step_index,
                    new_driving_state,
                    sink_potential=sink_potential,
                )
            elif config.solver_mode == FINITE_DIFFERENCE:
                new_state = _evolve_state_fd(
                    new_state,
                    step_size,
                    params.gamma,
                    config,
                    params,
                    helper_data_pad,
                    registered_variables,
                    new_driving_state,
                    sink_potential=sink_potential,
                )

            # --------------- ↓ Second half drift and kick ↓ ---------------

            new_sinks = sink_particles
            if sinks_active:
                end_sinks = _drift(mid_step_sinks, 0.5 * step_size, config)
                end_acceleration = _sink_acceleration(
                    new_state,
                    end_sinks,
                    config,
                    params,
                    registered_variables,
                )
                new_sinks = _kick(end_sinks, end_acceleration, 0.5 * step_size)

            # --------------- ↑ Second half drift and kick ↑ ---------------

            return new_driving_state, new_state, new_sinks

        if config.positivity_config.step_retry:
            # Repeat a step that left a non-finite value or a non-positive
            # density / pressure at half the step size (see
            # ``PositivityConfig.step_retry``). One loop body, so the evolve is
            # traced once.
            def admissible(state):
                admissible_state = jnp.all(jnp.isfinite(state)) & (
                    jnp.min(state[registered_variables.density_index]) > 0.0
                )
                if config.equation_of_state == IDEAL_GAS:
                    admissible_state = admissible_state & (
                        jnp.min(state[registered_variables.pressure_index]) > 0.0
                    )
                return admissible_state

            def retry_pending(carry):
                attempt, _, _, _, _, accepted = carry
                return jnp.logical_not(accepted) & (attempt <= MAXIMUM_STEP_RETRIES)

            def attempt_step(carry):
                attempt, step_size, _, _, _, _ = carry
                step_size = jnp.where(attempt == 0, step_size, 0.5 * step_size)
                new_driving_state, new_state, new_sinks = advance(step_size)
                return (
                    attempt + 1,
                    step_size,
                    new_driving_state,
                    new_state,
                    new_sinks,
                    admissible(new_state),
                )

            _, dt, driving_state, primitive_state, sink_particles, _ = jax.lax.while_loop(
                retry_pending,
                attempt_step,
                (
                    jnp.asarray(0),
                    dt,
                    driving_state,
                    primitive_state,
                    sink_particles,
                    jnp.asarray(False),
                ),
            )
        else:
            driving_state, primitive_state, sink_particles = advance(dt)

        # AthenaPK floors the density in every stage's conversion to
        # primitives, so its time step and output see the floored state; the
        # per-step hard floor does the same at the end of the step.
        if config.positivity_config.per_step_mode == POSITIVITY_HARD_FLOOR:
            primitive_state = _apply_density_floor(
                primitive_state,
                params.minimum_density,
                params.gamma,
                config,
                registered_variables,
                params.maximum_alfven_speed,
            )

        # Sink particle formation and accretion act on the updated state, so
        # sinks form from and accrete the gas as it is at the end of this step.
        # New sinks are created massless and get their mass from the accretion.
        if sinks_active:
            sink_particles = _form_sink_particles(
                primitive_state,
                sink_particles,
                config,
                params,
                registered_variables,
                dt,
            )
            primitive_state, sink_particles = _accrete_gas(
                primitive_state,
                sink_particles,
                config,
                params,
                registered_variables,
                dt,
            )

            # Accretion changes interior cells, and the next step can read the
            # ghost cells before its first refill.
            if config.boundary_handling == GHOST_CELLS:
                primitive_state = _fill_ghost_cells(
                    primitive_state,
                    config,
                    params,
                    registered_variables,
                )

        return dt, LoopState(primitive_state, driving_state, sink_particles)

    def _record_snapshot(time, state, store, idx):
        """Record snapshot ``idx`` (the requested diagnostics)."""
        primitive_state = state.primitive_state

        if config.boundary_handling != PERIODIC_ROLL:
            unpad_primitive_state = _unpad(primitive_state, config)
        else:
            unpad_primitive_state = primitive_state

        # Recover the unpadded helper data by slicing — free under jit.
        helper_data_unpad = _unpad_helper_data(helper_data_pad, config)

        store = record_snapshot(
            store,
            idx,
            time,
            unpad_primitive_state,
            helper_data_unpad,
            params,
            config,
            registered_variables,
        )

        if config.sink_particle_config.sink_particles:
            store = store._replace(
                sink_particles=jax.tree.map(
                    lambda buffer, field: buffer.at[idx].set(field),
                    store.sink_particles,
                    state.sink_particles,
                )
            )

        return store

    def _should_record_snapshot(time, idx):
        """Whether snapshot ``idx`` is due at the start of a step at ``time``."""
        if config.use_specific_snapshot_timepoints:
            return times_close(time, params.snapshot_timepoints[idx])
        return time >= params.t_start + idx * (
            params.t_end - params.t_start
        ) / config.num_snapshots

    def _record_callback(time, state, store, _idx):
        """Snapshot recorder for ``activate_snapshot_callback``: invoke the
        user callable; no preallocated buffers are written.

        NOTE: to pass data to the host, the callable must use
        ``jax.debug.callback`` internally, and should only pass the slice /
        summary statistics actually needed to avoid moving large arrays.
        """
        _call_snapshot_callable(
            snapshot_callable,
            time,
            state.primitive_state,
            state.sink_particles,
            config,
            registered_variables,
        )
        return store

    def _should_record_callback(time, idx):
        return time >= params.t_start + idx * (
            params.t_end - params.t_start
        ) / config.num_snapshots

    # -------------------------------------------------------------
    # ================ ↑ step / record closures ↑ =================
    # -------------------------------------------------------------

    # -------------------------------------------------------------
    # =================== ↓ loop-level logic ↓ ====================
    # -------------------------------------------------------------

    # Assemble the snapshot collection (when requested) and pick the loop
    # backend, then hand it all to the generic time-loop driver.

    if config.return_snapshots:
        snapshot_spec = SnapshotSpec(
            store=snapshot_data,
            record=_record_snapshot,
            should_record=_should_record_snapshot,
            record_final=True,
            # Reserve the last buffer slot for the true final state at t_end, so
            # it is always written (the evenly spaced grid never lands on t_end).
            final_index=config.num_snapshots - 1,
        )
    elif config.activate_snapshot_callback:
        snapshot_spec = SnapshotSpec(
            store=snapshot_data,
            record=_record_callback,
            should_record=_should_record_callback,
            record_final=True,
        )
    else:
        snapshot_spec = None

    # Fixed-step runs use a plain fori_loop; adaptive runs use a while loop,
    # checkpointed for reverse-mode differentiability.
    if config.fixed_timestep:
        backend = FIXED_STEP
        num_steps = config.num_timesteps
        num_checkpoints = None
    elif config.differentiation_mode == BACKWARDS:
        backend = ADAPTIVE_CHECKPOINTED
        num_steps = None
        num_checkpoints = config.num_checkpoints
    elif config.differentiation_mode == FORWARDS:
        backend = ADAPTIVE_WHILE
        num_steps = None
        num_checkpoints = None
    else:
        raise ValueError("Unknown differentiation mode.")

    t_final, loop_state, snapshot_store, num_iterations = integrate(
        initial_loop_state,
        _step,
        params.t_end,
        backend=backend,
        t_start=params.t_start,
        num_steps=num_steps,
        num_checkpoints=num_checkpoints,
        snapshots=snapshot_spec,
        progress=_show_progress if config.progress_bar else None,
    )

    # An adaptive loop also stops, instead of spinning forever, when a step can
    # no longer advance the clock. Report that once, after the loop, from the
    # host; the check costs one scalar callback per run. Fixed-step runs end
    # after their step count whatever the clock says, so they are not checked.
    if backend != FIXED_STEP:
        jax.debug.callback(_warn_if_clock_stalled, t_final, params.t_end)

    # -------------------------------------------------------------
    # =================== ↑ loop-level logic ↑ ====================
    # -------------------------------------------------------------

    return t_final, loop_state, snapshot_store, num_iterations


def _time_integration(
    state: Union[STATE_TYPE, StateStruct],
    config: SimulationConfig,
    params: SimulationParams,
    registered_variables: RegisteredVariables,
    helper_data_pad: Union[HelperData, NoneType],
    snapshot_callable = None,
    initial_loop_state: Union["LoopState", NoneType] = None,
) -> Union[STATE_TYPE, StateStruct, SnapshotData]:
    """
    Time integration (the body jitted by :func:`time_integration`).

    Args:
        state: The primitive state array, or a :class:`StateStruct` with the
            primitive state and the sink particles when
            ``config.state_struct`` is set.
        config: The simulation configuration.
        params: The simulation parameters.
        registered_variables: The registered variables.
        helper_data_pad: The padded helper data.
        snapshot_callable: The user callable for
            ``config.activate_snapshot_callback``, or ``None``.
        initial_loop_state: An optional explicit initial loop carry (used to
            resume a run); a fresh driving state when ``None``.

    Returns:
        Depending on the configuration (return_snapshots, num_snapshots)
        either the final state of the fluid after the time integration
        or snapshots of the time evolution.
    """

    # In simulations where we also follow e.g. sink particles, the state may
    # be a struct containing the primitive state and the sink particle data.
    if config.state_struct:
        primitive_state = state.primitive_state
        sink_particles = state.sink_particles
    else:
        primitive_state = state
        sink_particles = None

    # When sink particles are on but no sinks were passed in, the simulation
    # starts without sinks: every slot is empty. Sinks passed in with fewer
    # slots than max_num_sinks get empty slots appended.
    if config.sink_particle_config.sink_particles:
        if sink_particles is None:
            sink_particles = _empty_sink_particles(config, primitive_state.dtype)
        sink_particles = _pad_sink_particles(sink_particles, config)

    # Initialise the dual-energy g first, so the unpadded shape that sizes the
    # snapshot buffers includes its slot, then pad the state with ghost cells
    # to account for the boundary conditions (unless they are enforced by
    # rolling).
    primitive_state = _seed_internal_energy(primitive_state, params, registered_variables)
    original_shape = primitive_state.shape
    primitive_state = _prepare_padded_state(
        primitive_state, config, params, registered_variables
    )

    if initial_loop_state is None:
        initial_loop_state = LoopState(
            primitive_state,
            _initial_driving_state(config, primitive_state.dtype),
            sink_particles,
        )

    _, loop_state, snapshot_store, num_iterations = _integrate_core(
        config,
        params,
        registered_variables,
        helper_data_pad,
        snapshot_callable,
        initial_loop_state,
        original_shape,
    )

    primitive_state = loop_state.primitive_state

    # -------------------------------------------------------------
    # ===================== ↓ return logic ↓ ======================
    # -------------------------------------------------------------

    # Finally, we need to unpack the results from the loops and
    # return them in the appropriate format.

    if config.return_snapshots:
        snapshot_data = snapshot_store._replace(num_iterations=num_iterations)
        if config.snapshot_settings.return_final_state:
            if config.boundary_handling != PERIODIC_ROLL:
                unpad_primitive_state = _unpad(primitive_state, config)
            else:
                unpad_primitive_state = primitive_state
            snapshot_data = snapshot_data._replace(final_state=unpad_primitive_state)
        return snapshot_data

    # No-snapshot path (also the snapshot-callback case): return the state.
    if config.boundary_handling != PERIODIC_ROLL:
        primitive_state = _unpad(primitive_state, config)

    if config.state_struct:
        return StateStruct(
            primitive_state=primitive_state,
            sink_particles=loop_state.sink_particles,
        )

    return primitive_state

    # -------------------------------------------------------------
    # ===================== ↑ return logic ↑ ======================
    # -------------------------------------------------------------


def _run_segment(
    primitive_state,
    config: SimulationConfig,
    params: SimulationParams,
    registered_variables: RegisteredVariables,
    helper_data_pad: Union[HelperData, NoneType],
    initial_driving_state,
    initial_sink_particles=None,
):
    """Integrate one segment for the disk-checkpointing (TO_DISK) driver.

    Takes and returns the *unpadded* carry: it pads + fills boundaries on entry
    and unpads on exit, exactly as a cold start does. Because the boundary
    handler is a deterministic function of the interior, every segment boundary
    (whether reached in-memory or via a disk restart) regenerates identical
    ghost cells — so a run resumed from disk is bit-identical to the same run
    left uninterrupted. ``config`` always has snapshots disabled here (each
    segment end is itself a checkpoint), so no snapshot buffers are allocated.

    Returns ``(t_final, primitive_state_unpadded, driving_state,
    sink_particles, num_iterations)``; ``sink_particles`` is ``None`` when sink
    particles are off.
    """
    primitive_state = _seed_internal_energy(primitive_state, params, registered_variables)
    original_shape = primitive_state.shape
    primitive_state = _prepare_padded_state(
        primitive_state, config, params, registered_variables
    )
    initial_loop_state = LoopState(
        primitive_state,
        initial_driving_state,
        initial_sink_particles,
    )
    t_final, loop_state, _, num_iterations = _integrate_core(
        config,
        params,
        registered_variables,
        helper_data_pad,
        None,
        initial_loop_state,
        original_shape,
    )
    primitive_state = loop_state.primitive_state
    if config.boundary_handling != PERIODIC_ROLL:
        primitive_state = _unpad(primitive_state, config)
    return (
        t_final,
        primitive_state,
        loop_state.driving_state,
        loop_state.sink_particles,
        num_iterations,
    )


def _time_integration_to_disk(
    state,
    config: SimulationConfig,
    params: SimulationParams,
    registered_variables: RegisteredVariables,
    helper_data_pad: Union[HelperData, NoneType],
    snapshot_callable,
    sharding: Union[NoneType, jax.NamedSharding],
    restart_state: Union["LoopState", NoneType],
):
    """Host-driven disk-checkpointing integration (``snapshot_storage_mode ==
    TO_DISK``).

    The run is split into ``config.num_snapshots`` segments spanning
    ``[params.t_start, params.t_end]``. Each segment is integrated by the JIT'd
    :func:`_run_segment`; afterwards the loop carry (primitive state, driving
    state, sink particles) plus the time and cumulative iteration count are
    written to ``config.snapshot_storage_path`` via Orbax. The carry stays on
    device (sharded) between segments, and Orbax writes each device's shard
    independently, so this scales to multiple devices / nodes.

    Returns the final (unpadded) primitive state, or the state struct with the
    final sink particles, like the no-snapshot path of
    :func:`_time_integration`; the per-snapshot data lives on disk.

    ``activate_snapshot_callback`` is honoured: the user callable is invoked on
    the re-padded carry at ``t_start`` (cold start only; a resumed run's
    predecessor recorded it) and at the end of every segment, i.e. at the
    snapshot times. ``donate_state`` is honoured per segment: the segment
    donates its input carry, which the synchronous save of the previous
    segment no longer needs.
    """
    # local import keeps the (optional) orbax dependency out of the import path
    # for runs that never touch disk checkpointing.
    from astronomix._snapshotting._orbax_storage import (
        latest_step,
        loop_checkpointer,
        save_loop_checkpoint,
    )

    if config.state_struct:
        primitive_state = state.primitive_state
        sink_particles = state.sink_particles
    else:
        primitive_state = state
        sink_particles = None

    # The carry between segments is the unpadded state plus the state of the
    # turbulence driving and the sink particles. On a restart the latter come
    # from the checkpoint.
    if restart_state is not None:
        driving_state = restart_state.driving_state
        if restart_state.sink_particles is not None:
            sink_particles = restart_state.sink_particles
    else:
        driving_state = _initial_driving_state(config, jnp.result_type(primitive_state))

    # As in the in-memory path, a run with sink particles but none passed in
    # starts with every slot empty, and sinks passed in or restored with fewer
    # slots than max_num_sinks (e.g. from a checkpoint of a run with fewer
    # slots) get empty slots appended.
    if config.sink_particle_config.sink_particles:
        if sink_particles is None:
            sink_particles = _empty_sink_particles(config, primitive_state.dtype)
        sink_particles = _pad_sink_particles(sink_particles, config)

    # Segment config: snapshots stay off (each segment end *is* a checkpoint)
    # and ON_DEVICE so the segment runner does not recurse into this driver.
    segment_config = config._replace(
        return_snapshots=False,
        activate_snapshot_callback=False,
        snapshot_storage_mode=ON_DEVICE,
        progress_bar=False,
    )

    # snapshot times spanning [t_start, t_end] (host-side floats)
    t0 = float(params.t_start)
    t1 = float(params.t_end)
    n = config.num_snapshots
    times = [t0 + (t1 - t0) * k / n for k in range(n + 1)]

    # With donate_state the segment reuses the buffers of its input carry;
    # without donation every segment holds that carry next to its workspace
    # (one extra state per device at peak). The carry was saved synchronously
    # (and the frame written, see below) before the next segment donates it.
    run_segment_jit = jax.jit(
        _run_segment,
        static_argnames=["config", "registered_variables"],
        donate_argnames=["primitive_state"] if config.donate_state else (),
        compiler_options=_compiler_options(config, primitive_state, params),
    )

    mesh_ctx = sharding.mesh if sharding is not None else nullcontext()
    pallas_mesh = sharding.mesh if sharding is not None else None
    pallas_spec = sharding.spec if sharding is not None else None
    replicated = (
        jax.NamedSharding(sharding.mesh, PartitionSpec())
        if sharding is not None
        else None
    )

    # Continue step numbering after any checkpoints already in the output
    # directory, so resuming into the same path extends one run history
    # (fresh directory -> starts at step 1).
    start_step = latest_step(config.snapshot_storage_path) or 0

    # The snapshot callback: segment ends land exactly on the snapshot times,
    # so the callable sees the carry re-padded as at the start of a segment
    # (the ghost cells are a function of the interior and ``params``), as the
    # ON_DEVICE loop passes its padded carry. The frame is emitted under jit,
    # never eagerly: an eager ``jax.debug.callback`` in the callable moves its
    # operands to the host itself, which fails in a multi-process run for an
    # array that spans other processes' devices (not fully addressable); under
    # jit XLA moves them, as in the ON_DEVICE loop.
    emit_frames = config.activate_snapshot_callback and snapshot_callable is not None

    def _frame(time, primitive_state, sink_particles, frame_params):
        # As at the entry of a segment (_run_segment).
        primitive_state = _seed_internal_energy(primitive_state, frame_params, registered_variables)
        padded = _prepare_padded_state(primitive_state, config, frame_params, registered_variables)
        _call_snapshot_callable(
            snapshot_callable,
            time,
            padded,
            sink_particles,
            config,
            registered_variables,
        )

    frame_jit = jax.jit(_frame)

    def _emit_frame(time, primitive_state, sink_particles, frame_params):
        with mesh_ctx, pallas_mesh_context(
            pallas_mesh,
            pallas_spec,
            config.backend_config.halo_exchange,
        ):
            frame_jit(time, primitive_state, sink_particles, frame_params)
        # Host callbacks run asynchronously: wait until the frame is written
        # before the next segment donates the state it reads.
        jax.effects_barrier()

    if emit_frames and restart_state is None and start_step == 0:
        # numpy, not a single-device jax array, so that a multi-process mesh
        # takes it as replicated; the dtype of the segment end times.
        start_time = np.asarray(times[0], dtype=jnp.result_type(params.t_start))
        frame_params = params
        if sharding is not None:
            primitive_state = jax.device_put(primitive_state, sharding)
            if sink_particles is not None:
                sink_particles = jax.device_put(sink_particles, replicated)
        _emit_frame(start_time, primitive_state, sink_particles, frame_params)

    cumulative_iterations = 0
    with loop_checkpointer(config.snapshot_storage_path) as checkpointer:
        for i in range(n):
            # Canonicalise the carry onto the explicit sharding at every segment
            # boundary. A resumed run feeds in a state restored onto exactly this
            # sharding; pinning the in-memory carry the same way makes the two
            # paths use an identical device layout, so a disk restart reproduces
            # an uninterrupted run bit-for-bit (multi-device reductions are
            # otherwise sensitive to the layout XLA happens to pick).
            if sharding is not None:
                primitive_state = jax.device_put(primitive_state, sharding)
                # The sink particles, small, are copied to every device, the
                # layout they are also restored with from a checkpoint.
                if sink_particles is not None:
                    sink_particles = jax.device_put(sink_particles, replicated)

            segment_params = params._replace(t_start=times[i], t_end=times[i + 1])
            # Keep every params leaf on a concrete (replicated) sharding so pjit
            # dispatch on a multi-device mesh sees a sharding for the freshly
            # set t_start / t_end scalars too (see the note in time_integration).
            if replicated is not None:
                # jnp.asarray first, for the same cross-host fp32-vs-fp64
                # comparison reason as in time_integration's params promotion.
                segment_params = jax.tree.map(
                    lambda leaf: jax.device_put(jnp.asarray(leaf), replicated),
                    segment_params,
                )

            with mesh_ctx, pallas_mesh_context(
                pallas_mesh,
                pallas_spec,
                config.backend_config.halo_exchange,
            ):
                (
                    t_final,
                    primitive_state,
                    driving_state,
                    sink_particles,
                    num_iterations,
                ) = run_segment_jit(
                    primitive_state,
                    segment_config,
                    segment_params,
                    registered_variables,
                    helper_data_pad,
                    driving_state,
                    sink_particles,
                )

            cumulative_iterations = cumulative_iterations + num_iterations

            # Pin the to-be-saved arrays onto the concrete device sharding. The
            # carry coming out of a jit under an active mesh can carry an
            # abstract-mesh sharding, which trips Orbax's shard-transfer path;
            # device_put onto the explicit NamedSharding makes it concrete (and
            # is a no-op data-movement-wise when already so placed). The carry
            # itself is rebound, not aliased by a second name, so that no
            # reference to a buffer the next segment donates stays alive.
            if sharding is not None:
                primitive_state = jax.device_put(primitive_state, sharding)
                # The driving state (modes, not grid) stays replicated.
                if driving_state is not None:
                    driving_state = jax.device_put(driving_state, replicated)
                # The sink particles are small and replicated on every device.
                if sink_particles is not None:
                    sink_particles = jax.device_put(sink_particles, replicated)

            save_loop_checkpoint(
                checkpointer,
                step=start_step + i + 1,
                time=t_final,
                primitive_state=primitive_state,
                driving_state=driving_state,
                num_iterations=cumulative_iterations,
                sink_particles=sink_particles,
            )

            if emit_frames:
                _emit_frame(t_final, primitive_state, sink_particles, segment_params)

            # Release the staging references of the synchronous save now:
            # Python's garbage collector otherwise frees them several segments
            # late, which accumulates device buffers of the size of the state.
            gc.collect()

    if config.state_struct:
        return StateStruct(
            primitive_state=primitive_state,
            sink_particles=sink_particles,
        )

    return primitive_state
