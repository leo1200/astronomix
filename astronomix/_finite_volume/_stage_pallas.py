"""
The fused stage kernel: the Pallas backend of the finite-volume stage (``_stage.py``).

Each stage is a single fused Pallas kernel: for a block of cells it reads
the stage's primitive stencil, reconstructs (donor cell, or piecewise linear
with the configured limiter) the
two interface states on every face of the cell, evaluates the configured
Riemann solver on all ``2 * dim`` faces, forms the flux divergence, applies the
Dedner GLM source, and converts the updated conserved state back to primitives.
The initial conserved state ``U^n`` is recomputed in-kernel from ``W^n`` (a
pointwise read), so a full VL2 step is two kernel launches plus the time-step
reduction and holds only two state-sized buffers.

Every face flux is evaluated twice (once for each adjacent cell): Pallas'
Triton backend cannot shift register tiles, so faces cannot be shared between
the cells of a block. The alternative, AthenaPK's layout of separate flux
arrays, would halve the Riemann work but add three state-sized buffers and
roughly double the memory traffic.

AthenaPK's first-order flux correction runs as repeated stage evaluations: the
kernel reports which cells' updates lost positivity, and a re-evaluation with a
correction mask replaces the fluxes of the faces around those cells by
donor-cell local Lax-Friedrichs fluxes. In the common case that no cell fails,
this costs only one reduction over the reported codes.

The physics is not re-implemented here: the kernel calls the same elementwise
functions as the native path (the Riemann solvers of ``_riemann/``, the
interface frame of ``_interface_frame.py``, the component helpers of
``_stage.py`` and the extended Dedner source terms of
``_divergence/_glm.py``), so both backends evaluate the same expressions. A
barotropic gas (isothermal, polytropic) takes the parameters of its law as
three more scalar inputs, from which the kernel builds the same
``BarotropicLaw`` as the native stage.
"""

# jax
import jax
import jax.numpy as jnp

# astronomix constants
from astronomix.option_classes.simulation_config import (
    CARTESIAN,
    CONSTRAINED_TRANSPORT,
    DONOR_CELL,
    GHOST_CELLS,
    LAX_FRIEDRICHS,
    PERIODIC_ROLL,
)

# astronomix containers
from astronomix.option_classes.simulation_config import SimulationConfig
from astronomix.option_classes.simulation_params import SimulationParams
from astronomix.variable_registry.registered_variables import RegisteredVariables

# astronomix functions
from astronomix._fluid_equations._equation_of_state import is_barotropic
from astronomix._finite_volume._divergence._glm import _extended_dedner_source_terms
from astronomix._finite_volume._flux_correction import (
    NUM_FLUX_CORRECTION_ATTEMPTS,
    _newly_flagged_cells,
    _positivity_failure_code,
)
from astronomix._finite_volume._interface_frame import (
    _barotropic_law,
    _interface_flux_from_states,
    _interface_frame_indices,
    _state_components_from_frame,
)
from astronomix._finite_volume._reconstruction import _limited_slopes
from astronomix._finite_volume._stage import (
    _conserved_components_from_primitive,
    _native_stage_from_primitive_base,
    _primitive_components_from_conserved,
)
from astronomix._pallas_helpers import (
    _as_3tuple_block_shape,
    _backend_is_pallas,
    _current_pallas_mesh,
    _pallas_call_sharded,
    _pallas_compiler_params,
    _shard_cells,
    _shifted_index,
    diffable_pallas_call_n,
    pl,
)


# -------------------------------------------------------------
# ===================== ↓ Support predicate ↓ =================
# -------------------------------------------------------------


def _interior_spatial_shape(state, config: SimulationConfig):
    """The spatial shape of the cells the kernel updates (ghost cells excluded)."""
    spatial_shape = tuple(int(extent) for extent in state.shape[1:])
    if config.boundary_handling == GHOST_CELLS:
        num_ghost_cells = config.num_ghost_cells
        return tuple(extent - 2 * num_ghost_cells for extent in spatial_shape)
    return spatial_shape


def _fv_stage_block_shape(state, config: SimulationConfig):
    """The Pallas block shape, resolved on the updated (interior) extents."""
    ndim = int(config.dimensionality)
    return _as_3tuple_block_shape(
        config.backend_config.pallas_block_shape,
        ndim,
        spatial_shape=_interior_spatial_shape(state, config),
    )


def _fv_stage_pallas_supported(state, config: SimulationConfig) -> bool:
    """
    Whether the fused stage kernel applies to this state and configuration.

    Args:
        state: The (padded) primitive state.
        config: The simulation configuration.

    Returns:
        True if the Pallas backend can run the stages.
    """
    if pl is None:
        return False
    if not _backend_is_pallas(config):
        return False
    if config.geometry != CARTESIAN:
        return False
    if config.solver_config.divergence_control == CONSTRAINED_TRANSPORT:
        # The kernel has no face field and no edge electromotive forces.
        return False
    ndim = int(config.dimensionality)
    if state.ndim != ndim + 1:
        return False
    if config.boundary_handling not in (GHOST_CELLS, PERIODIC_ROLL):
        return False
    if config.boundary_handling == GHOST_CELLS:
        # The halo exchange of the multi-device wrapper is periodic, which only
        # matches the periodic-roll layout.
        mesh = _current_pallas_mesh()
        if mesh is not None and mesh.size > 1:
            return False
    block_shape = _fv_stage_block_shape(state, config)
    for extent, block in zip(_interior_spatial_shape(state, config), block_shape[:ndim], strict=True):
        if extent % block != 0:
            return False
    return True


# -------------------------------------------------------------
# ===================== ↑ Support predicate ↑ =================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ===================== ↓ Fused stage kernel ↓ ================
# -------------------------------------------------------------


def _fv_stage_pallas_local(
    stage_primitive_state,
    base_primitive_state,
    correction_mask,
    stage_time_step,
    cleaning_speed,
    damping_factor,
    gamma,
    density_floor,
    pressure_floor,
    law_parameters=(),
    *,
    reconstruction: int,
    report_failures: bool,
    config: SimulationConfig,
    registered_variables: RegisteredVariables,
):
    """
    Build and run the fused stage kernel on one (possibly halo-padded) shard.

    Every shape-dependent quantity is read from ``stage_primitive_state`` so the
    same build serves the global array and halo-padded local shards.

    Args:
        stage_primitive_state: The primitive state the fluxes are computed from.
        base_primitive_state: The primitive state ``W^n`` whose conserved form
            the update starts from, or ``None`` when it is the stage state (the
            predictor stage).
        correction_mask: ``None``, or a ``(1, *grid)`` array that is one in the
            cells whose faces take first-order LLF fluxes.
        stage_time_step: The stage's time-step weight ``beta * dt``.
        cleaning_speed: The GLM cleaning speed (zero for hydrodynamics).
        damping_factor: The stage's psi damping factor.
        gamma: The adiabatic index.
        density_floor: The density floor (used only with floors active).
        pressure_floor: The pressure floor (used only with floors active).
        law_parameters: A barotropic gas: the isothermal sound speed, the
            polytropic constant and the polytropic exponent; empty for the
            ideal gas.
        reconstruction: ``DONOR_CELL`` or ``PIECEWISE_LINEAR``.
        report_failures: Also return the positivity failure code of every
            cell's update (for the first-order flux correction).
        config: The simulation configuration.
        registered_variables: The registered variables.

    Returns:
        The primitive state after the stage (ghost cells not updated), and with
        ``report_failures`` the ``(1, *grid)`` failure codes.
    """
    # -------------------------------------------------------------
    # ===================== ↓ Static layout ↓ =====================
    # -------------------------------------------------------------

    ndim = int(config.dimensionality)
    num_vars = int(stage_primitive_state.shape[0])
    dtype = stage_primitive_state.dtype
    spatial_shape = tuple(int(extent) for extent in stage_primitive_state.shape[1:])
    ghost_cells = config.boundary_handling == GHOST_CELLS
    cell_offset = config.num_ghost_cells if ghost_cells else 0
    # The cells the kernel updates: the interior with ghost cells, otherwise the
    # whole array or, on the shard of a device mesh, the shard's cells, which
    # an input padded by a halo holds after it (``_shard_cells``).
    if ghost_cells:
        interior_extents = _interior_spatial_shape(stage_primitive_state, config)
    else:
        interior_extents = _shard_cells(spatial_shape)[1]
    output_extents = spatial_shape if ghost_cells else interior_extents
    block_extents = _as_3tuple_block_shape(
        config.backend_config.pallas_block_shape, ndim, spatial_shape=interior_extents
    )
    grid = tuple(interior_extents[axis] // block_extents[axis] for axis in range(ndim))

    frame_indices_per_axis = [
        _interface_frame_indices(axis, config, registered_variables) for axis in range(1, ndim + 1)
    ]
    stencil_reach = 1 if reconstruction == DONOR_CELL else 2
    has_base = base_primitive_state is not None
    has_mask = correction_mask is not None
    mhd = config.mhd

    # -------------------------------------------------------------
    # ===================== ↑ Static layout ↑ =====================
    # -------------------------------------------------------------

    # -------------------------------------------------------------
    # ================= ↓ Block specifications ↓ ==================
    # -------------------------------------------------------------

    def whole_array_spec(array):
        """A block that is the whole array (read with explicit indices)."""
        return pl.BlockSpec(array.shape, lambda *program_ids: (0,) * array.ndim)

    def cell_block_spec(leading_extent):
        """The output block of a program: its cells (all of them with ghost cells)."""
        if ghost_cells:
            # Ghost-cell layout: the interior starts at an offset that is not a
            # multiple of the block, so the kernel stores with explicit indices
            # into the whole array; the ghost cells are filled afterwards.
            return pl.BlockSpec(
                (leading_extent,) + spatial_shape,
                lambda *program_ids: (0,) * (ndim + 1),
            )
        return pl.BlockSpec(
            (leading_extent,) + tuple(block_extents[:ndim]),
            lambda *program_ids: (0,) + tuple(program_ids[:ndim]),
        )

    scalar_spec = pl.BlockSpec((), lambda *program_ids: ())

    # -------------------------------------------------------------
    # ================= ↑ Block specifications ↑ ==================
    # -------------------------------------------------------------

    # -------------------------------------------------------------
    # ======================== ↓ Kernel ↓ =========================
    # -------------------------------------------------------------

    def kernel(*refs):

        # --------------- ↓ Ref unpacking ↓ ----------------

        refs = list(refs)
        stage_ref = refs.pop(0)
        base_ref = refs.pop(0) if has_base else stage_ref
        mask_ref = refs.pop(0) if has_mask else None
        if report_failures and ghost_cells:
            # The zero-initialised codes input is never read; it is aliased to
            # ``codes_ref`` so that the ghost cells, which the kernel does not
            # write, report POSITIVE.
            refs.pop(0)
        stage_time_step_ref = refs.pop(0)
        cleaning_speed_ref = refs.pop(0)
        damping_factor_ref = refs.pop(0)
        gamma_ref = refs.pop(0)
        density_floor_ref = refs.pop(0)
        pressure_floor_ref = refs.pop(0)
        law_parameter_refs = [refs.pop(0) for _ in law_parameters]
        output_ref = refs.pop(0)
        codes_ref = refs.pop(0) if report_failures else None

        stage_time_step_value = stage_time_step_ref[()]
        cleaning_speed_value = cleaning_speed_ref[()]
        damping_factor_value = damping_factor_ref[()]
        gamma_value = gamma_ref[()]
        minimum_density = density_floor_ref[()]
        minimum_pressure = pressure_floor_ref[()]
        # The law of a barotropic gas from the kernel's values of its parameters (``None`` for the ideal gas).
        barotropic_law = None
        if law_parameter_refs:
            sound_speed, constant, exponent = (ref[()] for ref in law_parameter_refs)
            barotropic_law = _barotropic_law(
                SimulationParams(
                    isothermal_sound_speed=sound_speed, polytropic_constant=constant, polytropic_exponent=exponent
                ),
                config,
            )

        # --------------- ↑ Ref unpacking ↑ ----------------

        # --------------- ↓ Cell indices ↓ ----------------

        cell_indices = []
        for axis in range(ndim):
            shape = [1] * ndim
            shape[axis] = block_extents[axis]
            local = jnp.arange(block_extents[axis]).reshape(shape)
            cell_indices.append(cell_offset + pl.program_id(axis) * block_extents[axis] + local)

        def load(ref, variable_index, axis, offset):
            """Value of ``variable_index`` at the cell shifted by ``offset`` along ``axis``."""
            extents = ref.shape[1:]
            indices = [
                _shifted_index(index, (extent - cells) // 2)
                for index, extent, cells in zip(cell_indices, extents, output_extents, strict=True)
            ]
            if offset != 0:
                shifted = indices[axis] + offset
                if not ghost_cells:
                    shifted = shifted % extents[axis]
                indices[axis] = shifted
            return ref[(variable_index, *indices)]

        def store(ref, variable_index, value):
            """Write ``value`` of ``variable_index`` to the block's cells."""
            if ghost_cells:
                ref[(variable_index, *cell_indices)] = value
            else:
                ref[(variable_index,) + (slice(None),) * ndim] = value

        # --------------- ↑ Cell indices ↑ ----------------

        # --------------- ↓ Flux divergence ↓ ----------------

        def interface_flux(left_values, right_values, frame_indices, riemann_solver):
            """The flux (indexed like the state) of one face from its two states."""
            # Velocity components the layout lacks enter the solver as zeros.
            zero = jnp.zeros_like(left_values[registered_variables.density_index])
            return _state_components_from_frame(
                _interface_flux_from_states(
                    tuple(left_values[index] if index is not None else zero for index in frame_indices),
                    tuple(right_values[index] if index is not None else zero for index in frame_indices),
                    gamma_value,
                    cleaning_speed_value,
                    riemann_solver,
                    mhd,
                    barotropic_law,
                ),
                frame_indices,
                num_vars,
            )

        flux_difference = [None] * num_vars
        stencil_per_axis = []
        for axis in range(ndim):
            frame_indices = frame_indices_per_axis[axis]
            stencil = {
                offset: [load(stage_ref, variable, axis, offset) for variable in range(num_vars)]
                for offset in range(-stencil_reach, stencil_reach + 1)
            }
            stencil_per_axis.append(stencil)

            # The (left, right) states of the faces at i - 1/2 and i + 1/2.
            if reconstruction != DONOR_CELL:
                right_face_values = {}
                left_face_values = {}
                for center in (-1, 0, 1):
                    faces = [
                        _limited_slopes(
                            stencil[center - 1][variable],
                            stencil[center][variable],
                            stencil[center + 1][variable],
                            config.solver_config.limiter,
                        )
                        for variable in range(num_vars)
                    ]
                    right_face_values[center], left_face_values[center] = zip(*faces)
                minus_face = (right_face_values[-1], left_face_values[0])
                plus_face = (right_face_values[0], left_face_values[1])
            else:
                minus_face = (stencil[-1], stencil[0])
                plus_face = (stencil[0], stencil[1])

            minus_flux = interface_flux(*minus_face, frame_indices, config.solver_config.riemann_solver)
            plus_flux = interface_flux(*plus_face, frame_indices, config.solver_config.riemann_solver)

            if has_mask:
                # The faces bordering a flagged cell take donor-cell LLF fluxes.
                mask_minus = load(mask_ref, 0, axis, -1)
                mask_center = load(mask_ref, 0, axis, 0)
                mask_plus = load(mask_ref, 0, axis, 1)
                correct_minus = (mask_minus > 0.5) | (mask_center > 0.5)
                correct_plus = (mask_center > 0.5) | (mask_plus > 0.5)
                minus_first_order = interface_flux(
                    stencil[-1],
                    stencil[0],
                    frame_indices,
                    LAX_FRIEDRICHS,
                )
                plus_first_order = interface_flux(
                    stencil[0],
                    stencil[1],
                    frame_indices,
                    LAX_FRIEDRICHS,
                )
                minus_flux = [
                    jnp.where(correct_minus, first_order, high_order)
                    for first_order, high_order in zip(minus_first_order, minus_flux)
                ]
                plus_flux = [
                    jnp.where(correct_plus, first_order, high_order)
                    for first_order, high_order in zip(plus_first_order, plus_flux)
                ]

            for variable in range(num_vars):
                axis_difference = plus_flux[variable] - minus_flux[variable]
                if flux_difference[variable] is None:
                    flux_difference[variable] = axis_difference
                else:
                    flux_difference[variable] = flux_difference[variable] + axis_difference

        # --------------- ↑ Flux divergence ↑ ----------------

        # --------------- ↓ Conserved update and sources ↓ ----------------

        # The base state is read at the cell itself (offset 0).
        base_primitive = [
            load(base_ref, variable, axis=0, offset=0) for variable in range(num_vars)
        ]
        base_conserved = _conserved_components_from_primitive(
            base_primitive,
            gamma_value,
            config,
            registered_variables,
        )
        conserved = [
            base_conserved[variable]
            - stage_time_step_value * (flux_difference[variable] / config.grid_spacing)
            for variable in range(num_vars)
        ]

        if report_failures:
            codes = _positivity_failure_code(conserved, config, registered_variables)
            store(codes_ref, 0, codes.astype(dtype))

        if mhd:
            psi_index = registered_variables.magnetic_psi_index
            if config.solver_config.glm_extended_source:
                # The extended Dedner source from central differences of the
                # stage state, as in the native ``_dedner_source``. Offset 0
                # of any axis' stencil is the cell itself.
                magnetic_indices = tuple(registered_variables.magnetic_index)
                momentum_indices = tuple(registered_variables.momentum_index)
                stage_center_values = stencil_per_axis[0][0]
                field_components = [stage_center_values[index] for index in magnetic_indices]
                field_differences = [
                    stencil_per_axis[axis][1][magnetic_indices[axis]]
                    - stencil_per_axis[axis][-1][magnetic_indices[axis]]
                    for axis in range(ndim)
                ]
                psi_differences = [
                    stencil_per_axis[axis][1][psi_index] - stencil_per_axis[axis][-1][psi_index]
                    for axis in range(ndim)
                ]
                magnetic_divergence, field_dot_psi_gradient = _extended_dedner_source_terms(
                    field_components,
                    field_differences,
                    psi_differences,
                    config.grid_spacing,
                )
                for momentum_index, field_component in zip(momentum_indices, field_components):
                    conserved[momentum_index] = (
                        conserved[momentum_index]
                        - stage_time_step_value * magnetic_divergence * field_component
                    )
                if not is_barotropic(config):
                    energy_index = registered_variables.energy_index
                    conserved[energy_index] = (
                        conserved[energy_index] - stage_time_step_value * field_dot_psi_gradient
                    )
            conserved[psi_index] = conserved[psi_index] * damping_factor_value

        primitive = _primitive_components_from_conserved(
            conserved,
            gamma_value,
            minimum_density,
            minimum_pressure,
            config,
            registered_variables,
        )

        # --------------- ↑ Conserved update and sources ↑ ----------------

        # --------------- ↓ Output ↓ ----------------

        for variable in range(num_vars):
            store(output_ref, variable, primitive[variable])

        # --------------- ↑ Output ↑ ----------------

    # -------------------------------------------------------------
    # ======================== ↑ Kernel ↑ =========================
    # -------------------------------------------------------------

    # -------------------------------------------------------------
    # ====================== ↓ Kernel call ↓ ======================
    # -------------------------------------------------------------

    state_arguments = [stage_primitive_state]
    in_specs = [whole_array_spec(stage_primitive_state)]
    if has_base:
        state_arguments.append(base_primitive_state)
        in_specs.append(whole_array_spec(base_primitive_state))
    if has_mask:
        state_arguments.append(correction_mask)
        in_specs.append(whole_array_spec(correction_mask))
    if report_failures and ghost_cells:
        # Zero-initialise the codes so that the ghost cells, which the kernel
        # never writes, read as POSITIVE.
        state_arguments.append(jnp.zeros((1,) + spatial_shape, dtype=dtype))
        in_specs.append(whole_array_spec(state_arguments[-1]))

    scalar_arguments = [
        jnp.asarray(value, dtype=dtype)
        for value in (
            stage_time_step,
            cleaning_speed,
            damping_factor,
            gamma,
            density_floor,
            pressure_floor,
        )
        + tuple(law_parameters)
    ]
    in_specs += [scalar_spec] * len(scalar_arguments)

    out_shape = [jax.ShapeDtypeStruct((num_vars,) + output_extents, dtype)]
    out_specs = [cell_block_spec(num_vars)]
    if report_failures:
        out_shape.append(jax.ShapeDtypeStruct((1,) + output_extents, dtype))
        out_specs.append(cell_block_spec(1))

    input_output_aliases = {}
    if has_base:
        # The base state is only read at the cell being written, so the output
        # can reuse its buffer (in the ghost-cell layout its ghost cells keep
        # the old values until the boundary handler overwrites them).
        base_state_input_position = 1
        primitive_output_position = 0
        input_output_aliases[base_state_input_position] = primitive_output_position
    if report_failures and ghost_cells:
        initial_codes_input_position = len(state_arguments) - 1
        failure_codes_output_position = 1
        input_output_aliases[initial_codes_input_position] = failure_codes_output_position

    keyword_arguments = {}
    compiler_params = _pallas_compiler_params(config)
    if compiler_params is not None:
        keyword_arguments["compiler_params"] = compiler_params

    base_name = "base_state" if has_base else "own_base"
    reconstruction_name = "donor_cell"
    if reconstruction != DONOR_CELL:
        reconstruction_name = f"piecewise_linear_limiter_{config.solver_config.limiter}"
    kernel_name = f"fv_stage_{base_name}_{reconstruction_name}"
    if has_mask:
        kernel_name += "_flux_correction"

    outputs = pl.pallas_call(
        kernel,
        out_shape=tuple(out_shape) if report_failures else out_shape[0],
        grid=grid,
        in_specs=in_specs,
        out_specs=tuple(out_specs) if report_failures else out_specs[0],
        input_output_aliases=input_output_aliases,
        interpret=config.backend_config.pallas_interpret,
        name=kernel_name,
        **keyword_arguments,
    )(*state_arguments, *scalar_arguments)

    # -------------------------------------------------------------
    # ====================== ↑ Kernel call ↑ ======================
    # -------------------------------------------------------------

    return outputs


# -------------------------------------------------------------
# ===================== ↑ Fused stage kernel ↑ ================
# -------------------------------------------------------------

# -------------------------------------------------------------
# =================== ↓ Stage entry points ↓ ==================
# -------------------------------------------------------------


def _fv_stage_pallas_once(
    stage_primitive_state,
    base_primitive_state,
    correction_mask,
    stage_time_step,
    cleaning_speed,
    damping_factor,
    gamma,
    reconstruction: int,
    report_failures: bool,
    config: SimulationConfig,
    params: SimulationParams,
    registered_variables: RegisteredVariables,
):
    """
    One evaluation of the stage kernel, multi-device aware and differentiable.

    The kernel runs through ``_pallas_call_sharded`` so that on a device mesh
    every shard receives a periodic halo of the stencil reach instead of an
    all-gather. Derivatives are taken through the native stage
    (``diffable_pallas_call_n``), which evaluates the same expressions.

    Args:
        stage_primitive_state: The primitive state the fluxes are computed from.
        base_primitive_state: ``W^n``, or ``None`` when it is the stage state
            (the predictor stage).
        correction_mask: ``None``, or a ``(1, *grid)`` array that is one in the
            cells whose faces take first-order LLF fluxes.
        stage_time_step: The stage's time-step weight ``beta * dt``.
        cleaning_speed: The GLM cleaning speed (zero for hydrodynamics).
        damping_factor: The stage's psi damping factor.
        gamma: The adiabatic index.
        reconstruction: ``DONOR_CELL`` or ``PIECEWISE_LINEAR``.
        report_failures: Also return the positivity failure codes.
        config: The simulation configuration.
        params: The simulation parameters (floors).
        registered_variables: The registered variables.

    Returns:
        The primitive state after the stage (ghost cells not updated), and with
        ``report_failures`` the ``(1, *grid)`` failure codes.
    """
    ndim = int(config.dimensionality)
    block_shape = _fv_stage_block_shape(stage_primitive_state, config)
    halo = (1 if reconstruction == DONOR_CELL else 2,) * ndim
    has_base = base_primitive_state is not None
    has_mask = correction_mask is not None
    dtype = stage_primitive_state.dtype
    placeholder = jnp.zeros((), dtype=dtype)

    # Everything traced enters as a primal (closing over traced values inside a
    # custom_jvp is not allowed); config and the flags are static.
    def pallas_branch(
        stage_state,
        base_state,
        mask,
        stage_time_step_value,
        cleaning_speed_value,
        damping_factor_value,
        gamma_value,
        simulation_params,
    ):
        """The stage on the Pallas backend (sharded over the device mesh)."""
        state_inputs = (
            [stage_state] + ([base_state] if has_base else []) + ([mask] if has_mask else [])
        )

        law_parameters = ()
        if is_barotropic(config):
            law_parameters = (
                simulation_params.isothermal_sound_speed,
                simulation_params.polytropic_constant,
                simulation_params.polytropic_exponent,
            )

        def local_build(*local_states):
            """The kernel on one halo-padded shard."""
            local_states = list(local_states)
            local_stage = local_states.pop(0)
            local_base = local_states.pop(0) if has_base else None
            local_mask = local_states.pop(0) if has_mask else None
            return _fv_stage_pallas_local(
                local_stage,
                local_base,
                local_mask,
                stage_time_step_value,
                cleaning_speed_value,
                damping_factor_value,
                gamma_value,
                simulation_params.minimum_density,
                simulation_params.minimum_pressure,
                law_parameters,
                reconstruction=reconstruction,
                report_failures=report_failures,
                config=config,
                registered_variables=registered_variables,
            )

        # The kernel reads the base state U^n only in the cell it updates, so
        # its halo is never used: on a device mesh only the stage state (and
        # the correction mask, read across faces) exchange their neighbours'
        # cells, which saves a third of the corrector's communication.
        input_halos = (
            [halo]
            + ([(0,) * ndim] if has_base else [])
            + ([halo] if has_mask else [])
        )
        return _pallas_call_sharded(
            local_build,
            state_inputs=tuple(state_inputs),
            halo=halo,
            block_shape=block_shape[:ndim],
            num_state_outputs=2 if report_failures else 1,
            input_halos=tuple(input_halos),
            local_output=True,
        )

    def native_branch(
        stage_state,
        base_state,
        mask,
        stage_time_step_value,
        cleaning_speed_value,
        damping_factor_value,
        gamma_value,
        simulation_params,
    ):
        """The same stage in native JAX, whose tangent serves as the Pallas tangent."""
        if has_mask:
            native_mask = mask
        elif report_failures:
            # Failures are reported before any correction: an all-zero mask
            # corrects nothing but makes the native stage return the failure
            # codes as well, matching the Pallas outputs.
            native_mask = jnp.zeros((1,) + stage_state.shape[1:], dtype)
        else:
            native_mask = None
        return _native_stage_from_primitive_base(
            stage_state,
            base_state if has_base else stage_state,
            stage_time_step_value,
            reconstruction,
            cleaning_speed_value,
            damping_factor_value,
            gamma_value,
            config,
            simulation_params,
            registered_variables,
            correction_mask=native_mask,
        )

    return diffable_pallas_call_n(
        (
            stage_primitive_state,
            base_primitive_state if has_base else placeholder,
            correction_mask if has_mask else placeholder,
            jnp.asarray(stage_time_step, dtype=dtype),
            jnp.asarray(cleaning_speed, dtype=dtype),
            jnp.asarray(damping_factor, dtype=dtype),
            jnp.asarray(gamma, dtype=dtype),
            params,
        ),
        pallas_branch=pallas_branch,
        native_branch=native_branch,
    )


def _fv_stage_pallas(
    stage_primitive_state,
    base_primitive_state,
    stage_time_step,
    reconstruction: int,
    cleaning_speed,
    damping_factor,
    gamma,
    config: SimulationConfig,
    params: SimulationParams,
    registered_variables: RegisteredVariables,
):
    """
    One stage on the Pallas backend, including AthenaPK's first-order flux
    correction when it is configured.

    The flux correction mirrors AthenaPK's attempts: after an evaluation, the
    cells whose update lost positivity are added to the correction mask and
    the stage is re-evaluated with first-order fluxes around them (in the last
    attempt only density failures are added). An attempt that flags no new
    cell is skipped, so a stage without positivity problems costs one kernel
    evaluation and a reduction.

    Args:
        stage_primitive_state: The primitive state the fluxes are computed from.
        base_primitive_state: ``W^n`` (``None`` in the predictor stage, where it
            is the stage state).
        stage_time_step: The stage's time-step weight ``beta * dt``.
        reconstruction: ``DONOR_CELL`` or ``PIECEWISE_LINEAR``.
        cleaning_speed: The GLM cleaning speed (zero for hydrodynamics).
        damping_factor: The stage's psi damping factor.
        gamma: The adiabatic index.
        config: The simulation configuration.
        params: The simulation parameters.
        registered_variables: The registered variables.

    Returns:
        The primitive state after the stage (ghost cells not updated).
    """
    def evaluate(correction_mask, report_failures, inputs):
        """One kernel evaluation with the given correction mask."""
        stage_state, base_state, time_step, speed, damping, adiabatic_index, stage_params = inputs
        return _fv_stage_pallas_once(
            stage_state,
            base_state,
            correction_mask,
            time_step,
            speed,
            damping,
            adiabatic_index,
            reconstruction,
            report_failures,
            config,
            stage_params,
            registered_variables,
        )

    inputs = (stage_primitive_state, base_primitive_state, stage_time_step, cleaning_speed, damping_factor, gamma,
              params)
    if not config.solver_config.first_order_flux_correction:
        return evaluate(None, False, inputs)

    def corrected_state_and_mask(inputs):
        """The corrected stage and its final correction mask. The attempts run in a while loop, which stops at the
        first attempt that flags no new cell: a stage without failures costs one evaluation and one reduction, and
        no state is carried through a conditional (a conditional that passes the state through copies it)."""
        primitive_state, failure_codes = evaluate(None, True, inputs)

        def flagged(failure_codes, correction_mask, attempt):
            return jnp.where(_newly_flagged_cells(failure_codes, attempt), 1.0, correction_mask)

        def has_new_cells(carry):
            attempt, correction_mask, new_mask, _, _ = carry
            return (attempt < NUM_FLUX_CORRECTION_ATTEMPTS) & jnp.any(new_mask != correction_mask)

        def next_attempt(carry):
            attempt, _, new_mask, _, _ = carry
            primitive_state, failure_codes = evaluate(new_mask, True, inputs)
            return attempt + 1, new_mask, flagged(failure_codes, new_mask, attempt + 1), primitive_state, failure_codes

        no_cells = jnp.zeros_like(failure_codes)
        attempt = jnp.zeros((), jnp.int32)
        carry = (attempt, no_cells, flagged(failure_codes, no_cells, attempt), primitive_state, failure_codes)
        _, correction_mask, _, primitive_state, _ = jax.lax.while_loop(has_new_cells, next_attempt, carry)
        return primitive_state, correction_mask

    @jax.custom_jvp
    def corrected_stage(inputs):
        """The stage with the flux correction."""
        return corrected_state_and_mask(inputs)[0]

    @corrected_stage.defjvp
    def corrected_stage_jvp(primals, tangents):
        """The derivative of the evaluation with the final correction mask (the mask is piecewise constant)."""
        primitive_state, correction_mask = corrected_state_and_mask(primals[0])
        _, tangent = jax.jvp(lambda inputs: evaluate(correction_mask, True, inputs)[0], primals, tangents)
        return primitive_state, tangent

    return corrected_stage(inputs)


# -------------------------------------------------------------
# =================== ↑ Stage entry points ↑ ==================
# -------------------------------------------------------------
