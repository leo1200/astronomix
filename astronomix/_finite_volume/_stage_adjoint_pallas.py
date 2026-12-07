"""
The adjoint kernels of the fused stage kernel (``_stage_pallas.py``): the
reverse mode of a finite-volume stage on the Pallas backend with
``BackendConfig.pallas_adjoint``.

The stage maps the primitive state ``W`` it computes the fluxes from, the base
state ``W^n`` and the scalars ``beta dt``, ``c_h`` (cleaning speed) and the psi
damping factor to

    D_i  = sum_d (F_{i+1/2,d} - F_{i-1/2,d})
    U_i  = U(W^n_i) - beta dt D_i / dx,   U_i[psi] *= damping
    W'_i = W(U_i)

For a cotangent ``W'bar`` of the result, three kernels give the cotangents of
the inputs without a tape (every forward value they need is recomputed in the
kernel) and without a scatter (every kernel writes its own cells only):

  cell kernel    per cell: D_i as in the forward kernel, then the vjp of the
                 pointwise tail ``(D_i, W^n_i, beta dt, damping) -> W'_i``:
                 ``Dbar_i``, ``W^n bar_i`` and the cells' parts of the
                 cotangents of ``beta dt`` and of the damping factor
  face kernel    per axis, per face k + 1/2 (index k): its flux cotangent
                 ``Dbar_k - Dbar_{k+1}``, and the vjp of the Riemann flux with
                 respect to the two face states and ``c_h``; at a face of the
                 flux correction (its LLF flux of the donor-cell states) the
                 face states are the cells themselves
  gather kernel  per axis, per cell j: the vjp of the reconstruction
                 (``_limited_slopes``, with the derivative rule of the van Leer
                 limiter) of the cells j - 1, j, j + 1 against the cotangents of
                 their face values, read at j, added to the cotangent of the
                 axes before (in place)

The kernels call the same elementwise functions as the forward kernel and the
native stage (``jax.vjp`` of them inside the kernel), so the derivative is that
of the native stage, to rounding. The flux-correction mask is a constant of
the derivative, as in the native tangent; the kernels that evaluate the LLF
fluxes as well run only when the mask flags a cell. ``gamma``, the floors and
the parameters of a barotropic law are constants of the derivative (as in the
adjoint kernels of the finite-difference scheme).

The kernels index periodically. The ghost-cell layout runs on the padded state
extended by edge copies to extents a block tiles: the stage's output cotangent
is zero outside the interior (the boundary handler overwrites those cells
after the stage), so every face between two cells outside the interior gets a
zero cotangent and the periodic kernels give the cotangents of the interior
and of the ghost cells the stage reads. That holds for open, reflective,
periodic and fixed boundaries; a boundary that leaves ghost cells as the stage
wrote them (``MHD_JET_BOUNDARY`` outside the nozzle, a periodic boundary on one
side only) has undefined ghost cells after the forward predictor as well. In
this layout the kernels skip cells, faces and reconstructions whose cotangents
are zero, so that values the stage does not read (the corner ghost cells) need
not be finite.
"""

# general
from functools import partial

# jax
import jax
import jax.numpy as jnp

# astronomix constants
from astronomix.option_classes.simulation_config import (
    DONOR_CELL,
    GHOST_CELLS,
    LAX_FRIEDRICHS,
)

# astronomix containers
from astronomix.option_classes.simulation_config import SimulationConfig
from astronomix.option_classes.simulation_params import SimulationParams
from astronomix.variable_registry.registered_variables import RegisteredVariables

# astronomix functions
from astronomix._fluid_equations._equation_of_state import is_barotropic
from astronomix._finite_volume._interface_frame import _interface_frame_indices
from astronomix._finite_volume._reconstruction import _limited_slopes
from astronomix._finite_volume._stage import (
    _conserved_components_from_primitive,
    _primitive_components_from_conserved,
)
from astronomix._finite_volume._stage_pallas import (
    _block_cell_indices,
    _kernel_barotropic_law,
    _kernel_interface_flux,
    _stage_flux_difference,
    _stencil_reader,
)
from astronomix._pallas_helpers import (
    _as_3tuple_block_shape,
    _pallas_call_sharded,
    _pallas_compiler_params,
    _shard_cells,
    _tiling_grid,
    pl,
)


#: The multiple the extents of the ghost-cell layout are rounded up to, per dimensionality: the default block
#: then tiles the extended grid with at least 32 cells (3D: (2, 8, 8) at worst, 2D: (8, 16), 1D: 32).
GHOST_LAYOUT_MULTIPLE = {1: 32, 2: 16, 3: 8}


# -------------------------------------------------------------
# ===================== ↓ Support predicate ↓ =================
# -------------------------------------------------------------


def _fv_stage_adjoint_supported(state, config: SimulationConfig, registered_variables: RegisteredVariables) -> bool:
    """
    Whether the adjoint kernels hold the stage of a configuration whose forward
    stage runs the fused kernel (``_fv_stage_pallas_supported``): not with the
    extended Dedner source (a stencil source in the pointwise tail) and not
    with state rows outside the frame of an interface (carried densities).
    On a device mesh every kernel runs on the shards with its own halos.

    Args:
        state: The (padded) primitive state.
        config: The simulation configuration.
        registered_variables: The registered variables.

    Returns:
        True if the adjoint kernels can run.
    """
    if config.mhd and config.solver_config.glm_extended_source:
        return False
    num_vars = int(state.shape[0])
    for axis in range(1, int(config.dimensionality) + 1):
        frame_indices = _interface_frame_indices(axis, config, registered_variables)
        frame_rows = {index for index in frame_indices if index is not None}
        if frame_rows != set(range(num_vars)):
            return False
    return True


# -------------------------------------------------------------
# ===================== ↑ Support predicate ↑ =================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ======================= ↓ Kernel calls ↓ ====================
# -------------------------------------------------------------


def _adjoint_block_extents(extents, config: SimulationConfig):
    """
    The block of the adjoint kernels on the cells they write: the configured
    block where it tiles them, else the default block. The forward kernel's
    block tiles the interior, which in the ghost-cell layout is not the work
    layout of the adjoint (the padded extents rounded up to
    ``GHOST_LAYOUT_MULTIPLE``, which the default block tiles); the adjoint's
    block is free, as no forward value is shared between the kernels.

    Args:
        extents: The extents of the cells the kernels write.
        config: The simulation configuration.

    Returns:
        The block shape as a 3-tuple.
    """
    ndim = int(config.dimensionality)
    configured = _as_3tuple_block_shape(config.backend_config.pallas_block_shape, ndim, spatial_shape=extents)
    if all(extent % block == 0 and extent >= block for extent, block in zip(extents, configured[:ndim])):
        return configured
    return _as_3tuple_block_shape(None, ndim, spatial_shape=extents)


def _adjoint_grid(state, config: SimulationConfig):
    """
    The cells the adjoint kernels write (the work layout of the state, on a
    device mesh the cells of the shard that ``state`` holds with its halo), the
    block extents and the grid.
    """
    ndim = int(config.dimensionality)
    extents = _shard_cells(state.shape[1:])[1]
    block_extents = _adjoint_block_extents(extents, config)
    grid = _tiling_grid(extents, block_extents[:ndim], "finite-volume stage adjoint")
    return extents, block_extents, grid


def _adjoint_pallas_call(
    kernel,
    inputs,
    num_scalars: int,
    out_rows,
    state,
    config: SimulationConfig,
    name: str,
    input_output_aliases=None,
):
    """
    Call a kernel of this module: the state-shaped inputs whole (read with
    explicit indices), ``num_scalars`` scalar inputs after them, and outputs of
    ``out_rows`` rows (one entry per output) written block by block.

    Args:
        kernel: The kernel body.
        inputs: The state-shaped inputs, then the scalar inputs.
        num_scalars: The number of scalar inputs.
        out_rows: The number of rows of every output.
        state: The (work layout of the) stage state: the grid and the dtype.
        config: The simulation configuration.
        name: The name of the kernel.
        input_output_aliases: Optional aliases of inputs to outputs.

    Returns:
        The tuple of the outputs.
    """
    ndim = int(config.dimensionality)
    spatial_shape, block_extents, grid = _adjoint_grid(state, config)
    arrays = inputs[: len(inputs) - num_scalars]
    in_specs = [pl.BlockSpec(array.shape, lambda *ids, rank=array.ndim: (0,) * rank) for array in arrays]
    in_specs += [pl.BlockSpec((), lambda *ids: ())] * num_scalars
    out_shape = tuple(jax.ShapeDtypeStruct((rows,) + spatial_shape, state.dtype) for rows in out_rows)
    out_specs = tuple(
        pl.BlockSpec((rows,) + tuple(block_extents[:ndim]), lambda *ids: (0,) + tuple(ids[:ndim]))
        for rows in out_rows
    )
    keyword_arguments = {}
    compiler_params = _pallas_compiler_params(config)
    if compiler_params is not None:
        keyword_arguments["compiler_params"] = compiler_params
    outputs = pl.pallas_call(
        kernel,
        out_shape=out_shape,
        grid=grid,
        in_specs=in_specs,
        out_specs=out_specs,
        input_output_aliases=input_output_aliases or {},
        interpret=config.backend_config.pallas_interpret,
        name=name,
        **keyword_arguments,
    )(*inputs)
    return outputs


def _program_reader(state, config: SimulationConfig):
    """Inside a kernel: the periodic stencil read at the cells of the running program."""
    ndim = int(config.dimensionality)
    written_extents, block_extents, _ = _adjoint_grid(state, config)
    return _stencil_reader(_block_cell_indices(block_extents, ndim, 0), written_extents, periodic=True)


def _sharded_adjoint_call(build, arrays, scalars, input_halos, num_outputs: int, config: SimulationConfig):
    """
    Run the kernel build ``build(*arrays, *scalars)`` through
    ``_pallas_call_sharded``: on one device directly, on a device mesh on every
    shard, each state-shaped input with its own halo (``input_halos``, per
    input a per-axis tuple: the reach of the kernel's reads of that input).

    Args:
        build: The kernel build on (possibly halo-padded) local arrays.
        arrays: The state-shaped inputs.
        scalars: The scalar inputs (replicated).
        input_halos: The halo of every state-shaped input.
        num_outputs: The number of state-shaped outputs.
        config: The simulation configuration.

    Returns:
        The output (a tuple for more than one).
    """
    ndim = int(config.dimensionality)
    halo = tuple(max(input_halo[axis] for input_halo in input_halos) for axis in range(ndim))
    block_shape = _as_3tuple_block_shape(
        config.backend_config.pallas_block_shape,
        ndim,
        spatial_shape=arrays[0].shape[1:],
    )
    return _pallas_call_sharded(
        build,
        state_inputs=tuple(arrays),
        other_args=tuple(scalars),
        halo=halo,
        block_shape=block_shape[:ndim],
        num_state_outputs=num_outputs,
        input_halos=tuple(input_halos),
        local_output=True,
    )


def _axis_halo(reach: int, axis: int, ndim: int):
    """A halo of ``reach`` cells along ``axis`` and none along the other axes."""
    return tuple(reach if other == axis else 0 for other in range(ndim))


def _write_rows(out_ref, first_row, values):
    """Write the tiles ``values`` to the rows of ``out_ref`` from ``first_row`` on."""
    for row, value in enumerate(values, start=first_row):
        out_ref[(row,) + (slice(None),) * (out_ref.ndim - 1)] = value


def _any_nonzero(values):
    """Where any of the tiles ``values`` is not zero (a NaN counts as not zero)."""
    active = values[0] != 0.0
    for value in values[1:]:
        active = active | (value != 0.0)
    return active


# -------------------------------------------------------------
# ======================= ↑ Kernel calls ↑ ====================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ======================= ↓ Cell kernel ↓ =====================
# -------------------------------------------------------------


def _cell_adjoint_pallas(
    stage_state,
    base_state,
    correction_mask,
    output_cotangent,
    scalars,
    *,
    reconstruction: int,
    guard_inactive: bool,
    config: SimulationConfig,
    registered_variables: RegisteredVariables,
):
    """
    The cell kernel: per cell the flux difference ``D_i`` of the forward kernel
    and the vjp of the pointwise tail of the stage against the output
    cotangent.

    Args:
        stage_state: The primitive state the fluxes are computed from.
        base_state: ``W^n``, or ``None`` when it is the stage state.
        correction_mask: ``None``, or the ``(1, *grid)`` correction mask.
        output_cotangent: The cotangent of the stage's result.
        scalars: ``beta dt``, ``c_h``, the damping factor, ``gamma``, the two
            floors and the parameters of a barotropic law (typed like the state).
        reconstruction: ``DONOR_CELL`` or ``PIECEWISE_LINEAR``.
        guard_inactive: Write zeros at a cell whose output cotangent is zero
            (the extended ghost-cell layout: there the stage's value is not
            needed, and a non-finite value would turn the zero into NaN).
        config: The simulation configuration.
        registered_variables: The registered variables.

    Returns:
        ``(rows, base_cotangent)``: ``rows`` holds ``Dbar`` (``num_vars`` rows)
        and the cells' parts of the cotangents of ``beta dt`` and of the damping
        factor (two rows); ``base_cotangent`` is the cotangent of the base state
        (of the stage state when it is its own base).
    """
    num_vars = int(stage_state.shape[0])
    ndim = int(config.dimensionality)
    has_base = base_state is not None
    has_mask = correction_mask is not None
    frame_indices_per_axis = [
        _interface_frame_indices(axis, config, registered_variables) for axis in range(1, ndim + 1)
    ]

    def build(*arguments):
        """The kernel on one (possibly halo-padded) shard."""
        local_stage = arguments[0]

        def kernel(*refs):
            refs = list(refs)
            stage_ref = refs.pop(0)
            base_ref = refs.pop(0) if has_base else stage_ref
            mask_ref = refs.pop(0) if has_mask else None
            cotangent_ref = refs.pop(0)
            scalar_values = [refs.pop(0)[()] for _ in scalars]
            rows_ref, base_cotangent_ref = refs
            time_step, cleaning_speed, damping_factor, gamma, density_floor, pressure_floor = scalar_values[:6]
            barotropic_law = _kernel_barotropic_law(tuple(scalar_values[6:]), config)
            load = _program_reader(local_stage, config)

            def interface_flux(left_values, right_values, frame_indices, riemann_solver):
                return _kernel_interface_flux(
                    left_values,
                    right_values,
                    frame_indices,
                    riemann_solver,
                    gamma,
                    cleaning_speed,
                    barotropic_law,
                    config,
                    registered_variables,
                )

            # The forward values: the flux difference exactly as the forward kernel forms it. A vjp is not needed for
            # it: the face values die once the difference is formed, which keeps the kernel at the forward's registers.
            flux_difference, _ = _stage_flux_difference(
                load,
                stage_ref,
                mask_ref,
                reconstruction,
                interface_flux,
                frame_indices_per_axis,
                config,
                num_vars,
            )
            base_primitive = [load(base_ref, variable, 0, 0) for variable in range(num_vars)]
            cotangent = [load(cotangent_ref, variable, 0, 0) for variable in range(num_vars)]
            zero_tile = jnp.zeros_like(cotangent[0])

            def pointwise_tail(flux_difference, base_primitive, time_step_tile, damping_tile):
                """The stage after the flux difference: update, psi damping, conversion (as the forward kernel)."""
                base_conserved = _conserved_components_from_primitive(base_primitive, gamma, config, registered_variables)
                conserved = [
                    base_conserved[variable] - time_step_tile * (flux_difference[variable] / config.grid_spacing)
                    for variable in range(num_vars)
                ]
                if config.mhd:
                    psi_index = registered_variables.magnetic_psi_index
                    conserved[psi_index] = conserved[psi_index] * damping_tile
                return _primitive_components_from_conserved(
                    conserved,
                    gamma,
                    density_floor,
                    pressure_floor,
                    config,
                    registered_variables,
                )

            # The scalars enter as tiles, so that their cotangents are per-cell parts (summed outside).
            _, tail_vjp = jax.vjp(
                pointwise_tail,
                flux_difference,
                base_primitive,
                zero_tile + time_step,
                zero_tile + damping_factor,
            )
            flux_difference_bar, base_bar, time_step_bar, damping_bar = tail_vjp(cotangent)
            cell_rows = list(flux_difference_bar) + [time_step_bar, damping_bar]
            base_rows = list(base_bar)
            if guard_inactive:
                active = _any_nonzero(cotangent)
                cell_rows = [jnp.where(active, value, jnp.zeros_like(value)) for value in cell_rows]
                base_rows = [jnp.where(active, value, jnp.zeros_like(value)) for value in base_rows]
            _write_rows(rows_ref, 0, cell_rows)
            _write_rows(base_cotangent_ref, 0, base_rows)

        return _adjoint_pallas_call(
            kernel,
            list(arguments),
            len(scalars),
            (num_vars + 2, num_vars),
            local_stage,
            config,
            name,
        )

    array_inputs = [stage_state] + ([base_state] if has_base else []) + ([correction_mask] if has_mask else [])
    array_inputs.append(output_cotangent)
    base_name = "base_state" if has_base else "own_base"
    name = f"fv_stage_adjoint_cells_{base_name}_reconstruction_{reconstruction}" + ("_corrected" if has_mask else "")
    # The stage state is read across the faces of every axis, the mask at the neighbours, the rest at the cell.
    stencil_reach = 1 if reconstruction == DONOR_CELL else 2
    input_halos = (
        [(stencil_reach,) * ndim]
        + ([(0,) * ndim] if has_base else [])
        + ([(1,) * ndim] if has_mask else [])
        + [(0,) * ndim]
    )
    return _sharded_adjoint_call(build, array_inputs, scalars, input_halos, 2, config)


# -------------------------------------------------------------
# ======================= ↑ Cell kernel ↑ =====================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ======================= ↓ Face kernel ↓ =====================
# -------------------------------------------------------------


def _face_adjoint_pallas(
    stage_state,
    cell_rows,
    correction_mask,
    scalars,
    *,
    axis: int,
    reconstruction: int,
    guard_inactive: bool,
    config: SimulationConfig,
    registered_variables: RegisteredVariables,
):
    """
    The face kernel of one axis: per face k + 1/2 (written at k) the cotangents
    of its two face states and the face's part of the cotangent of ``c_h``.

    Args:
        stage_state: The primitive state the fluxes are computed from.
        cell_rows: The rows of the cell kernel (``Dbar`` first).
        correction_mask: ``None``, or the ``(1, *grid)`` correction mask.
        scalars: The scalars of the cell kernel.
        axis: The spatial axis (0-based) of the faces.
        reconstruction: ``DONOR_CELL`` or ``PIECEWISE_LINEAR``.
        guard_inactive: Write zeros at a face whose flux cotangent is
            zero (the extended ghost-cell layout, where such faces lie between
            cells the stage does not write and their vjp is not needed).
        config: The simulation configuration.
        registered_variables: The registered variables.

    Returns:
        ``2 num_vars + 1`` rows: the cotangent of the left face state, of the
        right face state (both indexed like the state; at a corrected face of
        the donor-cell states, i.e. of the cells k and k + 1), and of ``c_h``.
    """
    num_vars = int(stage_state.shape[0])
    ndim = int(config.dimensionality)
    has_mask = correction_mask is not None
    frame_indices = _interface_frame_indices(axis + 1, config, registered_variables)
    limiter = config.solver_config.limiter

    def build(*arguments):
        """The kernel on one (possibly halo-padded) shard."""
        local_stage = arguments[0]

        def kernel(*refs):
            refs = list(refs)
            stage_ref = refs.pop(0)
            rows_ref = refs.pop(0)
            mask_ref = refs.pop(0) if has_mask else None
            scalar_values = [refs.pop(0)[()] for _ in scalars]
            (out_ref,) = refs
            _, cleaning_speed, _, gamma = scalar_values[:4]
            barotropic_law = _kernel_barotropic_law(tuple(scalar_values[6:]), config)
            load = _program_reader(local_stage, config)

            offsets = (0, 1) if reconstruction == DONOR_CELL else (-1, 0, 1, 2)
            cells = {
                offset: [load(stage_ref, variable, axis, offset) for variable in range(num_vars)] for offset in offsets
            }
            # The face flux enters D_k with + and D_{k+1} with -.
            flux_cotangent = [
                load(rows_ref, variable, axis, 0) - load(rows_ref, variable, axis, 1) for variable in range(num_vars)
            ]
            if reconstruction == DONOR_CELL:
                left_state, right_state = cells[0], cells[1]
            else:
                # The left state is the right-face value of cell k, the right state the left-face value of cell k + 1.
                left_state = [
                    _limited_slopes(cells[-1][variable], cells[0][variable], cells[1][variable], limiter)[0]
                    for variable in range(num_vars)
                ]
                right_state = [
                    _limited_slopes(cells[0][variable], cells[1][variable], cells[2][variable], limiter)[1]
                    for variable in range(num_vars)
                ]
            speed_tile = jnp.zeros_like(cells[0][0]) + cleaning_speed

            def face_flux(left_values, right_values, speed, riemann_solver):
                return _kernel_interface_flux(
                    left_values,
                    right_values,
                    frame_indices,
                    riemann_solver,
                    gamma,
                    speed,
                    barotropic_law,
                    config,
                    registered_variables,
                )

            _, flux_vjp = jax.vjp(
                partial(face_flux, riemann_solver=config.solver_config.riemann_solver),
                left_state,
                right_state,
                speed_tile,
            )
            left_bar, right_bar, speed_bar = flux_vjp(flux_cotangent)
            left_bar, right_bar = list(left_bar), list(right_bar)

            if has_mask:
                # A face bordering a flagged cell takes the LLF flux of the donor-cell states.
                corrected = (load(mask_ref, 0, axis, 0) > 0.5) | (load(mask_ref, 0, axis, 1) > 0.5)
                _, first_order_vjp = jax.vjp(
                    partial(face_flux, riemann_solver=LAX_FRIEDRICHS),
                    cells[0],
                    cells[1],
                    speed_tile,
                )
                first_left_bar, first_right_bar, first_speed_bar = first_order_vjp(flux_cotangent)
                left_bar = [jnp.where(corrected, first, high) for first, high in zip(first_left_bar, left_bar)]
                right_bar = [jnp.where(corrected, first, high) for first, high in zip(first_right_bar, right_bar)]
                speed_bar = jnp.where(corrected, first_speed_bar, speed_bar)

            values = left_bar + right_bar + [speed_bar]
            if guard_inactive:
                # Outside the interior of the ghost-cell layout the vjp of a face between two cells the stage does not
                # write is not needed (its flux cotangent is zero), and the extended cells may hold states whose
                # derivatives are not finite.
                active = _any_nonzero(flux_cotangent)
                values = [jnp.where(active, value, jnp.zeros_like(value)) for value in values]
            _write_rows(out_ref, 0, values)

        (face_rows,) = _adjoint_pallas_call(
            kernel,
            list(arguments),
            len(scalars),
            (2 * num_vars + 1,),
            local_stage,
            config,
            name,
        )
        return face_rows

    array_inputs = [stage_state, cell_rows] + ([correction_mask] if has_mask else [])
    name = f"fv_stage_adjoint_faces_axis_{axis}_reconstruction_{reconstruction}" + ("_corrected" if has_mask else "")
    # A face reads the cells k - 1 ... k + 2 (donor cell: k, k + 1) and the cell rows and the mask at k, k + 1.
    stencil_reach = 1 if reconstruction == DONOR_CELL else 2
    input_halos = [_axis_halo(stencil_reach, axis, ndim), _axis_halo(1, axis, ndim)]
    input_halos += [_axis_halo(1, axis, ndim)] if has_mask else []
    return _sharded_adjoint_call(build, array_inputs, scalars, input_halos, 1, config)


# -------------------------------------------------------------
# ======================= ↑ Face kernel ↑ =====================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ====================== ↓ Gather kernel ↓ ====================
# -------------------------------------------------------------


def _gather_adjoint_pallas(
    stage_state,
    face_rows,
    correction_mask,
    accumulator,
    *,
    axis: int,
    reconstruction: int,
    guard_inactive: bool,
    config: SimulationConfig,
):
    """
    The gather kernel of one axis: per cell j the cotangent the face states of
    the axis pass back to it, added to ``accumulator`` (in place).

    Cell c's reconstruction gives its right-face value (the left state of the
    face c + 1/2, cotangent ``Lbar[c]``) and its left-face value (the right
    state of the face c - 1/2, cotangent ``Rbar[c - 1]``) from the cells
    c - 1, c, c + 1; the cell j collects the vjps of the reconstructions of
    j - 1, j and j + 1. A corrected face passes its cotangent to its donor cell
    directly.

    Args:
        stage_state: The primitive state the fluxes are computed from.
        face_rows: The rows of the face kernel of the axis.
        correction_mask: ``None``, or the ``(1, *grid)`` correction mask.
        accumulator: The cotangent so far (aliased to the result), or ``None``.
        axis: The spatial axis (0-based).
        reconstruction: ``DONOR_CELL`` or ``PIECEWISE_LINEAR``.
        guard_inactive: Skip the vjp of a reconstruction whose two face
            values have zero cotangents (the extended ghost-cell layout: there
            the cells may hold states whose derivatives are not finite).
        config: The simulation configuration.

    Returns:
        The cotangent of the stage state with the axis added.
    """
    num_vars = int(stage_state.shape[0])
    ndim = int(config.dimensionality)
    has_mask = correction_mask is not None and reconstruction != DONOR_CELL
    has_accumulator = accumulator is not None
    limiter = config.solver_config.limiter

    def build(*arguments):
        """The kernel on one (possibly halo-padded) shard."""
        local_stage = arguments[0]

        def kernel(*refs):
            refs = list(refs)
            stage_ref = refs.pop(0)
            face_ref = refs.pop(0)
            mask_ref = refs.pop(0) if has_mask else None
            accumulator_ref = refs.pop(0) if has_accumulator else None
            (out_ref,) = refs
            load = _program_reader(local_stage, config)

            total = [None] * num_vars
            if has_accumulator:
                total = [load(accumulator_ref, variable, axis, 0) for variable in range(num_vars)]

            def add(variable, value):
                total[variable] = value if total[variable] is None else total[variable] + value

            if reconstruction == DONOR_CELL:
                for variable in range(num_vars):
                    add(variable, load(face_ref, variable, axis, 0) + load(face_ref, num_vars + variable, axis, -1))
                _write_rows(out_ref, 0, total)
                return

            if has_mask:
                flagged = {offset: load(mask_ref, 0, axis, offset) > 0.5 for offset in range(-2, 3)}
                # The face k + 1/2 (relative index k) is corrected if a cell next to it is flagged.
                corrected = {face: flagged[face] | flagged[face + 1] for face in range(-2, 2)}

            def slope_vjp(cell_minus, cell, cell_plus, right_face_bar, left_face_bar):
                """The cotangents of the three cells of one reconstruction for those of its two face values."""
                _, reconstruction_vjp = jax.vjp(
                    lambda minus, center, plus: _limited_slopes(minus, center, plus, limiter),
                    cell_minus,
                    cell,
                    cell_plus,
                )
                return reconstruction_vjp((right_face_bar, left_face_bar))

            for variable in range(num_vars):
                cells = {offset: load(stage_ref, variable, axis, offset) for offset in range(-2, 3)}
                for center in (-1, 0, 1):
                    right_face_bar = load(face_ref, variable, axis, center)
                    left_face_bar = load(face_ref, num_vars + variable, axis, center - 1)
                    if has_mask:
                        zero = jnp.zeros_like(right_face_bar)
                        if center == 0:
                            # The donor-cell states of corrected faces are the cell itself.
                            add(variable, jnp.where(corrected[0], right_face_bar, zero))
                            add(variable, jnp.where(corrected[-1], left_face_bar, zero))
                        right_face_bar = jnp.where(corrected[center], zero, right_face_bar)
                        left_face_bar = jnp.where(corrected[center - 1], zero, left_face_bar)
                    minus_bar, center_bar, plus_bar = slope_vjp(
                        cells[center - 1],
                        cells[center],
                        cells[center + 1],
                        right_face_bar,
                        left_face_bar,
                    )
                    # The cell j is the right neighbour of j - 1, the centre of j and the left neighbour of j + 1.
                    contribution = {-1: plus_bar, 0: center_bar, 1: minus_bar}[center]
                    if guard_inactive:
                        active = _any_nonzero([right_face_bar, left_face_bar])
                        contribution = jnp.where(active, contribution, jnp.zeros_like(contribution))
                    add(variable, contribution)
            _write_rows(out_ref, 0, total)

        (result,) = _adjoint_pallas_call(
            kernel,
            list(arguments),
            0,
            (num_vars,),
            local_stage,
            config,
            name,
            aliases,
        )
        return result

    array_inputs = [stage_state, face_rows] + ([correction_mask] if has_mask else [])
    aliases = None
    if has_accumulator:
        aliases = {len(array_inputs): 0}
        array_inputs.append(accumulator)
    name = f"fv_stage_adjoint_gather_axis_{axis}_reconstruction_{reconstruction}" + ("_corrected" if has_mask else "")
    # A cell reads the cells j - 2 ... j + 2 and the faces j - 2 ... j + 1 (donor cell: j - 1, j), the mask at
    # j - 2 ... j + 2, and its own accumulated cotangent.
    # The donor-cell gather does not read the stage state (no reconstruction to differentiate).
    face_reach = 1 if reconstruction == DONOR_CELL else 2
    stage_reach = 0 if reconstruction == DONOR_CELL else 2
    input_halos = [_axis_halo(stage_reach, axis, ndim), _axis_halo(face_reach, axis, ndim)]
    input_halos += [_axis_halo(2, axis, ndim)] if has_mask else []
    input_halos += [(0,) * ndim] if has_accumulator else []
    return _sharded_adjoint_call(build, array_inputs, (), input_halos, 1, config)


# -------------------------------------------------------------
# ====================== ↑ Gather kernel ↑ ====================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ======================= ↓ Stage adjoint ↓ ===================
# -------------------------------------------------------------


def _ghost_work_layout(config: SimulationConfig, spatial_shape):
    """
    The ghost-cell layout: the extents of the work layout (the padded extents
    rounded up to ``GHOST_LAYOUT_MULTIPLE``) and the interior of the padded
    state; ``None`` for the periodic-roll layout.
    """
    if config.boundary_handling != GHOST_CELLS:
        return None
    multiple = GHOST_LAYOUT_MULTIPLE[int(config.dimensionality)]
    work_extents = tuple(-(-int(extent) // multiple) * multiple for extent in spatial_shape)
    num_ghost_cells = config.num_ghost_cells
    interior = tuple(slice(num_ghost_cells, int(extent) - num_ghost_cells) for extent in spatial_shape)
    return work_extents, interior


def _fv_stage_vjp_pallas(
    stage_state,
    base_state,
    correction_mask,
    stage_time_step,
    cleaning_speed,
    damping_factor,
    gamma,
    output_cotangent,
    *,
    reconstruction: int,
    config: SimulationConfig,
    params: SimulationParams,
    registered_variables: RegisteredVariables,
):
    """
    The reverse mode of the stage (``_stage_pallas._fv_stage_pallas``) through
    the adjoint kernels: the cell kernel, then per axis the face and the
    gather kernel.

    Args:
        stage_state: The primitive state the fluxes are computed from.
        base_state: ``W^n``, or ``None`` when it is the stage state.
        correction_mask: ``None``, or the final ``(1, *grid)`` correction mask
            of the forward stage.
        stage_time_step: The stage's time-step weight ``beta * dt``.
        cleaning_speed: The GLM cleaning speed.
        damping_factor: The stage's psi damping factor.
        gamma: The adiabatic index (a constant of the derivative).
        output_cotangent: The cotangent of the stage's result.
        reconstruction: ``DONOR_CELL`` or ``PIECEWISE_LINEAR``.
        config: The simulation configuration.
        params: The simulation parameters (floors and the barotropic law).
        registered_variables: The registered variables.

    Returns:
        The cotangents of the stage state, of the base state (``None`` without
        one), of ``beta dt``, of ``c_h`` and of the damping factor.
    """
    num_vars = int(stage_state.shape[0])
    ndim = int(config.dimensionality)
    dtype = stage_state.dtype
    has_base = base_state is not None
    spatial_shape = tuple(int(extent) for extent in stage_state.shape[1:])

    # -------------------------------------------------------------
    # ====================== ↓ Work layout ↓ ======================
    # -------------------------------------------------------------

    # The ghost-cell layout runs periodically on the padded state, extended by
    # edge copies (physical states, so that every recomputed face stays
    # finite); the output cotangent and the mask are zero outside the interior.
    ghost_layout = _ghost_work_layout(config, spatial_shape)
    if ghost_layout is not None:
        work_extents, interior = ghost_layout
        widths = [(0, 0)] + [(0, work - extent) for work, extent in zip(work_extents, spatial_shape)]
        inside = jnp.zeros(spatial_shape, dtype=bool).at[interior].set(True)

        def extended(array):
            """The array extended by edge copies."""
            return None if array is None else jnp.pad(array, widths, mode="edge")

        def extended_interior(array):
            """The array zero outside the interior, extended by zeros."""
            return None if array is None else jnp.pad(jnp.where(inside[None], array, 0.0), widths)

        def stripped(array):
            """The cotangent on the padded state (the extension removed)."""
            return array[(slice(None),) + tuple(slice(0, extent) for extent in spatial_shape)]

        stage_state = extended(stage_state)
        base_state = extended(base_state)
        output_cotangent = extended_interior(output_cotangent)
        correction_mask = extended_interior(correction_mask)
    else:

        def stripped(array):
            """The periodic-roll layout is the work layout."""
            return array

    # -------------------------------------------------------------
    # ====================== ↑ Work layout ↑ ======================
    # -------------------------------------------------------------

    # -------------------------------------------------------------
    # ======================== ↓ Kernels ↓ ========================
    # -------------------------------------------------------------

    law_parameters = ()
    if is_barotropic(config):
        law_parameters = (params.isothermal_sound_speed, params.polytropic_constant, params.polytropic_exponent)
    scalar_values = (
        stage_time_step,
        cleaning_speed,
        damping_factor,
        gamma,
        params.minimum_density,
        params.minimum_pressure,
    ) + law_parameters
    scalars = tuple(jnp.asarray(value, dtype=dtype) for value in scalar_values)
    # In the ghost-cell layout the kernels skip what lies outside the stage's reach (cells and faces with zero
    # cotangents), where the padded and extended state need not be finite (for example the corner ghost cells,
    # which no interior update reads).
    guard_inactive = ghost_layout is not None

    def adjoint(mask):
        """The kernels with the correction mask ``mask`` (``None``: no corrected face)."""
        cell_rows, base_bar = _cell_adjoint_pallas(
            stage_state,
            base_state,
            mask,
            output_cotangent,
            scalars,
            reconstruction=reconstruction,
            guard_inactive=guard_inactive,
            config=config,
            registered_variables=registered_variables,
        )
        # In the predictor the base is the stage state: its cotangent starts the sum over the axes.
        accumulator = None if has_base else base_bar
        speed_bar = jnp.zeros((), dtype)
        for axis in range(ndim):
            face_rows = _face_adjoint_pallas(
                stage_state,
                cell_rows,
                mask,
                scalars,
                axis=axis,
                reconstruction=reconstruction,
                guard_inactive=guard_inactive,
                config=config,
                registered_variables=registered_variables,
            )
            speed_bar = speed_bar + jnp.sum(face_rows[2 * num_vars])
            accumulator = _gather_adjoint_pallas(
                stage_state,
                face_rows,
                mask,
                accumulator,
                axis=axis,
                reconstruction=reconstruction,
                guard_inactive=guard_inactive,
                config=config,
            )
        stage_bar = stripped(accumulator)
        base_bar = stripped(base_bar) if has_base else jnp.zeros_like(stage_bar)
        time_step_bar = jnp.sum(cell_rows[num_vars])
        damping_bar = jnp.sum(cell_rows[num_vars + 1])
        return stage_bar, base_bar, time_step_bar, speed_bar, damping_bar

    # -------------------------------------------------------------
    # ======================== ↑ Kernels ↑ ========================
    # -------------------------------------------------------------

    # The variants that evaluate the LLF fluxes as well run only when the mask
    # flags a cell (the branches return new arrays only, so the conditional
    # copies no state).
    if correction_mask is None:
        stage_bar, base_bar, time_step_bar, speed_bar, damping_bar = adjoint(None)
    else:
        stage_bar, base_bar, time_step_bar, speed_bar, damping_bar = jax.lax.cond(
            jnp.any(correction_mask > 0.5),
            lambda: adjoint(correction_mask),
            lambda: adjoint(None),
        )
    return stage_bar, (base_bar if has_base else None), time_step_bar, speed_bar, damping_bar


# -------------------------------------------------------------
# ======================= ↑ Stage adjoint ↑ ===================
# -------------------------------------------------------------
