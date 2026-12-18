"""
The ghost-cell fills of the boundary handler: their values, and that a fill on a sharded axis needs no all-gather
of the whole state.

The fills write the ghost cells by masked selects (``astronomix._geometry._ghost_cells``). A scatter
(``state.at[ghosts].set(...)``) gives the same values, but GSPMD lowers it on a sharded axis to an all-gather of the
whole state along that axis, once per fill and so once per Runge-Kutta stage (a 32^3 finite-difference run over 4 x 2
devices gathered ``f32[5,40,20,40]`` from a ``[5,10,20,40]`` shard in every stage).

    JAX_PLATFORMS=cpu python -m pytest pytests/parallel/test_ghost_cell_fills.py
"""

# general
import re

# numerics
import numpy as np

# testing
import pytest

# jax
import jax
import jax.numpy as jnp
from jax.sharding import AxisType, NamedSharding, PartitionSpec

# astronomix constants
from astronomix import (
    FINITE_DIFFERENCE,
    OPEN_BOUNDARY,
    PERIODIC_BOUNDARY,
    REFLECTIVE_BOUNDARY,
)
from astronomix.option_classes.simulation_config import (
    FIXED_BOUNDARY,
    FIXED_BOUNDARY_OPEN_MOMENTUM,
    VARAXIS,
    XAXIS,
    YAXIS,
    ZAXIS,
    StaticFloatVector,
    StaticIntVector,
)

# astronomix containers
from astronomix import (
    BoundarySettings,
    BoundarySettings1D,
    FDSolverConfig,
    SimulationConfig,
    SimulationParams,
)
from astronomix.option_classes.simulation_params import FixedBoundaryState, FixedBoundaryState1D

# astronomix functions
from astronomix import finalize_config, get_registered_variables
from astronomix._fluid_equations._passive_scalars import _fill_scalar_ghost_cells
from astronomix._geometry.boundaries import _boundary_handler

NUM_CELLS = 8
NUM_VARS = 5


def _config(dimensionality, settings):
    """A finite-difference configuration with ghost cells and the per-axis boundaries ``settings``."""
    if dimensionality == 1:
        boundary_settings = BoundarySettings1D(*settings[0])
    else:
        axes = [BoundarySettings1D(*pair) for pair in settings]
        boundary_settings = BoundarySettings(*axes)
    config = SimulationConfig(
        dimensionality=dimensionality,
        box_size=StaticFloatVector(1.0, 1.0, 1.0),
        num_cells=StaticIntVector(NUM_CELLS, NUM_CELLS, NUM_CELLS),
        solver_mode=FINITE_DIFFERENCE,
        solver_config=FDSolverConfig(),
        boundary_settings=boundary_settings,
        progress_bar=False,
    )
    return finalize_config(config, (NUM_VARS,) + (NUM_CELLS,) * dimensionality)


def _fixed_states(dimensionality, rng):
    """Random fixed boundary states for every axis (left and right)."""
    def axis_states():
        return FixedBoundaryState1D(
            left_state=jnp.asarray(rng.random(NUM_VARS)), right_state=jnp.asarray(rng.random(NUM_VARS))
        )
    return FixedBoundaryState(x=axis_states(), y=axis_states(), z=axis_states())


def _reference_fill(state, config, params, settings):
    """The fills written as plain NumPy slice assignments (the semantics of the former scatters)."""
    state = np.array(state)
    ng = config.num_ghost_cells
    fixed = (params.fixed_boundary_state.x, params.fixed_boundary_state.y, params.fixed_boundary_state.z)
    for axis_index, (left, right) in enumerate(settings):
        axis = axis_index + 1
        moved = np.moveaxis(state, axis, 1)  # a view: assignments write into ``state``
        n = moved.shape[1]
        if left == PERIODIC_BOUNDARY and right == PERIODIC_BOUNDARY:
            moved[:, :ng] = moved[:, n - 2 * ng:n - ng]
            moved[:, n - ng:] = moved[:, ng:2 * ng]
            continue
        if left == OPEN_BOUNDARY:
            moved[:, :ng] = moved[:, ng:ng + 1]
        elif left == REFLECTIVE_BOUNDARY:
            block = moved[:, ng:2 * ng][:, ::-1].copy()
            block[axis] *= -1.0
            moved[:, :ng] = block
        elif left in (FIXED_BOUNDARY, FIXED_BOUNDARY_OPEN_MOMENTUM):
            moved[:, :ng] = np.asarray(fixed[axis_index].left_state).reshape((NUM_VARS,) + (1,) * (moved.ndim - 1))
            if left == FIXED_BOUNDARY_OPEN_MOMENTUM:
                moved[axis, :ng] = moved[axis, ng:ng + 1]
        if right == OPEN_BOUNDARY:
            moved[:, n - ng:] = moved[:, n - ng - 1:n - ng]
        elif right == REFLECTIVE_BOUNDARY:
            block = moved[:, n - 2 * ng:n - ng][:, ::-1].copy()
            block[axis] *= -1.0
            moved[:, n - ng:] = block
        elif right in (FIXED_BOUNDARY, FIXED_BOUNDARY_OPEN_MOMENTUM):
            moved[:, n - ng:] = np.asarray(fixed[axis_index].right_state).reshape(
                (NUM_VARS,) + (1,) * (moved.ndim - 1)
            )
            if right == FIXED_BOUNDARY_OPEN_MOMENTUM:
                moved[axis, n - ng:] = moved[axis, n - ng - 1:n - ng]
    return state


_PAIRS = [
    (OPEN_BOUNDARY, OPEN_BOUNDARY),
    (REFLECTIVE_BOUNDARY, OPEN_BOUNDARY),
    (PERIODIC_BOUNDARY, PERIODIC_BOUNDARY),
    (FIXED_BOUNDARY, REFLECTIVE_BOUNDARY),
    (OPEN_BOUNDARY, FIXED_BOUNDARY_OPEN_MOMENTUM),
]


@pytest.mark.parametrize("dimensionality", [2, 3])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_fills_equal_slice_assignments(dimensionality, dtype):
    """Every boundary type on every axis (each axis another pair) gives the values of plain slice assignments."""
    if dtype == jnp.float64 and not jax.config.jax_enable_x64:
        pytest.skip("64-bit floats are off")
    rng = np.random.default_rng(dimensionality)
    for shift in range(len(_PAIRS)):
        settings = [_PAIRS[(shift + axis) % len(_PAIRS)] for axis in range(dimensionality)]
        config = _config(dimensionality, settings)
        registered_variables = get_registered_variables(config)
        params = SimulationParams(fixed_boundary_state=_fixed_states(dimensionality, rng))
        padded = (NUM_CELLS + 2 * config.num_ghost_cells,) * dimensionality
        state = jnp.asarray(rng.standard_normal((NUM_VARS,) + padded), dtype=dtype)
        filled = _boundary_handler(state, config, registered_variables, params)
        assert filled.dtype == state.dtype
        expected = _reference_fill(state, config, params, settings)
        np.testing.assert_array_equal(np.asarray(filled), expected.astype(np.asarray(filled).dtype))


def test_one_dimensional_fills_equal_slice_assignments():
    """The flat 1D boundary settings."""
    rng = np.random.default_rng(1)
    for pair in _PAIRS[:4]:
        config = _config(1, [pair])
        registered_variables = get_registered_variables(config)
        params = SimulationParams(fixed_boundary_state=_fixed_states(1, rng))
        state = jnp.asarray(rng.standard_normal((NUM_VARS, NUM_CELLS + 2 * config.num_ghost_cells)), jnp.float32)
        filled = _boundary_handler(state, config, registered_variables, params)
        np.testing.assert_array_equal(np.asarray(filled), _reference_fill(state, config, params, [pair]))


def test_scalar_fills_copy_without_sign_change():
    """The passive-scalar fill: open, reflective (mirrored, no sign change) and periodic copies."""
    rng = np.random.default_rng(2)
    settings = [(OPEN_BOUNDARY, REFLECTIVE_BOUNDARY), (PERIODIC_BOUNDARY, PERIODIC_BOUNDARY),
                (REFLECTIVE_BOUNDARY, OPEN_BOUNDARY)]
    config = _config(3, settings)
    ng = config.num_ghost_cells
    scalars = jnp.asarray(rng.standard_normal((2,) + (NUM_CELLS + 2 * ng,) * 3), jnp.float32)
    filled = np.asarray(_fill_scalar_ghost_cells(scalars, config))
    expected = np.array(scalars)
    for axis_index, (left, right) in enumerate(settings):
        moved = np.moveaxis(expected, axis_index + 1, 1)
        n = moved.shape[1]
        if left == PERIODIC_BOUNDARY:
            moved[:, :ng] = moved[:, n - 2 * ng:n - ng]
            moved[:, n - ng:] = moved[:, ng:2 * ng]
            continue
        moved[:, :ng] = moved[:, ng:ng + 1] if left == OPEN_BOUNDARY else moved[:, ng:2 * ng][:, ::-1]
        moved[:, n - ng:] = (
            moved[:, n - ng - 1:n - ng] if right == OPEN_BOUNDARY else moved[:, n - 2 * ng:n - ng][:, ::-1]
        )
    np.testing.assert_array_equal(filled, expected)


def _all_gather_shapes(hlo_text):
    """The result shapes ``[d0,d1,...]`` of the all-gathers of a compiled module."""
    shapes = []
    for match in re.finditer(r"=\s*\w+\[([\d,]+)\][^=]*?\ball-gather(?:-start)?\(", hlo_text):
        shapes.append(tuple(int(v) for v in match.group(1).split(",")))
    return shapes


@pytest.fixture
def without_shardy():
    """The GSPMD partitioner for the duration of a test (the sharded runs and the mesh wrapper of the kernels need
    it)."""
    previous = jax.config.jax_use_shardy_partitioner
    jax.config.update("jax_use_shardy_partitioner", False)
    yield
    jax.config.update("jax_use_shardy_partitioner", previous)


@pytest.mark.devices(4)
@pytest.mark.parametrize("boundary", [OPEN_BOUNDARY, REFLECTIVE_BOUNDARY, FIXED_BOUNDARY_OPEN_MOMENTUM],
                         ids=["open", "reflective", "fixed_open_momentum"])
def test_fill_on_sharded_axes_gathers_no_whole_axis(boundary, without_shardy):
    """
    Over 2 x 2 devices (x and y split) the fill moves at most the ghost-cell blocks between the shards: no
    all-gather has the whole padded extent along a split axis.
    """
    settings = [(boundary, boundary)] * 3
    config = _config(3, settings)
    registered_variables = get_registered_variables(config)
    params = SimulationParams(fixed_boundary_state=_fixed_states(3, np.random.default_rng(4)))
    padded = NUM_CELLS + 2 * config.num_ghost_cells
    state = jnp.asarray(np.random.default_rng(5).standard_normal((NUM_VARS,) + (padded,) * 3), jnp.float32)

    mesh = jax.make_mesh((1, 2, 2, 1), (VARAXIS, XAXIS, YAXIS, ZAXIS), axis_types=(AxisType.Auto,) * 4,
                         devices=jax.devices()[:4])
    sharding = NamedSharding(mesh, PartitionSpec(VARAXIS, XAXIS, YAXIS, ZAXIS))
    fill = jax.jit(
        lambda s, p: _boundary_handler(s, config, registered_variables, p),
        in_shardings=(sharding, None),
        out_shardings=sharding,
    )
    sharded_state = jax.device_put(state, sharding)
    hlo = fill.lower(sharded_state, params).compile().as_text()
    for shape in _all_gather_shapes(hlo):
        assert shape[1] < padded and shape[2] < padded, f"all-gather of a whole axis: {shape}"
    np.testing.assert_array_equal(
        np.asarray(fill(sharded_state, params)), np.asarray(_boundary_handler(state, config, registered_variables, params))
    )
