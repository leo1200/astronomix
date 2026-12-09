"""
The adjoint kernels of the finite-volume stage (``_finite_volume/_stage_adjoint_pallas.py``): the reverse mode of
the fused stage kernel with ``BackendConfig.pallas_adjoint``.

The derivative of the native stage is the definition, so the checks compare with it:

* the stage cotangents (stage state, base state, ``beta dt``, the cleaning speed, the damping factor) of the
  adjoint kernels against the VJP of the native stage (``_native_stage_from_primitive_base``) with the same
  correction mask (an all-zero mask where the kernels take none), for GLM MHD with HLLD and HLL, ideal-gas
  hydrodynamics with HLLC, an isothermal and a polytropic gas, a state with ties of the van Leer limiter, the floors
  of the hard positivity floor acting, ghost cells in 1D, 2D and 3D, an explicit block shape with ghost cells, both
  reconstructions, with and without a base state and a correction mask; in float64 through the interpreter on any
  device and, where a GPU is present, compiled in both precisions (``test_adjoint_kernels_in_one_dimension`` is the
  fast one of the default selection);
* the two safeguards of the ghost-cell layout: an output cotangent in the ghost cells does not enter (the stage does
  not define them), and non-finite values in ghost cells the stage does not read do not reach the cotangents;
* the gradient of three fixed steps through ``time_integration`` with and without ``pallas_adjoint`` (the latter
  differentiates the Pallas stages through the native tangent): VL2 with and without the flux correction acting,
  with open boundaries in 1D, 2D and 3D, and RK2-SSP;
* the gradient of an adaptive run with the adjoint kernels for three checkpoint counts;
* the adjoint kernels on meshes of four devices against the native VJP on one device;
* what the selection predicate refuses.

The derivatives with respect to gamma and the parameters of the gas are checked in
``pytests/differentiability/test_adjoint_kernel_parameter_derivatives.py``.

    JAX_PLATFORMS=cpu python -m pytest -m "" pytests/mhd/test_vl2_adjoint_kernels.py
"""

# typing
from typing import NamedTuple

# numerics
import numpy as np

# testing
import pytest

# jax
import jax
import jax.numpy as jnp
from jax.sharding import AxisType, NamedSharding, PartitionSpec

# astronomix constants
from astronomix.option_classes.simulation_config import (
    BACKWARDS,
    DONOR_CELL,
    FINITE_VOLUME,
    FORWARDS,
    GLM,
    HLL,
    HLLC,
    HLLD,
    ISOTHERMAL,
    OPEN_BOUNDARY,
    PALLAS,
    PERIODIC_BOUNDARY,
    PERIODIC_ROLL,
    PIECEWISE_LINEAR,
    POLYTROPIC,
    POSITIVITY_HARD_FLOOR,
    RK2_SSP,
    VAN_LEER,
    VL2,
)

# astronomix containers
from astronomix.option_classes.presets import ATHENAPK_VL2
from astronomix.option_classes.simulation_config import (
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    FVSolverConfig,
    SimulationConfig,
)
from astronomix.option_classes.simulation_params import SimulationParams

# astronomix functions
from astronomix._pallas_helpers import pallas_mesh_context
from astronomix._finite_volume._stage import _native_stage_from_primitive_base
from astronomix._finite_volume._stage_adjoint_pallas import _fv_stage_vjp_pallas
from astronomix._finite_volume._stage_pallas import (
    _fv_stage_adjoint_kernels_selected,
    _fv_stage_pallas_once,
)
from astronomix.initial_condition_generation.construct_primitive_state import construct_primitive_state
from astronomix.option_classes.simulation_config import finalize_config
from astronomix.time_stepping.time_integration import time_integration
from astronomix.variable_registry.registered_variables import get_registered_variables

GAMMA = 5.0 / 3.0
PARAMS = SimulationParams(
    gamma=GAMMA,
    isothermal_sound_speed=1.0,
    polytropic_constant=1.0,
    polytropic_exponent=0.7,
    minimum_density=1e-10,
    minimum_pressure=1e-12,
)
#: The floors of the case with the hard positivity floor: about a third of the updated cells fall below them.
FLOORED_PARAMS = PARAMS._replace(minimum_density=0.45, minimum_pressure=0.45)


class StageCase(NamedTuple):
    """A configuration of the stage tests."""

    dimensionality: int
    mhd: bool
    riemann_solver: int
    equation_of_state: object = None
    boundary: int = PERIODIC_BOUNDARY
    cells: int = 16
    #: Constant on blocks of two cells: every cell has an equal neighbour along every axis (limiter ties).
    ties: bool = False
    #: ``BackendConfig.pallas_block_shape``.
    block: object = None
    #: The hard positivity floor (``POSITIVITY_HARD_FLOOR``) with floors that act.
    floors: bool = False
    #: The float64 bound of the state cotangents, relative to their largest value.
    tolerance: float = 1e-12


#: The stage cases. Measured in float64 interpreted on a CPU: at most 2.1e-14 over the cases and variants (1e-15 for
#: most), compiled on a GH200 at most 6.9e-16; in float32 compiled on a GH200 at most 2.8e-07. The polytropic gas has
#: a looser bound: there the native VJP itself differs by 9e-12 between two ways of taking it (linearised inside or
#: outside a jit), so the comparison cannot be closer.
STAGE_CASES = {
    "mhd_3d_hlld": StageCase(3, True, HLLD, cells=8),
    "mhd_3d_hlld_open": StageCase(3, True, HLLD, boundary=OPEN_BOUNDARY, cells=8),
    "mhd_2d_hlld_ties": StageCase(2, True, HLLD, ties=True),
    "mhd_2d_hlld_floors": StageCase(2, True, HLLD, floors=True),
    "mhd_2d_hll": StageCase(2, True, HLL),
    "hydro_2d_hllc": StageCase(2, False, HLLC),
    "hydro_2d_hllc_open": StageCase(2, False, HLLC, boundary=OPEN_BOUNDARY),
    "hydro_2d_hllc_open_block": StageCase(2, False, HLLC, boundary=OPEN_BOUNDARY, cells=32, block=(1, 32)),
    "hydro_1d_hllc_open": StageCase(1, False, HLLC, boundary=OPEN_BOUNDARY, cells=64),
    "isothermal_2d_hll": StageCase(2, False, HLL, equation_of_state=ISOTHERMAL),
    "polytropic_2d_hll": StageCase(2, False, HLL, equation_of_state=POLYTROPIC, tolerance=1e-10),
}
#: The single-precision bound (compiled), and the fraction of entries that may exceed it: near-ties of a selection
#: (limiter branch, wave-fan region of HLLD) that the two programs could decide differently, where the derivative
#: jumps (none in the measured cases).
SINGLE_TOLERANCE = 1e-5
SINGLE_OUTLIERS = 1e-3
#: The float64 bound of the safeguard and mesh tests (their cases have the default bound).
STAGE_TOLERANCE_DOUBLE = 1e-12
#: The gradient of three fixed steps (float64): adjoint kernels against the native tangent, relative to the largest
#: entry of the gradient.
GRADIENT_STEPS = 3
GRADIENT_TIME_STEP = 0.002
GRADIENT_TOLERANCE = 1e-10
BOTH_PATHS = pytest.mark.parametrize(
    "interpret",
    [True, pytest.param(False, marks=pytest.mark.gpu)],
    ids=["interpreted", "compiled"],
)


# -------------------------------------------------------------
# ========================= ↓ Set-ups ↓ =======================
# -------------------------------------------------------------


def _stage_setup(case: StageCase, interpret, dtype):
    """The configuration, the registered variables and a rough state of a stage case (padded with ghost cells)."""
    side = BoundarySettings1D(case.boundary, case.boundary)
    extra = {} if case.equation_of_state is None else dict(equation_of_state=case.equation_of_state)
    if case.floors:
        extra["positivity_config"] = SimulationConfig().positivity_config._replace(
            per_step_mode=POSITIVITY_HARD_FLOOR
        )
    dimensionality = case.dimensionality
    config = SimulationConfig(
        solver_mode=FINITE_VOLUME,
        dimensionality=dimensionality,
        mhd=case.mhd,
        num_cells=case.cells,
        box_size=1.0,
        boundary_settings=side if dimensionality == 1 else BoundarySettings(*([side] * dimensionality)),
        solver_config=FVSolverConfig(
            time_integrator=VL2,
            reconstruction=PIECEWISE_LINEAR,
            limiter=VAN_LEER,
            riemann_solver=case.riemann_solver,
            divergence_control=GLM,
            first_order_flux_correction=True,
        ),
        backend_config=BackendConfig(
            backend=PALLAS,
            pallas_interpret=interpret,
            pallas_adjoint=True,
            pallas_block_shape=case.block,
        ),
        differentiation_mode=BACKWARDS,
        progress_bar=False,
        **extra,
    )
    registered_variables = get_registered_variables(config)
    rng = np.random.default_rng(11)
    shape = (case.cells,) * dimensionality

    def field(low, high):
        """Uniform random values; with ties, constant on blocks of two cells (equal neighbours along every axis)."""
        if not case.ties:
            return rng.uniform(low, high, shape)
        coarse = rng.uniform(low, high, tuple(extent // 2 for extent in shape))
        for axis in range(dimensionality):
            coarse = np.repeat(coarse, 2, axis=axis)
        return coarse

    fields = dict(density=10.0 ** field(-0.5, 0.0))
    for axis in "xyz"[: 3 if case.mhd else dimensionality]:
        fields[f"velocity_{axis}"] = field(-0.6, 0.6)
    if case.equation_of_state is None:
        fields["gas_pressure"] = 10.0 ** field(-0.5, 0.0)
    if case.mhd:
        for axis in "xyz":
            fields[f"magnetic_field_{axis}"] = field(0.1, 0.5)
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        **{name: jnp.asarray(value, dtype=dtype) for name, value in fields.items()},
    )
    config = finalize_config(config, state.shape)
    if config.boundary_handling != PERIODIC_ROLL:
        num_ghost_cells = config.num_ghost_cells
        state = jnp.pad(state, [(0, 0)] + [(num_ghost_cells, num_ghost_cells)] * dimensionality, mode="edge")
    return config, registered_variables, state


def _stage_params(case: StageCase):
    """The parameters of a stage case."""
    return FLOORED_PARAMS if case.floors else PARAMS


def _interior(config, state):
    """The cells the stage updates (all of them in the periodic-roll layout)."""
    inside = np.ones(state.shape[1:], bool)
    if config.boundary_handling != PERIODIC_ROLL:
        num_ghost_cells = config.num_ghost_cells
        inside[:] = False
        inside[tuple(slice(num_ghost_cells, extent - num_ghost_cells) for extent in state.shape[1:])] = True
    return inside


def _stage_inputs(config, state, dtype):
    """A perturbed base state, a random correction mask (15 % of the cells) and a random output cotangent, both zero
    outside the interior, and the scalars of a stage."""
    rng = np.random.default_rng(5)
    inside = jnp.asarray(_interior(config, state), dtype)[None]
    base = (state * (1.0 + 0.05 * rng.normal(size=state.shape))).astype(dtype)
    mask = jnp.asarray(rng.uniform(size=(1,) + state.shape[1:]) > 0.85, dtype) * inside
    cotangent = jnp.asarray(rng.normal(size=state.shape), dtype) * inside
    scalars = tuple(jnp.asarray(value, dtype) for value in (0.01, 1.3, 0.93, GAMMA))
    return base, mask, cotangent, scalars


def _native_cotangents(config, params, registered_variables, state, base, mask, cotangent, scalars, reconstruction,
                       with_base):
    """
    The VJP of the native stage. Where the kernels take no correction mask the reference takes an all-zero one:
    without a mask the native stage would run its own correction attempts (another function).
    """
    time_step, speed, damping, gamma = scalars
    reference_mask = jnp.zeros((1,) + state.shape[1:], state.dtype) if mask is None else mask

    def native(stage, base_state, time_step, speed, damping):
        return _native_stage_from_primitive_base(
            stage,
            base_state if with_base else stage,
            time_step,
            reconstruction,
            speed,
            damping,
            gamma,
            config,
            params,
            registered_variables,
            correction_mask=reference_mask,
        )[0]

    _, native_vjp = jax.vjp(native, state, base, time_step, speed, damping)
    return jax.jit(native_vjp)(cotangent)


def _kernel_cotangents(config, params, registered_variables, state, base, mask, cotangent, scalars, reconstruction,
                       with_base):
    """The cotangents of the adjoint kernels."""

    def adjoint(stage, base_state, correction_mask, output_cotangent):
        return _fv_stage_vjp_pallas(
            stage,
            base_state if with_base else None,
            correction_mask,
            *scalars,
            output_cotangent,
            reconstruction=reconstruction,
            config=config,
            params=params,
            registered_variables=registered_variables,
        )

    return jax.jit(adjoint)(state, base, mask, cotangent)


def _fraction_above(a, b, tolerance):
    """The fraction of the entries at which a and b differ by more than ``tolerance`` times the largest value of b."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.mean(np.abs(a - b) > tolerance * np.max(np.abs(b))))


def _relative_difference(a, b):
    """max |a - b| relative to the largest value of b (or the largest value of a where b is zero)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    scale = np.max(np.abs(b))
    return float(np.max(np.abs(a - b)) / scale) if scale > 0 else float(np.max(np.abs(a)))


# -------------------------------------------------------------
# ========================= ↑ Set-ups ↑ =======================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ===================== ↓ Stage cotangents ↓ ==================
# -------------------------------------------------------------

#: The variants of a stage: (reconstruction, with a base state, with a correction mask).
ALL_VARIANTS = tuple(
    (reconstruction, with_base, with_mask)
    for reconstruction in (DONOR_CELL, PIECEWISE_LINEAR)
    for with_base in (False, True)
    for with_mask in (False, True)
)


def _stage_cotangents(case_name, interpret, precision, variants=ALL_VARIANTS):
    """Per variant the cotangents of the adjoint kernels and of the VJP of the native stage."""
    case = STAGE_CASES[case_name]
    dtype = jnp.float64 if precision == "double" else jnp.float32
    config, registered_variables, state = _stage_setup(case, interpret, dtype)
    params = _stage_params(case)
    assert _fv_stage_adjoint_kernels_selected(state, config, registered_variables)
    base, mask, cotangent, scalars = _stage_inputs(config, state, dtype)
    results = []
    for reconstruction, with_base, with_mask in variants:
        arguments = (
            config,
            params,
            registered_variables,
            state,
            base,
            mask if with_mask else None,
            cotangent,
            scalars,
            reconstruction,
            with_base,
        )
        expected = _native_cotangents(*arguments)
        kernels = _kernel_cotangents(*arguments)
        label = f"{case_name} reconstruction {reconstruction} base {int(with_base)} mask {int(with_mask)}"
        results.append((label, with_base, kernels, expected))
    return results


def _check_double(case_name, results):
    """The float64 comparison of a stage case: state cotangents to the case's bound, the scalars to 1e-12."""
    tolerance = STAGE_CASES[case_name].tolerance
    for label, with_base, kernels, expected in results:
        stage_bar, base_bar, time_step_bar, speed_bar, damping_bar = kernels
        expected_stage_bar, expected_base_bar, *expected_scalars = expected
        pairs = [("stage", stage_bar, expected_stage_bar)]
        if with_base:
            pairs.append(("base", base_bar, expected_base_bar))
        else:
            assert base_bar is None
        for name, got, want in pairs:
            difference = _relative_difference(got, want)
            print(f"{label}, {name}: {difference:.2e}")
            assert np.all(np.isfinite(np.asarray(got)))
            assert difference < tolerance
        scalar_names = ("beta dt", "c_h", "damping")
        scalar_cotangents = (time_step_bar, speed_bar, damping_bar)
        for name, got, want in zip(scalar_names, scalar_cotangents, expected_scalars):
            bound = 100.0 * tolerance * max(abs(float(want)), 1.0)
            assert abs(float(got) - float(want)) <= bound, name


def test_adjoint_kernels_in_one_dimension():
    """
    The fast check of the default selection: one-dimensional hydrodynamics with open boundaries (ghost cells), the
    piecewise-linear corrector with a base state and a correction mask and the donor-cell predictor, in float64
    through the interpreter, against the native VJP.
    """
    with jax.enable_x64(True):
        variants = ((PIECEWISE_LINEAR, True, True), (DONOR_CELL, False, False))
        _check_double("hydro_1d_hllc_open", _stage_cotangents("hydro_1d_hllc_open", True, "double", variants))


@pytest.mark.slow
@BOTH_PATHS
@pytest.mark.parametrize("case_name", list(STAGE_CASES))
def test_adjoint_kernels_equal_the_vjp_of_the_native_stage(case_name, interpret):
    """The stage cotangents of the adjoint kernels against the VJP of the native stage, in float64."""
    with jax.enable_x64(True):
        _check_double(case_name, _stage_cotangents(case_name, interpret, "double"))


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("case_name", [name for name in STAGE_CASES if STAGE_CASES[name].tolerance <= 1e-12])
def test_compiled_adjoint_kernels_in_single_precision(case_name):
    """The compiled adjoint kernels in float32 against the native VJP, to the single-precision bound."""
    for label, with_base, kernels, expected in _stage_cotangents(case_name, False, "single"):
        pairs = [("stage", kernels[0], expected[0])] + ([("base", kernels[1], expected[1])] if with_base else [])
        for name, got, want in pairs:
            print(f"{label}, {name}: {_relative_difference(got, want):.2e}")
            assert got.dtype == jnp.float32
            assert np.all(np.isfinite(np.asarray(got)))
            assert _fraction_above(got, want, SINGLE_TOLERANCE) <= SINGLE_OUTLIERS


# -------------------------------------------------------------
# ===================== ↑ Stage cotangents ↑ ==================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ============ ↓ Safeguards of the ghost-cell layout ↓ ========
# -------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("case_name", ["hydro_2d_hllc_open", "hydro_1d_hllc_open"])
def test_output_cotangent_in_the_ghost_cells_does_not_enter(case_name):
    """
    The stage does not define its ghost cells (the boundary handler fills them after it), so a cotangent there is
    not a derivative of the stage: the kernels' cotangents for an output cotangent that is not zero in the ghost
    cells equal the native VJP of the cotangent restricted to the interior, and differ from the native VJP of the
    whole cotangent (which the native stage, defined on the padded array, propagates).
    """
    with jax.enable_x64(True):
        case = STAGE_CASES[case_name]
        config, registered_variables, state = _stage_setup(case, True, jnp.float64)
        base, mask, _, scalars = _stage_inputs(config, state, jnp.float64)
        whole_cotangent = jnp.asarray(np.random.default_rng(9).normal(size=state.shape))
        interior_cotangent = whole_cotangent * jnp.asarray(_interior(config, state))[None]
        common = (config, PARAMS, registered_variables, state, base, mask)
        variant = (PIECEWISE_LINEAR, True)
        kernels = _kernel_cotangents(*common, whole_cotangent, scalars, *variant)
        expected = _native_cotangents(*common, interior_cotangent, scalars, *variant)
        unrestricted = _native_cotangents(*common, whole_cotangent, scalars, *variant)
        for got, want, other in zip(kernels[:2], expected[:2], unrestricted[:2]):
            assert _relative_difference(got, want) < STAGE_TOLERANCE_DOUBLE
            assert _relative_difference(other, want) > 1e-3


@pytest.mark.slow
def test_unread_ghost_cells_do_not_reach_the_cotangents():
    """
    Non-finite values in the corner ghost cells, which no update of the interior reads: the kernels' cotangents are
    finite and equal the native VJP of the same state with finite corners (the native VJP of the state with the
    non-finite corners is not finite).
    """
    with jax.enable_x64(True):
        case = STAGE_CASES["hydro_2d_hllc_open"]
        config, registered_variables, state = _stage_setup(case, True, jnp.float64)
        base, mask, cotangent, scalars = _stage_inputs(config, state, jnp.float64)
        num_ghost_cells = config.num_ghost_cells
        corners = np.zeros(state.shape[1:], bool)
        for x_side in (slice(0, num_ghost_cells), slice(-num_ghost_cells, None)):
            for y_side in (slice(0, num_ghost_cells), slice(-num_ghost_cells, None)):
                corners[x_side, y_side] = True
        corners = jnp.asarray(corners)[None]
        poisoned_state = jnp.where(corners, jnp.nan, state)
        poisoned_base = jnp.where(corners, jnp.nan, base)
        for reconstruction, with_base in ((PIECEWISE_LINEAR, True), (DONOR_CELL, False)):
            variant = (reconstruction, with_base)
            kernels = _kernel_cotangents(
                config, PARAMS, registered_variables, poisoned_state, poisoned_base, mask, cotangent, scalars, *variant
            )
            expected = _native_cotangents(
                config, PARAMS, registered_variables, state, base, mask, cotangent, scalars, *variant
            )
            poisoned_native = _native_cotangents(
                config, PARAMS, registered_variables, poisoned_state, poisoned_base, mask, cotangent, scalars,
                *variant,
            )
            assert not np.all(np.isfinite(np.asarray(poisoned_native[0])))
            pairs = [(kernels[0], expected[0])] + ([(kernels[1], expected[1])] if with_base else [])
            for got, want in pairs:
                assert np.all(np.isfinite(np.asarray(got)))
                assert _relative_difference(got, want) < STAGE_TOLERANCE_DOUBLE



# -------------------------------------------------------------
# ============ ↑ Safeguards of the ghost-cell layout ↑ ========
# -------------------------------------------------------------

# -------------------------------------------------------------
# ======================= ↓ Device mesh ↓ =====================
# -------------------------------------------------------------


@pytest.fixture
def without_shardy():
    """The GSPMD partitioner for the duration of a test (the mesh wrapper of the kernels needs it)."""
    previous = jax.config.jax_use_shardy_partitioner
    jax.config.update("jax_use_shardy_partitioner", False)
    yield
    jax.config.update("jax_use_shardy_partitioner", previous)


#: The meshes of four devices of the mesh test: (mesh shape, axis names, state spec, variant).
MESHES = {
    "x_split_corrector": ((4,), ("x",), PartitionSpec(None, "x"), (PIECEWISE_LINEAR, True, True)),
    "x_and_y_split_predictor": ((2, 2), ("x", "y"), PartitionSpec(None, "x", "y"), (DONOR_CELL, False, True)),
    "y_split_own_base": ((4,), ("y",), PartitionSpec(None, None, "y"), (PIECEWISE_LINEAR, False, False)),
}


@pytest.mark.slow
@pytest.mark.devices(4)
@pytest.mark.parametrize("mesh_name", list(MESHES))
def test_sharded_adjoint_kernels_equal_the_native_vjp(mesh_name, without_shardy):
    """
    The adjoint kernels on a mesh of four devices (every kernel exchanges its own halos) against the VJP of the
    native stage on one device, in float64 through the interpreter: 2D GLM MHD (HLLD), 16^2.
    """
    mesh_shape, axis_names, spec, (reconstruction, with_base, with_mask) = MESHES[mesh_name]
    with jax.enable_x64(True):
        case = StageCase(2, True, HLLD)
        config, registered_variables, state = _stage_setup(case, True, jnp.float64)
        base, mask, cotangent, scalars = _stage_inputs(config, state, jnp.float64)
        correction_mask = mask if with_mask else None
        expected = _native_cotangents(
            config, PARAMS, registered_variables, state, base, correction_mask, cotangent, scalars, reconstruction,
            with_base,
        )
        types = (AxisType.Auto,) * len(axis_names)
        mesh = jax.make_mesh(mesh_shape, axis_names, axis_types=types, devices=jax.devices()[:4])
        sharding = NamedSharding(mesh, spec)
        with mesh, pallas_mesh_context(mesh, spec):
            sharded = _kernel_cotangents(
                config,
                PARAMS,
                registered_variables,
                *(jax.device_put(array, sharding) for array in (state, base)),
                None if correction_mask is None else jax.device_put(correction_mask, sharding),
                jax.device_put(cotangent, sharding),
                scalars,
                reconstruction,
                with_base,
            )
        names = ("stage", "base", "beta dt", "c_h", "damping")
        for name, got, want in zip(names, sharded, expected):
            if name == "base" and not with_base:
                assert got is None
                continue
            difference = _relative_difference(got, want)
            print(f"{mesh_name}, sharded against the native VJP, {name}: {difference:.2e}")
            assert difference < STAGE_TOLERANCE_DOUBLE


# -------------------------------------------------------------
# ======================= ↑ Device mesh ↑ =====================
# -------------------------------------------------------------

# -------------------------------------------------------------
# =================== ↓ Gradients of a run ↓ ==================
# -------------------------------------------------------------


class RunCase(NamedTuple):
    """A configuration of the run tests."""

    dimensionality: int
    mhd: bool
    riemann_solver: int
    boundary: int = PERIODIC_BOUNDARY
    cells: int = 16
    #: A cold gas in diverging streams, on which the first-order flux correction acts.
    harsh: bool = False
    time_integrator: int = VL2


RUN_CASES = {
    "mhd_2d_hlld": RunCase(2, True, HLLD),
    "mhd_3d_hlld": RunCase(3, True, HLLD, cells=8),
    "mhd_3d_hlld_open": RunCase(3, True, HLLD, boundary=OPEN_BOUNDARY, cells=8),
    "mhd_2d_hlld_flux_correction": RunCase(2, True, HLLD, harsh=True),
    "hydro_2d_hllc_flux_correction": RunCase(2, False, HLLC, harsh=True),
    "hydro_2d_hllc_open": RunCase(2, False, HLLC, boundary=OPEN_BOUNDARY),
    "hydro_1d_hllc_open": RunCase(1, False, HLLC, boundary=OPEN_BOUNDARY, cells=64),
    "hydro_2d_hllc_rk2_ssp": RunCase(2, False, HLLC, time_integrator=RK2_SSP),
}


def _run_setup(case_name, interpret, pallas_adjoint):
    """A configuration (ATHENAPK_VL2 for MHD, HLLC with the flux correction for hydrodynamics) and its state."""
    case = RUN_CASES[case_name]
    dimensionality = case.dimensionality
    side = BoundarySettings1D(case.boundary, case.boundary)
    if case.mhd:
        solver_config = ATHENAPK_VL2._replace(riemann_solver=case.riemann_solver)
    else:
        solver_config = FVSolverConfig(
            time_integrator=case.time_integrator,
            reconstruction=PIECEWISE_LINEAR,
            limiter=VAN_LEER,
            riemann_solver=case.riemann_solver,
            first_order_flux_correction=True,
        )
    config = SimulationConfig(
        solver_mode=FINITE_VOLUME,
        dimensionality=dimensionality,
        mhd=case.mhd,
        num_cells=case.cells,
        box_size=1.0,
        boundary_settings=side if dimensionality == 1 else BoundarySettings(*([side] * dimensionality)),
        solver_config=solver_config,
        backend_config=BackendConfig(backend=PALLAS, pallas_interpret=interpret, pallas_adjoint=pallas_adjoint),
        differentiation_mode=BACKWARDS,
        progress_bar=False,
    )
    registered_variables = get_registered_variables(config)
    rng = np.random.default_rng(21)
    shape = (case.cells,) * dimensionality
    x = (np.arange(case.cells) + 0.5) / case.cells
    grid = np.meshgrid(*([x] * dimensionality), indexing="ij")
    smooth = sum(np.sin(2.0 * np.pi * (coordinate + 0.1 * (axis + 1))) for axis, coordinate in enumerate(grid))
    fields = dict(
        density=1.0 + 0.3 * smooth / dimensionality + 0.05 * rng.normal(size=shape),
        gas_pressure=1.0 + 0.2 * smooth / dimensionality,
    )
    for axis, name in enumerate("xyz"[: 3 if case.mhd else dimensionality]):
        phase = grid[axis % dimensionality] + 0.2 * axis
        fields[f"velocity_{name}"] = 0.3 * np.cos(2.0 * np.pi * phase) + 0.05 * rng.normal(size=shape)
    if case.harsh:
        fields["density"] = 10.0 ** rng.uniform(-2.0, 0.0, shape)
        fields["gas_pressure"] = 1e-4 * np.ones(shape)
        fields["velocity_x"] = 4.0 * np.sign(np.sin(2.0 * np.pi * grid[0])) + rng.normal(size=shape)
    if case.mhd:
        for strength, name in zip((0.4, 0.3, 0.1), "xyz"):
            fields[f"magnetic_field_{name}"] = strength + 0.02 * rng.normal(size=shape)
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        **{name: jnp.asarray(value, dtype=jnp.float64) for name, value in fields.items()},
    )
    return config, registered_variables, state


def _gradient(case_name, interpret, pallas_adjoint, num_checkpoints=None):
    """
    The gradient of a weighted sum of the final state: three fixed steps, or (with ``num_checkpoints``) an adaptive
    run through the checkpointed loop.
    """
    config, registered_variables, state = _run_setup(case_name, interpret, pallas_adjoint)
    if num_checkpoints is None:
        config = config._replace(fixed_timestep=True, num_timesteps=GRADIENT_STEPS)
        params = PARAMS._replace(t_end=GRADIENT_STEPS * GRADIENT_TIME_STEP)
    else:
        config = config._replace(num_checkpoints=num_checkpoints)
        params = PARAMS._replace(t_end=0.02, C_cfl=0.3)
    config = finalize_config(config, state.shape)
    weights = jnp.asarray(np.random.default_rng(5).normal(size=state.shape), jnp.float64)

    def loss(initial_state):
        return jnp.sum(weights * time_integration(initial_state, config, params, registered_variables))

    return np.asarray(jax.jit(jax.grad(loss))(state)), config, params, registered_variables, state


@pytest.mark.slow
@BOTH_PATHS
@pytest.mark.parametrize("case_name", list(RUN_CASES))
def test_gradient_of_steps_with_the_adjoint_kernels(case_name, interpret):
    """Three fixed steps (float64): the gradient with ``pallas_adjoint`` against the native tangent of the kernels."""
    with jax.enable_x64(True):
        kernels, config, params, registered_variables, state = _gradient(case_name, interpret, True)
        native, *_ = _gradient(case_name, interpret, False)
        difference = _relative_difference(kernels, native)
        print(f"gradient of {GRADIENT_STEPS} steps, {case_name}: adjoint kernels, native tangent {difference:.2e}")
        assert np.all(np.isfinite(kernels))
        assert difference < GRADIENT_TOLERANCE
        if RUN_CASES[case_name].harsh:
            # The case must exercise the flux correction: a stage of the first step from the initial state (the
            # donor-cell predictor or the piecewise-linear corrector) flags cells.
            num_flagged = 0
            for reconstruction, base_state, time_step in (
                (DONOR_CELL, None, 0.5 * GRADIENT_TIME_STEP),
                (PIECEWISE_LINEAR, state, GRADIENT_TIME_STEP),
            ):
                _, failure_codes = _fv_stage_pallas_once(
                    state,
                    base_state,
                    None,
                    time_step,
                    1.0,
                    1.0,
                    GAMMA,
                    reconstruction,
                    True,
                    config,
                    params,
                    registered_variables,
                )
                num_flagged += int(np.sum(np.asarray(failure_codes) > 0))
            assert num_flagged > 0


@pytest.mark.slow
def test_gradient_does_not_depend_on_the_checkpoint_count():
    """An adaptive run with the adjoint kernels: the gradient for 2, 3 and 5 checkpoints, to rounding."""
    with jax.enable_x64(True):
        gradients = {count: _gradient("mhd_2d_hlld", True, True, count)[0] for count in (2, 3, 5)}
        for count in (3, 5):
            difference = _relative_difference(gradients[count], gradients[2])
            print(f"checkpoints {count} against 2: {difference:.2e}")
            assert difference < GRADIENT_TOLERANCE


# -------------------------------------------------------------
# =================== ↑ Gradients of a run ↑ ==================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ======================= ↓ Predicate ↓ =======================
# -------------------------------------------------------------


def test_predicate_refuses_what_the_adjoint_kernels_do_not_serve():
    """The adjoint kernels run in the reverse mode with ``pallas_adjoint`` only, and not with the extended source."""
    config, registered_variables, state = _stage_setup(STAGE_CASES["mhd_2d_hlld_ties"], True, jnp.float32)
    assert _fv_stage_adjoint_kernels_selected(state, config, registered_variables)
    refused = [
        config._replace(differentiation_mode=FORWARDS),
        config._replace(backend_config=config.backend_config._replace(pallas_adjoint=False)),
        config._replace(solver_config=config.solver_config._replace(glm_extended_source=True)),
    ]
    for refused_config in refused:
        assert not _fv_stage_adjoint_kernels_selected(state, refused_config, registered_variables)


# -------------------------------------------------------------
# ======================= ↑ Predicate ↑ =======================
# -------------------------------------------------------------
