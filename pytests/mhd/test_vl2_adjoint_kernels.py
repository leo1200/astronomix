"""
The adjoint kernels of the finite-volume stage (``_finite_volume/_stage_adjoint_pallas.py``): the reverse mode of
the fused stage kernel with ``BackendConfig.pallas_adjoint``.

The derivative of the native stage is the definition, so the checks compare with it:

* the stage cotangents (stage state, base state, ``beta dt``, the cleaning speed, the damping factor) of the
  adjoint kernels against the VJP of the native stage (``_native_stage_from_primitive_base``), for GLM MHD with
  HLLD and HLL, ideal-gas hydrodynamics with HLLC (periodic and with ghost cells), an isothermal gas, a state with
  ties of the van Leer limiter, both reconstructions, with and without a base state and a correction mask;
  in float64 through the interpreter on any device and, where a GPU is present, compiled in both precisions;
* the gradient of three fixed VL2 steps through ``time_integration`` with and without ``pallas_adjoint`` (the
  latter differentiates the Pallas stages through the native tangent), including a state on which the
  first-order flux correction acts and a state with open boundaries;
* the gradient of an adaptive run with the adjoint kernels for three checkpoint counts;
* the adjoint kernels on a mesh of four devices (x split) against one device;
* what the selection predicate refuses.

    JAX_PLATFORMS=cpu python -m pytest -m "" pytests/mhd/test_vl2_adjoint_kernels.py
"""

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

HAS_GPU = jax.default_backend() == "gpu"
GAMMA = 5.0 / 3.0
PARAMS = SimulationParams(
    gamma=GAMMA,
    isothermal_sound_speed=1.0,
    minimum_density=1e-10,
    minimum_pressure=1e-12,
)

#: The stage cases: (dimensionality, mhd, Riemann solver, equation of state or None, boundary, cells, ties).
STAGE_CASES = {
    "mhd_3d_hlld": (3, True, HLLD, None, PERIODIC_BOUNDARY, 8, False),
    "mhd_3d_hlld_16": (3, True, HLLD, None, PERIODIC_BOUNDARY, 16, False),
    "mhd_2d_hlld_ties": (2, True, HLLD, None, PERIODIC_BOUNDARY, 16, True),
    "mhd_2d_hll": (2, True, HLL, None, PERIODIC_BOUNDARY, 16, False),
    "hydro_2d_hllc": (2, False, HLLC, None, PERIODIC_BOUNDARY, 16, False),
    "hydro_1d_hllc_open": (1, False, HLLC, None, OPEN_BOUNDARY, 64, False),
    "isothermal_2d_hll": (2, False, HLL, ISOTHERMAL, PERIODIC_BOUNDARY, 16, False),
}
#: Bound on the largest difference between a state cotangent of the adjoint kernels and the native VJP, relative to
#: its largest value. Measured in float64 interpreted on a CPU: at most 2.1e-14 over the cases and variants (the
#: isothermal MHD stage with PLM; 1e-15 elsewhere), compiled on a GH200: at most 6.5e-16; in float32 compiled on a
#: GH200: at most 2.8e-07.
STAGE_TOLERANCE = {"double": 1e-12, "single": 1e-5}
#: The fraction of entries that may exceed the single-precision bound: near-ties of a selection (limiter branch,
#: wave-fan region of HLLD) that the two programs could decide differently, where the derivative jumps (none in the
#: measured cases).
STAGE_OUTLIERS = {"double": 0.0, "single": 1e-3}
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


def _stage_setup(case, interpret, dtype):
    """The configuration, the registered variables and a rough state of a stage case (padded with ghost cells)."""
    dimensionality, mhd, riemann_solver, equation_of_state, boundary, cells, ties = STAGE_CASES[case]
    side = BoundarySettings1D(boundary, boundary)
    extra = {} if equation_of_state is None else dict(equation_of_state=equation_of_state)
    config = SimulationConfig(
        solver_mode=FINITE_VOLUME,
        dimensionality=dimensionality,
        mhd=mhd,
        num_cells=cells,
        box_size=1.0,
        boundary_settings=side if dimensionality == 1 else BoundarySettings(*([side] * dimensionality)),
        solver_config=FVSolverConfig(
            time_integrator=VL2,
            reconstruction=PIECEWISE_LINEAR,
            limiter=VAN_LEER,
            riemann_solver=riemann_solver,
            divergence_control=GLM,
            first_order_flux_correction=True,
        ),
        backend_config=BackendConfig(backend=PALLAS, pallas_interpret=interpret, pallas_adjoint=True),
        differentiation_mode=BACKWARDS,
        progress_bar=False,
        **extra,
    )
    registered_variables = get_registered_variables(config)
    rng = np.random.default_rng(11)
    shape = (cells,) * dimensionality

    def field(low, high):
        """Uniform random values; with ties, constant on blocks of two cells (equal neighbours along every axis)."""
        if not ties:
            return rng.uniform(low, high, shape)
        coarse = rng.uniform(low, high, tuple(extent // 2 for extent in shape))
        for axis in range(dimensionality):
            coarse = np.repeat(coarse, 2, axis=axis)
        return coarse

    fields = dict(density=10.0 ** field(-0.5, 0.0))
    for axis in "xyz"[: 3 if mhd else dimensionality]:
        fields[f"velocity_{axis}"] = field(-0.6, 0.6)
    if equation_of_state is None:
        fields["gas_pressure"] = 10.0 ** field(-0.5, 0.0)
    if mhd:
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


def _interior(config, state):
    """The cells the stage updates (all of them in the periodic-roll layout)."""
    inside = np.ones(state.shape[1:], bool)
    if config.boundary_handling != PERIODIC_ROLL:
        num_ghost_cells = config.num_ghost_cells
        inside[:] = False
        inside[tuple(slice(num_ghost_cells, extent - num_ghost_cells) for extent in state.shape[1:])] = True
    return inside


def _fraction_above(a, b, tolerance):
    """The fraction of the entries at which a and b differ by more than ``tolerance`` times the largest value of b."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.mean(np.abs(a - b) > tolerance * np.max(np.abs(b))))


def _relative_difference(a, b):
    """max |a - b| relative to the largest value of b."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


# -------------------------------------------------------------
# ========================= ↑ Set-ups ↑ =======================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ===================== ↓ Stage cotangents ↓ ==================
# -------------------------------------------------------------


def _stage_cotangents(case, interpret, precision):
    """
    Per variant (reconstruction, base state, correction mask) the cotangents of the adjoint kernels and of the VJP
    of the native stage, for a random output cotangent (zero outside the interior, as the boundary handler leaves
    it) and a random correction mask.
    """
    dtype = jnp.float64 if precision == "double" else jnp.float32
    config, registered_variables, state = _stage_setup(case, interpret, dtype)
    assert _fv_stage_adjoint_kernels_selected(state, config, registered_variables)
    rng = np.random.default_rng(5)
    inside = jnp.asarray(_interior(config, state), dtype)[None]
    base = (state * (1.0 + 0.05 * rng.normal(size=state.shape))).astype(dtype)
    mask = jnp.asarray(rng.uniform(size=(1,) + state.shape[1:]) > 0.85, dtype) * inside
    cotangent = jnp.asarray(rng.normal(size=state.shape), dtype) * inside
    time_step, speed, damping, gamma = (jnp.asarray(value, dtype) for value in (0.01, 1.3, 0.93, GAMMA))
    results = []
    for reconstruction in (DONOR_CELL, PIECEWISE_LINEAR):
        for with_base in (False, True):
            for with_mask in (False, True):

                def native(stage, base_state, time_step, speed, damping):
                    new_state = _native_stage_from_primitive_base(
                        stage,
                        base_state if with_base else stage,
                        time_step,
                        reconstruction,
                        speed,
                        damping,
                        gamma,
                        config,
                        PARAMS,
                        registered_variables,
                        correction_mask=mask if with_mask else None,
                    )
                    return new_state[0] if with_mask else new_state

                def adjoint(stage, base_state, output_cotangent):
                    return _fv_stage_vjp_pallas(
                        stage,
                        base_state if with_base else None,
                        mask if with_mask else None,
                        time_step,
                        speed,
                        damping,
                        gamma,
                        output_cotangent,
                        reconstruction=reconstruction,
                        config=config,
                        params=PARAMS,
                        registered_variables=registered_variables,
                    )

                _, native_vjp = jax.vjp(native, state, base, time_step, speed, damping)
                expected = jax.jit(native_vjp)(cotangent)
                kernels = jax.jit(adjoint)(state, base, cotangent)
                label = f"{case} reconstruction {reconstruction} base {int(with_base)} mask {int(with_mask)}"
                results.append((label, with_base, kernels, expected))
    return results


@pytest.mark.slow
@BOTH_PATHS
@pytest.mark.parametrize("case", [case for case in STAGE_CASES if case != "mhd_3d_hlld_16"])
def test_adjoint_kernels_equal_the_vjp_of_the_native_stage(case, interpret):
    """The stage cotangents of the adjoint kernels against the VJP of the native stage, in float64."""
    with jax.enable_x64(True):
        for label, with_base, kernels, expected in _stage_cotangents(case, interpret, "double"):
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
                assert difference < STAGE_TOLERANCE["double"]
            scalar_names = ("beta dt", "c_h", "damping")
            scalar_cotangents = (time_step_bar, speed_bar, damping_bar)
            for name, got, want in zip(scalar_names, scalar_cotangents, expected_scalars):
                bound = STAGE_TOLERANCE["double"] * max(abs(float(want)), 1.0)
                assert abs(float(got) - float(want)) <= bound, name


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("case", [case for case in STAGE_CASES if case != "mhd_3d_hlld_16"])
def test_compiled_adjoint_kernels_in_single_precision(case):
    """The compiled adjoint kernels in float32 against the native VJP, to the single-precision bound."""
    for label, with_base, kernels, expected in _stage_cotangents(case, False, "single"):
        pairs = [("stage", kernels[0], expected[0])] + ([("base", kernels[1], expected[1])] if with_base else [])
        for name, got, want in pairs:
            print(f"{label}, {name}: {_relative_difference(got, want):.2e}")
            assert got.dtype == jnp.float32
            assert np.all(np.isfinite(np.asarray(got)))
            assert _fraction_above(got, want, STAGE_TOLERANCE["single"]) <= STAGE_OUTLIERS["single"]


@pytest.fixture
def without_shardy():
    """The GSPMD partitioner for the duration of a test (the mesh wrapper of the kernels needs it)."""
    previous = jax.config.jax_use_shardy_partitioner
    jax.config.update("jax_use_shardy_partitioner", False)
    yield
    jax.config.update("jax_use_shardy_partitioner", previous)


@pytest.mark.slow
@pytest.mark.devices(4)
def test_sharded_adjoint_kernels_equal_one_device(without_shardy):
    """
    The adjoint kernels on a mesh of four devices (x split; every kernel exchanges its own halos) against one
    device, in float64 through the interpreter: 3D GLM MHD (HLLD), piecewise linear, with a base state and a
    correction mask.
    """
    with jax.enable_x64(True):
        config, registered_variables, state = _stage_setup("mhd_3d_hlld_16", True, jnp.float64)
        rng = np.random.default_rng(5)
        base = (state * (1.0 + 0.05 * rng.normal(size=state.shape))).astype(jnp.float64)
        mask = jnp.asarray(rng.uniform(size=(1,) + state.shape[1:]) > 0.85, jnp.float64)
        cotangent = jnp.asarray(rng.normal(size=state.shape), jnp.float64)
        time_step, speed, damping, gamma = (jnp.asarray(value, jnp.float64) for value in (0.01, 1.3, 0.93, GAMMA))

        def adjoint(stage, base_state, correction_mask, output_cotangent):
            return _fv_stage_vjp_pallas(
                stage,
                base_state,
                correction_mask,
                time_step,
                speed,
                damping,
                gamma,
                output_cotangent,
                reconstruction=PIECEWISE_LINEAR,
                config=config,
                params=PARAMS,
                registered_variables=registered_variables,
            )

        expected = jax.jit(adjoint)(state, base, mask, cotangent)
        mesh = jax.make_mesh((4,), ("x",), axis_types=(AxisType.Auto,), devices=jax.devices()[:4])
        spec = PartitionSpec(None, "x")
        sharding = NamedSharding(mesh, spec)
        with mesh, pallas_mesh_context(mesh, spec):
            sharded = jax.jit(adjoint)(*(jax.device_put(array, sharding) for array in (state, base, mask, cotangent)))
        for name, got, want in zip(("stage", "base", "beta dt", "c_h", "damping"), sharded, expected):
            difference = _relative_difference(got, want)
            print(f"sharded against one device, {name}: {difference:.2e}")
            assert difference < STAGE_TOLERANCE["double"]


# -------------------------------------------------------------
# ===================== ↑ Stage cotangents ↑ ==================
# -------------------------------------------------------------

# -------------------------------------------------------------
# =================== ↓ Gradients of a run ↓ ==================
# -------------------------------------------------------------

#: The runs: (dimensionality, mhd, Riemann solver, boundary, cells, harsh). A harsh state is a cold gas in diverging
#: streams, on which the first-order flux correction acts.
RUN_CASES = {
    "mhd_2d_hlld": (2, True, HLLD, PERIODIC_BOUNDARY, 16, False),
    "mhd_3d_hlld": (3, True, HLLD, PERIODIC_BOUNDARY, 8, False),
    "mhd_2d_hlld_flux_correction": (2, True, HLLD, PERIODIC_BOUNDARY, 16, True),
    "hydro_2d_hllc_flux_correction": (2, False, HLLC, PERIODIC_BOUNDARY, 16, True),
    "hydro_1d_hllc_open": (1, False, HLLC, OPEN_BOUNDARY, 64, False),
}


def _run_setup(case, interpret, pallas_adjoint):
    """A VL2 configuration (ATHENAPK_VL2 for MHD, HLLC with the flux correction for hydrodynamics) and its state."""
    dimensionality, mhd, riemann_solver, boundary, cells, harsh = RUN_CASES[case]
    side = BoundarySettings1D(boundary, boundary)
    if mhd:
        solver_config = ATHENAPK_VL2._replace(riemann_solver=riemann_solver)
    else:
        solver_config = FVSolverConfig(
            time_integrator=VL2,
            reconstruction=PIECEWISE_LINEAR,
            limiter=VAN_LEER,
            riemann_solver=riemann_solver,
            first_order_flux_correction=True,
        )
    config = SimulationConfig(
        solver_mode=FINITE_VOLUME,
        dimensionality=dimensionality,
        mhd=mhd,
        num_cells=cells,
        box_size=1.0,
        boundary_settings=side if dimensionality == 1 else BoundarySettings(*([side] * dimensionality)),
        solver_config=solver_config,
        backend_config=BackendConfig(backend=PALLAS, pallas_interpret=interpret, pallas_adjoint=pallas_adjoint),
        differentiation_mode=BACKWARDS,
        progress_bar=False,
    )
    registered_variables = get_registered_variables(config)
    rng = np.random.default_rng(21)
    shape = (cells,) * dimensionality
    x = (np.arange(cells) + 0.5) / cells
    grid = np.meshgrid(*([x] * dimensionality), indexing="ij")
    smooth = sum(np.sin(2.0 * np.pi * (coordinate + 0.1 * (axis + 1))) for axis, coordinate in enumerate(grid))
    fields = dict(
        density=1.0 + 0.3 * smooth / dimensionality + 0.05 * rng.normal(size=shape),
        gas_pressure=1.0 + 0.2 * smooth / dimensionality,
    )
    for axis, name in enumerate("xyz"[: 3 if mhd else dimensionality]):
        phase = grid[axis % dimensionality] + 0.2 * axis
        fields[f"velocity_{name}"] = 0.3 * np.cos(2.0 * np.pi * phase) + 0.05 * rng.normal(size=shape)
    if harsh:
        fields["density"] = 10.0 ** rng.uniform(-2.0, 0.0, shape)
        fields["gas_pressure"] = 1e-4 * np.ones(shape)
        fields["velocity_x"] = 4.0 * np.sign(np.sin(2.0 * np.pi * grid[0])) + rng.normal(size=shape)
    if mhd:
        for strength, name in zip((0.4, 0.3, 0.1), "xyz"):
            fields[f"magnetic_field_{name}"] = strength + 0.02 * rng.normal(size=shape)
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        **{name: jnp.asarray(value, dtype=jnp.float64) for name, value in fields.items()},
    )
    return config, registered_variables, state


def _gradient(case, interpret, pallas_adjoint, num_checkpoints=None):
    """
    The gradient of a weighted sum of the final state: three fixed steps, or (with ``num_checkpoints``) an adaptive
    run through the checkpointed loop.
    """
    config, registered_variables, state = _run_setup(case, interpret, pallas_adjoint)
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
@pytest.mark.parametrize("case", list(RUN_CASES))
def test_gradient_of_steps_with_the_adjoint_kernels(case, interpret):
    """Three fixed steps (float64): the gradient with ``pallas_adjoint`` against the native tangent of the kernels."""
    with jax.enable_x64(True):
        kernels, config, params, registered_variables, state = _gradient(case, interpret, True)
        native, *_ = _gradient(case, interpret, False)
        difference = _relative_difference(kernels, native)
        print(f"gradient of {GRADIENT_STEPS} steps, {case}: adjoint kernels, native tangent {difference:.2e}")
        assert np.all(np.isfinite(kernels))
        assert difference < GRADIENT_TOLERANCE
        if RUN_CASES[case][-1]:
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
    config, registered_variables, state = _stage_setup("mhd_2d_hlld_ties", True, jnp.float32)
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
