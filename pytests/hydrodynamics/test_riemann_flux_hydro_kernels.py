"""
The kernels of the hydrodynamic form of the finite-difference scheme with a Riemann flux
(``FDSolverConfig.scheme = RIEMANN_FLUX``, ``mhd=False``, ``BackendConfig.backend = PALLAS``): the two flux
kernels per axis of ``_riemann_flux_pallas.py`` and the stage combination, for the ideal, the isothermal and the
polytropic gas.

The array form is the definition of the scheme, so every check compares the kernels with it: two steps from a
rough state with periodic boundaries and a few steps of a smooth state with open boundaries in float32, through
the interpreter on any device (``BackendConfig.pallas_interpret``) and compiled where a GPU is present, the two
steps from the rough state compiled in float64, and the adjoint kernels of the reverse mode with
``BackendConfig.pallas_adjoint`` against the VJP of the array form (compiled, both precisions). The two forms are
different programs of the same arithmetic (the kernels project on the characteristic variables in primitive
form), so the comparison is to rounding, not bitwise. What the predicate refuses runs in the array form.

    JAX_PLATFORMS=cpu python -m pytest pytests/hydrodynamics/test_riemann_flux_hydro_kernels.py
"""

# general
import functools

# numerics
import numpy as np

# testing
import pytest

# jax
import jax
import jax.numpy as jnp

# astronomix constants
from astronomix.option_classes.simulation_config import (
    BACKWARDS,
    FINITE_DIFFERENCE,
    IDEAL_GAS,
    ISOTHERMAL,
    NATIVE_JAX,
    OPEN_BOUNDARY,
    PALLAS,
    PERIODIC_BOUNDARY,
    POLYTROPIC,
)

# astronomix containers
from astronomix.option_classes.presets import FD_RIEMANN_IDEAL_GAS, FD_RIEMANN_ISOTHERMAL
from astronomix.option_classes.simulation_config import (
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    SimulationConfig,
)
from astronomix.option_classes.simulation_params import SimulationParams

# astronomix functions
from astronomix._finite_difference._interface_fluxes._riemann_flux import (
    interface_flux,
    maximum_signal_speed,
    reads_velocity_fall,
    transverse_compression,
    velocity_fall,
)
from astronomix._finite_difference._interface_fluxes._riemann_flux_pallas import _riemann_flux_pallas_supported
from astronomix._finite_difference._ratio_rules import _floored_ratio
from astronomix._fluid_equations._equations import conserved_state_from_primitive
from astronomix.initial_condition_generation.construct_primitive_state import construct_primitive_state
from astronomix.option_classes.simulation_config import finalize_config
from astronomix.time_stepping.time_integration import time_integration
from astronomix.variable_registry.registered_variables import get_registered_variables

NUM_CELLS = 16
THREE_GASES = pytest.mark.parametrize(
    "equation_of_state", [IDEAL_GAS, ISOTHERMAL, POLYTROPIC], ids=["ideal_gas", "isothermal", "polytropic"]
)
BOTH_PATHS = pytest.mark.parametrize(
    "interpret",
    [True, pytest.param(False, marks=pytest.mark.gpu)],
    ids=["interpreted", "compiled"],
)
#: The solver options of the two forward schemes of the kernels: the default one (the ramped correction weight of
#: the cell-flux correction) and the one with the smoothness switch (the basis blend acts in the MHD form only).
SCHEMES = {"default": {}, "switch": dict(correction_ramp=False)}
BOTH_SCHEMES = pytest.mark.parametrize("scheme", list(SCHEMES))

#: Bound on the largest difference between the kernels and the array form after two steps from the rough state
#: (and after the steps with open boundaries), relative to the largest value of the state. Measured with the
#: interpreted kernels on a CPU (float32, 16 cells per axis): 2.5e-07 (ideal gas), 2.2e-07 (isothermal,
#: polytropic), at most 1.8e-07 in 1D and 2D; with open boundaries (smooth state, five steps) 2.0e-05, which in
#: float64 is 1.0e-15: single entries at which float32 rounding flips a selection. Compiled on a GH200: 2.9e-07 in
#: 3D, 2.7e-07 in 1D and 2D, 1.4e-05 with open boundaries. The bound is five times the largest.
STEP_TOLERANCE = 1e-4
#: The same in float64 (compiled on a GH200: at most 6.9e-16 in 3D, 1.3e-16 in 1D).
DOUBLE_STEP_TOLERANCE = 1e-12
#: Bounds on the largest difference between a cotangent of the adjoint kernels (state, reference step, eta) and
#: the VJP of the array form, relative to its largest value, per precision (the bounds of the MHD form). A
#: near-tie of a selection that the two programs decide differently makes the derivative jump.
ADJOINT_TOLERANCE = {"single": 1e-4, "double": 1e-11}
ADJOINT_OUTLIERS = {"single": 1e-2, "double": 0.0}
#: The ghost layers of the hydrodynamic form in 3D (``finalize_config``): with the ramped correction weight 5,
#: rounded up to 8 for the kernels, with the smoothness switch 4; a block of 8 cells tiles 16 + 2 * 8 and 16 + 2 * 4.
GHOST_CELLS = {"default": 8, "switch": 4}


def _config(equation_of_state, backend, interpret=False, boundary=PERIODIC_BOUNDARY, dimensionality=3, mhd=False,
            scheme="default"):
    """A configuration of the hydrodynamic form with the preset of the gas and a scheme of ``SCHEMES``."""
    preset = FD_RIEMANN_IDEAL_GAS if equation_of_state == IDEAL_GAS else FD_RIEMANN_ISOTHERMAL
    side = BoundarySettings1D(boundary, boundary)
    return SimulationConfig(
        solver_mode=FINITE_DIFFERENCE,
        dimensionality=dimensionality,
        mhd=mhd,
        equation_of_state=equation_of_state,
        num_cells=NUM_CELLS,
        box_size=1.0,
        boundary_settings=side if dimensionality == 1 else BoundarySettings(*([side] * dimensionality)),
        backend_config=BackendConfig(backend=backend, pallas_interpret=interpret),
        solver_config=preset._replace(**SCHEMES[scheme]),
        progress_bar=False,
    )


def _params(t_end):
    """The parameters of a run to ``t_end`` at a CFL number of 0.5 (polytropic: Gamma 0.7, K 1)."""
    return SimulationParams(
        C_cfl=0.5, gamma=5.0 / 3.0, isothermal_sound_speed=1.0, polytropic_constant=1.0, polytropic_exponent=0.7,
        minimum_density=1e-10, minimum_pressure=1e-12, t_end=t_end,
    )


def _state(config, registered_variables, rough):
    """A rough state (density 0.1 to 1, velocities of rms 1, pressure 0.1 to 10 times rho) or a smooth one."""
    x = (np.arange(NUM_CELLS) + 0.5) / NUM_CELLS
    X, Y, Z = list(np.meshgrid(*([x] * config.dimensionality), indexing="ij")) + [0.0] * (3 - config.dimensionality)
    shape = X.shape
    if rough:
        rng = np.random.default_rng(3)
        density = 10.0 ** rng.uniform(-1.0, 0.0, shape)
        velocity = [rng.normal(size=shape) for _ in range(config.dimensionality)]
        pressure = density * 10.0 ** rng.uniform(-1.0, 1.0, shape)
    else:
        density = 1.0 + 0.3 * np.sin(2 * np.pi * (X + 2 * Y)) * np.cos(2 * np.pi * Z)
        velocity = [0.3 * np.sin(2 * np.pi * Y), 0.2 * np.cos(2 * np.pi * Z), 0.1 * np.sin(2 * np.pi * X)]
        velocity = [component + 0.0 * X for component in velocity[: config.dimensionality]]
        pressure = 1.0 + 0.2 * np.cos(2 * np.pi * (X - Z))
    fields = dict(density=jnp.asarray(density, jnp.float32))
    for axis, component in zip("xyz", velocity):
        fields[f"velocity_{axis}"] = jnp.asarray(component, jnp.float32)
    if config.equation_of_state == IDEAL_GAS:
        fields["gas_pressure"] = jnp.asarray(pressure, jnp.float32)
    return construct_primitive_state(config=config, registered_variables=registered_variables, **fields)


def _fraction_above(a, b, tolerance):
    """The fraction of the entries at which a and b differ by more than ``tolerance`` times the largest value of b."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.mean(np.abs(a - b) > tolerance * np.max(np.abs(b))))


def _relative_difference(a, b):
    """max |a - b| relative to the largest value of b, and the number of differing entries."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b))), int(np.sum(a != b))


@functools.lru_cache(maxsize=None)
def _run(equation_of_state, backend, interpret, boundary, dimensionality=3, dtype=jnp.float32, scheme="default"):
    """(initial state, final state): two steps from the rough state (periodic) or the smooth state (open)."""
    config = _config(equation_of_state, backend, interpret, boundary, dimensionality, scheme=scheme)
    registered_variables = get_registered_variables(config)
    state = _state(config, registered_variables, rough=boundary == PERIODIC_BOUNDARY).astype(dtype)
    config = finalize_config(config, state.shape)
    padded = jnp.zeros(
        (registered_variables.num_vars,) + (NUM_CELLS + 2 * config.num_ghost_cells,) * dimensionality, dtype
    )
    assert bool(_riemann_flux_pallas_supported(padded, config)) == (backend == PALLAS)
    t_end = 0.004 if boundary == PERIODIC_BOUNDARY else 0.03
    final = time_integration(state, config, _params(t_end), registered_variables)
    return np.asarray(state), np.asarray(final)


@pytest.mark.slow
@BOTH_SCHEMES
@BOTH_PATHS
@THREE_GASES
def test_step_of_the_kernels_equals_the_array_form(equation_of_state, interpret, scheme):
    """Two steps from the rough state, periodic: the kernels against the array form, to rounding."""
    state, array_form = _run(equation_of_state, NATIVE_JAX, False, PERIODIC_BOUNDARY, scheme=scheme)
    _, kernels = _run(equation_of_state, PALLAS, interpret, PERIODIC_BOUNDARY, scheme=scheme)
    difference, differing = _relative_difference(kernels, array_form)
    change, _ = _relative_difference(array_form, state)
    print(f"kernel steps {scheme} eos {equation_of_state} interpret {interpret}: {differing} of {kernels.size} entries "
          f"differ, largest difference {difference:.2e} of the largest value (the steps change {change:.2e})")
    assert kernels.dtype == np.float32 and np.all(np.isfinite(kernels))
    assert change > 1e-2
    assert difference < STEP_TOLERANCE


@BOTH_PATHS
@THREE_GASES
@pytest.mark.parametrize("dimensionality", [1, 2], ids=["1d", "2d"])
def test_lower_dimensional_steps_of_the_kernels_equal_the_array_form(dimensionality, equation_of_state, interpret):
    """1D and 2D, the same two steps: the kernels on a layer of one cell across against the array form."""
    state, array_form = _run(equation_of_state, NATIVE_JAX, False, PERIODIC_BOUNDARY, dimensionality)
    _, kernels = _run(equation_of_state, PALLAS, interpret, PERIODIC_BOUNDARY, dimensionality)
    difference, differing = _relative_difference(kernels, array_form)
    change, _ = _relative_difference(array_form, state)
    print(f"{dimensionality}D kernel steps eos {equation_of_state} interpret {interpret}: {differing} of "
          f"{kernels.size} entries differ, largest difference {difference:.2e} of the largest value (the steps "
          f"change {change:.2e})")
    assert kernels.dtype == np.float32 and np.all(np.isfinite(kernels))
    assert change > 1e-2
    assert difference < STEP_TOLERANCE


@pytest.mark.slow
@pytest.mark.gpu
@THREE_GASES
@pytest.mark.parametrize("dimensionality", [1, 3], ids=["1d", "3d"])
def test_steps_of_the_kernels_equal_the_array_form_in_double_precision(dimensionality, equation_of_state):
    """The two steps from the rough state in float64: the compiled kernels against the array form, to rounding."""
    with jax.enable_x64(True):
        _, array_form = _run(equation_of_state, NATIVE_JAX, False, PERIODIC_BOUNDARY, dimensionality, jnp.float64)
        _, kernels = _run(equation_of_state, PALLAS, False, PERIODIC_BOUNDARY, dimensionality, jnp.float64)
        difference, differing = _relative_difference(kernels, array_form)
        print(f"{dimensionality}D kernel steps float64 eos {equation_of_state}: {differing} of {kernels.size} entries "
              f"differ, largest difference {difference:.2e} of the largest value")
        assert kernels.dtype == np.float64 and np.all(np.isfinite(kernels))
        assert difference < DOUBLE_STEP_TOLERANCE


def _flux_cotangents(config, params, registered_variables, state, cotangent):
    """
    Per axis the cotangents of state, reference step, eta and (where the scheme reads it: the ramped correction
    weight) velocity fall of ``interface_flux``, in one program (one build of the adjoint kernels serves the axes).
    """
    etas = transverse_compression(state, params, config, registered_variables)
    falls = [None] * config.dimensionality
    if reads_velocity_fall(config):
        falls = velocity_fall(state, params, config, registered_variables)
    cotangents = []
    for axis in range(config.dimensionality):
        reference_step = _floored_ratio(1.0, maximum_signal_speed(state, params, config, registered_variables, axis))

        def flux(conserved_state, step, compression, sensor=None, axis=axis):
            return interface_flux(
                conserved_state, None, step, compression, sensor, params, config, registered_variables, axis
            )

        primals = (state, reference_step, etas[axis]) + (() if falls[axis] is None else (falls[axis],))
        _, flux_vjp = jax.vjp(flux, *primals)
        cotangents.append(flux_vjp(cotangent))
    return cotangents


@pytest.mark.slow
@pytest.mark.gpu
@BOTH_SCHEMES
@pytest.mark.parametrize("precision", ["single", "double"])
@pytest.mark.parametrize("dimensionality", [1, 3], ids=["1d", "3d"])
@THREE_GASES
def test_adjoint_kernels_equal_the_vjp_of_the_array_form(equation_of_state, dimensionality, precision, scheme):
    """
    The reverse mode of the interface flux with ``pallas_adjoint`` (the adjoint kernels) against the VJP of the
    array form, per axis, at the conserved state of the rough state and a random cotangent.
    """
    with jax.enable_x64(precision == "double"):
        dtype = jnp.float64 if precision == "double" else jnp.float32
        params = _params(0.004)
        results = {}
        for backend in (NATIVE_JAX, PALLAS):
            config = _config(equation_of_state, backend, dimensionality=dimensionality, scheme=scheme)
            registered_variables = get_registered_variables(config)
            primitive = _state(config, registered_variables, rough=True).astype(dtype)
            config = finalize_config(config, primitive.shape)
            config = config._replace(
                differentiation_mode=BACKWARDS, backend_config=config.backend_config._replace(pallas_adjoint=True)
            )
            state = conserved_state_from_primitive(primitive, params.gamma, config, registered_variables)
            cotangent = jax.random.normal(jax.random.key(7), state.shape, dtype)
            cotangents = jax.jit(_flux_cotangents, static_argnums=(0, 2))
            results[backend] = cotangents(config, params, registered_variables, state, cotangent)
        for axis in range(dimensionality):
            for name, kernels, array_form in zip(
                ("state", "reference step", "eta", "fall"), results[PALLAS][axis], results[NATIVE_JAX][axis]
            ):
                difference, _ = _relative_difference(kernels, array_form)
                print(f"adjoint {precision} {scheme} {dimensionality}D eos {equation_of_state} axis {axis}, {name}: "
                      f"{difference:.2e}")
                assert kernels.dtype == dtype
                assert np.all(np.isfinite(kernels))
                assert _fraction_above(kernels, array_form, ADJOINT_TOLERANCE[precision]) <= ADJOINT_OUTLIERS[precision]


@pytest.mark.slow
@BOTH_PATHS
def test_open_boundaries_with_the_kernels(interpret):
    """Open boundaries, ideal gas, smooth state: the kernels on the padded grid against the array form."""
    _, array_form = _run(IDEAL_GAS, NATIVE_JAX, False, OPEN_BOUNDARY)
    _, kernels = _run(IDEAL_GAS, PALLAS, interpret, OPEN_BOUNDARY)
    difference, differing = _relative_difference(kernels, array_form)
    print(f"kernels with open boundaries, interpret {interpret}: {differing} of {kernels.size} entries differ, "
          f"largest difference {difference:.2e} of the largest value")
    assert np.all(np.isfinite(kernels))
    assert difference < STEP_TOLERANCE


@THREE_GASES
def test_predicate(equation_of_state):
    """The kernels serve the hydrodynamic form in 1D to 3D on the Pallas backend; the native backend runs the
    array form, and so does the polytropic gas in the MHD form."""
    probe = jnp.zeros((5,) + (NUM_CELLS,) * 3, jnp.float32)
    assert _riemann_flux_pallas_supported(probe, _config(equation_of_state, PALLAS, interpret=True))
    assert not _riemann_flux_pallas_supported(probe, _config(equation_of_state, NATIVE_JAX))
    for dimensionality, served in ((1, True), (2, True)):
        config = _config(equation_of_state, PALLAS, interpret=True, dimensionality=dimensionality)
        probe_low = jnp.zeros((5,) + (NUM_CELLS,) * dimensionality, jnp.float32)
        assert bool(_riemann_flux_pallas_supported(probe_low, config)) == served
    mhd_config = _config(equation_of_state, PALLAS, interpret=True, mhd=True)
    assert bool(_riemann_flux_pallas_supported(probe, mhd_config)) == (equation_of_state != POLYTROPIC)
