"""
The straight-through derivative of the finite-difference scheme with a Riemann flux
(``FDSolverConfig.ad_smooth_sibling``): values of the configured scheme, derivative of its smooth sibling (the
ramped correction weight, the basis blend and the smooth limiters) at the same state.

* the option is off by default, and the default scheme is the one with the ramped correction weight and without
  the basis blend (the smoothness switch is the option ``correction_ramp=False``);
* the rules of ``finalize_config``: the option needs ``scheme = RIEMANN_FLUX``, excludes ``smooth_limiters`` (the
  scheme would be its own sibling) and takes the ghost layers of the sibling's stencil; the flux-splitting scheme
  finalizes with the default fields;
* with the option the interface flux, the edge EMFs and a stage right-hand side have the values of the scheme
  without it, bit for bit;
* the derivative of one flux call and of the edge EMFs is the derivative of the sibling at the same state, and
  not the one of the scheme itself;
* the adjoint kernels of the sibling as the reverse rule of the forward kernels give the cotangents of the
  array-form rule (interpreted kernels; slow);
* a run with the option is the run without it, bit for bit (slow: it compiles the step twice).

The derivatives are evaluated without compiling (``jax.disable_jit``): a compiled derivative of one flux call
takes minutes on a CPU, operation by operation it takes seconds. Float64, 12^3 periodic box (the kernels 16^3).
"""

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
    WENO_FLUX_SPLITTING,
)

# astronomix containers
from astronomix.option_classes.presets import FD_PAPER, FD_RIEMANN_IDEAL_GAS, FD_RIEMANN_ISOTHERMAL
from astronomix.option_classes.simulation_config import (
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    FDSolverConfig,
    SimulationConfig,
)
from astronomix.option_classes.simulation_params import SimulationParams

# astronomix functions
from astronomix._finite_difference._interface_fluxes._riemann_flux import (
    edge_limiter_sensors,
    interface_flux,
    maximum_signal_speed,
    reads_velocity_fall,
    sibling_adjoint_kernels_selected,
    transverse_compression,
    velocity_fall,
)
from astronomix._finite_difference._interface_fluxes._riemann_flux_pallas import _riemann_flux_pallas_supported
from astronomix._finite_difference._magnetic_update._constrained_transport import update_cell_center_fields
from astronomix._finite_difference._magnetic_update._flux_form_ct import (
    _edge_emfs,
    _edge_emfs_of_the_scheme,
    flux_form_ct_rhs,
    flux_form_ct_rhs_with_energy,
)
from astronomix._finite_difference._ratio_rules import _floored_ratio
from astronomix._finite_difference._straight_through import sibling_config, with_derivative_of_sibling
from astronomix._finite_difference._time_integrators._ssprk import _riemann_flux_increment
from astronomix._fluid_equations._equations import conserved_state_from_primitive
from astronomix._spatial_operators._interpolate import interp_face_to_center
from astronomix.analysis_helpers._exposed_rhs import _exposed_rhs
from astronomix.initial_condition_generation.construct_primitive_state import construct_primitive_state
from astronomix.option_classes.simulation_config import finalize_config
from astronomix.time_stepping.time_integration import time_integration
from astronomix.variable_registry.registered_variables import get_registered_variables

# The comparisons are to rounding or bitwise.
pytestmark = pytest.mark.x64

NUM_CELLS = 12
KERNEL_CELLS = 16
SOUND_SPEED = 0.1
GAMMA = 5.0 / 3.0
PRESETS = {ISOTHERMAL: FD_RIEMANN_ISOTHERMAL, IDEAL_GAS: FD_RIEMANN_IDEAL_GAS}
BOTH_GASES = pytest.mark.parametrize("equation_of_state", [ISOTHERMAL, IDEAL_GAS], ids=["isothermal", "ideal_gas"])
#: Bound on the difference between two evaluations of one derivative (relative to its largest entry).
ROUNDING = 1e-11


def _config(equation_of_state, num_cells=NUM_CELLS, boundary=PERIODIC_BOUNDARY, backend=NATIVE_JAX, mhd=True,
            dimensionality=3, **options):
    """A finite-difference configuration with the Riemann-flux preset of the gas and the given solver options."""
    side = BoundarySettings1D(boundary, boundary)
    return SimulationConfig(
        solver_mode=FINITE_DIFFERENCE,
        dimensionality=dimensionality,
        mhd=mhd,
        equation_of_state=equation_of_state,
        num_cells=num_cells,
        box_size=1.0,
        boundary_settings=side if dimensionality == 1 else BoundarySettings(side, side, side),
        backend_config=backend if isinstance(backend, BackendConfig) else BackendConfig(backend=backend),
        solver_config=PRESETS[equation_of_state]._replace(**options),
        progress_bar=False,
    )


def _params(equation_of_state, t_end=1.0):
    if equation_of_state == IDEAL_GAS:
        return SimulationParams(C_cfl=0.5, gamma=GAMMA, minimum_density=1e-10, minimum_pressure=1e-12, t_end=t_end)
    return SimulationParams(C_cfl=0.5, minimum_density=1e-10, isothermal_sound_speed=SOUND_SPEED, t_end=t_end)


def _finalized(config):
    """(registered variables, finalized configuration) of a configuration on its cubic grid."""
    registered_variables = get_registered_variables(config)
    shape = (registered_variables.num_vars,) + (config.num_cells,) * config.dimensionality
    return registered_variables, finalize_config(config, shape)


def _fields(num_cells, equation_of_state):
    """
    Density, velocity, interface fields and pressure of a state with smooth flow and a front next to each other
    (the state of ``test_smooth_limiters.py``): the velocity along x falls across the plane x = 1/2 by an amount
    that grows along y from nothing to about 0.7 fast speeds, so that the sibling's sensor takes the values 0, 1
    and those of the ramps in between, plus a cell-to-cell roughness of a few per cent, which makes the limiters
    of the default scheme act away from the front as well.
    """
    x = (np.arange(num_cells) + 0.5) / num_cells
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")

    def s(a):
        return np.sin(2.0 * np.pi * a)

    def c(a):
        return np.cos(2.0 * np.pi * a)

    random = np.random.default_rng(11)
    half = 0.5 / num_cells
    density = 1.0 + 0.15 * s(X + 0.07) * c(Y + 0.13) + 0.08 * s(Z + 0.11)
    density = density * (1.0 + 0.03 * random.standard_normal(X.shape))
    front = -0.25 * np.tanh((X - 0.5) / 0.08) * np.cos(np.pi * (Y - 0.5)) ** 2
    scale = 1.0 if equation_of_state == ISOTHERMAL else 6.0  # the fast speed of the ideal gas below is larger
    velocity = [
        scale * (front + 0.02 * s(Y + 0.21) * c(Z + 0.03)),
        scale * (0.05 * s(Z + 0.41) * c(X + 0.09) + 0.02 * s(Y + 0.57)),
        scale * (0.05 * s(X + 0.29) * c(Y + 0.19) + 0.02 * c(Z + 0.23)),
    ]
    velocity = [component + 0.005 * scale * random.standard_normal(X.shape) for component in velocity]
    # each interface component does not depend on its own coordinate, plus a pair whose differences cancel
    faces = [
        0.3 + 0.1 * s(Y + 0.12) * c(Z + 0.04) + 0.04 * s(X + half + 0.37) * c(Y + 0.27),
        0.15 + 0.1 * s(Z + 0.33) * c(X + 0.06) - 0.04 * c(X + 0.37) * s(Y + half + 0.27),
        0.1 + 0.1 * s(X + 0.71) * c(Y + 0.08),
    ]
    pressure = 0.6 * (1.0 + 0.2 * c(X + Y + 0.05) + 0.1 * s(Z + 0.15))
    return density, velocity, [jnp.asarray(face) for face in faces], pressure


def _conserved(registered_variables, equation_of_state, num_cells=NUM_CELLS):
    """The cell-centred rows of the conserved state (field interpolated from the interface fields) and the faces."""
    density, velocity, faces, pressure = _fields(num_cells, equation_of_state)
    first_face = registered_variables.interface_magnetic_field_index.x
    state = jnp.zeros((first_face,) + density.shape)
    state = state.at[registered_variables.density_index].set(density)
    kinetic, magnetic = 0.0, 0.0
    for axis, (row, field_row) in enumerate(
        zip(registered_variables.momentum_index, registered_variables.magnetic_index, strict=True)
    ):
        centred = interp_face_to_center(faces[axis], axis)
        state = state.at[row].set(density * velocity[axis])
        state = state.at[field_row].set(centred)
        kinetic = kinetic + 0.5 * density * velocity[axis] ** 2
        magnetic = magnetic + 0.5 * centred**2
    if equation_of_state == IDEAL_GAS:
        state = state.at[registered_variables.energy_index].set(pressure / (GAMMA - 1.0) + kinetic + magnetic)
    return state, tuple(faces)


def _primitive_state(config, registered_variables, equation_of_state, num_cells=NUM_CELLS):
    """The primitive state of ``_fields`` for ``time_integration``."""
    density, velocity, faces, pressure = _fields(num_cells, equation_of_state)
    fields = dict(
        density=jnp.asarray(density),
        velocity_x=jnp.asarray(velocity[0]),
        velocity_y=jnp.asarray(velocity[1]),
        velocity_z=jnp.asarray(velocity[2]),
        magnetic_field_x=interp_face_to_center(faces[0], 0),
        magnetic_field_y=interp_face_to_center(faces[1], 1),
        magnetic_field_z=interp_face_to_center(faces[2], 2),
        interface_magnetic_field_x=faces[0],
        interface_magnetic_field_y=faces[1],
        interface_magnetic_field_z=faces[2],
    )
    if equation_of_state == IDEAL_GAS:
        fields["gas_pressure"] = jnp.asarray(pressure)
    return construct_primitive_state(config=config, registered_variables=registered_variables, **fields)


def _flux_problem(equation_of_state, axis, num_cells=NUM_CELLS, backend=NATIVE_JAX, **options):
    """
    (flux function of (state, face field, reference step, eta), its arguments, the configuration) for one call
    of ``interface_flux`` along ``axis``. The scheme's velocity fall (ramped weight, smooth limiters) is formed
    from the state inside the function, as a stage forms it.
    """
    registered_variables, config = _finalized(_config(equation_of_state, num_cells, backend=backend, **options))
    if isinstance(backend, BackendConfig) and backend.pallas_adjoint:
        config = config._replace(differentiation_mode=BACKWARDS)
    params = _params(equation_of_state)
    state, faces = _conserved(registered_variables, equation_of_state, num_cells)
    eta = transverse_compression(state, params, config, registered_variables)[axis]
    step = _floored_ratio(1.0, maximum_signal_speed(state, params, config, registered_variables, axis))

    def flux(conserved, face_field, reference_step, compression):
        fall = None
        if reads_velocity_fall(config):
            fall = velocity_fall(conserved, params, config, registered_variables)[axis]
        return interface_flux(
            conserved, face_field, reference_step, compression, fall, params, config, registered_variables, axis
        )

    return flux, (state, faces[axis], step, eta), config


def _flux_and_cotangents(flux, arguments, seed=7):
    """The flux and its cotangents for a random flux cotangent, evaluated without compiling."""
    cotangent = jax.random.normal(jax.random.key(seed), arguments[0].shape, arguments[0].dtype)
    with jax.disable_jit():
        value, flux_vjp = jax.vjp(flux, *arguments)
        cotangents = flux_vjp(cotangent)
    return np.asarray(value), [np.asarray(c) for c in cotangents]


def _difference(a, b):
    """max |a - b| relative to the largest entry of b (the difference itself where b vanishes)."""
    a, b = np.asarray(a), np.asarray(b)
    scale = float(np.max(np.abs(b)))
    return float(np.max(np.abs(a - b))) / (scale if scale > 0.0 else 1.0)


# ======================= configuration =======================


def test_option_is_off_by_default_and_the_default_scheme_has_the_ramp():
    """The standard: the ramped correction weight, no basis blend, no smooth limiters, no straight-through rule."""
    for solver in (FDSolverConfig(), FD_RIEMANN_ISOTHERMAL, FD_RIEMANN_IDEAL_GAS):
        assert solver.ad_smooth_sibling is False
        assert solver.correction_ramp is True and solver.basis_blend is False and solver.smooth_limiters is False
    # through the presets and through a bare configuration of the scheme alike, also after finalize_config
    for solver in (FD_RIEMANN_IDEAL_GAS, FDSolverConfig(scheme=FD_RIEMANN_IDEAL_GAS.scheme)):
        _, config = _finalized(_config(IDEAL_GAS)._replace(solver_config=solver))
        assert config.solver_config.correction_ramp is True and reads_velocity_fall(config)
    # the smoothness switch on request
    _, switched = _finalized(_config(IDEAL_GAS, correction_ramp=False))
    assert switched.solver_config.correction_ramp is False and not reads_velocity_fall(switched)


def test_sibling_configuration():
    """The sibling: ramped weight, basis blend, smooth limiters, no rule of its own; everything else as configured."""
    _, config = _finalized(_config(IDEAL_GAS, ad_smooth_sibling=True))
    sibling = sibling_config(config)
    solver = sibling.solver_config
    assert (solver.correction_ramp, solver.basis_blend, solver.smooth_limiters, solver.ad_smooth_sibling) == (
        True, True, True, False,
    )
    assert sibling._replace(solver_config=config.solver_config) == config
    # with the blend configured, or the smoothness switch, the option keeps it in the forward scheme
    _, ramped = _finalized(_config(IDEAL_GAS, ad_smooth_sibling=True, basis_blend=True))
    assert ramped.solver_config.correction_ramp and ramped.solver_config.basis_blend
    _, switched = _finalized(_config(IDEAL_GAS, ad_smooth_sibling=True, correction_ramp=False))
    assert switched.solver_config.correction_ramp is False and switched.solver_config.basis_blend is False
    assert reads_velocity_fall(ramped) and reads_velocity_fall(config) and not reads_velocity_fall(switched)


@pytest.mark.parametrize("option", ["correction_ramp", "basis_blend", "smooth_limiters", "ad_smooth_sibling"])
def test_options_are_rejected_with_the_other_scheme(option):
    """Under ``WENO_FLUX_SPLITTING`` the options of the Riemann-flux scheme keep their defaults (the ramp's is True)."""
    solver = FDSolverConfig(scheme=WENO_FLUX_SPLITTING, **{option: not FDSolverConfig._field_defaults[option]})
    config = _config(ISOTHERMAL)._replace(solver_config=solver)
    with pytest.raises(ValueError, match=f"{option} is read with scheme=RIEMANN_FLUX only"):
        _finalized(config)


def test_the_flux_splitting_scheme_finalizes_with_the_default_fields():
    """``FDSolverConfig()`` (flux splitting) and its paper preset: the default fields pass, nothing is changed."""
    for solver in (FDSolverConfig(), FD_PAPER):
        assert solver.scheme == WENO_FLUX_SPLITTING
        _, config = _finalized(_config(ISOTHERMAL)._replace(solver_config=solver))
        assert config.solver_config == solver


def test_option_is_rejected_with_the_smooth_limiters():
    """With ``smooth_limiters`` the scheme is its own sibling: the combination is refused."""
    with pytest.raises(ValueError, match="its own sibling"):
        _finalized(_config(ISOTHERMAL, smooth_limiters=True, ad_smooth_sibling=True))


def test_smooth_limiters_imply_the_ramp_and_the_blend():
    _, config = _finalized(_config(ISOTHERMAL, smooth_limiters=True))
    assert config.solver_config.correction_ramp is True and config.solver_config.basis_blend is True


def test_finalize_config_serves_the_option_with_both_backends():
    for backend in (NATIVE_JAX, PALLAS):
        _, config = _finalized(_config(IDEAL_GAS, backend=backend, ad_smooth_sibling=True))
        assert config.solver_config.ad_smooth_sibling is True
        # the forward scheme stays the configured one
        assert config.solver_config.smooth_limiters is False and config.solver_config.basis_blend is False
        assert config.solver_config.correction_ramp is True


def test_ghost_layers_cover_the_stencil_of_the_sibling():
    """
    Open boundaries: default (the ramp) 8 (MHD, 3D) and 5 (hydrodynamics, 1D), also with the blend; the smoothness
    switch 7 -> 8 and 4; the option 11 -> 12 and 8.
    """
    layers = {}
    for name, options in (
        ("default", {}),
        ("ramp", dict(basis_blend=True)),
        ("switch", dict(correction_ramp=False)),
        ("option", dict(ad_smooth_sibling=True)),
        ("smooth", dict(smooth_limiters=True)),
    ):
        _, mhd = _finalized(_config(ISOTHERMAL, boundary=OPEN_BOUNDARY, **options))
        _, hydro = _finalized(
            _config(ISOTHERMAL, num_cells=64, boundary=OPEN_BOUNDARY, mhd=False, dimensionality=1, **options)
        )
        layers[name] = (mhd.num_ghost_cells, hydro.num_ghost_cells)
    assert layers == {"default": (8, 5), "ramp": (8, 5), "switch": (8, 4), "option": (12, 8), "smooth": (12, 8)}


def test_adjoint_kernels_of_the_sibling_are_selected_in_the_reverse_mode_only():
    """The predicate of the dispatch: the option, BACKWARDS, ``pallas_adjoint``, the MHD form, kernels that run."""
    registered_variables = get_registered_variables(_config(IDEAL_GAS, KERNEL_CELLS))
    probe = np.zeros((registered_variables.interface_magnetic_field_index.x,) + (KERNEL_CELLS,) * 3)
    interpreted = BackendConfig(backend=PALLAS, pallas_interpret=True, pallas_adjoint=True)

    def selected(backend, mode=BACKWARDS, **options):
        _, config = _finalized(_config(IDEAL_GAS, KERNEL_CELLS, backend=backend, **options))
        return sibling_adjoint_kernels_selected(probe, config._replace(differentiation_mode=mode))

    assert selected(interpreted, ad_smooth_sibling=True)
    assert not selected(interpreted)
    assert not selected(interpreted._replace(pallas_adjoint=False), ad_smooth_sibling=True)
    assert not selected(BackendConfig(backend=NATIVE_JAX, pallas_adjoint=True), ad_smooth_sibling=True)
    _, forwards = _finalized(_config(IDEAL_GAS, KERNEL_CELLS, backend=interpreted, ad_smooth_sibling=True))
    assert not sibling_adjoint_kernels_selected(probe, forwards)


# ======================= the rule =======================


def test_rule_gives_the_value_of_the_scheme_and_the_derivative_of_the_sibling():
    """``with_derivative_of_sibling`` on two scalar functions: value, forward mode, reverse mode, no trace of the
    sibling without a differentiation."""
    traced = []

    def scheme(x, y):
        return jnp.sin(x) * y

    def sibling(x, y):
        traced.append(1)
        return x**3 + 2.0 * y

    def ruled(x, y):
        return with_derivative_of_sibling((x, y), scheme=scheme, sibling=sibling)

    x, y = jnp.asarray(0.7), jnp.asarray(1.3)
    assert float(jax.jit(ruled)(x, y)) == float(jax.jit(scheme)(x, y)) and not traced
    value, tangent = jax.jvp(ruled, (x, y), (jnp.asarray(1.0), jnp.asarray(0.5)))
    assert float(value) == float(scheme(x, y))
    assert float(tangent) == pytest.approx(3.0 * 0.7**2 + 2.0 * 0.5, rel=1e-14)
    gradient = jax.grad(ruled, argnums=(0, 1))(x, y)
    assert [float(g) for g in gradient] == pytest.approx([3.0 * 0.7**2, 2.0], rel=1e-14)


def test_rule_holds_under_a_second_differentiation():
    """
    The value that the rule returns is the ruled function itself, so a second differentiation (a Hessian-vector
    product) takes the sibling's tangent for the value as well: with the scheme F = sin and the sibling S = x^3,
    f = ruled(x)^2 has f' = 2 F S' and f'' = 2 S'^2 + 2 F S''. With the scheme's own derivative of the value it
    would be 2 F' S' + 2 F S''.
    """

    def squared(x):
        return with_derivative_of_sibling((x,), scheme=jnp.sin, sibling=lambda a: a**3) ** 2

    x = jnp.asarray(0.7)
    value, slope, curvature = np.sin(0.7), 3.0 * 0.7**2, 6.0 * 0.7
    expected = 2.0 * slope**2 + 2.0 * value * curvature
    own = 2.0 * np.cos(0.7) * slope + 2.0 * value * curvature
    assert abs(expected - own) > 1.0
    assert float(jax.grad(squared)(x)) == pytest.approx(2.0 * value * slope, rel=1e-14)
    assert float(jax.grad(jax.grad(squared))(x)) == pytest.approx(expected, rel=1e-13)
    _, forward_over_reverse = jax.jvp(jax.grad(squared), (x,), (jnp.asarray(1.0),))
    assert float(forward_over_reverse) == pytest.approx(expected, rel=1e-13)
    assert float(jax.jit(jax.jacfwd(jax.jacfwd(squared)))(x)) == pytest.approx(expected, rel=1e-13)


# ======================= values =======================


@BOTH_GASES
def test_flux_values_with_the_option_are_those_of_the_scheme(equation_of_state):
    """One flux call per axis with the option: the flux of the scheme without it, bit for bit."""
    for axis in range(3):
        flux, arguments, _ = _flux_problem(equation_of_state, axis)
        ruled, _, _ = _flux_problem(equation_of_state, axis, ad_smooth_sibling=True)
        with jax.disable_jit():
            expected, obtained = np.asarray(flux(*arguments)), np.asarray(ruled(*arguments))
        assert np.all(np.isfinite(expected))
        assert obtained.tobytes() == expected.tobytes()


@BOTH_GASES
def test_stage_values_with_the_option_are_those_of_the_scheme(equation_of_state):
    """The increments of one stage (fluid and interface fields) with the option and without, bit for bit."""
    results = []
    for options in ({}, dict(ad_smooth_sibling=True)):
        registered_variables, config = _finalized(_config(equation_of_state, **options))
        params = _params(equation_of_state)
        state, faces = _conserved(registered_variables, equation_of_state)
        spacing = 1.0 / NUM_CELLS
        dt = 0.1 * spacing
        with jax.disable_jit():
            state = update_cell_center_fields(state, *faces, config, registered_variables, params)
            increment, _, edge_sensors = _riemann_flux_increment(
                state, faces, dt / spacing, params, config, registered_variables
            )
            assert edge_sensors is None
            if equation_of_state == IDEAL_GAS:
                fields = flux_form_ct_rhs_with_energy(state, *faces, dt, spacing, params, config, registered_variables)
            else:
                fields = flux_form_ct_rhs(state, *faces, dt, spacing, params, config, registered_variables)
        results.append([np.asarray(increment)] + [np.asarray(field) for field in fields])
    for without, with_option in zip(*results, strict=True):
        assert np.all(np.isfinite(without)) and np.max(np.abs(without)) > 0.0
        assert with_option.tobytes() == without.tobytes()


# ======================= derivatives =======================


def test_flux_derivative_with_the_option_is_the_derivative_of_the_sibling():
    """
    One flux call along y (ideal gas): with the option the value is the scheme's and the cotangents of state,
    face field, reference step and eta are those of the sibling at the same arguments, and not the scheme's own.
    """
    axis = 1
    flux, arguments, _ = _flux_problem(IDEAL_GAS, axis)
    ruled, _, _ = _flux_problem(IDEAL_GAS, axis, ad_smooth_sibling=True)
    sibling, _, _ = _flux_problem(IDEAL_GAS, axis, smooth_limiters=True)
    value, own = _flux_and_cotangents(flux, arguments)
    ruled_value, ruled_cotangents = _flux_and_cotangents(ruled, arguments)
    sibling_value, sibling_cotangents = _flux_and_cotangents(sibling, arguments)
    assert ruled_value.tobytes() == value.tobytes()
    # the sibling is another scheme at this state, and the scheme's own derivative another derivative
    assert _difference(sibling_value, value) > 1e-4
    assert _difference(own[0], sibling_cotangents[0]) > 1e-2
    for name, obtained, expected in zip(("state", "face field", "reference step", "eta"), ruled_cotangents,
                                        sibling_cotangents, strict=True):
        difference = _difference(obtained, expected)
        print(f"cotangent of the {name}: option against sibling {difference:.2e}")
        assert np.all(np.isfinite(obtained))
        assert difference < ROUNDING


def test_emf_derivative_with_the_option_is_the_derivative_of_the_sibling():
    """
    The edge EMFs (isothermal gas): with the option the values are the scheme's, bit for bit, and the tangent is
    the one of the sibling's EMFs, whose shock sensors follow the state.
    """
    registered_variables, config = _finalized(_config(ISOTHERMAL))
    _, ruled = _finalized(_config(ISOTHERMAL, ad_smooth_sibling=True))
    sibling = sibling_config(ruled)
    params = _params(ISOTHERMAL)
    state, faces = _conserved(registered_variables, ISOTHERMAL)

    def emfs_of_the_scheme(conserved, bx, by, bz):
        return _edge_emfs(conserved, bx, by, bz, params, config, registered_variables)

    def emfs_with_the_option(conserved, bx, by, bz):
        return _edge_emfs_of_the_scheme(conserved, (bx, by, bz), params, ruled, registered_variables)

    def emfs_of_the_sibling(conserved, bx, by, bz):
        falls = velocity_fall(conserved, params, sibling, registered_variables)
        sensors = edge_limiter_sensors(conserved, falls, params, sibling, registered_variables)
        return _edge_emfs(conserved, bx, by, bz, params, sibling, registered_variables, sensors)

    keys = jax.random.split(jax.random.key(5), 4)
    tangents = tuple(jax.random.normal(key, value.shape, value.dtype) for key, value in zip(keys, (state, *faces)))
    with jax.disable_jit():
        values, own_tangent = jax.jvp(emfs_of_the_scheme, (state, *faces), tangents)
        ruled_values, ruled_tangent = jax.jvp(emfs_with_the_option, (state, *faces), tangents)
        _, sibling_tangent = jax.jvp(emfs_of_the_sibling, (state, *faces), tangents)
    for value, ruled_value, own, obtained, expected in zip(
        values, ruled_values, own_tangent, ruled_tangent, sibling_tangent, strict=True
    ):
        assert np.asarray(ruled_value).tobytes() == np.asarray(value).tobytes()
        assert _difference(obtained, expected) < ROUNDING
        assert _difference(own, expected) > 1e-3


def test_ghost_layers_cover_the_derivative_of_the_sibling():
    """
    Open boundaries in a differentiated right-hand side (hydrodynamic form, 1D, ``_exposed_rhs``): with the ghost
    layers that ``finalize_config`` sets for the option (8) the value and the tangent of the right-hand side do not
    change when layers are added; with the 5 layers of the default scheme (the ramp) the tangent does. The density rises
    eightfold across the box, so that the wrap of the padded array is a jump which the sibling's sensor marks as
    soon as a stencil reaches around it (with the state of the other tests a missing layer does not show).
    """
    num_cells = 40
    registered_variables, config = _finalized(
        _config(IDEAL_GAS, num_cells, boundary=OPEN_BOUNDARY, mhd=False, dimensionality=1, ad_smooth_sibling=True)
    )
    assert config.num_ghost_cells == 8
    _, without = _finalized(_config(IDEAL_GAS, num_cells, boundary=OPEN_BOUNDARY, mhd=False, dimensionality=1))
    default_layers = without.num_ghost_cells
    assert default_layers == 5
    params = _params(IDEAL_GAS)
    x = (np.arange(num_cells) + 0.5) / num_cells
    random = np.random.default_rng(3)
    primitive = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=jnp.asarray((1.0 + 7.0 * x) * (1.0 + 0.05 * random.standard_normal(num_cells))),
        velocity_x=jnp.asarray(0.3 * np.sin(2.0 * np.pi * x) + 0.05 * random.standard_normal(num_cells)),
        gas_pressure=jnp.asarray(1.0 + 0.1 * random.standard_normal(num_cells)),
    )
    state = conserved_state_from_primitive(primitive, params.gamma, config, registered_variables)
    tangent = jax.random.normal(jax.random.key(5), state.shape, state.dtype)

    def value_and_tangent(layers):
        padded = config._replace(num_ghost_cells=layers)
        with jax.disable_jit():
            value, derivative = jax.jvp(
                lambda q: _exposed_rhs(q, params, padded, registered_variables), (state,), (tangent,)
            )
        return np.asarray(value), np.asarray(derivative)

    value, expected = value_and_tangent(16)
    set_value, obtained = value_and_tangent(config.num_ghost_cells)
    _, too_few = value_and_tangent(default_layers)
    assert np.all(np.isfinite(expected)) and np.max(np.abs(expected)) > 0.0
    assert set_value.tobytes() == value.tobytes()
    print(f"tangent with 8 layers against 16: {_difference(obtained, expected):.2e}, with {default_layers} layers: "
          f"{_difference(too_few, expected):.2e}")
    assert _difference(obtained, expected) < ROUNDING
    assert _difference(too_few, expected) > 1e-3


# ======================= kernels =======================


@pytest.mark.slow
def test_adjoint_kernels_of_the_sibling_give_the_cotangents_of_the_array_form():
    """
    One flux call along y at 16^3 (ideal gas), reverse mode with ``pallas_adjoint`` and the option: the forward
    kernels of the scheme and the adjoint kernels of the sibling (through the interpreter) against the array-form
    rule: the value to rounding (kernels against array form), the cotangents of state, face field, reference
    step and eta to rounding.
    """
    axis = 1
    interpreted = BackendConfig(backend=PALLAS, pallas_interpret=True, pallas_adjoint=True)
    array_form, arguments, _ = _flux_problem(IDEAL_GAS, axis, KERNEL_CELLS, ad_smooth_sibling=True)
    kernels, _, config = _flux_problem(IDEAL_GAS, axis, KERNEL_CELLS, backend=interpreted, ad_smooth_sibling=True)
    assert sibling_adjoint_kernels_selected(arguments[0], config)
    value, expected = _flux_and_cotangents(array_form, arguments)
    kernel_value, obtained = _flux_and_cotangents(kernels, arguments)
    assert _difference(kernel_value, value) < ROUNDING
    for name, kernel_cotangent, array_cotangent in zip(("state", "face field", "reference step", "eta"), obtained,
                                                        expected, strict=True):
        difference = _difference(kernel_cotangent, array_cotangent)
        print(f"cotangent of the {name}: adjoint kernels of the sibling against the array-form rule {difference:.2e}")
        assert np.all(np.isfinite(kernel_cotangent))
        assert difference < ROUNDING


def test_hydrodynamic_form_takes_the_tangent_of_the_sibling_behind_the_kernels():
    """
    The hydrodynamic form with the option in the reverse mode with ``pallas_adjoint`` (1D, 32 cells, interpreted
    kernels): the adjoint kernels of the sibling are not selected (they serve the MHD form), the values are those
    of the forward kernels of the scheme, and the cotangents of state, reference step and eta are those of the
    sibling's array form at the same arguments (the transposed array-form tangent behind the forward kernels), not
    the scheme's own.
    """
    num_cells = 32
    interpreted = BackendConfig(backend=PALLAS, pallas_interpret=True, pallas_adjoint=True)
    params = _params(IDEAL_GAS)

    def problem(backend, **options):
        registered_variables, config = _finalized(
            _config(IDEAL_GAS, num_cells, backend=backend, mhd=False, dimensionality=1, **options)
        )
        return registered_variables, config._replace(differentiation_mode=BACKWARDS)

    registered_variables, with_kernels = problem(interpreted, ad_smooth_sibling=True)
    x = (np.arange(num_cells) + 0.5) / num_cells
    random = np.random.default_rng(3)
    density = (1.0 + 0.3 * np.sin(2.0 * np.pi * x)) * 10.0 ** random.uniform(-0.15, 0.15, num_cells)
    primitive = construct_primitive_state(
        config=with_kernels,
        registered_variables=registered_variables,
        density=jnp.asarray(density),
        velocity_x=jnp.asarray(0.4 * np.cos(2.0 * np.pi * x) + 0.15 * random.standard_normal(num_cells)),
        gas_pressure=jnp.asarray(density * 10.0 ** random.uniform(-0.2, 0.2, num_cells)),
    )
    state = conserved_state_from_primitive(primitive, params.gamma, with_kernels, registered_variables)
    assert _riemann_flux_pallas_supported(state, with_kernels)
    assert not sibling_adjoint_kernels_selected(state, with_kernels)

    def value_and_cotangents(config):
        eta = transverse_compression(state, params, config, registered_variables)[0]
        step = _floored_ratio(1.0, maximum_signal_speed(state, params, config, registered_variables, 0))

        def flux(conserved, reference_step, compression):
            fall = None
            if reads_velocity_fall(config):
                fall = velocity_fall(conserved, params, config, registered_variables)[0]
            return interface_flux(
                conserved, None, reference_step, compression, fall, params, config, registered_variables, 0
            )

        return _flux_and_cotangents(flux, (state, step, eta))

    kernel_value, obtained = value_and_cotangents(with_kernels)
    value, own = value_and_cotangents(problem(NATIVE_JAX)[1])
    _, expected = value_and_cotangents(problem(NATIVE_JAX, smooth_limiters=True)[1])
    assert _difference(kernel_value, value) < ROUNDING
    assert _difference(own[0], expected[0]) > 1e-2
    for name, kernel_cotangent, sibling_cotangent in zip(("state", "reference step", "eta"), obtained, expected,
                                                          strict=True):
        difference = _difference(kernel_cotangent, sibling_cotangent)
        print(f"cotangent of the {name}: option behind the kernels against the sibling {difference:.2e}")
        assert np.all(np.isfinite(kernel_cotangent))
        assert difference < ROUNDING


# ======================= a run =======================


@pytest.mark.slow
def test_run_with_the_option_is_the_run_without():
    """Three steps of ``time_integration`` (ideal gas) with the option and without: the same final state, bitwise."""
    finals = []
    for options in ({}, dict(ad_smooth_sibling=True)):
        registered_variables, config = _finalized(
            _config(IDEAL_GAS, **options)._replace(fixed_timestep=True, num_timesteps=3)
        )
        state = _primitive_state(config, registered_variables, IDEAL_GAS)
        finals.append(np.asarray(time_integration(state, config, _params(IDEAL_GAS, 0.01), registered_variables)))
    assert np.all(np.isfinite(finals[0]))
    assert finals[1].tobytes() == finals[0].tobytes()
