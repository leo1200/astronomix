"""
Smooth limiters of the finite-difference scheme with a Riemann flux (``FDSolverConfig.smooth_limiters``), array
form: the limiters of the reconstruction relaxed in smooth flow and kept at shocks, steered by the shock sensor
sigma of the correction weight with lower ramps.

* the rules of ``finalize_config``: the option needs ``scheme = RIEMANN_FLUX`` and the native backend, and more
  ghost layers;
* the sensor is one on a uniform state and zero across a strong shock and at a density jump, for the face values
  of a sweep (there also at the three faces on either side of a marked face) and for the edge values of the
  constrained transport;
* the weighted MP bound and the sensor-weighted epsilon of the face values and of the constrained transport at
  sigma = 0 and 1;
* without the option a right-hand side is the one of the default scheme, with it another one;
* with the option a right-hand side is finite and continuous in the state;
* a short run with the option keeps the interface divergence at rounding, and the gradient of one step composed
  of stages is finite (both slow: a run compiles the whole step, the gradient is evaluated without compiling).

The right-hand sides are those of one stage of the integrator (cell-centred field rebuilt, fluid increment,
constrained transport) on a 12^3 periodic box, isothermal MHD.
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
    FINITE_DIFFERENCE,
    ISOTHERMAL,
    NATIVE_JAX,
    OPEN_BOUNDARY,
    PALLAS,
    PERIODIC_BOUNDARY,
    WENO_FLUX_SPLITTING,
)

# astronomix containers
from astronomix.option_classes.presets import FD_RIEMANN_IDEAL_GAS, FD_RIEMANN_ISOTHERMAL
from astronomix.option_classes.simulation_config import (
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    FDSolverConfig,
    SimulationConfig,
)
from astronomix.option_classes.simulation_params import SimulationParams

# astronomix functions
from astronomix._finite_difference._interface_fluxes import _riemann_flux
from astronomix._finite_difference._interface_fluxes._riemann_flux import (
    edge_limiter_sensors,
    velocity_fall,
)
from astronomix._finite_difference._magnetic_update import _flux_form_ct
from astronomix._finite_difference._magnetic_update._constrained_transport import update_cell_center_fields
from astronomix._finite_difference._magnetic_update._flux_form_ct import flux_form_ct_rhs
from astronomix._finite_difference._time_integrators._ssprk import _riemann_flux_increment
from astronomix._spatial_operators._differencing import _interface_field_divergence
from astronomix._spatial_operators._interpolate import interp_face_to_center
from astronomix.initial_condition_generation.construct_primitive_state import construct_primitive_state
from astronomix.option_classes.simulation_config import finalize_config
from astronomix.time_stepping.time_integration import time_integration
from astronomix.variable_registry.registered_variables import get_registered_variables

# The comparisons are to rounding or bitwise.
pytestmark = pytest.mark.x64

NUM_CELLS = 12
SOUND_SPEED = 0.1
SMOOTH_PRESET = FD_RIEMANN_ISOTHERMAL._replace(smooth_limiters=True)


def _config(solver_config=FD_RIEMANN_ISOTHERMAL, boundary=PERIODIC_BOUNDARY, num_cells=NUM_CELLS, **fields):
    """A 3D isothermal finite-difference MHD configuration (float64, native backend unless given)."""
    side = BoundarySettings1D(boundary, boundary)
    settings = dict(
        solver_mode=FINITE_DIFFERENCE,
        dimensionality=3,
        mhd=True,
        equation_of_state=ISOTHERMAL,
        num_cells=num_cells,
        box_size=1.0,
        boundary_settings=BoundarySettings(side, side, side),
        backend_config=BackendConfig(backend=NATIVE_JAX),
        solver_config=solver_config,
        progress_bar=False,
    )
    settings.update(fields)
    return SimulationConfig(**settings)


def _params(t_end=1.0):
    return SimulationParams(C_cfl=0.5, minimum_density=1e-10, isothermal_sound_speed=SOUND_SPEED, t_end=t_end)


def _finalized(config):
    """(registered variables, finalized configuration) of a configuration on the cubic grid."""
    registered_variables = get_registered_variables(config)
    shape = (registered_variables.num_vars,) + (config.num_cells,) * 3
    return registered_variables, finalize_config(config, shape)


def _fields(num_cells=NUM_CELLS):
    """
    Density, velocity and interface fields of a state with smooth flow and a front next to each other: the
    velocity along x falls across the plane x = 1/2 by an amount that grows along y from nothing to about 0.7 fast
    speeds, in waves of small amplitude, so that the sensor takes the values 0, 1 and those of the ramps in between.
    """
    x = (np.arange(num_cells) + 0.5) / num_cells
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")

    def s(a):
        return np.sin(2.0 * np.pi * a)

    def c(a):
        return np.cos(2.0 * np.pi * a)

    half = 0.5 / num_cells
    density = 1.0 + 0.15 * s(X + 0.07) * c(Y + 0.13) + 0.08 * s(Z + 0.11)
    front = -0.25 * np.tanh((X - 0.5) / 0.08) * np.cos(np.pi * (Y - 0.5)) ** 2
    velocity = [
        front + 0.02 * s(Y + 0.21) * c(Z + 0.03),
        0.05 * s(Z + 0.41) * c(X + 0.09) + 0.02 * s(Y + 0.57),
        0.05 * s(X + 0.29) * c(Y + 0.19) + 0.02 * c(Z + 0.23),
    ]
    # each interface component does not depend on its own coordinate, plus a pair whose differences cancel
    faces = [
        0.3 + 0.1 * s(Y + 0.12) * c(Z + 0.04) + 0.04 * s(X + half + 0.37) * c(Y + 0.27),
        0.15 + 0.1 * s(Z + 0.33) * c(X + 0.06) - 0.04 * c(X + 0.37) * s(Y + half + 0.27),
        0.1 + 0.1 * s(X + 0.71) * c(Y + 0.08),
    ]
    return density, velocity, [jnp.asarray(face) for face in faces]


def _conserved(registered_variables, density, velocity, faces):
    """The conserved state (cell-centred field interpolated from the interface fields)."""
    state = jnp.zeros((registered_variables.num_vars,) + density.shape)
    state = state.at[registered_variables.density_index].set(density)
    for axis, (row, field_row) in enumerate(
        zip(registered_variables.momentum_index, registered_variables.magnetic_index, strict=True)
    ):
        state = state.at[row].set(density * velocity[axis])
        state = state.at[field_row].set(interp_face_to_center(faces[axis], axis))
    return state


def _primitive_state(config, registered_variables):
    """The primitive state of ``_fields`` for ``time_integration``."""
    density, velocity, faces = _fields()
    return construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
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


@functools.lru_cache(maxsize=None)
def _problem(smooth_limiters):
    """(right-hand side, conserved state, interface fields, registered variables, params, config)."""
    registered_variables, config = _finalized(_config(SMOOTH_PRESET if smooth_limiters else FD_RIEMANN_ISOTHERMAL))
    density, velocity, faces = _fields()
    state = _conserved(registered_variables, density, velocity, faces)
    params = _params()
    spacing = 1.0 / NUM_CELLS
    dt = 0.1 * spacing

    def right_hand_side(conserved, bx, by, bz):
        """The increments of one stage: the fluid and the three interface fields."""
        conserved = update_cell_center_fields(conserved, bx, by, bz, config, registered_variables, params)
        increment, _, edge_sensors = _riemann_flux_increment(
            conserved, (bx, by, bz), dt / spacing, params, config, registered_variables
        )
        field_increments = flux_form_ct_rhs(
            conserved, bx, by, bz, dt, spacing, params, config, registered_variables, edge_sensors
        )
        return (increment, *field_increments)

    return right_hand_side, state, tuple(faces), registered_variables, params, config


# ======================= configuration =======================


def test_option_is_off_by_default():
    assert FDSolverConfig().smooth_limiters is False
    assert FD_RIEMANN_ISOTHERMAL.smooth_limiters is False and FD_RIEMANN_IDEAL_GAS.smooth_limiters is False


def test_finalize_config_serves_the_option_in_the_array_form():
    """Native backend, both presets; the scheme setup carries the option."""
    for preset in (FD_RIEMANN_ISOTHERMAL, FD_RIEMANN_IDEAL_GAS):
        _, config = _finalized(_config(preset._replace(smooth_limiters=True)))
        assert config.solver_config.smooth_limiters is True
    right_hand_side, state, _, registered_variables, params, config = _problem(True)
    assert _riemann_flux._scheme_setup(state, params, config, registered_variables).smooth_limiters is True
    assert _riemann_flux._scheme_setup(state, params, _problem(False)[5], registered_variables).smooth_limiters is False


def test_finalize_config_rejects_the_option_with_the_pallas_backend():
    with pytest.raises(ValueError, match="smooth_limiters"):
        _finalized(_config(SMOOTH_PRESET, backend_config=BackendConfig(backend=PALLAS)))


def test_finalize_config_rejects_the_option_with_the_other_scheme():
    solver_config = FDSolverConfig(scheme=WENO_FLUX_SPLITTING, smooth_limiters=True)
    with pytest.raises(ValueError, match="smooth_limiters"):
        _finalized(_config(solver_config))


def test_ghost_layers_with_the_option():
    """
    The sensor of the face values reaches ``LIMITER_REACH`` = 3 faces further: the update of a cell reads 8 cells
    to either side (default, the ramped weight: 5; the smoothness switch: 4), in MHD 11 layers with the rebuilt
    field, rounded to 12 (default 8). The counts of ``finalize_config`` are written out there: a change of the reach
    has to change them too.
    """
    _, default = _finalized(_config(boundary=OPEN_BOUNDARY))
    _, smooth = _finalized(_config(SMOOTH_PRESET, boundary=OPEN_BOUNDARY))
    assert (default.num_ghost_cells, smooth.num_ghost_cells) == (8, 12)
    layers = []
    for solver_config in (FD_RIEMANN_ISOTHERMAL._replace(correction_ramp=False), FD_RIEMANN_ISOTHERMAL, SMOOTH_PRESET):
        hydro = SimulationConfig(
            solver_mode=FINITE_DIFFERENCE,
            dimensionality=1,
            mhd=False,
            equation_of_state=ISOTHERMAL,
            num_cells=64,
            box_size=1.0,
            boundary_settings=BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY),
            backend_config=BackendConfig(backend=NATIVE_JAX),
            solver_config=solver_config,
            progress_bar=False,
        )
        layers.append(finalize_config(hydro, (get_registered_variables(hydro).num_vars, 64)).num_ghost_cells)
    # the smoothness switch reads four cells; the ramped weight of the default scheme one more, the reach of the
    # sensor of the option three more
    assert layers == [4, 5, 5 + _riemann_flux.LIMITER_REACH]


# ======================= the sensor =======================

#: The sensor tests take 24 cells along x: with a reach of three faces a marked zone is 13 faces wide and would
#: fill a box of 12.
SENSOR_SHAPE = (24, 6, 6)


def _sensors(density, velocity, faces):
    """
    The sensors of a state along x: (the sensor of one face without the reach, the sensor of the face values,
    the sensors of the constrained transport for the three axes).
    """
    _, _, _, registered_variables, params, config = _problem(True)
    conserved = _conserved(registered_variables, density, velocity, faces)
    falls = velocity_fall(conserved, params, config, registered_variables)
    ramps = (
        _riemann_flux.LIMITER_FALL_ON,
        _riemann_flux.LIMITER_FALL_OFF,
        _riemann_flux.LIMITER_RATIO_ON,
        _riemann_flux.LIMITER_RATIO_OFF,
    )
    marked = _riemann_flux._shock_sensor(jnp.asarray(density), falls[0], range(-2, 4), 0, *ramps)
    sigma_x = _riemann_flux._limiter_sensor(jnp.asarray(density), falls[0])
    edge = edge_limiter_sensors(conserved, falls, params, config, registered_variables)
    return np.asarray(marked), np.asarray(sigma_x), [np.asarray(sigma) for sigma in edge]


def _zero_on(sigma, faces):
    """Whether ``sigma`` is zero on the faces ``faces`` along x (a range) and one on every other face."""
    expected = np.ones(sigma.shape[0])
    expected[list(faces)] = 0.0
    return bool(np.all(sigma == expected[:, None, None]))


def _collision():
    """Two streams of Mach 10 that collide in the plane between the cells 11 and 12 along x (uniform density)."""
    index = np.arange(SENSOR_SHAPE[0])[:, None, None] * np.ones(SENSOR_SHAPE)
    velocity = [np.where(index <= 11, 1.0, -1.0) * 10.0 * SOUND_SPEED, np.zeros(SENSOR_SHAPE), np.zeros(SENSOR_SHAPE)]
    faces = [jnp.full(SENSOR_SHAPE, value) for value in (0.05, 0.05, 0.02)]
    return np.ones(SENSOR_SHAPE), velocity, faces


def test_sensor_is_one_on_a_uniform_state():
    faces = [jnp.full(SENSOR_SHAPE, value) for value in (0.3, 0.2, 0.1)]
    velocity = [np.full(SENSOR_SHAPE, value) for value in (0.4, -0.2, 0.1)]
    marked, sigma_x, edge = _sensors(np.ones(SENSOR_SHAPE), velocity, faces)
    assert np.all(marked == 1.0) and np.all(sigma_x == 1.0)
    assert all(np.all(sigma == 1.0) for sigma in edge)


def test_sensor_is_zero_across_a_strong_shock_and_three_faces_to_either_side():
    """
    The collision plane lies between the cells 11 and 12, whose velocity falls are large. Without the reach the
    sensor is zero at the faces whose six cells hold one of the two (8 + 1/2 .. 14 + 1/2); the sensor of the face
    values is zero at the three faces on either side as well (5 + 1/2 .. 17 + 1/2); the sensor of the constrained
    transport along x at the half points whose eight cells hold one of the two (7 + 1/2 .. 15 + 1/2). All are one
    everywhere else (the streams part at the periodic boundary: a rise of the velocity, no fall), and along y and
    z, where nothing varies, the sensor is one.
    """
    marked, sigma_x, edge = _sensors(*_collision())
    assert _zero_on(marked, range(8, 15))
    assert _zero_on(sigma_x, range(5, 18))
    assert _zero_on(edge[0], range(7, 16))
    assert np.all(edge[1] == 1.0) and np.all(edge[2] == 1.0)


def test_sensor_is_zero_at_a_density_jump():
    """
    A density of 5 in the cells 10 .. 13 and 1 elsewhere, at rest (a ratio above the upper end 4 of the ratio
    ramp): the faces whose six cells hold a jump (7 + 1/2 .. 15 + 1/2) are marked, the sensor of the face values
    is zero on three more faces to either side, the sensor of the constrained transport where the eight cells
    hold a jump (6 + 1/2 .. 16 + 1/2).
    """
    index = np.arange(SENSOR_SHAPE[0])[:, None, None] * np.ones(SENSOR_SHAPE)
    density = np.where((index >= 10) & (index <= 13), 5.0, 1.0)
    faces = [jnp.full(SENSOR_SHAPE, value) for value in (0.05, 0.05, 0.02)]
    marked, sigma_x, edge = _sensors(density, [np.zeros(SENSOR_SHAPE)] * 3, faces)
    assert _zero_on(marked, range(7, 16))
    assert _zero_on(sigma_x, range(4, 19))
    assert _zero_on(edge[0], range(6, 17))
    assert np.all(edge[1] == 1.0) and np.all(edge[2] == 1.0)


def test_reach_takes_the_smallest_value_of_seven_faces():
    """The sensor of the face values is the smallest sensor without the reach over the faces i - 3 .. i + 3."""
    density, velocity, faces = _fields()
    marked, sigma_x, _ = _sensors(density, velocity, faces)
    expected = np.min([np.roll(marked, shift, axis=0) for shift in range(-3, 4)], axis=0)
    assert np.array_equal(sigma_x, expected)
    assert _riemann_flux.LIMITER_REACH == 3
    assert float(np.mean(sigma_x < marked)) > 0.05


def test_weighted_bound_at_the_ends_of_the_sensor():
    """
    sigma = 0 returns the MP bound to the last bit, sigma = 1 the value itself to rounding, sigma = None (the
    option off) the bound; in between the value lies between the two.
    """
    key_cells, key_left, key_right = jax.random.split(jax.random.key(5), 3)
    cells = list(jax.random.normal(key_cells, (6, 200)))
    # values far outside the cell values, so that the bound acts on most of them
    u_L = cells[2] + 3.0 * jax.random.normal(key_left, (200,))
    u_R = cells[3] + 3.0 * jax.random.normal(key_right, (200,))
    bound = _riemann_flux._mp_bounded_pair(u_L, u_R, cells, None)
    assert float(jnp.mean(bound[0] != u_L)) > 0.5
    at_zero = _riemann_flux._mp_bounded_pair(u_L, u_R, cells, jnp.zeros(200))
    at_one = _riemann_flux._mp_bounded_pair(u_L, u_R, cells, jnp.ones(200))
    between = _riemann_flux._mp_bounded_pair(u_L, u_R, cells, jnp.full(200, 0.25))
    for side, value in enumerate((u_L, u_R)):
        assert np.array_equal(at_zero[side], bound[side])
        np.testing.assert_allclose(at_one[side], value, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(between[side], value + 0.75 * (bound[side] - value), rtol=0.0, atol=1e-14)


def test_epsilon_at_the_ends_of_the_sensor():
    """
    exp((1 - sigma) ln(sharp) + sigma ln(smooth)) at sigma = 0, 1/2, 1. Face values and edge values of the
    constrained transport: 1e-6 at a marked face, 1e-2 in smooth flow.
    """
    sigma = jnp.asarray([0.0, 0.5, 1.0])
    assert (_riemann_flux.WENO_EPSILON_RELATIVE, _riemann_flux.WENO_EPSILON_RELATIVE_SMOOTH) == (1e-6, 1e-2)
    assert (_flux_form_ct.CT_WENO_EPSILON_RELATIVE, _flux_form_ct.CT_WENO_EPSILON_RELATIVE_SMOOTH) == (1e-6, 1e-2)
    face = _flux_form_ct._sensor_weighted_epsilon(sigma, 1e-6, 1e-2)
    edge = _flux_form_ct._sensor_weighted_epsilon(sigma, 1e-6, 1e-2)
    np.testing.assert_allclose(face, [1e-6, 1e-4, 1e-2], rtol=1e-13)
    np.testing.assert_allclose(edge, [1e-6, 1e-4, 1e-2], rtol=1e-13)


def test_limiters_of_a_sweep_follow_the_sensor():
    """
    ``_limiters`` of the collision: with the option the relative epsilon of the face values is 1e-6 at the marked
    faces (5 + 1/2 .. 17 + 1/2) and 1e-2 at the others, and the weight of the bound is the sensor; without the
    option the constant 1e-6 and the bound itself.
    """
    _, state, _, registered_variables, params, config = _problem(True)
    density, velocity, faces = _collision()
    conserved = _conserved(registered_variables, density, velocity, faces)
    fall = velocity_fall(conserved, params, config, registered_variables)[0]
    setup = _riemann_flux._scheme_setup(state, params, config, registered_variables)
    limiters = _riemann_flux._limiters(jnp.asarray(density), fall, setup)
    assert _zero_on(np.asarray(limiters.sigma), range(5, 18))
    marked = np.asarray(limiters.sigma) == 0.0
    np.testing.assert_allclose(np.asarray(limiters.relative_epsilon)[marked], 1e-6, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(limiters.relative_epsilon)[~marked], 1e-2, rtol=1e-13)
    default = _riemann_flux._limiters(jnp.asarray(density), fall, setup._replace(smooth_limiters=False))
    assert default == _riemann_flux.Limiters(1e-6, None)


def test_face_values_with_the_limiters_of_the_option():
    """
    The face values with a field of the relative epsilon and a sensor are the WENO5-Z values with that epsilon,
    u, and the weighted bound MP(u) + sigma (u - MP(u)).
    """
    key_cells, key_sigma = jax.random.split(jax.random.key(6))
    cells = list(jax.random.normal(key_cells, (6, 200)))
    sigma = jax.random.uniform(key_sigma, (200,))
    relative_epsilon = _flux_form_ct._sensor_weighted_epsilon(sigma, 1e-6, 1e-2)
    left, right = _riemann_flux._weno5z_face_values(cells, _riemann_flux.Limiters(relative_epsilon, sigma), False)
    epsilon = relative_epsilon * functools.reduce(jnp.maximum, [cell * cell for cell in cells]) + 1e-30
    u_L = _flux_form_ct._weno5z_point_interpolation(*cells[:5], epsilon)
    u_R = _flux_form_ct._weno5z_point_interpolation(*cells[:0:-1], epsilon)
    bound_L, bound_R = _riemann_flux._mp_bounded_pair(u_L, u_R, cells, None)
    assert np.array_equal(left, bound_L + sigma * (u_L - bound_L))
    assert np.array_equal(right, bound_R + sigma * (u_R - bound_R))
    assert float(jnp.mean(bound_L != u_L)) > 0.05


# ======================= a right-hand side =======================


def test_option_off_is_the_default_scheme():
    """
    The right-hand side with the option set to False is the one of the preset, bit for bit, and its face values
    are those written out here (epsilon 1e-6, the MP bound itself); with the option it is another right-hand
    side.
    """
    right_hand_side, state, faces, registered_variables, params, config = _problem(False)
    default = right_hand_side(state, *faces)
    _, explicit_config = _finalized(_config(FD_RIEMANN_ISOTHERMAL._replace(smooth_limiters=False)))
    assert explicit_config == config

    setup = _riemann_flux._scheme_setup(state, params, config, registered_variables)
    cells = list(jax.random.normal(jax.random.key(6), (6, 200)))
    limiters = _riemann_flux._limiters(state[registered_variables.density_index], jnp.zeros(state.shape[1:]), setup)
    assert limiters == _riemann_flux.Limiters(1e-6, None)
    left, right = _riemann_flux._weno5z_face_values(cells, limiters, setup.frozen_weights)
    epsilon = 1e-6 * functools.reduce(jnp.maximum, [cell * cell for cell in cells]) + 1e-30
    expected = _riemann_flux._mp_bounded_pair(
        _flux_form_ct._weno5z_point_interpolation(*cells[:5], epsilon),
        _flux_form_ct._weno5z_point_interpolation(*cells[:0:-1], epsilon),
        cells,
        None,
    )
    assert np.array_equal(left, expected[0]) and np.array_equal(right, expected[1])

    smooth = _problem(True)[0](state, *faces)
    assert all(bool(jnp.all(jnp.isfinite(a))) for a in default)
    changes = [float(jnp.max(jnp.abs(a - b))) for a, b in zip(default, smooth, strict=True)]
    print(f"option on against off, largest change of the increments: {changes}")
    assert min(changes) > 1e-8


#: Largest change of a right-hand side over the size of the change of the state (both in the maximum norm). Measured
#: on the CPU: 1.292 for both distances; the bound is about ten times the measured value.
LIPSCHITZ_BOUND = 12.0


def test_option_on_is_finite_and_continuous_in_the_state():
    """
    With the option a right-hand side is finite, the sensor of the state takes the values 0 and 1 and those in
    between, and two states at a distance delta give right-hand sides at a distance of at most
    ``LIPSCHITZ_BOUND`` delta, for delta = 1e-6 and 1e-9: a jump of the right-hand side would show at the
    smaller distance.
    """
    right_hand_side, state, faces, registered_variables, params, config = _problem(True)
    density, velocity, face_fields = _fields()
    _, sigma_x, edge = _sensors(density, velocity, face_fields)
    for sigma in (sigma_x, edge[0]):
        between = (sigma > 0.0) & (sigma < 1.0)
        fractions = [float(np.mean(sigma == 0.0)), float(np.mean(between)), float(np.mean(sigma == 1.0))]
        print(f"sensor 0 / between / 1: {fractions}")
        assert min(fractions) > 0.05

    base = right_hand_side(state, *faces)
    assert all(bool(jnp.all(jnp.isfinite(a))) for a in base)
    # a direction that keeps the interface fields solenoidal is not needed for one right-hand side
    keys = jax.random.split(jax.random.key(2), 4)
    direction = [
        jax.random.uniform(key, a.shape, minval=-1.0, maxval=1.0) for key, a in zip(keys, (state, *faces), strict=True)
    ]
    for delta in (1e-6, 1e-9):
        moved = right_hand_side(*(a + delta * d for a, d in zip((state, *faces), direction, strict=True)))
        change = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(base, moved, strict=True))
        print(f"delta {delta:.0e}: change of the right-hand side / delta = {change / delta:.3f}")
        assert change < LIPSCHITZ_BOUND * delta


# ======================= a run =======================


@pytest.mark.slow
def test_short_run_with_the_option():
    """
    A few steps of the 12^3 problem through ``time_integration`` with the option (the front steepens into a
    shock): the final state is finite, the density positive and the interface divergence at rounding.
    """
    config = _config(SMOOTH_PRESET)
    registered_variables = get_registered_variables(config)
    state = _primitive_state(config, registered_variables)
    config = finalize_config(config, state.shape)
    final = time_integration(state, config, _params(t_end=0.3), registered_variables)
    faces = registered_variables.interface_magnetic_field_index
    spacing = 1.0 / NUM_CELLS
    divergence = _interface_field_divergence(final[faces.x], final[faces.y], final[faces.z], spacing)
    largest_field = float(jnp.max(jnp.abs(final[jnp.array([faces.x, faces.y, faces.z])])))
    density = final[registered_variables.density_index]
    print(f"density {float(density.min()):.3f} to {float(density.max()):.3f}, "
          f"div B {float(jnp.max(jnp.abs(divergence))) * spacing / largest_field:.2e}")
    assert bool(jnp.all(jnp.isfinite(final)))
    assert float(density.min()) > 0.0
    assert float(jnp.max(jnp.abs(final - state))) > 1e-2
    assert float(jnp.max(jnp.abs(divergence))) * spacing / largest_field < 1e-12


# ======================= the gradient of a run =======================


@pytest.mark.slow
def test_gradient_of_a_short_run_is_finite():
    """
    One SSPRK(3,3) step of the 12^3 problem with the option, composed of the right-hand side of a stage: the
    reverse-mode gradient of a weighted sum of the final state and interface fields with respect to the initial
    ones is finite and not zero in every argument.

    The derivative is evaluated operation by operation (``jax.disable_jit``), in about two minutes on eight CPU
    cores. Compiled, the derivative of the interface flux takes far longer: the same step more than half an hour,
    two steps through the reverse-mode time loop of ``time_integration`` 58 minutes on eight CPU cores and 40
    minutes on a GPU (run once for this option: finite).
    """
    right_hand_side, state, faces, _, _, _ = _problem(True)
    initial = (state, *faces)
    keys = jax.random.split(jax.random.key(4), 4)
    weights = [jax.random.normal(key, a.shape) for key, a in zip(keys, initial, strict=True)]

    def euler(u):
        return tuple(a + increment for a, increment in zip(u, right_hand_side(*u), strict=True))

    def objective(*u0):
        u1 = euler(u0)
        u2 = tuple(0.75 * a + 0.25 * b for a, b in zip(u0, euler(u1), strict=True))
        u3 = tuple(a / 3.0 + 2.0 / 3.0 * b for a, b in zip(u0, euler(u2), strict=True))
        return sum(jnp.sum(w * a) for w, a in zip(weights, u3, strict=True))

    with jax.disable_jit():
        value, gradient = jax.value_and_grad(objective, argnums=(0, 1, 2, 3))(*initial)
    sizes = [float(jnp.max(jnp.abs(g))) for g in gradient]
    print(f"objective {float(value):.6e}, gradient: largest entries {sizes}")
    assert bool(jnp.isfinite(value)) and all(bool(jnp.all(jnp.isfinite(g))) for g in gradient)
    assert min(sizes) > 0.0
