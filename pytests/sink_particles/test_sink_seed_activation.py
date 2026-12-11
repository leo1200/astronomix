"""
The activation of a seed is a continuous function of the gas, at the default
widths: a Gaussian clump at rest whose peak overdensity is scanned, one call
of ``_form_sink_particles`` each.

In this clump the Jeans check decides whether the centre forms a sink: the
density check already passes at a peak density of ρ_res (overdensity ≈ 128),
the Jeans check only from about 2.5 times that. Below the Jeans threshold no seed
is active and every activation is exactly 0; above it, one seed at the
centre has an activation that rises continuously from 0 to 1 across the band
of the Jeans factor, and inside the band ``jax.grad`` of that activation
agrees with a finite difference.

In the same clump, a seed is not held back by a less active neighbour that
merges into it; a seed that holds gas taken from its TSC cells has the
checks and the weight of that gas before it took it; the checks do not
change across a periodic boundary; and the activation rises towards the
weight by at most Δt / τ per call. The other tests take a time step longer
than τ, so that one call raises the activation to the weight.
"""

# general
from functools import cache

# numerics
import numpy as np

# testing
import pytest

# jax
import jax
import jax.numpy as jnp

# astronomix functions
from astronomix._modules._sink_particles._sink_particle_dynamics import _tsc_weights
from astronomix._modules._sink_particles._sink_particle_formation import (
    _cell_quantities,
    _form_sink_particles,
    _proximity_factor,
    _slot_checks,
)
from astronomix._modules._sink_particles._sink_particle_helpers import _empty_sink_particles

# sink particle test helpers
from _sink_helpers import (
    CELL_SIZE,
    LONG_TIME_STEP,
    NUM_CELLS,
    SETTINGS,
    _density_threshold,
    _setup,
)

pytestmark = pytest.mark.x64

#: The scanned peak overdensities: one at 0.9 ρ_res, where no cell passes the
#: density check, and 21 across the Jeans threshold (overdensity ≈ 320) and
#: the band of the Jeans factor (up to ≈ 351).
LOWEST_PEAK_OVERDENSITY_IN_DENSITY_THRESHOLDS = 0.9
JEANS_SCAN = tuple(np.linspace(300.0, 370.0, 21))

#: The cell at the clump centre.
CENTER_CELL = (NUM_CELLS // 2,) * 3

#: The largest change of the activation between neighbouring scan points
#: (3.5 apart in overdensity): the Jeans factor rises by at most about 0.17
#: there, while a hard check would jump from 0 to 1.
LARGEST_ACTIVATION_STEP = 0.3

#: The step of the central finite difference, in overdensity.
FINITE_DIFFERENCE_STEP = 1e-3

#: A massless neighbour of the seed at the clump centre, within r_acc of it:
#: its offset from the centre of the central cell in cells, and its
#: activation in the weak case, far below the centre's own weight of 1.
NEIGHBOUR_OFFSET_IN_CELLS = (1.2, 0.0, 0.0)
WEAK_NEIGHBOUR_ACTIVATION = 0.05

#: The own weight of the seed whose f_prox is scanned against the activation
#: of its neighbour.
SCANNED_OWN_WEIGHT = 0.8

#: The seed that holds gas taken from its TSC cells: its offset from the
#: centre of the central cell in cells, its mass as a share of the largest
#: mass its cells can give, and the uniform velocity of the gas and the
#: seed in units of c_s.
GAS_TAKING_SEED_OFFSET_IN_CELLS = (0.3, -0.2, 0.1)
TAKEN_SHARE = 0.5
BULK_VELOCITY = (0.3, -0.2, 0.1)

#: A small activation of the gas-taking seed, so that it is active and one
#: call raises it to its weight.
SMALL_ACTIVATION = 1e-6

#: The relative tolerance of the comparison of the gas-taking seed with the
#: gas before it took it: the two Poisson solves see the same total density
#: up to rounding.
GAS_TAKING_TOLERANCE = 1e-9

#: The number of formation calls of the activation-rate test, each with the
#: time step τ / ACTIVATION_RATE_STEPS_PER_TIME.
ACTIVATION_RATE_CALLS = 12
ACTIVATION_RATE_STEPS_PER_TIME = 10


@cache
def _clump():
    """The clump setup, and the primitive state as a function of the peak
    overdensity, at a uniform c_s².

    Returns:
        ``(state_at, config, params, registered_variables)``.
    """
    state, config, params, registered_variables = _setup()
    primitive_state = state.primitive_state
    profile = (
        primitive_state[registered_variables.density_index] - SETTINGS.background_density
    ) / SETTINGS.peak_overdensity

    def state_at(peak_overdensity):
        density = SETTINGS.background_density + peak_overdensity * profile
        return (
            primitive_state.at[registered_variables.density_index]
            .set(density)
            .at[registered_variables.pressure_index]
            .set(density * SETTINGS.sound_speed_squared / SETTINGS.gamma)
        )

    return state_at, config, params, registered_variables


def _form_at(peak_overdensity):
    """The sink particles after one call of ``_form_sink_particles`` on the
    clump of the given peak overdensity, starting from no seeds."""
    state_at, config, params, registered_variables = _clump()
    primitive_state = state_at(peak_overdensity)
    sink_particles = _form_sink_particles(
        primitive_state,
        _empty_sink_particles(config, primitive_state.dtype),
        config,
        params,
        registered_variables,
        LONG_TIME_STEP,
    )
    return sink_particles


def _jeans_ratio_at_center(peak_overdensity):
    """|E_grav| / (2 E_th + E_mag) of the control volume of the centre cell."""
    state_at, config, params, registered_variables = _clump()
    primitive_state = state_at(peak_overdensity)
    empty = _empty_sink_particles(config, primitive_state.dtype)
    center = (jnp.asarray(CENTER_CELL, dtype=primitive_state.dtype) + 0.5) * CELL_SIZE
    checks = _slot_checks(
        jnp.asarray(CENTER_CELL)[None, :],
        jnp.zeros(1, dtype=primitive_state.dtype),
        center[None, :],
        jnp.zeros((1, 3), dtype=primitive_state.dtype),
        _cell_quantities(primitive_state, empty, config, params, registered_variables),
        config,
    )
    return float(checks.jeans_ratio[0])


@cache
def _scan():
    """The scan: for each peak overdensity, the Jeans ratio at the centre and
    the sink particles after formation."""
    _, config, params, _ = _clump()
    lowest_peak = (
        LOWEST_PEAK_OVERDENSITY_IN_DENSITY_THRESHOLDS * float(_density_threshold(config, params))
        - SETTINGS.background_density
    )
    peaks = (lowest_peak,) + JEANS_SCAN
    return [(peak, _jeans_ratio_at_center(peak), _form_at(peak)) for peak in peaks]


def test_no_seed_below_the_jeans_threshold():
    """Where the control volume of the centre is not Jeans unstable, no slot
    is active and every activation is exactly 0, whether or not the density
    check passes."""
    below = [(peak, sinks) for peak, jeans_ratio, sinks in _scan() if jeans_ratio <= 1.0]
    assert len(below) >= 3, f"only {len(below)} scan points lie below the Jeans threshold"
    for peak, sinks in below:
        assert jnp.all(sinks.activation == 0.0), (
            f"at peak overdensity {peak:.1f}, below the Jeans threshold, activations "
            f"{sinks.activation[sinks.activation != 0.0]} are not 0"
        )


def test_activation_rises_continuously_above_the_jeans_threshold():
    """Above the Jeans threshold one seed is active, at the centre cell and
    with that cell as home cell. Its activation never drops along the scan,
    takes values strictly between 0 and 1 in the band of the Jeans factor,
    reaches 1, and changes by less than ``LARGEST_ACTIVATION_STEP`` between
    neighbouring scan points."""
    above = [(peak, sinks) for peak, jeans_ratio, sinks in _scan() if jeans_ratio > 1.0]
    assert len(above) >= 3, f"only {len(above)} scan points lie above the Jeans threshold"

    activations = []
    for peak, sinks in above:
        num_active = int(jnp.sum(sinks.activation > 0.0))
        assert num_active == 1, (
            f"at peak overdensity {peak:.1f}, {num_active} slots are active, not 1"
        )
        cell = tuple(int(index) for index in jnp.floor(sinks.position[0] / CELL_SIZE))
        assert cell == CENTER_CELL and tuple(sinks.home_cell[0].tolist()) == CENTER_CELL, (
            f"at peak overdensity {peak:.1f} the seed sits in cell {cell} with home cell "
            f"{sinks.home_cell[0].tolist()}, not the centre cell {CENTER_CELL}"
        )
        activations.append(float(sinks.activation[0]))

    activations = np.asarray(activations)
    steps = np.diff(np.concatenate([[0.0], activations]))
    assert np.all(steps >= 0.0), f"the activation drops along the scan: {activations}"
    assert np.sum((activations > 0.0) & (activations < 1.0)) >= 3, (
        f"fewer than 3 scan points lie inside the band: {activations}"
    )
    assert activations[-1] == 1.0, f"the activation does not reach 1: {activations}"
    assert np.max(steps) < LARGEST_ACTIVATION_STEP, (
        f"the activation jumps by {np.max(steps):.3f} between neighbouring scan points: "
        f"{activations}"
    )


def test_activation_gradient_matches_finite_difference():
    """Inside the band of the Jeans factor, the derivative of the seed's
    activation with respect to the peak overdensity from ``jax.grad`` agrees
    with a central finite difference."""

    def activation(peak_overdensity):
        return _form_at(peak_overdensity).activation[0]

    in_band = [
        peak
        for peak, _, sinks in _scan()
        if 0.0 < float(sinks.activation[0]) < 1.0
    ]
    assert in_band, "no scan point lies inside the band"
    gradient = jax.grad(activation)
    for peak in in_band:
        derivative = float(gradient(peak))
        finite_difference = float(
            (activation(peak + FINITE_DIFFERENCE_STEP) - activation(peak - FINITE_DIFFERENCE_STEP))
            / (2.0 * FINITE_DIFFERENCE_STEP)
        )
        assert derivative > 0.0, (
            f"at peak overdensity {peak:.1f} the derivative of the activation is {derivative}"
        )
        np.testing.assert_allclose(
            derivative,
            finite_difference,
            rtol=1e-5,
            err_msg=(
                f"at peak overdensity {peak:.1f}, jax.grad gives {derivative} and the "
                f"finite difference {finite_difference}"
            ),
        )


def _form_with_neighbour(neighbour_activation):
    """One call of ``_form_sink_particles`` on the clump at the top of the
    Jeans scan, where the centre's own weight is 1, with a massless seed of
    the given activation in slot 0, ``NEIGHBOUR_OFFSET_IN_CELLS`` from the
    centre and with its cell as home cell."""
    state_at, config, params, registered_variables = _clump()
    primitive_state = state_at(JEANS_SCAN[-1])
    dtype = primitive_state.dtype
    position = (
        jnp.asarray(CENTER_CELL, dtype=dtype) + 0.5 + jnp.asarray(NEIGHBOUR_OFFSET_IN_CELLS, dtype=dtype)
    ) * CELL_SIZE
    seeds = _empty_sink_particles(config, dtype)
    seeds = seeds._replace(
        position=seeds.position.at[0].set(position),
        activation=seeds.activation.at[0].set(neighbour_activation),
        home_cell=seeds.home_cell.at[0].set(
            jnp.floor(position / CELL_SIZE).astype(seeds.home_cell.dtype)
        ),
        home_claim=seeds.home_claim.at[0].set(1.0),
    )
    return _form_sink_particles(
        primitive_state, seeds, config, params, registered_variables, LONG_TIME_STEP
    )


def test_seed_is_not_held_back_by_a_weaker_neighbour():
    """At the clump centre the own weight is 1. With a neighbour of
    activation 0.05 within r_acc, the seed at the centre activates fully and
    takes the neighbour in, in the same call; with a neighbour of activation
    1, no seed forms at the centre."""
    weak = _form_with_neighbour(WEAK_NEIGHBOUR_ACTIVATION)
    active = np.nonzero(np.asarray(weak.activation) > 0.0)[0].tolist()
    assert active == [1], (
        f"with a neighbour of activation {WEAK_NEIGHBOUR_ACTIVATION}, slots {active} are active, "
        "not only the new seed's slot 1 with the neighbour merged into it"
    )
    assert tuple(weak.home_cell[1].tolist()) == CENTER_CELL, (
        f"the new seed has home cell {weak.home_cell[1].tolist()}, not the centre cell {CENTER_CELL}"
    )
    assert float(weak.activation[1]) == 1.0, (
        f"the seed at the centre has activation {float(weak.activation[1])}, not its own weight 1: "
        "the weaker neighbour held it back"
    )

    full = _form_with_neighbour(1.0)
    active = np.nonzero(np.asarray(full.activation) > 0.0)[0].tolist()
    assert active == [0] and float(full.activation[0]) == 1.0, (
        f"with a neighbour of activation 1, slots {active} are active with activations "
        f"{np.asarray(full.activation)[active]}, not only the neighbour at activation 1"
    )


def test_proximity_factor_is_continuous_in_the_activation_ratio():
    """f_prox of a seed of own weight 0.8, with one neighbour within r_acc,
    as the neighbour's activation a' crosses the band of a' / f from 1 − ω
    to 1: 1 below the band, 1 − S(a') above it, with S(a') = 3a'² − 2a'³,
    falling continuously and monotonically in between, where ``jax.grad``
    agrees with a finite difference."""
    _, config, _, _ = _clump()
    check_width = config.sink_particle_config.check_width
    distance_squared = jnp.asarray([[(NEIGHBOUR_OFFSET_IN_CELLS[0] * CELL_SIZE) ** 2]])
    counts = jnp.asarray([[True]])

    def factor(neighbour_activation):
        return _proximity_factor(
            distance_squared,
            jnp.reshape(neighbour_activation, (1,)),
            jnp.asarray([SCANNED_OWN_WEIGHT]),
            counts,
            config,
        )[0]

    band = ((1.0 - check_width) * SCANNED_OWN_WEIGHT, SCANNED_OWN_WEIGHT)
    values = np.linspace(band[0] - 0.05, band[1] + 0.05, 41)
    factors = np.array([float(factor(value)) for value in values])

    below, above = values <= band[0], values >= band[1]
    np.testing.assert_array_equal(
        factors[below], 1.0, err_msg="a neighbour below the band holds the seed back"
    )
    np.testing.assert_allclose(
        factors[above],
        1.0 - (3.0 * values[above] ** 2 - 2.0 * values[above] ** 3),
        rtol=1e-12,
        err_msg="a neighbour above the band does not hold the seed back by S(a')",
    )
    assert np.all(np.diff(factors) <= 0.0), f"f_prox does not fall monotonically: {factors}"
    # d f_prox / d a' is at most max(S') + S(a') max(step') / f, with
    # max(S') = 1.5, S ≤ 1 and max(step') = 1.5 / ω.
    largest_step = (1.5 + 1.5 / (check_width * SCANNED_OWN_WEIGHT)) * (values[1] - values[0])
    assert np.max(np.abs(np.diff(factors))) <= largest_step * (1.0 + 1e-9), (
        f"f_prox changes by {np.max(np.abs(np.diff(factors)))} between neighbouring values, "
        f"more than the {largest_step} its slope allows"
    )

    gradient = jax.grad(factor)
    for value in np.linspace(*band, 5)[1:-1]:
        step = 1e-6 * (band[1] - band[0])
        finite_difference = (float(factor(value + step)) - float(factor(value - step))) / (2.0 * step)
        np.testing.assert_allclose(
            float(gradient(value)),
            finite_difference,
            rtol=1e-6,
            err_msg=f"jax.grad of f_prox disagrees with a finite difference at a' = {value}",
        )


def _gas_taking_seed(peak_overdensity):
    """The clump of the given peak overdensity moving at ``BULK_VELOCITY``,
    and the same clump after a seed with home cell at the centre took the
    mass m from the gas of its 27 TSC cells, in proportion to their TSC
    weights, with the gas's velocity.

    Returns:
        ``(gas, taken, seed, config, params, registered_variables)``: the
        primitive states before and after, and the seed in slot 0 with
        activation ``SMALL_ACTIVATION``.
    """
    state_at, config, params, registered_variables = _clump()
    primitive_state = state_at(peak_overdensity)
    dtype = primitive_state.dtype
    sound_speed = np.sqrt(SETTINGS.sound_speed_squared)
    velocity_indices = registered_variables.velocity_index
    for component, index in zip(BULK_VELOCITY, (velocity_indices.x, velocity_indices.y, velocity_indices.z)):
        primitive_state = primitive_state.at[index].set(component * sound_speed)

    position = (
        jnp.asarray(CENTER_CELL, dtype=dtype) + 0.5 + jnp.asarray(GAS_TAKING_SEED_OFFSET_IN_CELLS, dtype=dtype)
    ) * CELL_SIZE
    cell_indices, weights = _tsc_weights(position[None, :], primitive_state.shape[1:], config)
    cell_indices = tuple(index[0] for index in cell_indices)
    weights = weights[0]
    cell_volume = CELL_SIZE**3
    density = primitive_state[registered_variables.density_index]
    mass = TAKEN_SHARE * float(jnp.min(density[cell_indices] * cell_volume / weights))
    taken_density = density.at[cell_indices].add(-mass * weights / cell_volume)
    taken = (
        primitive_state.at[registered_variables.density_index]
        .set(taken_density)
        .at[registered_variables.pressure_index]
        .set(taken_density * SETTINGS.sound_speed_squared / SETTINGS.gamma)
    )

    seed = _empty_sink_particles(config, dtype)
    seed = seed._replace(
        mass=seed.mass.at[0].set(mass),
        position=seed.position.at[0].set(position),
        velocity=seed.velocity.at[0].set(jnp.asarray(BULK_VELOCITY, dtype=dtype) * sound_speed),
        activation=seed.activation.at[0].set(SMALL_ACTIVATION),
        home_cell=seed.home_cell.at[0].set(jnp.asarray(CENTER_CELL, dtype=seed.home_cell.dtype)),
        home_claim=seed.home_claim.at[0].set(1.0),
    )
    return primitive_state, taken, seed, config, params, registered_variables


def test_seed_that_took_gas_has_the_checks_and_weight_of_that_gas():
    """At the scan point whose centre weight is closest to ½, a seed that
    took gas from its TSC cells, at the gas's velocity, has the check
    quantities at its home cell centre and the weight of the gas before it
    took it, read by a massless seed there: the gas it accreted still counts
    for its own checks."""
    peak, _, sinks = min(_scan(), key=lambda entry: abs(float(entry[2].activation[0]) - 0.5))
    gas_weight = float(sinks.activation[0])
    assert 0.0 < gas_weight < 1.0, (
        f"the centre weight {gas_weight} at peak overdensity {peak:.1f} is not inside the band"
    )
    gas, taken, seed, config, params, registered_variables = _gas_taking_seed(peak)
    dtype = gas.dtype
    center = (jnp.asarray(CENTER_CELL, dtype=dtype) + 0.5)[None, :] * CELL_SIZE
    home_cell = seed.home_cell[:1]
    empty = _empty_sink_particles(config, dtype)
    before = _slot_checks(
        home_cell,
        jnp.zeros(1, dtype=dtype),
        center,
        jnp.zeros((1, 3), dtype=dtype),
        _cell_quantities(gas, empty, config, params, registered_variables),
        config,
    )
    after = _slot_checks(
        home_cell,
        seed.mass[:1],
        seed.position[:1],
        seed.velocity[:1],
        _cell_quantities(taken, seed, config, params, registered_variables),
        config,
    )
    for name in ("density_ratio", "converging_velocity", "potential_height", "jeans_ratio", "bound_ratio"):
        np.testing.assert_allclose(
            np.asarray(getattr(after, name)),
            np.asarray(getattr(before, name)),
            rtol=GAS_TAKING_TOLERANCE,
            atol=GAS_TAKING_TOLERANCE,
            err_msg=f"the seed's {name} differs from that of the gas before it took it",
        )

    formed = _form_sink_particles(
        taken, seed, config, params, registered_variables, LONG_TIME_STEP
    )
    active = np.nonzero(np.asarray(formed.activation) > 0.0)[0].tolist()
    assert active == [0], f"slots {active} are active, not only the gas-taking seed"
    np.testing.assert_allclose(
        float(formed.activation[0]),
        gas_weight,
        rtol=GAS_TAKING_TOLERANCE,
        err_msg="the gas-taking seed's weight differs from that of the gas before it took it",
    )


@pytest.mark.parametrize("home", [0, NUM_CELLS - 1], ids=["first_cell", "last_cell"])
@pytest.mark.parametrize("axis", [0, 1, 2], ids=["x", "y", "z"])
def test_checks_do_not_change_across_the_periodic_boundary(axis, home):
    """The checks of a seed with mass are the same when the gas and the seed
    are moved along a periodic axis, so that its home cell is the first or
    the last cell of the box. The seed and the gas move differently, so the
    seed's own mass changes the converging-flow velocities.

    Args:
        axis: The axis along which the setup is moved.
        home: The home cell of the moved seed along this axis.
    """
    gas, _, seed, config, params, registered_variables = _gas_taking_seed(JEANS_SCAN[-1])
    assert config.num_ghost_cells == 0, "the periodic box has ghost cells"
    # A velocity along the axis that differs from cell to cell.
    phase = 2.0 * jnp.pi * (jnp.arange(NUM_CELLS) - CENTER_CELL[axis]) / NUM_CELLS
    gas = gas.at[registered_variables.velocity_index[axis]].set(
        -jnp.sin(phase).reshape([-1 if d == axis else 1 for d in range(3)])
    )

    def checks_after(num_cells_moved):
        """The checks of the seed with the setup moved along the axis."""
        shift = np.zeros(3, dtype=int)
        shift[axis] = num_cells_moved
        moved_seed = seed._replace(
            position=seed.position.at[0].add(shift * CELL_SIZE),
            home_cell=seed.home_cell.at[0].add(shift),
        )
        return _slot_checks(
            moved_seed.home_cell[:1],
            moved_seed.mass[:1],
            moved_seed.position[:1],
            moved_seed.velocity[:1],
            _cell_quantities(
                jnp.roll(gas, num_cells_moved, axis=1 + axis),
                moved_seed,
                config,
                params,
                registered_variables,
            ),
            config,
        )

    expected = checks_after(0)
    moved = checks_after(home - CENTER_CELL[axis])
    for name in expected._fields:
        np.testing.assert_allclose(
            np.asarray(getattr(moved, name)),
            np.asarray(getattr(expected, name)),
            rtol=1e-10,
            atol=1e-10,
            err_msg=f"the seed's {name} changes when its home cell is cell {home} along the axis",
        )


def test_activation_rises_by_at_most_the_activation_rate():
    """At the clump centre the weight is 1. With the time step τ / 10, the
    activation after n calls of the formation is n / 10 until it reaches 1,
    exactly, where it stops."""
    state_at, config, params, registered_variables = _clump()
    primitive_state = state_at(JEANS_SCAN[-1])
    free_fall_time = np.sqrt(
        3.0 * np.pi / (32.0 * params.gravitational_constant * float(_density_threshold(config, params)))
    )
    activation_time = config.sink_particle_config.activation_time * free_fall_time
    assert activation_time < LONG_TIME_STEP, (
        f"the activation time {activation_time} is not shorter than the long time step of the "
        "other tests"
    )

    seeds = _empty_sink_particles(config, primitive_state.dtype)
    activations = []
    for _ in range(ACTIVATION_RATE_CALLS):
        seeds = _form_sink_particles(
            primitive_state,
            seeds,
            config,
            params,
            registered_variables,
            activation_time / ACTIVATION_RATE_STEPS_PER_TIME,
        )
        active = np.nonzero(np.asarray(seeds.activation) > 0.0)[0].tolist()
        assert active == [0], f"slots {active} are active, not only the seed at the centre"
        activations.append(float(seeds.activation[0]))

    activations = np.asarray(activations)
    rising = ACTIVATION_RATE_STEPS_PER_TIME - 1
    np.testing.assert_allclose(
        activations[:rising],
        np.arange(1, rising + 1) / ACTIVATION_RATE_STEPS_PER_TIME,
        rtol=1e-12,
        err_msg="the activation does not rise by Δt / τ per call",
    )
    assert np.all(np.diff(activations) >= 0.0), f"the activation drops: {activations}"
    assert activations[-1] == 1.0, (
        f"after {ACTIVATION_RATE_CALLS} calls the activation is {activations[-1]}, not 1"
    )
