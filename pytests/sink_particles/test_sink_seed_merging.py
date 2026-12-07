"""
A seed merges into a more active seed within its reach: it hands over its
mass and momentum and leaves its slot, and the fraction it gives is a
continuous function of the distance and of the activations. Two seeds are
placed by hand along x and merged once with the default widths, with the
per-step fractions; at a rate in time, a seed gives over one step what it
gives over four steps of a quarter, and even a seed that gives everything
under the per-step rule gives only part of itself in a step. Within a home
cell the later seed merges into the earlier one at equal activations within
one step, at a rate too and beyond the reach of seeds of different cells,
and a
new seed of a home cell gets a generation above those of its active seeds.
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
from astronomix._modules._sink_particles._sink_particle_formation import (
    _form_sink_particles,
    _minimum_image,
)
from astronomix._modules._sink_particles._sink_particle_helpers import _empty_sink_particles
from astronomix._modules._sink_particles._sink_particle_merging import (
    EMPTIED_ACTIVATION,
    _merge_seeds,
)

# sink particle test helpers
from _sink_helpers import CELL_SIZE, CLUMP_CENTER, LONG_TIME_STEP, _density_threshold, _setup

pytestmark = pytest.mark.x64

#: The more active seed (slot 0) and the less active one (slot 1): activation,
#: mass and velocity.
RECEIVER = (0.9, 0.3, (1.0, 0.0, 0.0))
DONOR = (0.05, 0.1, (0.0, 2.0, -1.0))

#: The distance of the less active seed from the more active one along x, in
#: cells, well within the accretion radius of 2.5 cells.
SEPARATION_IN_CELLS = 0.5

#: The relative tolerance of mass and momentum conservation.
CONSERVATION_TOLERANCE = 1e-12


@cache
def _config():
    """The configuration with the default widths, and ρ_res of the setup."""
    _, config, params, _ = _setup()
    return config, float(_density_threshold(config, params))


def _two_seeds(separation_in_cells, donor_activation, dtype=jnp.float64):
    """Sink particles with the receiver at the clump centre and the donor
    ``separation_in_cells`` cells along x from it, each with its whole claim
    on the cell it lies in."""
    config, _ = _config()
    empty = _empty_sink_particles(config, dtype)
    positions = jnp.stack(
        [
            jnp.full((3,), CLUMP_CENTER, dtype=dtype),
            jnp.full((3,), CLUMP_CENTER, dtype=dtype).at[0].add(separation_in_cells * CELL_SIZE),
        ]
    )
    return empty._replace(
        mass=empty.mass.at[:2].set(jnp.asarray([RECEIVER[1], DONOR[1]], dtype=dtype)),
        position=empty.position.at[:2].set(positions),
        velocity=empty.velocity.at[:2].set(jnp.asarray([RECEIVER[2], DONOR[2]], dtype=dtype)),
        activation=empty.activation.at[0].set(RECEIVER[0]).at[1].set(donor_activation),
        home_cell=empty.home_cell.at[:2].set(jnp.floor(positions / CELL_SIZE).astype(jnp.int32)),
        home_claim=empty.home_claim.at[:2].set(1.0),
    )


def _merge(sink_particles, step_over_activation_time=None):
    """One merging step, as at the end of the formation, with the per-step
    fractions or, given Δt / τ, at a rate in time."""
    config, density_threshold = _config()
    position = sink_particles.position
    if step_over_activation_time is not None:
        step_over_activation_time = jnp.full(
            position.shape[0], step_over_activation_time, dtype=position.dtype
        )
    return _merge_seeds(
        sink_particles,
        _minimum_image(position[None, :, :] - position[:, None, :], config),
        jnp.full(position.shape[0], density_threshold, dtype=position.dtype),
        step_over_activation_time,
        config,
    )


def _given_fraction(separation_in_cells, donor_activation):
    """The fraction of its mass the donor gives in one step."""
    sinks = _two_seeds(separation_in_cells, donor_activation)
    merged = _merge(sinks)
    return 1.0 - merged.mass[1] / sinks.mass[1]


def test_weak_seed_merges_into_stronger_one():
    """A seed of activation 0.05, half a cell from one of activation 0.9,
    gives it all its mass and momentum in one step and leaves its slot; the
    receiver moves to the centre of mass, with ε ρ_res ΔV added to its mass,
    and keeps its activation and its claim on its home cell."""
    config, density_threshold = _config()
    sinks = _two_seeds(SEPARATION_IN_CELLS, DONOR[0])
    merged = _merge(sinks)

    np.testing.assert_array_equal(
        np.asarray(merged.activation[1:]),
        0.0,
        err_msg="the donor's slot, or a slot that was empty, is not empty after the merge",
    )
    for field in ("mass", "home_claim"):
        assert float(getattr(merged, field)[1]) == 0.0, (
            f"the donor keeps {field} = {float(getattr(merged, field)[1])} after giving everything"
        )
    assert float(merged.activation[0]) == RECEIVER[0], (
        f"the receiver's activation changed from {RECEIVER[0]} to {float(merged.activation[0])}"
    )
    assert float(merged.home_claim[0]) == 1.0, "the receiver gave up part of its home claim"

    total_mass = RECEIVER[1] + DONOR[1]
    np.testing.assert_allclose(
        float(merged.mass[0]),
        total_mass,
        rtol=CONSERVATION_TOLERANCE,
        err_msg="the merge does not conserve mass",
    )
    momentum = RECEIVER[1] * np.asarray(RECEIVER[2]) + DONOR[1] * np.asarray(DONOR[2])
    np.testing.assert_allclose(
        np.asarray(jnp.sum(merged.mass[:, None] * merged.velocity, axis=0)),
        momentum,
        rtol=CONSERVATION_TOLERANCE,
        err_msg="the merge does not conserve momentum",
    )

    position_update_mass = (
        config.sink_particle_config.position_update_mass * density_threshold * CELL_SIZE**3
    )
    expected_shift = DONOR[1] * SEPARATION_IN_CELLS * CELL_SIZE / (total_mass + position_update_mass)
    np.testing.assert_allclose(
        np.asarray(merged.position[0] - sinks.position[0]),
        [expected_shift, 0.0, 0.0],
        rtol=1e-12,
        atol=1e-15,
        err_msg="the receiver did not move to the regularized centre of mass",
    )


def _check_band(name, values, band, given_fraction):
    """The given fraction over a scan that crosses a band: 1 on one side, 0
    on the other, continuous and monotonic, and inside the band its
    derivative agrees with a central finite difference."""
    fractions = np.array([float(given_fraction(value)) for value in values])
    assert fractions[0] == 1.0 and fractions[-1] == 0.0, (
        f"{name}: the given fraction goes from {fractions[0]} to {fractions[-1]}, "
        "not from 1 to 0 across the band"
    )
    assert np.all(np.diff(fractions) <= 0.0), (
        f"{name}: the given fraction is not monotonic: {fractions}"
    )
    # The smooth step 3t² − 2t³ has slope at most 1.5 / width.
    largest_step = 1.5 * (values[1] - values[0]) / (band[1] - band[0])
    assert np.max(np.abs(np.diff(fractions))) <= largest_step * (1.0 + 1e-9), (
        f"{name}: the given fraction jumps by {np.max(np.abs(np.diff(fractions)))} "
        f"between neighbouring values, more than the {largest_step} of a smooth step"
    )

    gradient = jax.grad(given_fraction)
    for value in np.linspace(*band, 5)[1:-1]:
        step = 1e-6 * (band[1] - band[0])
        finite_difference = (
            float(given_fraction(value + step)) - float(given_fraction(value - step))
        ) / (2.0 * step)
        np.testing.assert_allclose(
            float(gradient(value)),
            finite_difference,
            rtol=1e-6,
            err_msg=f"{name}: jax.grad disagrees with a finite difference at {value}",
        )


def test_merging_is_continuous():
    """The fraction a seed of activation 0.05 gives one of activation 0.9
    falls from 1 to 0 as their distance crosses the band from r_acc to
    r_acc + ℓ Δx, and the fraction a seed gives one of activation 0.9 falls
    from 1 to 0 as their activation ratio crosses the band from 1 − δ to 1,
    so that seeds of equal activation do not merge."""
    config, _ = _config()
    sink_particle_config = config.sink_particle_config
    accretion_radius = sink_particle_config.accretion_radius_in_cells
    spatial_width = sink_particle_config.spatial_width_in_cells
    merging_width = sink_particle_config.merging_width

    distance_band = (accretion_radius, accretion_radius + spatial_width)
    _check_band(
        "distance",
        np.linspace(distance_band[0] - 0.2, distance_band[1] + 0.2, 37),
        distance_band,
        lambda separation: _given_fraction(separation, DONOR[0]),
    )

    ratio_band = (1.0 - merging_width, 1.0)
    _check_band(
        "activation ratio",
        np.linspace(ratio_band[0] - 0.05, ratio_band[1], 31),
        ratio_band,
        lambda ratio: _given_fraction(SEPARATION_IN_CELLS, ratio * RECEIVER[0]),
    )


#: The step of the merging at a rate, in activation times.
RATE_STEP_OVER_ACTIVATION_TIME = 0.1


def test_partial_merge_is_a_rate_in_time():
    """A massless seed of activation 0.05 in the middle of the reach band of
    one of activation 0.9, where it gives a fraction μ = ½ per step under the
    per-step rule, gives over one step of Δt = τ / 10 what it gives over four
    steps of Δt / 4: its activation and its claim on its home cell end the
    same, and the fraction it gives is that of the rate μ per τ."""
    config, _ = _config()
    sink_particle_config = config.sink_particle_config
    separation_in_cells = (
        sink_particle_config.accretion_radius_in_cells
        + 0.5 * sink_particle_config.spatial_width_in_cells
    )
    sinks = _two_seeds(separation_in_cells, DONOR[0])
    sinks = sinks._replace(mass=sinks.mass.at[1].set(0.0))

    one_step = _merge(sinks, RATE_STEP_OVER_ACTIVATION_TIME)
    quarters = sinks
    for _ in range(4):
        quarters = _merge(quarters, RATE_STEP_OVER_ACTIVATION_TIME / 4.0)

    per_step_fraction = 1.0 - float(_merge(sinks).activation[1]) / DONOR[0]
    np.testing.assert_allclose(
        per_step_fraction, 0.5, rtol=1e-12,
        err_msg="the per-step fraction in the middle of the reach band is not ½",
    )
    np.testing.assert_allclose(
        float(one_step.activation[1]),
        DONOR[0] * np.exp(-RATE_STEP_OVER_ACTIVATION_TIME * 0.5),
        rtol=1e-12,
        err_msg="over one step the donor does not give the fraction of the rate μ per τ",
    )
    for field in ("activation", "home_claim"):
        np.testing.assert_allclose(
            float(getattr(quarters, field)[1]),
            float(getattr(one_step, field)[1]),
            rtol=1e-12,
            err_msg=f"the donor's {field} after four steps of a quarter differs from that after one step",
        )


def test_complete_merge_takes_time_at_a_rate():
    """A seed of activation 0.05, half a cell from one of activation 0.9,
    which gives everything in one step under the per-step rule, gives only
    1 − exp(−Δt / τ) of its activation, mass and home claim over a step of
    Δt = τ / 10 at a rate, and the same over four steps of Δt / 4."""
    sinks = _two_seeds(SEPARATION_IN_CELLS, DONOR[0])
    assert float(_merge(sinks).activation[1]) == 0.0, (
        "under the per-step rule the donor does not give everything"
    )

    one_step = _merge(sinks, RATE_STEP_OVER_ACTIVATION_TIME)
    quarters = sinks
    for _ in range(4):
        quarters = _merge(quarters, RATE_STEP_OVER_ACTIVATION_TIME / 4.0)

    kept = np.exp(-RATE_STEP_OVER_ACTIVATION_TIME)
    for field, before in (("activation", DONOR[0]), ("mass", DONOR[1]), ("home_claim", 1.0)):
        np.testing.assert_allclose(
            float(getattr(one_step, field)[1]),
            before * kept,
            rtol=1e-12,
            err_msg=f"over one step the donor does not keep exp(−Δt / τ) of its {field}",
        )
        np.testing.assert_allclose(
            float(getattr(quarters, field)[1]),
            float(getattr(one_step, field)[1]),
            rtol=1e-12,
            err_msg=f"the donor's {field} after four steps of a quarter differs from that after one step",
        )


def test_donor_below_the_emptied_activation_gives_everything():
    """At a rate, a donor whose activation would fall below
    ``EMPTIED_ACTIVATION`` gives everything and leaves its slot, and the
    receiver holds the mass of both."""
    sinks = _two_seeds(SEPARATION_IN_CELLS, 1.05 * EMPTIED_ACTIVATION)
    merged = _merge(sinks, RATE_STEP_OVER_ACTIVATION_TIME)
    assert float(merged.activation[1]) == 0.0 and float(merged.mass[1]) == 0.0, (
        f"the donor keeps activation {float(merged.activation[1])} and mass "
        f"{float(merged.mass[1])} below the emptied activation"
    )
    np.testing.assert_allclose(
        float(merged.mass[0]),
        RECEIVER[1] + DONOR[1],
        rtol=CONSERVATION_TOLERANCE,
        err_msg="the receiver does not hold the mass of both seeds",
    )


#: The activation of two seeds of one home cell.
TIED_ACTIVATION = 0.3


@pytest.mark.parametrize("step_over_activation_time", [None, RATE_STEP_OVER_ACTIVATION_TIME])
@pytest.mark.parametrize("earlier_slot", [0, 1])
def test_later_seed_of_a_home_cell_merges_into_the_earlier_one(earlier_slot, step_over_activation_time):
    """Two seeds of one home cell at equal activations: the later one gives
    everything to the earlier one within one step, under the per-step rule
    and at a rate, whichever slot each is in, and the earlier one keeps its
    activation."""
    sinks = _two_seeds(SEPARATION_IN_CELLS, TIED_ACTIVATION)
    later_slot = 1 - earlier_slot
    sinks = sinks._replace(
        activation=sinks.activation.at[:2].set(TIED_ACTIVATION),
        home_cell=sinks.home_cell.at[1].set(sinks.home_cell[0]),
        generation=sinks.generation.at[earlier_slot].set(0).at[later_slot].set(1),
    )
    merged = _merge(sinks, step_over_activation_time)
    assert float(merged.activation[later_slot]) == 0.0, (
        f"the later seed keeps activation {float(merged.activation[later_slot])}"
    )
    assert float(merged.activation[earlier_slot]) == TIED_ACTIVATION, (
        f"the earlier seed's activation changed to {float(merged.activation[earlier_slot])}"
    )
    np.testing.assert_allclose(
        float(merged.mass[earlier_slot]),
        RECEIVER[1] + DONOR[1],
        rtol=CONSERVATION_TOLERANCE,
        err_msg="the earlier seed does not hold the mass of both",
    )


#: The generation of an active seed whose earlier seeds of its home cell have
#: left.
REMAINING_GENERATION = 1


def test_new_seed_of_a_home_cell_gets_a_generation_above_its_active_seeds():
    """A seed of the clump centre's cell with generation 1, drifted 8 cells
    away, is the only active seed of the cell. The formation raises it and
    the new seed formed at the cell to the same activation, as both read the
    checks at the cell centre. The new seed gets generation 2, above it, so
    it gives itself to the drifted seed within the formation call, and the
    drifted seed stays the cell's only active seed; two seeds of one
    generation at equal activations would both stay."""
    state, config, params, registered_variables = _setup()
    empty = _empty_sink_particles(config, state.primitive_state.dtype)
    center_cell = jnp.floor(jnp.full((3,), CLUMP_CENTER) / CELL_SIZE).astype(jnp.int32)
    far_position = jnp.full((3,), CLUMP_CENTER).at[0].add(8.0 * CELL_SIZE)
    sinks = empty._replace(
        position=empty.position.at[0].set(far_position),
        activation=empty.activation.at[0].set(0.3),
        home_cell=empty.home_cell.at[0].set(center_cell),
        generation=empty.generation.at[0].set(REMAINING_GENERATION),
        home_claim=empty.home_claim.at[0].set(1.0),
    )
    formed = _form_sink_particles(
        state.primitive_state, sinks, config, params, registered_variables, LONG_TIME_STEP
    )
    is_seed_of_cell = np.all(np.asarray(formed.home_cell) == np.asarray(center_cell), axis=-1) & (
        np.asarray(formed.activation) > 0.0
    )
    assert is_seed_of_cell.sum() == 1, (
        f"{is_seed_of_cell.sum()} active seeds of the clump centre's cell after the formation, not 1"
    )
    assert is_seed_of_cell[0], "the drifted seed left its slot instead of taking in the new seed"
    assert int(formed.generation[0]) == REMAINING_GENERATION, (
        f"the drifted seed's generation changed to {int(formed.generation[0])}"
    )


#: The activation and mass of a newborn of the donor's home cell.
NEWBORN = (0.02, 0.01)


def test_seed_giving_itself_away_at_a_rate_takes_in_a_newborn_of_its_cell():
    """A seed of activation 0.05 that gives itself away at a rate to one of
    activation 0.9 still takes in a newborn of its own home cell whole: the
    newborn leaves its slot within one step, the seed keeps exp(−Δt / τ) of
    its activation, and mass is conserved."""
    sinks = _two_seeds(SEPARATION_IN_CELLS, DONOR[0])
    sinks = sinks._replace(
        mass=sinks.mass.at[2].set(NEWBORN[1]),
        position=sinks.position.at[2].set(sinks.position[1]),
        activation=sinks.activation.at[2].set(NEWBORN[0]),
        home_cell=sinks.home_cell.at[2].set(sinks.home_cell[1]),
        generation=sinks.generation.at[2].set(1),
        home_claim=sinks.home_claim.at[2].set(1.0),
    )
    merged = _merge(sinks, RATE_STEP_OVER_ACTIVATION_TIME)
    assert float(merged.activation[2]) == 0.0, (
        f"the newborn keeps activation {float(merged.activation[2])}"
    )
    np.testing.assert_allclose(
        float(merged.activation[1]),
        DONOR[0] * np.exp(-RATE_STEP_OVER_ACTIVATION_TIME),
        rtol=1e-12,
        err_msg="the seed that takes in the newborn does not keep exp(−Δt / τ) of its activation",
    )
    np.testing.assert_allclose(
        float(jnp.sum(merged.mass)),
        RECEIVER[1] + DONOR[1] + NEWBORN[1],
        rtol=CONSERVATION_TOLERANCE,
        err_msg="the merge does not conserve mass",
    )


#: A distance beyond the merging reach of seeds of different home cells, in
#: cells: the accretion radius of 2.5 cells plus the width of 0.5 cells.
BEYOND_REACH_IN_CELLS = 3.2


@pytest.mark.parametrize("step_over_activation_time", [None, RATE_STEP_OVER_ACTIVATION_TIME])
def test_seeds_of_one_home_cell_merge_beyond_reach(step_over_activation_time):
    """Two seeds of one home cell, 3.2 cells apart at equal activations: the
    later one gives everything to the earlier one within one step, under the
    per-step rule and at a rate, and mass is conserved."""
    sinks = _two_seeds(BEYOND_REACH_IN_CELLS, TIED_ACTIVATION)
    sinks = sinks._replace(
        activation=sinks.activation.at[:2].set(TIED_ACTIVATION),
        home_cell=sinks.home_cell.at[1].set(sinks.home_cell[0]),
        generation=sinks.generation.at[0].set(0).at[1].set(1),
    )
    merged = _merge(sinks, step_over_activation_time)
    assert float(merged.activation[1]) == 0.0, (
        f"the later seed keeps activation {float(merged.activation[1])}"
    )
    np.testing.assert_allclose(
        float(merged.mass[0]),
        RECEIVER[1] + DONOR[1],
        rtol=CONSERVATION_TOLERANCE,
        err_msg="the earlier seed does not hold the mass of both",
    )


def test_seeds_of_different_home_cells_beyond_reach_do_not_merge():
    """A seed of activation 0.05, 3.2 cells from one of activation 0.9 in
    another home cell, keeps its activation and mass."""
    sinks = _two_seeds(BEYOND_REACH_IN_CELLS, DONOR[0])
    merged = _merge(sinks)
    assert float(merged.activation[1]) == DONOR[0], (
        f"the seed beyond reach changed its activation to {float(merged.activation[1])}"
    )
    assert float(merged.mass[1]) == DONOR[1], (
        f"the seed beyond reach changed its mass to {float(merged.mass[1])}"
    )


def test_drifted_seed_takes_in_the_newborns_of_its_cell():
    """The earliest seed of a cell has drifted 2.7 cells from the cell centre
    to half a cell from a seed of activation 0.9 of another cell, and gives
    itself to it at a rate. Two newborns at the cell centre, out of reach of
    the seed of activation 0.9, give everything to the drifted seed within
    one step: their slots are empty, and mass is conserved."""
    config, _ = _config()
    sinks = _two_seeds(SEPARATION_IN_CELLS, DONOR[0])
    cell_centre = sinks.position[1].at[0].add(2.7 * CELL_SIZE)
    home = jnp.floor(cell_centre / CELL_SIZE).astype(jnp.int32)
    sinks = sinks._replace(
        mass=sinks.mass.at[2:4].set(NEWBORN[1]),
        position=sinks.position.at[2:4].set(cell_centre),
        activation=sinks.activation.at[2:4].set(NEWBORN[0]),
        home_cell=sinks.home_cell.at[1:4].set(home),
        generation=sinks.generation.at[1].set(0).at[2].set(1).at[3].set(2),
        home_claim=sinks.home_claim.at[2:4].set(1.0),
    )
    merged = _merge(sinks, RATE_STEP_OVER_ACTIVATION_TIME)
    np.testing.assert_array_equal(
        np.asarray(merged.activation[2:4]),
        0.0,
        err_msg="a newborn of the drifted seed's cell keeps its slot",
    )
    np.testing.assert_allclose(
        float(jnp.sum(merged.mass)),
        RECEIVER[1] + DONOR[1] + 2 * NEWBORN[1],
        rtol=CONSERVATION_TOLERANCE,
        err_msg="the merge does not conserve mass",
    )
