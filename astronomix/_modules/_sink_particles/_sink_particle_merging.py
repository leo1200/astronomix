"""
Merging of seeds into more active seeds within their reach.

Seeds of one collapse that activate at different times hold each other back
through f_prox, so a collapse can leave several partly active seeds where the
checks of Federrath et al. (2010) form one sink. Merging them makes them one
sink. Once per time step, at the end of the formation, seed j gives seed i the
fraction

    μ_ij = K(|y_i − y_j| − ℓ Δx) step_ω(1 − b_ij a_j / a_i)

of its mass and momentum, with K the radial weight of f_prox. Only a less
active seed gives, so two sinks of activation 1 in different home cells never
merge.

Between seeds of different home cells b_ij = 1. Seeds of one home cell read
the same checks and could stay tied, so the earlier seed counts as 1 / (1 − ω)
times as active: b_ij = 1 − ω where i is the earlier seed, and 1 / (1 − ω)
where it is the later one. They merge with K = 1 wherever they are, so a
newborn still gives itself to an earlier seed that has drifted out of reach.

Seed j gives F_j = 1 − Π_i (1 − μ_ij) in all, shared among its receivers in
proportion to μ_ij, and keeps (1 − F_j) of its mass, momentum, activation and
claim on its home cell; a seed that gives everything leaves its slot empty.
What a seed takes in is scaled by 1 − step_½(F_i − ½): all of it while it
gives at most half of itself, and nothing once it gives everything, so that no
mass is left in an empty slot. The receivers keep their activations and take
in mass and momentum as in the accretion (``_take_in_mass``).

With an activation time τ > 0, seed j gives at the rate μ_ij per τ instead,
1 − exp(−(Δt / τ_j) μ_ij) in a step, so that what it gives over a time does
not depend on the number of steps. A newborn next to a more active seed can
then still overtake it if its weight is higher. A fraction at a rate never
reaches 1, so a donor whose activation would fall below ``EMPTIED_ACTIVATION``
gives everything. Seeds of one home cell keep the per-step fractions, so that
newborns do not pile up in a cell whose earlier seed gives itself away at a
rate.

In the hard limit every activation is 0 or 1 and ω = 0, so no seed merges.
"""

# jax
import jax
import jax.numpy as jnp

# astronomix containers
from astronomix.data_classes.simulation_state_struct import SinkParticles
from astronomix.option_classes.simulation_config import SimulationConfig

# astronomix functions
from astronomix._modules._sink_particles._sink_particle_helpers import (
    _minimum_image,
    _reach_weight,
    _take_in_mass,
)
from astronomix._modules._sink_particles._sink_particle_smoothing import (
    _safe_divide,
    _smooth_step,
)


#: At a rate, a donor whose activation would fall below this gives everything
#: and leaves its slot, since a fraction at a rate never reaches 1. The mass
#: it then hands over at once is this fraction of its activation before it
#: started to give, times its mass then.
EMPTIED_ACTIVATION = 1e-6


def _merge_fractions(
    distance_squared: jax.Array,
    activation: jax.Array,
    is_same_home: jax.Array,
    generation: jax.Array,
    config: SimulationConfig,
) -> jax.Array:
    """
    The fraction μ_ij = K(|y_i − y_j| − ℓ Δx) step_ω(1 − b_ij a_j / a_i) of
    seed j that merges into seed i in one step under the per-step rule,
    between active seeds, with b_ij the order within a home cell and K = 1
    within a home cell.

    Args:
        distance_squared: The squared distance between every two slots,
            shape (num_slots, num_slots).
        activation: The activation of every slot, shape (num_slots,).
        is_same_home: Whether two slots have the same home cell, shape
            (num_slots, num_slots).
        generation: The generation of every slot, shape (num_slots,).
        config: The simulation configuration.

    Returns:
        μ, shape (num_slots, num_slots), the receiver i along the first axis
        and the giving seed j along the second.
    """
    is_active = activation > 0.0
    is_pair = (
        is_active[:, None]
        & is_active[None, :]
        & ~jnp.eye(activation.shape[0], dtype=bool)
    )
    reach = _reach_weight(distance_squared, config)
    check_width = config.sink_particle_config.check_width
    bias = jnp.where(
        is_same_home & (generation[:, None] < generation[None, :]),
        1.0 - check_width,
        jnp.where(
            is_same_home & (generation[:, None] > generation[None, :]),
            1.0 / (1.0 - check_width),
            1.0,
        ),
    )
    order = _smooth_step(
        1.0 - bias * _safe_divide(activation[None, :], activation[:, None]),
        check_width,
    )
    return jnp.where(is_pair, jnp.where(is_same_home, 1.0, reach) * order, 0.0)


def _given_fraction(merge_fraction: jax.Array) -> jax.Array:
    """
    The fraction F_j = 1 − Π_i (1 − μ_ij) that each seed gives in all.

    F is −expm1 of a sum of logarithms, which keeps its relative precision
    when every μ is small; a seed with μ = 1 towards any receiver gives
    everything.

    Args:
        merge_fraction: μ, shape (num_slots, num_slots), receivers along the
            first axis.

    Returns:
        F, shape (num_slots,).
    """
    is_saturated = merge_fraction >= 1.0
    log_remaining = jnp.where(
        is_saturated,
        0.0,
        jnp.log1p(-jnp.where(is_saturated, 0.0, merge_fraction)),
    )
    return jnp.where(
        jnp.any(is_saturated, axis=0),
        1.0,
        -jnp.expm1(jnp.sum(log_remaining, axis=0)),
    )


def _merge_seeds(
    sink_particles: SinkParticles,
    density_threshold: jax.Array,
    step_over_activation_time,
    config: SimulationConfig,
) -> SinkParticles:
    """
    Merge every seed into the more active seeds within its reach.

    Args:
        sink_particles: The sink particles.
        density_threshold: ρ_res at every slot, shape (num_slots,).
        step_over_activation_time: Δt / τ at every slot, shape
            (num_slots,), or ``None`` for the per-step fractions μ.
        config: The simulation configuration.

    Returns:
        The sink particles after merging; the slots of the seeds that gave
        everything are empty.
    """
    activation = sink_particles.activation
    mass = sink_particles.mass
    position = sink_particles.position
    # y_j − y_i between every two slots, i along the first axis.
    separation = _minimum_image(position[None, :, :] - position[:, None, :], config)

    home_cell = sink_particles.home_cell
    is_same_home = jnp.all(home_cell[:, None, :] == home_cell[None, :, :], axis=-1)
    merge_fraction = _merge_fractions(
        jnp.sum(separation**2, axis=-1),
        activation,
        is_same_home,
        sink_particles.generation,
        config,
    )
    if step_over_activation_time is not None:
        merge_fraction = jnp.where(
            is_same_home,
            merge_fraction,
            -jnp.expm1(-step_over_activation_time[None, :] * merge_fraction),
        )

    def given(merge_fraction):
        """F of each seed; at a rate, a donor left below
        ``EMPTIED_ACTIVATION`` gives everything."""
        given_fraction = _given_fraction(merge_fraction)
        if step_over_activation_time is None:
            return given_fraction
        return jnp.where(
            (given_fraction > 0.0) & ((1.0 - given_fraction) * activation < EMPTIED_ACTIVATION),
            1.0,
            given_fraction,
        )

    # A seed that gives more than half of itself takes in less.
    receiver_scale = 1.0 - _smooth_step(given(merge_fraction) - 0.5, 0.5)
    merge_fraction = receiver_scale[:, None] * merge_fraction
    given_fraction = given(merge_fraction)
    given_mass = (
        given_fraction[None, :]
        * _safe_divide(merge_fraction, jnp.sum(merge_fraction, axis=0)[None, :])
        * mass[None, :]
    )

    new_mass, new_position, new_velocity = _take_in_mass(
        sink_particles,
        (1.0 - given_fraction) * mass,
        given_mass,
        separation,
        sink_particles.velocity[None, :, :],
        density_threshold,
        config,
    )

    new_activation = (1.0 - given_fraction) * activation
    is_emptied = (activation > 0.0) & ~(new_activation > 0.0)

    def kept(field):
        """The field, 0 in the slots emptied by the merging."""
        return jnp.where(
            is_emptied.reshape(is_emptied.shape + (1,) * (field.ndim - 1)),
            jnp.zeros_like(field),
            field,
        )

    return SinkParticles(
        mass=kept(new_mass),
        position=kept(new_position),
        velocity=kept(new_velocity),
        activation=new_activation,
        home_cell=kept(sink_particles.home_cell),
        generation=kept(sink_particles.generation),
        home_claim=(1.0 - given_fraction) * sink_particles.home_claim,
    )
