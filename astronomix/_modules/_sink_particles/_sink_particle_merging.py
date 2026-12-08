"""
Merging of seeds into more active seeds within their reach, so that the
seeds of one collapse become one sink.

Seeds of one collapse that activate at different times hold each other back
through f_prox, so a collapse can leave several partly active seeds where
the checks of Federrath et al. (2010) form one sink. Once per time step, at
the end of the formation, seed j gives seed i the fraction

    μ_ij = K(|y_i − y_j| − ℓ Δx) step_δ(1 − b_ij a_j / a_i)

of its mass and momentum, with K the radial weight of f_prox and δ = ω the
merging width: only a less active seed gives, so two seeds of activation 1
in different home cells never merge, and seeds merge within the reach of
f_prox. Seeds of one home cell merge by their order alone, with K = 1
wherever they are, since their checks are all read at the cell centre: a
newborn of a cell whose earlier seed has drifted out of reach still gives
itself to that seed. b_ij is 1 between seeds of different home cells. Within a home cell
the earlier seed counts as 1 / (1 − δ) times as active, b_ij = 1 − δ where
i is the earlier seed and 1 / (1 − δ) where it is the later one: a later
seed gives everything to the earlier one at equal activations, and the
earlier one gives to the later one only below (1 − δ) times its activation,
so that seeds of one cell, which read the same checks, do not stay tied.
Seed j gives F_j = 1 − Π_i (1 − μ_ij) in all, shared among its receivers in
proportion to μ_ij, and keeps (1 − F_j) of its mass, momentum, activation
and claim on its home cell; a seed that gives everything leaves its slot
empty. What a seed takes in is scaled by 1 − step_½(F_i − ½), all of it
while it gives at most half of itself and nothing once it gives everything,
so that no mass is left in an empty slot, while a seed that gives a small
part of itself at a rate still takes in a newborn of its cell whole. The
receivers keep their activations, so the
activation of a group of merged seeds is that of its most active seed, or
within a home cell at most a factor 1 − δ below it.

Each receiver moves to the centre of mass of what it keeps and what it
takes in, with the mass ε ρ_res ΔV added to its own as in the accretion, and
its velocity is that of the total momentum; mass and momentum are conserved.

μ is the fraction a seed gives per step under a per-step rule. With an
activation time τ > 0, seed j gives at the rate μ_ij per τ instead,
1 − exp(−(Δt / τ_j) μ_ij) in a step, with τ_j read at the donor, so that
what a donor gives over a time does not depend on the number of steps, and
no seed gives everything within one step: a newborn next to a more active
seed loses at most a fraction Δt / τ of its activation per step while its
activation rises by Δt / τ, so it can still overtake that seed if its weight
is higher. A donor whose activation would fall below ``EMPTIED_ACTIVATION``
gives everything, so that its slot is freed. Seeds of one home cell keep the
per-step fractions: a seed born at a cell whose earlier seed has given part
of itself away gives everything to it in its birth call, as it reads the
same checks and holds no mass yet, so a cell holds no pile of such seeds
while its earlier seed gives itself away at a rate.

At the hard limit every activation is 0 or 1 and δ = 0, so no seed merges.
"""

# jax
import jax
import jax.numpy as jnp

# astronomix containers
from astronomix.data_classes.simulation_state_struct import SinkParticles
from astronomix.option_classes.simulation_config import SimulationConfig

# astronomix functions
from astronomix._modules._sink_particles._sink_particle_helpers import (
    _derived_widths,
    _periodic_box,
)
from astronomix._modules._sink_particles._sink_particle_smoothing import (
    _radial_weight,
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
    The fraction μ_ij = K(|y_i − y_j| − ℓ Δx) step_δ(1 − b_ij a_j / a_i) of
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
    sink_particle_config = config.sink_particle_config
    spatial_width = sink_particle_config.spatial_width_in_cells * config.grid_spacing
    accretion_radius = sink_particle_config.accretion_radius_in_cells * config.grid_spacing

    is_active = activation > 0.0
    is_pair = (
        is_active[:, None]
        & is_active[None, :]
        & ~jnp.eye(activation.shape[0], dtype=bool)
    )
    reach = _radial_weight(
        distance_squared,
        accretion_radius + spatial_width,
        spatial_width,
    )
    merging_width = _derived_widths(sink_particle_config).merging_width
    bias = jnp.where(
        is_same_home & (generation[:, None] < generation[None, :]),
        1.0 - merging_width,
        jnp.where(
            is_same_home & (generation[:, None] > generation[None, :]),
            1.0 / (1.0 - merging_width),
            1.0,
        ),
    )
    order = _smooth_step(
        1.0 - bias * _safe_divide(activation[None, :], activation[:, None]),
        merging_width,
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
    separation: jax.Array,
    density_threshold: jax.Array,
    step_over_activation_time,
    config: SimulationConfig,
) -> SinkParticles:
    """
    Merge every seed into the more active seeds within its reach.

    Args:
        sink_particles: The sink particles.
        separation: y_j − y_i between every two slots, taken to the nearest
            periodic copy, shape (num_slots, num_slots, 3), i along the first
            axis.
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
    velocity = sink_particles.velocity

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

    merge_fraction = merge_fraction * (1.0 - _smooth_step(given(merge_fraction) - 0.5, 0.5))[:, None]
    given_fraction = given(merge_fraction)
    given_mass = (
        given_fraction[None, :]
        * _safe_divide(merge_fraction, jnp.sum(merge_fraction, axis=0)[None, :])
        * mass[None, :]
    )

    new_mass = (1.0 - given_fraction) * mass + jnp.sum(given_mass, axis=1)
    position_update_mass = (
        config.sink_particle_config.position_update_mass
        * density_threshold
        * config.grid_spacing**3
    )
    position_shift = _safe_divide(
        jnp.sum(given_mass[..., None] * separation, axis=1),
        (new_mass + position_update_mass)[:, None],
    )
    velocity_shift = _safe_divide(
        jnp.sum(
            given_mass[..., None] * (velocity[None, :, :] - velocity[:, None, :]),
            axis=1,
        ),
        new_mass[:, None],
    )

    is_periodic, box_length = _periodic_box(config)
    new_position = sink_particles.position + position_shift
    new_position = jnp.where(
        is_periodic,
        jnp.mod(new_position, box_length),
        new_position,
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
        velocity=kept(velocity + velocity_shift),
        activation=new_activation,
        home_cell=kept(sink_particles.home_cell),
        generation=kept(sink_particles.generation),
        home_claim=(1.0 - given_fraction) * sink_particles.home_claim,
    )
