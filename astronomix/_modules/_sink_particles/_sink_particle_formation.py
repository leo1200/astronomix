"""
Sink particle formation with fixed seeds, following the creation checks of
Federrath et al. (2010), ApJ 713, 269, Section 2.2, made smooth
(``_sink_particle_smoothing.py``).

Every cell holds an inactive seed from the start of the run, and a seed turns
into a sink gradually. Once per time step every seed gets a creation weight
w in [0, 1], the product of one factor per creation check, and its activation
rises towards it, a ← a + min(max(w − a, 0), Δt / τ), with τ the activation
time. A seed of activation 0 has no effect on anything; one of activation 1 is
a sink. A seed is stored in a slot of ``SinkParticles`` from the step its
activation first exceeds 0, with its cell as home cell; the inactive seed of
the next generation then takes its place in that cell.

The factors of seed s, read at its home cell (``_slot_checks``), whose centre
is x_c(s), are

    f_ρ    = step_ω(ρ_s / ρ_res − 1),
    f_conv = Π_k [1 − step_ω(−δ_k)], the six converging-flow velocities,
    f_φ    = 1 − step_ω((φ_s − min φ) / c_s²), with min φ the lowest
             potential within r_acc of x_c(s),
    f_J    = step_ω(|E_grav| / (2 E_th + E_mag) − 1),
    f_b    = step_ω(|E_grav| / (E_th + E_kin + E_mag) − 1),
    f_prox = Π_{s' ≠ s} [1 − S(a_s') K(|y_s' − y_s| − ℓ Δx)
                          (1 − step_ω(1 − a_s' / f_s))],
    f_home = Π_{s'} [1 − c_s' K(|y_s' − x_c(s)| − ℓ Δx)], over the seeds s'
             that activated before s in its home cell, with c_s' the claim
             of s' on its home cell,

with f_s the product of the other factors, the seed's own weight, and
S(a) = 3a² − 2a³ the smooth step of an activation, flat at 0 and 1. The
potential φ is that of the gas, of the seeds and of any external field. All
activations are updated together, with those of the previous step in f_prox,
so seeds that pass in the same step do not hold each other back.

Exactly at its threshold, each check gives the answer of the hard check. The
density, Jeans and bound-state checks are strict (>): f_ρ, f_J and f_b are 0 up
to the threshold and rise to 1 over ω beyond it. Gas at rest passes the
converging-flow check, and the deepest cell the potential-minimum check:
f_conv and f_φ are 1 there and fall to 0 over ω on the failing side, so a cell
that just fails one of these two hard checks still gets a partial factor.

The weights of the inactive seeds are computed only where they can be above
0. f_ρ, f_conv, f_prox and f_home need no control volume, and f_φ is also
computed on the whole grid, with a slack for rounding: the interior cells
where all five can be above 0 are listed, in a list of fixed length, and only
the listed cells get the factors that need a control volume. A cell leaving or
entering the list has w = 0, so the list changes no result unless it is full.

After the activations and the new seeds, every seed merges into the more
active seeds within its reach (``_sink_particle_merging.py``).

In the hard limit (ω = ℓ = τ = 0) each factor is a hard check of Federrath et
al. (2010), a seed becomes a full sink in the first step its cell passes them
all, and no seed merges.

Only gas in interior cells counts. A control volume wraps around periodic
axes and ends at the edge of the box on non-periodic axes. Reflective walls
are treated like the other edges: mirrored gas is not counted.

The refinement check of Section 2.2.2 is not applied: astronomix uses a
uniform grid, so every cell is already on the highest level of refinement.
"""

# general
from functools import partial

# numerics
import numpy as np

# typing
from types import NoneType
from typing import NamedTuple, Union

# jax
import jax
import jax.numpy as jnp

# astronomix constants
from astronomix.option_classes.simulation_config import (
    FIELD_TYPE,
    GHOST_CELLS,
    STATE_TYPE,
)

# astronomix containers
from astronomix.data_classes.simulation_state_struct import SinkParticles
from astronomix.option_classes.simulation_config import SimulationConfig
from astronomix.option_classes.simulation_params import SimulationParams
from astronomix.variable_registry.registered_variables import RegisteredVariables

# astronomix functions
from astronomix._fluid_equations._eigen_mhd_baro import zero_safe_sqrt
from astronomix._fluid_equations._equations_mhd import _b_squared3D
from astronomix._geometry.boundaries import _axis_slice, _periodic_boundaries
from astronomix._modules._gravity._gravity import _compute_total_potential
from astronomix._modules._sink_particles._sink_particle_dynamics import (
    _sink_density,
    _tsc_kernel,
)
from astronomix._modules._sink_particles._sink_particle_helpers import (
    _collect_candidates,
    _control_volume_energies,
    _density_threshold,
    _interior_cell_indices,
    _interior_mask,
    _minimum_image,
    _offsets_within,
    _periodic_box,
    _raise_sink_slots_full,
    _reach_weight,
    _sound_speed_squared,
)
from astronomix._modules._sink_particles._sink_particle_merging import _merge_seeds
from astronomix._modules._sink_particles._sink_particle_smoothing import (
    _cell_weights,
    _radial_weight,
    _safe_divide,
    _smooth_step,
    _soft_maximum,
)
from astronomix._stencil_operations._stencil_operations import _shift


# -------------------------------------------------------------
# ===================== ↓ Cell quantities ↓ ===================
# -------------------------------------------------------------


class CellQuantities(NamedTuple):
    """The cell quantities that the creation and accretion checks read, on the
    (padded) grid or on a set of cells. Accretion reads only the first four,
    and its quantities leave the others ``None``."""

    #: The gas density ρ.
    density: FIELD_TYPE

    #: The gas velocity, with the three components on the last axis.
    velocity: jax.Array

    #: The squared sound speed c_s².
    sound_speed_squared: FIELD_TYPE

    #: The density threshold ρ_res of Eq. 32, ρ* for a polytropic gas.
    density_threshold: FIELD_TYPE

    #: The potential of the gas, of the seeds (their masses spread with the
    #: TSC weights of their motion) and the external potential.
    potential: Union[FIELD_TYPE, NoneType] = None

    #: The six velocity differences δ_k of the converging-flow check, in
    #: units of c_s and positive where the flow converges, shape (6, ...).
    converging_velocity: Union[jax.Array, NoneType] = None

    #: |B|², or ``None`` without a magnetic field.
    magnetic_field_squared: Union[FIELD_TYPE, NoneType] = None


def _gas_quantities(
    primitive_state: STATE_TYPE,
    config: SimulationConfig,
    params: SimulationParams,
    registered_variables: RegisteredVariables,
) -> CellQuantities:
    """
    The cell quantities that accretion reads: ρ, v, c_s² and ρ_res.

    Args:
        primitive_state: The primitive state, on the (padded) grid or on a set
            of cells.
        config: The simulation configuration.
        params: The simulation parameters.
        registered_variables: The registered variables.

    Returns:
        The cell quantities, with the potential, the converging-flow
        velocities and |B|² left ``None``.
    """
    sound_speed_squared = _sound_speed_squared(
        primitive_state,
        config,
        params,
        registered_variables,
    )
    return CellQuantities(
        density=primitive_state[registered_variables.density_index],
        velocity=jnp.stack(
            [
                primitive_state[registered_variables.velocity_index.x],
                primitive_state[registered_variables.velocity_index.y],
                primitive_state[registered_variables.velocity_index.z],
            ],
            axis=-1,
        ),
        sound_speed_squared=sound_speed_squared,
        density_threshold=_density_threshold(sound_speed_squared, config, params),
    )


def _cell_quantities(
    primitive_state: STATE_TYPE,
    sink_particles: SinkParticles,
    config: SimulationConfig,
    params: SimulationParams,
    registered_variables: RegisteredVariables,
) -> CellQuantities:
    """
    The cell quantities of the creation checks, with the potential of the
    gas density plus the seeds' masses.

    Along each axis d, the converging-flow check compares the cell with its
    neighbours at ±1: δ = (v_d(0) − v_d(+1)) / c_s and (v_d(−1) − v_d(0)) / c_s,
    both ≥ 0 where neither neighbour moves away from the cell (Federrath et
    al. 2010, Section 2.2.3). It reads the velocity of the ghost cells, since
    these ±1 neighbours are what the hydro solver sees at the boundary.

    Args:
        primitive_state: The (padded) primitive state.
        sink_particles: The sink particles, whose masses enter the potential.
        config: The simulation configuration.
        params: The simulation parameters.
        registered_variables: The registered variables.

    Returns:
        The cell quantities.
    """
    cells = _gas_quantities(primitive_state, config, params, registered_variables)
    density = cells.density
    potential = _compute_total_potential(
        density + _sink_density(sink_particles, density.shape, config),
        config.grid_spacing,
        config,
        params,
        registered_variables,
        params.gravitational_constant,
    )

    sound_speed = jnp.sqrt(cells.sound_speed_squared)
    converging_velocity = []
    for axis in range(3):
        velocity_component = cells.velocity[..., axis]
        # _shift(field, -1, axis) holds the value of the neighbour at +1.
        velocity_at_plus_one = _shift(velocity_component, -1, axis)
        velocity_at_minus_one = _shift(velocity_component, 1, axis)
        converging_velocity.append(
            (velocity_component - velocity_at_plus_one) / sound_speed
        )
        converging_velocity.append(
            (velocity_at_minus_one - velocity_component) / sound_speed
        )

    magnetic_field_squared = None
    if config.mhd:
        magnetic_field_squared = _b_squared3D(primitive_state, registered_variables)

    return cells._replace(
        potential=potential,
        converging_velocity=jnp.stack(converging_velocity),
        magnetic_field_squared=magnetic_field_squared,
    )


# -------------------------------------------------------------
# ===================== ↑ Cell quantities ↑ ===================
# -------------------------------------------------------------

# -------------------------------------------------------------
# =================== ↓ Cells around a slot ↓ =================
# -------------------------------------------------------------


class SlotNeighbourhood(NamedTuple):
    """The cells around each of a set of positions: those within
    r_acc + √3/2 cells of the centre of its cell, which hold every cell within
    r_acc of it. Arrays have the shape (num_positions, num_offsets)."""

    #: A tuple of three integer index arrays into the padded field.
    cell_indices: tuple

    #: Whether each cell is a real cell; cells past a non-periodic edge are
    #: not, and every weight is 0 on them.
    is_real_cell: jax.Array

    #: The separation from the position to each cell centre, to the nearest
    #: periodic copy along periodic axes, with a trailing vector axis.
    separation: jax.Array

    #: The squared length of the separation.
    distance_squared: jax.Array

    #: The radial weight K of each cell.
    radial_weight: jax.Array

    #: The cell weight h of each cell.
    cell_weight: jax.Array


def _slot_neighbourhood(
    position: jax.Array,
    grid_shape: tuple,
    config: SimulationConfig,
) -> SlotNeighbourhood:
    """
    The cells around each position, with their separations and weights.

    Args:
        position: The positions, shape (num_positions, 3).
        grid_shape: The shape of a (padded) field.
        config: The simulation configuration.

    Returns:
        The neighbourhood of each position.
    """
    sink_particle_config = config.sink_particle_config
    grid_spacing = config.grid_spacing
    accretion_radius = sink_particle_config.accretion_radius_in_cells * grid_spacing
    spatial_width_in_cells = sink_particle_config.spatial_width_in_cells
    # A position lies at most √3/2 cells from the centre of its cell.
    offsets = _offsets_within(
        sink_particle_config.accretion_radius_in_cells + 0.5 * np.sqrt(3.0)
    )

    containing_cell = jnp.floor(position / grid_spacing).astype(jnp.int32)
    cell_indices, interior_index, is_real_cell = _interior_cell_indices(
        containing_cell[:, None, :] + offsets[None, :, :],
        grid_shape,
        config,
    )

    cell_centers = (interior_index + 0.5) * grid_spacing
    separation = _minimum_image(cell_centers - position[:, None, :], config)
    distance_squared = jnp.sum(separation**2, axis=-1)

    radial_weight = jnp.where(
        is_real_cell,
        _radial_weight(
            distance_squared,
            accretion_radius,
            spatial_width_in_cells * grid_spacing,
        ),
        0.0,
    )
    cell_weight = _cell_weights(
        position,
        offsets,
        is_real_cell,
        grid_spacing,
        spatial_width_in_cells,
    )

    return SlotNeighbourhood(
        cell_indices=cell_indices,
        is_real_cell=is_real_cell,
        separation=separation,
        distance_squared=distance_squared,
        radial_weight=radial_weight,
        cell_weight=cell_weight,
    )


def _separation_squared(
    position: jax.Array,
    other_position: jax.Array,
    config: SimulationConfig,
) -> jax.Array:
    """
    The squared distances between two sets of points, to the nearest
    periodic copy along periodic axes.

    Args:
        position: The first points, shape (num_positions, 3).
        other_position: The second points, shape (num_other_positions, 3).
        config: The simulation configuration.

    Returns:
        The squared distances, shape (num_positions, num_other_positions).
    """
    separation = _minimum_image(
        position[:, None, :] - other_position[None, :, :],
        config,
    )
    return jnp.sum(separation**2, axis=-1)


def _read_at_positions(
    values: jax.Array,
    neighbourhood: SlotNeighbourhood,
) -> jax.Array:
    """
    A cell quantity q read at each position with the cell weights, Σ h q. It
    falls smoothly to 0 as a position leaves the box through a non-periodic
    edge.

    Args:
        values: q in the cells of the neighbourhood, shape (num_positions,
            num_offsets).
        neighbourhood: The cells around each position.

    Returns:
        q at each position, shape (num_positions,).
    """
    return jnp.sum(neighbourhood.cell_weight * values, axis=-1)


# -------------------------------------------------------------
# =================== ↑ Cells around a slot ↑ =================
# -------------------------------------------------------------

# -------------------------------------------------------------
# =================== ↓ Checks at a position ↓ ================
# -------------------------------------------------------------


class SlotChecks(NamedTuple):
    """The quantities of the creation checks of a set of seeds, each of shape
    (num_positions,) unless stated otherwise."""

    #: ρ / ρ_res.
    density_ratio: jax.Array

    #: ρ_res.
    density_threshold: jax.Array

    #: The six converging-flow velocities δ_k, shape (num_positions, 6).
    converging_velocity: jax.Array

    #: (φ − min φ) / c_s², the height above the lowest potential of the
    #: control volume.
    potential_height: jax.Array

    #: |E_grav| / (2 E_th + E_mag).
    jeans_ratio: jax.Array

    #: |E_grav| / (E_th + E_kin + E_mag).
    bound_ratio: jax.Array

    #: The centre-of-mass velocity of the control volume, shape
    #: (num_positions, 3).
    center_of_mass_velocity: jax.Array


def _own_density(
    cell_coordinates: jax.Array,
    position: jax.Array,
    mass: jax.Array,
    grid_shape: tuple,
    config: SimulationConfig,
) -> jax.Array:
    """
    The density of each seed's own mass at a set of cells: its mass spread
    over its 27 TSC cells, as in the potential of ``_cell_quantities``.

    Args:
        cell_coordinates: The cells of each seed, counted from the first
            interior cell, shape (num_positions, num_cells, 3).
        position: The position of each seed, shape (num_positions, 3).
        mass: The mass of each seed, shape (num_positions,).
        grid_shape: The shape of a (padded) field.
        config: The simulation configuration.

    Returns:
        The density, shape (num_positions, num_cells).
    """
    _, interior_index, is_real_cell = _interior_cell_indices(
        cell_coordinates,
        grid_shape,
        config,
    )
    cell_centers = (interior_index + 0.5) * config.grid_spacing
    separation = _minimum_image(cell_centers - position[:, None, :], config)
    weight = jnp.prod(_tsc_kernel(separation / config.grid_spacing), axis=-1)
    return jnp.where(
        is_real_cell,
        mass[:, None] * weight / config.grid_spacing**3,
        0.0,
    )


def _slot_checks(
    home_cell: jax.Array,
    mass: jax.Array,
    position: jax.Array,
    velocity: jax.Array,
    cells: CellQuantities,
    config: SimulationConfig,
) -> SlotChecks:
    """
    The quantities of the creation checks of a set of seeds, each read at the
    home cell of the seed.

    The checks see the gas plus the seed's own mass and momentum, spread over
    its 27 TSC cells (``_own_density``): in a cell, the density ρ + ρ_own and
    the velocity (ρ v + ρ_own v_s) / (ρ + ρ_own), and the own mass has the
    sound speed of the cell. The gas a seed accretes therefore still counts
    for its own checks. The potential holds every seed already.

    The control volume holds this matter in every real cell within r_acc of
    the home cell. Its gravitational energy is measured from the soft maximum
    of the potential, at the temperature ω c_s² with c_s² of the home cell,
    and the potential height from the lowest potential of the volume.

    Args:
        home_cell: The home cell of each seed, counted from the first interior
            cell, shape (num_positions, 3).
        mass: The mass of each seed, shape (num_positions,); 0 reads the gas
            alone.
        position: The position of each seed, shape (num_positions, 3).
        velocity: The velocity of each seed, shape (num_positions, 3).
        cells: The cell quantities.
        config: The simulation configuration.

    Returns:
        The quantities of the checks.
    """
    sink_particle_config = config.sink_particle_config
    cell_volume = config.grid_spacing**3
    grid_shape = cells.density.shape

    def matter_in(cell_indices):
        """The density and the velocity of the gas plus the seed's own mass,
        in the cells ``cell_indices`` of each seed."""
        own_density = _own_density(
            jnp.stack(cell_indices, axis=-1) - config.num_ghost_cells,
            position,
            mass,
            grid_shape,
            config,
        )
        gas_velocity = cells.velocity[cell_indices]
        density = cells.density[cell_indices] + own_density
        own_share = _safe_divide(own_density, density)[..., None]
        return density, gas_velocity + own_share * (velocity[:, None, :] - gas_velocity)

    home_indices, _, _ = _interior_cell_indices(home_cell, grid_shape, config)
    density_threshold = cells.density_threshold[home_indices]
    sound_speed_squared = cells.sound_speed_squared[home_indices]

    # The home cell, then its neighbours at +1 and at −1 along each axis. The
    # indices wrap at the end of the array and read the ghost cells, as
    # ``_shift`` does in ``_cell_quantities``.
    axis_steps = np.eye(3, dtype=int)
    steps = np.concatenate([np.zeros((1, 3), dtype=int), axis_steps, -axis_steps])
    density_around_home, velocity_around_home = matter_in(
        tuple(
            (home_indices[axis][:, None] + steps[:, axis]) % grid_shape[axis]
            for axis in range(3)
        )
    )
    axes = np.arange(3)
    velocity_at_home = velocity_around_home[:, 0]
    velocity_at_plus_one = velocity_around_home[:, 1 + axes, axes]
    velocity_at_minus_one = velocity_around_home[:, 4 + axes, axes]
    converging_velocity = jnp.concatenate(
        [
            velocity_at_home - velocity_at_plus_one,
            velocity_at_minus_one - velocity_at_home,
        ],
        axis=-1,
    ) / jnp.sqrt(sound_speed_squared)[:, None]

    volume_offsets = _offsets_within(sink_particle_config.accretion_radius_in_cells)
    volume_indices, _, is_real_cell = _interior_cell_indices(
        home_cell[:, None, :] + volume_offsets,
        grid_shape,
        config,
    )
    density_in_volume, velocity_in_volume = matter_in(volume_indices)
    potential_in_volume = cells.potential[volume_indices]
    minimum_potential = jnp.min(
        jnp.where(is_real_cell, potential_in_volume, jnp.inf),
        axis=-1,
    )
    # An unused entry of the list of cells can have a volume without a real
    # cell.
    minimum_potential = jnp.where(jnp.isfinite(minimum_potential), minimum_potential, 0.0)
    counts = is_real_cell.astype(cells.density.dtype)
    maximum_potential = _soft_maximum(
        potential_in_volume,
        counts,
        sink_particle_config.check_width,
        sound_speed_squared,
    )

    magnetic_field_squared = None
    if cells.magnetic_field_squared is not None:
        magnetic_field_squared = cells.magnetic_field_squared[volume_indices]
    energies = _control_volume_energies(
        counts * density_in_volume * cell_volume,
        counts * cell_volume,
        velocity_in_volume,
        cells.sound_speed_squared[volume_indices],
        magnetic_field_squared,
        maximum_potential[:, None] - potential_in_volume,
    )

    return SlotChecks(
        density_ratio=density_around_home[:, 0] / density_threshold,
        density_threshold=density_threshold,
        converging_velocity=converging_velocity,
        potential_height=(cells.potential[home_indices] - minimum_potential)
        / sound_speed_squared,
        jeans_ratio=_safe_divide(
            energies.gravitational_energy_magnitude,
            2.0 * energies.thermal_energy + energies.magnetic_energy,
        ),
        bound_ratio=_safe_divide(
            energies.gravitational_energy_magnitude,
            energies.thermal_energy + energies.kinetic_energy + energies.magnetic_energy,
        ),
        center_of_mass_velocity=energies.center_of_mass_velocity,
    )


# -------------------------------------------------------------
# =================== ↑ Checks at a position ↑ ================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ===================== ↓ Creation weight ↓ ===================
# -------------------------------------------------------------


def _exclusion_factor(
    distance_squared: jax.Array,
    strength: jax.Array,
    counts: jax.Array,
    config: SimulationConfig,
) -> jax.Array:
    """
    Π [1 − s K(d − ℓ Δx)] over the seeds that count, with s the strength of
    each seed: 0 where a seed of strength 1 lies within r_acc, 1 where every
    seed that counts lies farther than r_acc + ℓ Δx. With the hold of each
    seed as strength this is f_prox (``_proximity_factor``), with the claims
    on the home cell as strengths and the distances from the home cell it is
    f_home.

    Args:
        distance_squared: The squared distance d² to each seed, shape
            (num_positions, num_slots).
        strength: The strength s of each seed, shape (num_slots,), or of
            each seed on each position, shape (num_positions, num_slots).
        counts: Whether each seed counts, shape (num_positions, num_slots).
        config: The simulation configuration.

    Returns:
        The factor, shape (num_positions,).
    """
    reach = _reach_weight(distance_squared, config)
    return jnp.prod(jnp.where(counts, 1.0 - strength * reach, 1.0), axis=-1)


def _proximity_factor(
    distance_squared: jax.Array,
    activation: jax.Array,
    own_weight: jax.Array,
    counts: jax.Array,
    config: SimulationConfig,
) -> jax.Array:
    """
    f_prox = Π [1 − S(a') K(d − ℓ Δx) (1 − step_ω(1 − a' / f))] over the
    seeds that count, with a' their activations, S(a') = 3a'² − 2a'³ and f the
    own weight of the seed it is computed for.

    A neighbour holds a seed back by S(a') when its activation is at least the
    seed's own weight, so one of activation 1 holds back every seed within
    r_acc fully. Below (1 − ω) times the own weight it does not hold the seed
    back: it merges into the seed once the seed is the more active.

    Args:
        distance_squared: The squared distance d² to each seed, shape
            (num_positions, num_slots).
        activation: The activation a' of each seed, shape (num_slots,).
        own_weight: The own weight f at each position, shape
            (num_positions,).
        counts: Whether each seed counts, shape (num_positions, num_slots).
        config: The simulation configuration.

    Returns:
        f_prox, shape (num_positions,).
    """
    hold = _smooth_step(activation, 1.0)[None, :] * (
        1.0
        - _smooth_step(
            1.0 - _safe_divide(activation[None, :], own_weight[:, None]),
            config.sink_particle_config.check_width,
        )
    )
    return _exclusion_factor(distance_squared, hold, counts, config)


def _own_weight(
    checks: SlotChecks,
    home: jax.Array,
    config: SimulationConfig,
) -> jax.Array:
    """
    The own weight f of a set of seeds, the product of every factor of the
    creation weight but f_prox (see the module docstring for the factors).

    Args:
        checks: The quantities of the checks of every seed.
        home: f_home of every seed.
        config: The simulation configuration.

    Returns:
        f, shape (num_positions,).
    """
    check_width = config.sink_particle_config.check_width
    density = _smooth_step(checks.density_ratio - 1.0, check_width)
    converging_flow = jnp.prod(
        1.0 - _smooth_step(-checks.converging_velocity, check_width),
        axis=-1,
    )
    potential_minimum = 1.0 - _smooth_step(checks.potential_height, check_width)
    jeans_instability = _smooth_step(checks.jeans_ratio - 1.0, check_width)
    bound_state = _smooth_step(checks.bound_ratio - 1.0, check_width)
    return (
        density
        * converging_flow
        * potential_minimum
        * jeans_instability
        * bound_state
        * home
    )


def _creation_weight(
    home_cell: jax.Array,
    mass: jax.Array,
    position: jax.Array,
    velocity: jax.Array,
    is_earlier_seed: jax.Array,
    can_hold_back: jax.Array,
    sink_particles: SinkParticles,
    cells: CellQuantities,
    config: SimulationConfig,
) -> tuple[jax.Array, SlotChecks]:
    """
    The creation weight w = f f_prox of a set of seeds, with f their own
    weight (``_own_weight``).

    Args:
        home_cell: The home cell of each seed, counted from the first interior
            cell, shape (num_positions, 3).
        mass: The mass of each seed, shape (num_positions,).
        position: The position of each seed, shape (num_positions, 3).
        velocity: The velocity of each seed, shape (num_positions, 3).
        is_earlier_seed: Whether each stored seed activated before the seed in
            its home cell, for f_home, shape (num_positions, num_slots).
        can_hold_back: Whether each stored seed counts in f_prox, broadcast to
            (num_positions, num_slots).
        sink_particles: The stored seeds.
        cells: The cell quantities.
        config: The simulation configuration.

    Returns:
        ``(weight, checks)``: w, shape (num_positions,), and the quantities of
        the checks.
    """
    checks = _slot_checks(home_cell, mass, position, velocity, cells, config)
    home = _exclusion_factor(
        _separation_squared(
            (home_cell + 0.5) * config.grid_spacing,
            sink_particles.position,
            config,
        ),
        sink_particles.home_claim,
        is_earlier_seed,
        config,
    )
    own_weight = _own_weight(checks, home, config)
    proximity = _proximity_factor(
        _separation_squared(position, sink_particles.position, config),
        sink_particles.activation,
        own_weight,
        can_hold_back,
        config,
    )
    return own_weight * proximity, checks


def _raised_activation(
    activation: jax.Array,
    weight: jax.Array,
    density_threshold: jax.Array,
    time_step: jax.Array,
    config: SimulationConfig,
    params: SimulationParams,
) -> jax.Array:
    """
    The activation after one step, a + min(max(w − a, 0), Δt / τ), with τ the
    activation time (``_step_over_activation_time``); max(a, w) for τ = 0.

    Args:
        activation: The activation a before the step.
        weight: The creation weight w.
        density_threshold: ρ_res at each seed.
        time_step: The time step Δt.
        config: The simulation configuration.
        params: The simulation parameters.

    Returns:
        The new activation, with the shape of ``activation``.
    """
    if config.sink_particle_config.activation_time == 0.0:
        return jnp.maximum(activation, weight)
    largest_rise = _step_over_activation_time(density_threshold, time_step, config, params)
    return activation + jnp.minimum(jnp.maximum(weight - activation, 0.0), largest_rise)


def _step_over_activation_time(
    density_threshold: jax.Array,
    time_step: jax.Array,
    config: SimulationConfig,
    params: SimulationParams,
) -> jax.Array:
    """
    Δt / τ, with τ = ``activation_time`` × t_ff > 0 and t_ff = (3π / (32 G ρ_res))^½
    the free-fall time at the density threshold.

    Args:
        density_threshold: ρ_res at each seed.
        time_step: The time step Δt.
        config: The simulation configuration.
        params: The simulation parameters.

    Returns:
        Δt / τ, with the shape of ``density_threshold``.
    """
    # 1 / t_ff = (32 G ρ_res / (3π))^½, 0 where ρ_res = 0, with a finite
    # derivative there.
    inverse_free_fall_time = zero_safe_sqrt(
        32.0 * params.gravitational_constant * density_threshold / (3.0 * jnp.pi)
    )
    return time_step * inverse_free_fall_time / config.sink_particle_config.activation_time


# -------------------------------------------------------------
# ===================== ↑ Creation weight ↑ ===================
# -------------------------------------------------------------

# -------------------------------------------------------------
# =============== ↓ Potential minimum on the grid ↓ ===========
# -------------------------------------------------------------

#: How much looser the grid-wide potential-minimum check of the cell
#: selection is than f_φ > 0, which holds for a potential height h < ω (h ≤ 0
#: at ω = 0), as a share of |φ| / c_s². The grid and ``_slot_checks`` take
#: the same minimum, but their heights can differ by rounding. A listed
#: cell with h ≥ ω has f_φ = 0 and so w = 0.
POTENTIAL_HEIGHT_SLACK_IN_POTENTIALS = 1e-4


def _fill_potential_ghost_cells(
    gravitational_potential: FIELD_TYPE,
    config: SimulationConfig,
) -> FIELD_TYPE:
    """
    Overwrite the ghost cells of the potential for the potential-minimum check,
    so that a control volume only compares real cells.

    Along a periodic axis the ghost cells get periodic copies of the interior
    potential. Along a non-periodic axis they get +∞, which marks them as
    cells past the edge; this includes the ghost cells that also lie beyond a
    periodic axis.

    Args:
        gravitational_potential: The (padded) gravitational potential.
        config: The simulation configuration.

    Returns:
        The potential with its ghost cells overwritten.
    """
    if config.boundary_handling != GHOST_CELLS:
        return gravitational_potential

    num_ghost_cells = config.num_ghost_cells
    num_axes = gravitational_potential.ndim
    is_periodic, _ = _periodic_box(config)
    for axis in range(num_axes):
        if is_periodic[axis]:
            gravitational_potential = _periodic_boundaries(
                gravitational_potential,
                num_ghost_cells,
                axis=axis,
            )
        else:
            left_ghost_cells = _axis_slice(axis, 0, num_ghost_cells, num_axes)
            right_ghost_cells = _axis_slice(axis, -num_ghost_cells, None, num_axes)
            gravitational_potential = (
                gravitational_potential.at[left_ghost_cells]
                .set(jnp.inf)
                .at[right_ghost_cells]
                .set(jnp.inf)
            )
    return gravitational_potential


def _potential_height_on_grid(
    potential: FIELD_TYPE,
    sound_speed_squared: FIELD_TYPE,
    config: SimulationConfig,
) -> FIELD_TYPE:
    """
    (φ − min φ) / c_s² in every cell, with the minimum over the cells within
    r_acc of it: the potential height of ``_slot_checks``.

    Cells past a non-periodic edge are left out. The values are meaningful in
    interior cells only.

    Args:
        potential: The (padded) potential.
        sound_speed_squared: The (padded) c_s².
        config: The simulation configuration.

    Returns:
        The potential height, with the shape of the potential.
    """
    filled_potential = _fill_potential_ghost_cells(potential, config)

    def at_offset(offset):
        """The filled potential of the cell at ``offset`` from each cell."""
        shifted = filled_potential
        for axis in range(3):
            if offset[axis] != 0:
                # Shifting by −offset brings the value at cell + offset.
                shifted = _shift(shifted, -int(offset[axis]), axis)
        return shifted

    minimum = filled_potential
    for offset in _offsets_within(config.sink_particle_config.accretion_radius_in_cells):
        minimum = jnp.minimum(minimum, at_offset(offset))
    return _safe_divide(potential - minimum, sound_speed_squared)


def _may_pass_potential_minimum(
    cells: CellQuantities,
    config: SimulationConfig,
) -> FIELD_TYPE:
    """
    Boolean mask of the cells whose inactive seed can have f_φ > 0, from the
    potential height on the grid, with the slack of
    ``POTENTIAL_HEIGHT_SLACK_IN_POTENTIALS``.

    Args:
        cells: The cell quantities.
        config: The simulation configuration.

    Returns:
        The mask, with the shape of the potential; meaningful in interior
        cells only.
    """
    check_width = config.sink_particle_config.check_width
    potential_height = _potential_height_on_grid(
        cells.potential,
        cells.sound_speed_squared,
        config,
    )
    slack = POTENTIAL_HEIGHT_SLACK_IN_POTENTIALS * _safe_divide(
        jnp.abs(cells.potential),
        cells.sound_speed_squared,
    )
    return potential_height <= check_width + slack


# -------------------------------------------------------------
# =============== ↑ Potential minimum on the grid ↑ ===========
# -------------------------------------------------------------

# -------------------------------------------------------------
# ================ ↓ Cells of the inactive seeds ↓ ============
# -------------------------------------------------------------


def _cells_without_weight(
    sink_particles: SinkParticles,
    grid_shape: tuple,
    config: SimulationConfig,
) -> FIELD_TYPE:
    """
    Boolean mask of the cells whose inactive seed has f_prox = 0 or
    f_home = 0: the cells within r_acc of a seed of activation 1, and the
    home cells of the seeds with their whole claim on it that lie within
    r_acc of it.

    Args:
        sink_particles: The sink particles.
        grid_shape: The shape of a (padded) field.
        config: The simulation configuration.

    Returns:
        The mask, with shape ``grid_shape``.
    """
    is_full_sink = sink_particles.activation >= 1.0

    neighbourhood = _slot_neighbourhood(sink_particles.position, grid_shape, config)
    near_full_sink = (
        is_full_sink[:, None]
        & neighbourhood.is_real_cell
        & (_reach_weight(neighbourhood.distance_squared, config) >= 1.0)
    )
    mask = jnp.zeros(grid_shape, dtype=bool).at[neighbourhood.cell_indices].max(
        near_full_sink
    )

    home_indices, home_interior_index, home_is_real_cell = _interior_cell_indices(
        sink_particles.home_cell,
        grid_shape,
        config,
    )
    home_centers = (home_interior_index + 0.5) * config.grid_spacing
    distance_squared_from_home = jnp.sum(
        _minimum_image(home_centers - sink_particles.position, config) ** 2,
        axis=-1,
    )
    near_home = (
        (sink_particles.home_claim >= 1.0)
        & home_is_real_cell
        & (_reach_weight(distance_squared_from_home, config) >= 1.0)
    )
    return mask.at[home_indices].max(near_home)


# -------------------------------------------------------------
# ================ ↑ Cells of the inactive seeds ↑ ============
# -------------------------------------------------------------


@partial(jax.jit, static_argnames=["config", "registered_variables"])
def _form_sink_particles(
    primitive_state: STATE_TYPE,
    sink_particles: SinkParticles,
    config: SimulationConfig,
    params: SimulationParams,
    registered_variables: RegisteredVariables,
    time_step: jax.Array,
) -> SinkParticles:
    """
    Raise the activation of every active seed towards its creation weight,
    store the inactive seeds whose weight is above 0 in free slots, and merge
    every seed into the more active seeds within its reach.

    An inactive seed sits at the centre of its cell with no mass. When its
    weight is above 0 it takes the next free slot, with its cell as home cell
    and its whole claim on that cell, a generation one above the highest of
    the active seeds of that home cell (0 if there are none), and the
    centre-of-mass velocity of its control volume (Eq. 12). It gets its mass
    from the merging and from the accretion step that follows.

    Args:
        primitive_state: The (padded) primitive state after the hydro update.
        sink_particles: The current sink particles.
        config: The simulation configuration.
        params: The simulation parameters.
        registered_variables: The registered variables.
        time_step: The time step Δt.

    Returns:
        The sink particles with the new activations, the new seeds and the
        merged seeds.
    """
    sink_particle_config = config.sink_particle_config
    max_num_sinks = sink_particle_config.max_num_sinks
    max_num_candidates = sink_particle_config.max_num_candidates
    check_width = sink_particle_config.check_width
    grid_spacing = config.grid_spacing

    cells = _cell_quantities(
        primitive_state,
        sink_particles,
        config,
        params,
        registered_variables,
    )
    grid_shape = cells.density.shape
    activation = sink_particles.activation
    is_active = activation > 0.0

    # -------------------------------------------------------------
    # ============== ↓ Weights of the active seeds ↓ ==============
    # -------------------------------------------------------------

    home_cell = sink_particles.home_cell
    generation = sink_particles.generation
    slot_weight, slot_checks = _creation_weight(
        home_cell,
        sink_particles.mass,
        sink_particles.position,
        sink_particles.velocity,
        is_active[None, :]
        & jnp.all(home_cell[None, :, :] == home_cell[:, None, :], axis=-1)
        & (generation[None, :] < generation[:, None]),
        is_active[None, :] & ~jnp.eye(max_num_sinks, dtype=bool),
        sink_particles,
        cells,
        config,
    )
    new_activation = jnp.where(
        is_active,
        _raised_activation(
            activation,
            slot_weight,
            slot_checks.density_threshold,
            time_step,
            config,
            params,
        ),
        0.0,
    )

    # -------------------------------------------------------------
    # ============== ↑ Weights of the active seeds ↑ ==============
    # -------------------------------------------------------------

    # -------------------------------------------------------------
    # ========= ↓ Stage 1: cells where w can be above 0 ↓ =========
    # -------------------------------------------------------------

    # The listing only decides where weights are computed, and every cell left
    # out has w = 0, so it carries no derivative.
    grid_cells = jax.lax.stop_gradient(cells)
    candidate_mask = (
        _interior_mask(grid_cells.density, config)
        & (grid_cells.density > grid_cells.density_threshold)
        & jnp.all(grid_cells.converging_velocity >= -check_width, axis=0)
        & _may_pass_potential_minimum(grid_cells, config)
        & ~_cells_without_weight(
            jax.lax.stop_gradient(sink_particles),
            grid_shape,
            config,
        )
    )

    # JIT needs fixed array sizes, so the cells are collected into a list of
    # fixed length; unused entries are marked as invalid.
    candidate_indices, num_candidates_found = _collect_candidates(
        candidate_mask,
        max_num_candidates,
    )
    candidate_is_valid = jnp.arange(max_num_candidates) < num_candidates_found

    # -------------------------------------------------------------
    # ========= ↑ Stage 1: cells where w can be above 0 ↑ =========
    # -------------------------------------------------------------

    # -------------------------------------------------------------
    # ========== ↓ Stage 2: weights of the listed seeds ↓ =========
    # -------------------------------------------------------------

    # The inactive seed of each listed cell sits at the cell centre. Unused
    # entries of the list point at the corner of the padded grid; their
    # weight is set to 0.
    candidate_cell = candidate_indices - config.num_ghost_cells
    candidate_positions = (candidate_cell + 0.5) * grid_spacing
    # Every active seed of a listed cell activated before its inactive seed.
    is_seed_of_cell = is_active[None, :] & jnp.all(
        home_cell[None, :, :] == candidate_cell[:, None, :],
        axis=-1,
    )
    candidate_weight, candidate_checks = _creation_weight(
        candidate_cell,
        jnp.zeros(max_num_candidates, dtype=candidate_positions.dtype),
        candidate_positions,
        jnp.zeros_like(candidate_positions),
        is_seed_of_cell,
        is_active[None, :],
        sink_particles,
        cells,
        config,
    )
    candidate_weight = jnp.where(candidate_is_valid, candidate_weight, 0.0)
    candidate_activation = _raised_activation(
        jnp.zeros_like(candidate_weight),
        candidate_weight,
        candidate_checks.density_threshold,
        time_step,
        config,
        params,
    )
    is_new_seed = candidate_activation > 0.0

    # -------------------------------------------------------------
    # ========== ↑ Stage 2: weights of the listed seeds ↑ =========
    # -------------------------------------------------------------

    # -------------------------------------------------------------
    # ================= ↓ Storing new seeds ↓ =====================
    # -------------------------------------------------------------

    # Without an earlier seed in the cell the maximum is −1, so the generation
    # is 0.
    highest_generation = jnp.max(
        jnp.where(is_seed_of_cell, generation[None, :], -1),
        axis=-1,
    )
    new_seeds = SinkParticles(
        mass=jnp.zeros_like(candidate_activation),
        position=candidate_positions,
        velocity=candidate_checks.center_of_mass_velocity,
        activation=candidate_activation,
        home_cell=candidate_cell,
        generation=highest_generation + 1,
        home_claim=jnp.ones_like(candidate_activation),
    )

    # Each new seed gets the next free slot; the other entries get the
    # out-of-range slot max_num_sinks. With mode="drop", writes to an
    # out-of-range slot are discarded, which also discards new seeds once
    # every slot is taken.
    free_slots = jnp.nonzero(~is_active, size=max_num_sinks, fill_value=max_num_sinks)[0]
    new_seed_rank = jnp.cumsum(is_new_seed) - 1
    slot = jnp.where(
        is_new_seed & (new_seed_rank < max_num_sinks),
        free_slots[jnp.clip(new_seed_rank, 0, max_num_sinks - 1)],
        max_num_sinks,
    )
    sink_particles = jax.tree.map(
        lambda stored, new: stored.at[slot].set(new.astype(stored.dtype), mode="drop"),
        sink_particles._replace(activation=new_activation),
        new_seeds,
    )
    num_new_seeds = jnp.sum(is_new_seed)
    num_free_slots = jnp.sum(~is_active)

    # Cells beyond max_num_candidates are only skipped for this step, a
    # jump in their weights from w to 0, so a warning is printed. A new seed
    # without a free slot would be lost, leaving its gas to collapse without
    # one, so the run stops with an error instead (a host callback that
    # raises aborts the jitted computation).
    jax.lax.cond(
        num_candidates_found > max_num_candidates,
        lambda: jax.debug.print(
            "WARNING: {} cells may form sink particles, only the first {} are "
            "checked this step (increase max_num_candidates).",
            num_candidates_found,
            max_num_candidates,
        ),
        lambda: None,
    )
    jax.lax.cond(
        num_new_seeds > num_free_slots,
        lambda: jax.debug.callback(
            _raise_sink_slots_full,
            num_new_seeds - num_free_slots,
            max_num_sinks,
        ),
        lambda: None,
    )

    # -------------------------------------------------------------
    # ================= ↑ Storing new seeds ↑ =====================
    # -------------------------------------------------------------

    neighbourhood = _slot_neighbourhood(sink_particles.position, grid_shape, config)
    seed_density_threshold = _read_at_positions(
        cells.density_threshold[neighbourhood.cell_indices],
        neighbourhood,
    )
    step_over_activation_time = None
    if config.sink_particle_config.activation_time > 0.0:
        step_over_activation_time = _step_over_activation_time(
            seed_density_threshold,
            time_step,
            config,
            params,
        )
    return _merge_seeds(
        sink_particles,
        seed_density_threshold,
        step_over_activation_time,
        config,
    )
