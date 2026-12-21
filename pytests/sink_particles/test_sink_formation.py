"""
Sink particle formation pytest (fast).

Checks the sink particle creation of Federrath et al. (2010), Section 2.2:
the creation checks (converging flow, potential minimum, Jeans instability
with and without a magnetic field, bound state, proximity to existing
sinks), one sink from a clump centred between cells, the limit on the number
of sink slots, the wrapping of a new sink's position into a periodic box, the
control volume at an open boundary, and the density threshold of a polytropic
gas. The tests run at the hard limit of the smooth checks (``HARD_LIMIT``),
except those of the potential-minimum check, which also run with the default
widths, and the one of the control volume at cell centres, which holds every
cell within r_acc at the default widths too.
"""

# ==== GPU selection ====
from autocvd import autocvd
autocvd(num_gpus=1)
# ruff: noqa: E402
# =======================

# testing
import pytest

# numerics
import numpy as np

# jax
import jax.numpy as jnp

# astronomix containers
from astronomix.option_classes.simulation_config import BoundarySettings

# astronomix functions
from astronomix._modules._sink_particles._sink_particle_formation import (
    _cell_quantities,
    _form_sink_particles,
    _may_pass_potential_minimum,
    _slot_checks,
)
from astronomix._modules._sink_particles._sink_particle_helpers import (
    _density_threshold,
    _empty_sink_particles,
    _interior_mask,
    _offsets_within,
    _sound_speed_squared,
)
from astronomix._modules._sink_particles._sink_particle_smoothing import _smooth_step
from astronomix.time_stepping.time_integration import _prepare_padded_state

# sink particle test helpers
from _sink_helpers import (
    CELL_SIZE,
    CLUMP_CENTER,
    HARD_LIMIT,
    LONG_TIME_STEP,
    NUM_CELLS,
    POLYTROPIC_CONSTANT,
    POLYTROPIC_EXPONENT,
    SETTINGS,
    _form_sinks_once,
    _num_sinks,
    _one_sink_at,
    _polytropic_setup,
    _setup,
    _with_linear_velocity,
)


def test_position_wrapping():
    """A sink whose centre of mass falls past a periodic boundary is stored
    inside the box."""
    # A clump centred on the second cell along x (index 1), and an external
    # potential well in the last cell along x (index 31), two cells away across
    # the x = 0 boundary. The well makes the last cell the potential minimum,
    # so the sink forms from it, while most of the gas in its control volume
    # lies past the edge: the centre of mass comes out at x ≈ 1.011.
    boundary_settings = SETTINGS._replace(
        peak_overdensity=400.0,
        overdensity_center=(1.5 * CELL_SIZE, CLUMP_CENTER, CLUMP_CENTER),
    )
    state, config, params, registered_variables = _setup(settings=boundary_settings, **HARD_LIMIT)
    config = config._replace(
        gravity_config=config.gravity_config._replace(external_potential=True)
    )
    well_index = (NUM_CELLS - 1, NUM_CELLS // 2, NUM_CELLS // 2)
    params = params._replace(
        gravitational_potential=jnp.zeros((NUM_CELLS,) * 3).at[well_index].set(-10.0)
    )

    sink_particles = _form_sinks_once(state, config, params, registered_variables)

    # The stored x lies within the first cell: past the edge, wrapped back.
    assert _num_sinks(sink_particles) == 1
    assert 0.0 <= sink_particles.position[0, 0] < CELL_SIZE


def test_proximity():
    """No sink forms within r_acc of an existing sink (Section 2.2.7), with
    distances taken across periodic boundaries."""
    state, config, params, registered_variables = _setup(**HARD_LIMIT)
    dtype = state.primitive_state.dtype
    box_length = SETTINGS.box_length

    # The sink created by the first call blocks a second call on the same
    # state.
    sink_particles = _form_sinks_once(state, config, params, registered_variables)
    assert _num_sinks(sink_particles) == 1
    sink_particles = _form_sinks_once(
        state, config, params, registered_variables, sink_particles
    )
    assert _num_sinks(sink_particles) == 1

    # A sink far from the clump does not block formation.
    far_sink = _one_sink_at((0.1, 0.1, 0.1), config, dtype)
    sink_particles = _form_sinks_once(
        state, config, params, registered_variables, far_sink
    )
    assert _num_sinks(sink_particles) == 2

    # A sink one box length away from the clump centre is its own periodic
    # copy, so it blocks formation.
    periodic_copy_sink = _one_sink_at(
        (CLUMP_CENTER + box_length, CLUMP_CENTER, CLUMP_CENTER),
        config,
        dtype,
    )
    sink_particles = _form_sinks_once(
        state, config, params, registered_variables, periodic_copy_sink
    )
    assert _num_sinks(sink_particles) == 1

    # A clump centred on the first cell along x, next to the x = 0 boundary.
    # An existing sink in the last cell along x is one cell away across the
    # boundary, so it blocks formation.
    boundary_settings = SETTINGS._replace(
        overdensity_center=(0.5 * CELL_SIZE, CLUMP_CENTER, CLUMP_CENTER),
    )
    state, config, params, registered_variables = _setup(settings=boundary_settings, **HARD_LIMIT)
    sink_particles = _form_sinks_once(state, config, params, registered_variables)
    assert _num_sinks(sink_particles) == 1
    across_boundary_sink = _one_sink_at(
        (box_length - 0.5 * CELL_SIZE, CLUMP_CENTER, CLUMP_CENTER),
        config,
        dtype,
    )
    sink_particles = _form_sinks_once(
        state, config, params, registered_variables, across_boundary_sink
    )
    assert _num_sinks(sink_particles) == 1


@pytest.mark.parametrize(
    "velocity_gradient, expected_num_sinks",
    [
        # Contracting along every axis: a sink forms.
        ((-1.0, -1.0, -1.0), 1),
        # Expanding along every axis: no sink.
        ((1.0, 1.0, 1.0), 0),
        # Contracting along y and z but expanding along x. The divergence is
        # negative, but the flow must converge along each axis: no sink.
        ((1.0, -2.0, -2.0), 0),
    ],
    ids=["contracting", "expanding", "expanding_along_x_only"],
)
def test_converging_flow(velocity_gradient, expected_num_sinks):
    """Sinks only form where the flow converges along every axis (Section
    2.2.3)."""
    state, config, params, registered_variables = _setup(**HARD_LIMIT)
    state = _with_linear_velocity(state, registered_variables, velocity_gradient)

    sink_particles = _form_sinks_once(state, config, params, registered_variables)

    assert _num_sinks(sink_particles) == expected_num_sinks


def test_potential_minimum():
    """A sink forms only where the potential is lowest in the control volume
    (Section 2.2.4), which need not be the densest cell."""
    state, config, params, registered_variables = _setup(**HARD_LIMIT)

    # Add a narrow density spike in a single cell, 2 cells from the clump
    # centre along x (within r_acc). The spike cell becomes the densest cell
    # (ρ ≈ 484 against ≈ 401 at the centre), but it holds too little mass to
    # move the potential minimum away from the clump centre. The pressure is
    # raised with the density, keeping c_s² = 1.
    spike_index = (NUM_CELLS // 2 + 2, NUM_CELLS // 2, NUM_CELLS // 2)
    density_index = registered_variables.density_index
    pressure_index = registered_variables.pressure_index
    primitive_state = state.primitive_state
    primitive_state = primitive_state.at[(density_index, *spike_index)].add(300.0)
    primitive_state = primitive_state.at[(pressure_index, *spike_index)].set(
        primitive_state[(density_index, *spike_index)]
        * SETTINGS.sound_speed_squared
        / SETTINGS.gamma
    )
    state = state._replace(primitive_state=primitive_state)
    density = primitive_state[density_index]
    assert density[spike_index] == jnp.max(density)

    sink_particles = _form_sinks_once(state, config, params, registered_variables)

    # A single sink, formed from the centre cell: its centre of mass is pulled
    # slightly toward the spike, but stays within half a cell of the centre.
    assert _num_sinks(sink_particles) == 1
    assert jnp.all(jnp.abs(sink_particles.position[0] - CLUMP_CENTER) < 0.5 * CELL_SIZE)


def test_one_sink_per_control_volume():
    """A clump centred between several cells forms one sink: two cells within
    r_acc of each other both pass the potential-minimum check only at exactly
    equal potentials (Section 2.2.4)."""
    # The clump is centred 0.05 cells from the corner shared by the 8 cells
    # around cell (16, 16, 16), toward the centre of that cell, so that it is
    # the potential minimum of all 8; exactly on the corner, the 8 potentials
    # would differ only by rounding.
    corner = CLUMP_CENTER - 0.5 * CELL_SIZE
    clump_center = corner + 0.05 * CELL_SIZE
    settings = SETTINGS._replace(
        overdensity_center=(clump_center, clump_center, clump_center)
    )
    state, config, params, registered_variables = _setup(settings, **HARD_LIMIT)

    sink_particles = _form_sinks_once(state, config, params, registered_variables)

    # A single sink, which accretes the gas around the corner: its centre of
    # mass stays within one cell of the corner.
    assert _num_sinks(sink_particles) == 1
    assert jnp.all(jnp.abs(sink_particles.position[0] - corner) < CELL_SIZE)


@pytest.mark.parametrize(
    "peak_overdensity, sound_speed_squared, expected_num_sinks",
    [
        # Cold and dense enough: |E_grav| ≈ 1.26 × 2 E_th, a sink forms.
        (400.0, 1.0, 1),
        # Above the density threshold, but not Jeans unstable:
        # |E_grav| ≈ 0.63 × 2 E_th.
        (200.0, 1.0, 0),
        # Hot: doubling c_s² doubles E_th (|E_grav| ≈ 0.63 × 2 E_th). The
        # threshold doubles too (ρ_res ≈ 257), but the centre (ρ ≈ 401) stays
        # above it, so only the Jeans check fails.
        (400.0, 2.0, 0),
    ],
    ids=["jeans_unstable", "not_dense_enough", "too_hot"],
)
def test_jeans_instability(peak_overdensity, sound_speed_squared, expected_num_sinks):
    """A sink forms only if the gas in the control volume is Jeans unstable,
    |E_grav| > 2 E_th + E_mag (Section 2.2.5)."""
    settings = SETTINGS._replace(
        peak_overdensity=peak_overdensity,
        sound_speed_squared=sound_speed_squared,
    )
    state, config, params, registered_variables = _setup(settings=settings, **HARD_LIMIT)

    sink_particles = _form_sinks_once(state, config, params, registered_variables)

    assert _num_sinks(sink_particles) == expected_num_sinks


def _with_rotation(state, registered_variables, angular_velocity):
    """Set the gas velocity to a solid-body rotation with ``angular_velocity``
    about the z axis through the clump centre.

    Along each axis, the velocity component along that axis does not change,
    so the converging-flow check still passes; the centre-of-mass velocity is
    zero by symmetry, so all the motion counts as kinetic energy.
    """
    cell_centers = (jnp.arange(NUM_CELLS) + 0.5) * CELL_SIZE
    x, y, _ = jnp.meshgrid(cell_centers, cell_centers, cell_centers, indexing="ij")
    velocity_index = registered_variables.velocity_index
    primitive_state = state.primitive_state
    primitive_state = primitive_state.at[velocity_index.x].set(
        -angular_velocity * (y - CLUMP_CENTER)
    )
    primitive_state = primitive_state.at[velocity_index.y].set(
        angular_velocity * (x - CLUMP_CENTER)
    )
    primitive_state = primitive_state.at[velocity_index.z].set(0.0)
    return state._replace(primitive_state=primitive_state)


@pytest.mark.parametrize(
    "angular_velocity, expected_num_sinks",
    [
        # At rest, |E_grav| − E_th ≈ 1.52 E_th, and the rotation becomes
        # unbound at Ω ≈ 25.5 (where E_kin reaches |E_grav| − E_th).
        # About half of that: bound, a sink forms.
        (12.5, 1),
        # About twice that: unbound, no sink.
        (50.0, 0),
    ],
    ids=["slow_rotation_bound", "fast_rotation_unbound"],
)
def test_bound_state(angular_velocity, expected_num_sinks):
    """A sink forms only if the gas in the control volume is bound,
    E_grav + E_th + E_kin + E_mag < 0 (Section 2.2.6)."""
    state, config, params, registered_variables = _setup(**HARD_LIMIT)
    state = _with_rotation(state, registered_variables, angular_velocity)

    sink_particles = _form_sinks_once(state, config, params, registered_variables)

    assert _num_sinks(sink_particles) == expected_num_sinks


@pytest.mark.parametrize(
    "magnetic_field, expected_num_sinks",
    [
        # The control volume stops being Jeans unstable between B = 9 and
        # B = 10, and E_mag grows as B².
        # About 1% of the threshold magnetic energy: a sink forms.
        (1.0, 1),
        # About 10 times the threshold magnetic energy: no sink.
        (30.0, 0),
    ],
    ids=["weak_field", "strong_field"],
)
def test_magnetic_energy(magnetic_field, expected_num_sinks):
    """The magnetic energy E_mag = ½ Σ |B|² ΔV of the control volume counts
    against sink formation in the Jeans check, |E_grav| > 2 E_th + E_mag
    (Section 2.2.5)."""
    state, config, params, registered_variables = _setup(
        settings=SETTINGS._replace(magnetic_field_z=magnetic_field),
        mhd=True,
        **HARD_LIMIT,
    )

    sink_particles = _form_sinks_once(state, config, params, registered_variables)

    assert _num_sinks(sink_particles) == expected_num_sinks


def test_control_volume_at_open_boundary():
    """At an open boundary the control volume holds interior cells only, so
    the starting velocity of a new sink is the mass-weighted mean over them.
    """
    # A clump on the first cell along x, in a flow contracting along x. The
    # Poisson solve leaves out the ghost cells, so the potential minimum, and
    # with it the sink, lies one cell inside the box, where the control volume
    # still reaches 2 cells past the boundary. The ghost cells copy the
    # velocity of the first cell, which differs from the mean over the
    # interior cells: counting them gives 0.478 instead of 0.473.
    settings = SETTINGS._replace(
        boundary_settings=BoundarySettings(),
        overdensity_center=(0.5 * CELL_SIZE, CLUMP_CENTER, CLUMP_CENTER),
    )
    state, config, params, registered_variables = _setup(settings=settings, **HARD_LIMIT)
    state = _with_linear_velocity(state, registered_variables, (-1.0, 0.0, 0.0))
    primitive_state = _prepare_padded_state(
        state.primitive_state,
        config,
        params,
        registered_variables,
    )

    # Formation alone, since accretion changes the velocity of the sink.
    sink_particles = _form_sink_particles(
        primitive_state,
        _empty_sink_particles(config, primitive_state.dtype),
        config,
        params,
        registered_variables,
        LONG_TIME_STEP,
    )

    assert _num_sinks(sink_particles) == 1, (
        f"the clump formed {_num_sinks(sink_particles)} sinks instead of 1"
    )
    sink_cell_x = int(sink_particles.position[0, 0] / CELL_SIZE)
    offsets = _offsets_within(config.sink_particle_config.accretion_radius_in_cells)
    assert sink_cell_x + int(offsets[:, 0].min()) < 0, (
        "the control volume of the sink does not reach past the boundary"
    )
    interior_offsets = offsets[sink_cell_x + offsets[:, 0] >= 0]
    cells = tuple((interior_offsets + (sink_cell_x, NUM_CELLS // 2, NUM_CELLS // 2)).T)
    density = state.primitive_state[registered_variables.density_index][cells]
    velocity_x = state.primitive_state[registered_variables.velocity_index.x][cells]
    expected_velocity_x = jnp.sum(density * velocity_x) / jnp.sum(density)

    assert jnp.allclose(sink_particles.velocity[0, 0], expected_velocity_x)


@pytest.mark.parametrize(
    "widths",
    [pytest.param(HARD_LIMIT, id="hard_limit"), pytest.param({}, id="default_widths")],
)
def test_potential_minimum_selection_lists_every_seed_with_weight(widths):
    """The potential-minimum check on the whole grid, which narrows the list
    of cells that may form sinks, keeps every cell whose seed has f_φ > 0 in
    ``_slot_checks``, so that the list changes no weight; and of the 57 clump
    cells above the density threshold it keeps only the centre.

    Args:
        widths: The widths of the smooth checks.
    """
    state, config, params, registered_variables = _setup(**widths)
    primitive_state = _prepare_padded_state(
        state.primitive_state,
        config,
        params,
        registered_variables,
    )
    cells = _cell_quantities(
        primitive_state,
        _empty_sink_particles(config, primitive_state.dtype),
        config,
        params,
        registered_variables,
    )
    interior_cells = np.argwhere(np.asarray(_interior_mask(cells.density, config)))
    cell_centers = jnp.asarray(
        (interior_cells - config.num_ghost_cells + 0.5) * config.grid_spacing,
        dtype=primitive_state.dtype,
    )
    checks = _slot_checks(
        jnp.asarray(interior_cells - config.num_ghost_cells),
        jnp.zeros(cell_centers.shape[0], dtype=primitive_state.dtype),
        cell_centers,
        jnp.zeros_like(cell_centers),
        cells,
        config,
    )
    potential_minimum_factor = np.asarray(
        1.0 - _smooth_step(checks.potential_height, config.sink_particle_config.check_width)
    )
    index = tuple(interior_cells.T)
    is_listed = np.asarray(_may_pass_potential_minimum(cells, config))[index]

    is_missed = (potential_minimum_factor > 0.0) & ~is_listed
    assert not is_missed.any(), (
        f"{int(is_missed.sum())} cells with f_φ > 0 are left out of the list, the first at "
        f"interior index {interior_cells[np.argmax(is_missed)] - config.num_ghost_cells}"
    )
    is_dense = np.asarray(cells.density > cells.density_threshold)[index]
    num_dense_listed = int(np.sum(is_dense & is_listed))
    assert num_dense_listed == 1, (
        f"{num_dense_listed} of the {int(is_dense.sum())} cells above the density threshold "
        "pass the potential-minimum check on the grid, not the centre alone"
    )


#: The peak overdensity of a shallow clump, whose potential rises by less
#: than ω c_s² from its centre over the next cells, so that their f_φ lies
#: inside the band.
SHALLOW_PEAK_OVERDENSITY = 10.0


def test_potential_minimum_factor_falls_from_the_deepest_cell():
    """With the default widths, f_φ of a seed at a cell centre is
    1 − step_ω((φ − min φ) / c_s²), with min φ the lowest potential of the
    cells within r_acc: 1 at the deepest cell, the centre of a shallow clump,
    and falling to 0 over ω c_s² above it in the cells along x whose control
    volume holds the centre."""
    state, config, params, registered_variables = _setup(
        settings=SETTINGS._replace(peak_overdensity=SHALLOW_PEAK_OVERDENSITY)
    )
    primitive_state = _prepare_padded_state(
        state.primitive_state,
        config,
        params,
        registered_variables,
    )
    cells = _cell_quantities(
        primitive_state,
        _empty_sink_particles(config, primitive_state.dtype),
        config,
        params,
        registered_variables,
    )
    check_width = config.sink_particle_config.check_width
    accretion_radius_in_cells = config.sink_particle_config.accretion_radius_in_cells

    center = int(CLUMP_CENTER / CELL_SIZE)
    interior_cells = np.array([(center + offset, center, center) for offset in range(6)])
    cell_centers = jnp.asarray((interior_cells + 0.5) * CELL_SIZE, dtype=primitive_state.dtype)
    checks = _slot_checks(
        jnp.asarray(interior_cells),
        jnp.zeros(len(interior_cells), dtype=primitive_state.dtype),
        cell_centers,
        jnp.zeros_like(cell_centers),
        cells,
        config,
    )
    factor = np.asarray(1.0 - _smooth_step(checks.potential_height, check_width))

    # The same factor from the grid potential.
    potential = np.asarray(cells.potential)
    sound_speed_squared = np.asarray(cells.sound_speed_squared)
    offsets = _offsets_within(accretion_radius_in_cells)
    expected = []
    for cell in interior_cells + config.num_ghost_cells:
        lowest = min(potential[tuple(cell + offset)] for offset in offsets)
        height = (potential[tuple(cell)] - lowest) / sound_speed_squared[tuple(cell)]
        scaled = np.clip(height / check_width, 0.0, 1.0)
        expected.append(1.0 - scaled * scaled * (3.0 - 2.0 * scaled))

    np.testing.assert_allclose(
        factor,
        expected,
        atol=1e-4,
        err_msg="f_φ at the cell centres differs from 1 − step_ω((φ − min φ) / c_s²)",
    )
    assert factor[0] == 1.0, f"the deepest cell, the clump centre, has f_φ = {factor[0]}, not 1"
    assert np.any((factor > 0.0) & (factor < 1.0)), (
        f"no cell along x lies inside the band of f_φ, so the test checks no ramp: {factor}"
    )
    holds_center = np.arange(len(interior_cells)) < accretion_radius_in_cells
    assert np.all(np.diff(factor[holds_center]) <= 0.0), (
        f"f_φ does not fall away from the centre within r_acc of it: {factor[holds_center]}"
    )


def test_checks_at_cell_centres_count_every_cell_within_the_accretion_radius():
    """With the default widths, the checks at the cell centres around a
    contracting clump are those with ℓ = 0: the control volume holds every
    cell within r_acc fully, as in the hard checks, whatever the width of
    the radial weight. The cells between r_acc − ℓ Δx and r_acc, 48 of the
    81, hold gas that moves relative to the centre, so a band of the radial
    weight would change the energies."""
    state, config, params, registered_variables = _setup()
    state = _with_linear_velocity(state, registered_variables, (-1.0, 0.5, -0.3))
    primitive_state = _prepare_padded_state(
        state.primitive_state,
        config,
        params,
        registered_variables,
    )
    cells = _cell_quantities(
        primitive_state,
        _empty_sink_particles(config, primitive_state.dtype),
        config,
        params,
        registered_variables,
    )
    no_band = config._replace(
        sink_particle_config=config.sink_particle_config._replace(spatial_width_in_cells=0.0)
    )
    assert config.sink_particle_config.spatial_width_in_cells > 0.0, (
        "the default widths have no band of the radial weight to compare against"
    )

    center = int(CLUMP_CENTER / CELL_SIZE)
    interior_cells = np.array(
        [(center + dx, center + dy, center) for dx in (-2, 0, 1) for dy in (-1, 0, 2)]
    )
    cell_centers = jnp.asarray((interior_cells + 0.5) * CELL_SIZE, dtype=primitive_state.dtype)

    def checks_with(checked_config):
        return _slot_checks(
            jnp.asarray(interior_cells),
            jnp.zeros(len(interior_cells), dtype=primitive_state.dtype),
            cell_centers,
            jnp.zeros_like(cell_centers),
            cells,
            checked_config,
        )

    checks, expected = checks_with(config), checks_with(no_band)
    for field in (
        "density_ratio",
        "converging_velocity",
        "potential_height",
        "jeans_ratio",
        "bound_ratio",
        "center_of_mass_velocity",
    ):
        np.testing.assert_allclose(
            np.asarray(getattr(checks, field)),
            np.asarray(getattr(expected, field)),
            rtol=1e-12,
            atol=1e-14,
            err_msg=f"the {field} at the cell centres depends on the width of the radial weight",
        )


def test_error_when_sink_slots_full():
    """When a new sink passes every check but all slots are taken, the run
    stops with an error, since the sink and its gas would otherwise be lost."""
    state, config, params, registered_variables = _setup(max_num_sinks=1, **HARD_LIMIT)
    far_sink = _one_sink_at((0.1, 0.1, 0.1), config, state.primitive_state.dtype)

    # JAX wraps the RuntimeError raised in the host callback in its own
    # runtime error type, which keeps the message.
    with pytest.raises(Exception, match="Increase max_num_sinks"):
        sink_particles = _form_sinks_once(
            state, config, params, registered_variables, far_sink
        )
        sink_particles.mass.block_until_ready()


def test_density_threshold_of_polytropic_gas():
    """For a polytropic gas, with c_s² = Γ K ρ^(Γ−1), the density threshold
    is ρ* = (π Γ K / (4 G r_acc²))^(1 / (2 − Γ)) in every cell, also where the
    gas is not at ρ*, and gas at ρ* is at the threshold π c_s² / (4 G r_acc²)
    of its own c_s²."""
    density = 10.0
    primitive_state, config, params, registered_variables = _polytropic_setup(density)
    accretion_radius = (
        config.sink_particle_config.accretion_radius_in_cells * config.grid_spacing
    )
    coefficient = np.pi / (4.0 * params.gravitational_constant * accretion_radius**2)
    resolved_density = (coefficient * POLYTROPIC_EXPONENT * POLYTROPIC_CONSTANT) ** (
        1.0 / (2.0 - POLYTROPIC_EXPONENT)
    )

    density_threshold = _density_threshold(
        _sound_speed_squared(primitive_state, config, params, registered_variables),
        config,
        params,
    )

    assert density_threshold.shape == primitive_state.shape[1:], (
        f"the threshold has the shape {density_threshold.shape}, not that of the grid"
    )
    assert jnp.allclose(density_threshold, resolved_density, rtol=1e-6), (
        f"the density threshold of the polytropic gas at ρ = {density} lies between "
        f"{float(density_threshold.min())} and {float(density_threshold.max())}, "
        f"not at ρ* = {resolved_density}"
    )
    own_threshold = coefficient * float(
        _sound_speed_squared(*_polytropic_setup(resolved_density)).max()
    )
    assert np.isclose(own_threshold, resolved_density, rtol=1e-6), (
        f"gas at ρ* = {resolved_density} has the threshold {own_threshold} of its own "
        "c_s², so ρ* is not the density at which the gas is at its own threshold"
    )


if __name__ == "__main__":
    test_position_wrapping()
    test_proximity()
    test_converging_flow((-1.0, -1.0, -1.0), 1)
    test_converging_flow((1.0, 1.0, 1.0), 0)
    test_converging_flow((1.0, -2.0, -2.0), 0)
    test_potential_minimum()
    test_jeans_instability(400.0, 1.0, 1)
    test_jeans_instability(200.0, 1.0, 0)
    test_jeans_instability(400.0, 2.0, 0)
    test_bound_state(12.5, 1)
    test_bound_state(50.0, 0)
    test_magnetic_energy(1.0, 1)
    test_magnetic_energy(30.0, 0)
    test_control_volume_at_open_boundary()
    test_error_when_sink_slots_full()
    test_density_threshold_of_polytropic_gas()
