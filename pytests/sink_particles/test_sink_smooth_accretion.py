"""
Smooth accretion at the default widths: everything a sink takes from the gas
vanishes with its activation. A massless seed off the centre of the clump
accretes once at activations 0, 10⁻⁶, 10⁻³ and 1, in a step of a tenth of
the activation time τ; the accreted mass scales with the effect
A = 1 − exp(−(Δt / τ) S / (1 − S)) of the activation, with S(a) = 3a² − 2a³,
the position shift goes to 0 with it, and mass and momentum are conserved at
every activation, including the momentum the seed exchanges with the gas
when its velocity is tied to that of the gas. A partial seed takes its gas
at a rate in time: four steps of a quarter take what one step takes.
"""

# general
from functools import cache

# numerics
import numpy as np

# testing
import pytest

# jax
import jax.numpy as jnp

# astronomix functions
from astronomix._modules._sink_particles._sink_particle_accretion import _accrete_gas
from astronomix._modules._sink_particles._sink_particle_helpers import (
    _empty_sink_particles,
)

# sink particle test helpers
from _sink_helpers import (
    CELL_SIZE,
    CLUMP_CENTER,
    _density_threshold,
    _setup,
    _with_linear_velocity,
)

pytestmark = pytest.mark.x64

#: The relative tolerance of the conservation checks.
CONSERVATION_TOLERANCE = 1e-8

#: The rounding of the gas's loss, relative to the mass and momentum of the
#: cells the seed takes from: the new density and momentum of a cell are
#: rounded at their own size. At activation 10⁻⁶ the seed takes
#: S(10⁻⁶) ≈ 3 × 10⁻¹² of what a full sink takes, about 10⁻¹³ of the mass of
#: those cells; in a step of τ / 10 it takes a tenth of that, compared
#: within this rounding.
ROUNDING_TOLERANCE = 1e-15

#: The activations of the seed, the full sink last.
ACTIVATIONS = (0.0, 1e-6, 1e-3, 1.0)

#: The time step of the accretion, in activation times τ, as for the
#: turbulent cluster at its usual steps.
STEP_OVER_ACTIVATION_TIME = 0.1


def _activation_time(config, params):
    """τ = ``activation_time`` × (3π / (32 G ρ_res))^½ for the setup's ρ_res."""
    free_fall_time = np.sqrt(
        3.0 * np.pi / (32.0 * params.gravitational_constant * float(_density_threshold(config, params)))
    )
    return config.sink_particle_config.activation_time * free_fall_time


def _activation_effect(activation, step_over_activation_time=STEP_OVER_ACTIVATION_TIME):
    """A = 1 − exp(−(Δt / τ) S / (1 − S)), with S(a) = 3a² − 2a³, the factor
    of everything a seed takes in a step Δt."""
    smooth_step = 3.0 * activation**2 - 2.0 * activation**3
    if smooth_step == 1.0:
        return 1.0
    return -np.expm1(-step_over_activation_time * smooth_step / (1.0 - smooth_step))

#: The seed's offset from the clump centre, in cells: off the centre, so that
#: the gas it accretes has its centre of mass away from the seed, and within
#: ½ ℓ cells of a face along x, so that its cell weight is shared between two
#: cells there.
SEED_OFFSET_IN_CELLS = (0.3, 0.2, 0.0)

#: The bulk velocity of the gas and of the seed, on top of the infall of the
#: gas toward the clump centre.
BULK_VELOCITY = (1.0, -2.0, 0.5)


@cache
def _accrete_at_each_activation():
    """Accrete once onto a massless seed of each activation of
    ``ACTIVATIONS``, with the default widths.

    Returns:
        ``(primitive_state, seed, results, config, params, registered_variables)``,
        with ``results`` mapping each activation to the primitive state and
        the sink particles after accretion.
    """
    state, config, params, registered_variables = _setup()
    state = _with_linear_velocity(state, registered_variables, (-1.0, -1.0, -1.0))
    primitive_state = state.primitive_state
    for axis, velocity_index in enumerate(registered_variables.velocity_index):
        primitive_state = primitive_state.at[velocity_index].add(BULK_VELOCITY[axis])

    seed = _empty_sink_particles(config, primitive_state.dtype)
    seed = seed._replace(
        position=seed.position.at[0].set(
            CLUMP_CENTER + jnp.asarray(SEED_OFFSET_IN_CELLS) * CELL_SIZE
        ),
        velocity=seed.velocity.at[0].set(jnp.asarray(BULK_VELOCITY)),
    )

    time_step = STEP_OVER_ACTIVATION_TIME * _activation_time(config, params)
    results = {}
    for activation in ACTIVATIONS:
        results[activation] = _accrete_gas(
            primitive_state,
            seed._replace(activation=seed.activation.at[0].set(activation)),
            config,
            params,
            registered_variables,
            time_step,
        )
    return primitive_state, seed, results, config, params, registered_variables


def test_accreted_mass_scales_with_activation():
    """The mass a seed accretes is A(a) times the mass a full sink accretes
    at the same place; at activation 0 it takes nothing and leaves the gas
    unchanged bit for bit."""
    primitive_state, seed, results, _, _, _ = _accrete_at_each_activation()
    full_gain = float(results[1.0][1].mass[0])
    assert full_gain > 0.0, "the full sink accreted nothing"

    for activation in ACTIVATIONS[:-1]:
        new_primitive_state, new_seed = results[activation]
        gain = float(new_seed.mass[0])
        np.testing.assert_allclose(
            gain,
            _activation_effect(activation) * full_gain,
            rtol=1e-12,
            atol=0.0,
            err_msg=(
                f"at activation {activation} the seed accreted {gain}, not "
                f"A({activation}) × {full_gain} of the full sink"
            ),
        )

    unchanged_state, unchanged_seed = results[0.0]
    assert jnp.array_equal(unchanged_state, primitive_state), (
        "a seed of activation 0 changed the gas"
    )
    assert jnp.array_equal(unchanged_seed.position, seed.position) and jnp.array_equal(
        unchanged_seed.velocity, seed.velocity
    ), "a seed of activation 0 moved or changed its velocity"


def test_position_shift_vanishes_with_activation():
    """A seed of activation a moves by A D / (A M + ε ρ_res ΔV), with D
    and M the first moment and the mass of the gas a full sink takes: the
    shift goes to 0 with a, and the mass ε ρ_res ΔV keeps a seed that takes
    little gas from jumping to that gas' centre of mass."""
    _, seed, results, config, params, _ = _accrete_at_each_activation()
    position_update_mass = (
        config.sink_particle_config.position_update_mass
        * float(_density_threshold(config, params))
        * CELL_SIZE**3
    )
    full_gain = float(results[1.0][1].mass[0])
    full_shift = np.asarray(results[1.0][1].position[0] - seed.position[0])
    assert np.linalg.norm(full_shift) > 0.05 * CELL_SIZE, (
        f"the full sink moved by only {full_shift / CELL_SIZE} cells; the test needs "
        "accreted gas off the seed"
    )
    first_moment = full_shift * (full_gain + position_update_mass)

    for activation in ACTIVATIONS[1:-1]:
        shift = np.asarray(results[activation][1].position[0] - seed.position[0])
        effect = _activation_effect(activation)
        np.testing.assert_allclose(
            shift,
            effect * first_moment / (effect * full_gain + position_update_mass),
            rtol=1e-10,
            # The shift is read back as the difference of two positions of
            # about 0.5, each rounded to about 1e-16.
            atol=1e-15,
            err_msg=f"the shift at activation {activation} is not A D / (A M + ε ρ_res ΔV)",
        )

    smallest_shift = np.asarray(results[ACTIVATIONS[1]][1].position[0] - seed.position[0])
    assert np.linalg.norm(smallest_shift) < 1e-2 * np.linalg.norm(full_shift), (
        f"at activation {ACTIVATIONS[1]} the seed moved by {smallest_shift / CELL_SIZE} "
        f"cells, not less than 1 % of the full sink's {full_shift / CELL_SIZE}"
    )


def test_accretion_conserves_mass_and_momentum_at_any_activation():
    """At every activation the gas loses exactly the mass and the momentum the
    seed gains."""
    primitive_state, seed, results, config, _, registered_variables = (
        _accrete_at_each_activation()
    )
    cell_volume = CELL_SIZE**3
    density_index = registered_variables.density_index
    velocity_index = jnp.asarray(registered_variables.velocity_index)

    def mass_and_momentum_density(state):
        density = state[density_index]
        return density, density * state[velocity_index]

    density_before, momentum_before = mass_and_momentum_density(primitive_state)
    seed_momentum_before = seed.mass[0] * seed.velocity[0]
    for activation in ACTIVATIONS[1:]:
        new_primitive_state, new_seed = results[activation]
        density_after, momentum_after = mass_and_momentum_density(new_primitive_state)

        touched = density_after != density_before
        gas_mass_lost = float(jnp.sum(density_before - density_after) * cell_volume)
        seed_mass_gain = float(new_seed.mass[0] - seed.mass[0])
        np.testing.assert_allclose(
            gas_mass_lost,
            seed_mass_gain,
            rtol=CONSERVATION_TOLERANCE,
            atol=ROUNDING_TOLERANCE
            * float(jnp.sum(jnp.where(touched, density_before, 0.0)) * cell_volume),
            err_msg=f"at activation {activation} the gas lost a different mass than the seed gained",
        )

        gas_momentum_lost = np.asarray(
            jnp.sum(momentum_before - momentum_after, axis=(1, 2, 3)) * cell_volume
        )
        seed_momentum_gain = np.asarray(
            new_seed.mass[0] * new_seed.velocity[0] - seed_momentum_before
        )
        np.testing.assert_allclose(
            gas_momentum_lost,
            seed_momentum_gain,
            rtol=CONSERVATION_TOLERANCE,
            atol=ROUNDING_TOLERANCE
            * float(jnp.max(jnp.sum(jnp.where(touched, jnp.abs(momentum_before), 0.0), axis=(1, 2, 3))))
            * cell_volume,
            err_msg=(
                f"at activation {activation} the gas lost a different momentum than the "
                "seed gained"
            ),
        )


#: The activation of the seed that accretes at a rate, with S(a) = ½.
RATE_ACTIVATION = 0.5

#: The step, in activation times, that is split into quarters.
RATE_STEP_OVER_ACTIVATION_TIME = 0.02

#: How closely four steps of a quarter take the mass of one step. Cells
#: that a seed takes from in full, K = 1 and every motion check passed, give
#: exactly the same over both; at the edge of the accretion radius K and the
#: bound check lie below 1 and the two differ in the second order of the
#: step, about 0.5% here. Under a per-step rule the four steps take about
#: 1.9 times as much.
RATE_TOLERANCE = 1e-2


def test_partial_seed_accretes_at_a_rate_in_time():
    """A seed of activation ½ at rest at the centre of the clump at rest
    takes the same mass in one step of Δt = τ / 50 as in four steps of
    Δt / 4, within 1%. The gas it takes has its centre of mass at the seed,
    so the seed stays where it is between the steps."""
    state, config, params, registered_variables = _setup()
    seed = _empty_sink_particles(config, state.primitive_state.dtype)
    seed = seed._replace(
        position=seed.position.at[0].set(jnp.full((3,), CLUMP_CENTER)),
        activation=seed.activation.at[0].set(RATE_ACTIVATION),
    )
    time_step = RATE_STEP_OVER_ACTIVATION_TIME * _activation_time(config, params)

    _, one_step = _accrete_gas(
        state.primitive_state, seed, config, params, registered_variables, time_step
    )
    primitive_state, quarters = state.primitive_state, seed
    for _ in range(4):
        primitive_state, quarters = _accrete_gas(
            primitive_state, quarters, config, params, registered_variables, time_step / 4.0
        )

    one_step_gain = float(one_step.mass[0])
    assert one_step_gain > 0.0, "the seed accreted nothing in one step"
    np.testing.assert_allclose(
        float(quarters.mass[0]),
        one_step_gain,
        rtol=RATE_TOLERANCE,
        err_msg="four steps of a quarter took a different mass than one step",
    )
