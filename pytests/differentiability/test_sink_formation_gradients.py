"""
Automatic differentiation through the formation of a sink particle.

The problem is a 16³ periodic box with a Gaussian clump 1.6 cells wide, run in
float64 with the NATIVE_JAX backend from no sinks, at the default widths of
``SinkParticleConfig``. The clump sits 0.3 cells off the centre of cell
(8, 8, 8) along x, and the gas moves with a uniform velocity. Its peak
overdensity puts the control volume of that cell just inside the band of the
Jeans factor, so a seed is born there at the first formation call with a
creation weight of about 0.01. As the clump collapses, the weight rises, and
over 16 fixed steps of τ / 8 the activation follows it to about 0.35. The seed
accretes at the rate its activation sets, moves towards the centre of mass of
the gas it takes, and takes on the velocity of that gas.

What is checked:

* the run has one active seed, whose activation rises at every call by more
  than 0 and less than 3/4 of Δt / τ, and ends between 0.1 and 0.9: at every
  call the activation is the creation weight, away from the rate limit and
  from a weight that stops rising, where its derivative jumps;
* the Jacobian of six outputs (the total sink mass, the mass-weighted
  displacement of the sinks along x and y, their momentum along x and y, and
  the total activation) with respect to three inputs (the peak overdensity,
  the offset of the clump, the speed of the gas), from ``jax.jacrev`` through
  ``time_integration``, agrees with central finite differences to 10⁻⁵.

The derivatives pass through the smooth creation checks, the activation, the
accretion and the motion of a partial seed, so a path that loses its
derivative, or a function that is not differentiable along the run, shows as
a difference from the finite differences.

Run on the CPU (``-m ""`` selects the slow tests)::

    JAX_PLATFORMS=cpu python -m pytest pytests/differentiability/test_sink_formation_gradients.py -m ""
"""

# numerics
import numpy as np

# testing
import pytest

# jax
import jax
import jax.numpy as jnp

# astronomix constants
from astronomix import NATIVE_JAX

# astronomix containers
from astronomix import (
    BackendConfig,
    SimulationConfig,
    SimulationParams,
    SinkParticleConfig,
)
from astronomix.option_classes.simulation_config import StaticIntVector

# astronomix functions
from astronomix import (
    get_registered_variables,
    time_integration,
)
from astronomix._modules._sink_particles._sink_particle_helpers import (
    _empty_sink_particles,
    _pad_sink_particles,
)
from astronomix.test_setups.self_gravity.sink_particle_formation3D import (
    SinkFormationSettings,
    setup_sink_formation,
)

pytestmark = [pytest.mark.x64, pytest.mark.slow]


NUM_CELLS = 16
CELL_SIZE = 1.0 / NUM_CELLS
MAX_NUM_SINKS = 8
MAX_NUM_CANDIDATES = 32

#: The centre of cell (8, 8, 8), the seed's home cell.
CENTRAL_CELL_CENTER = 0.5 + 0.5 * CELL_SIZE

#: The inputs. The Jeans factor of the central control volume passes from 0
#: to 1 between peak overdensities of about 62 and 68 with this offset;
#: 62.5 gives the seed a weight of about 0.01 at birth.
PEAK_OVERDENSITY = 62.5
CLUMP_OFFSET_IN_CELLS = 0.3
GAS_SPEED = 0.2
GAS_DIRECTION = (0.6, -0.8, 0.0)

#: With c_s² = G = 1 and r_acc = 2.5 cells on the unit box, the density
#: threshold of Eq. 32 of Federrath et al. (2010) is ρ_res = π / (4 r_acc²)
#: ≈ 32.2, and the activation time τ = ``activation_time`` × t_ff(ρ_res) ≈
#: 0.0048 at the default, about a twentieth of the clump's free-fall time.
DEFAULTS = SinkParticleConfig()
DENSITY_THRESHOLD = np.pi / (4.0 * (DEFAULTS.accretion_radius_in_cells * CELL_SIZE) ** 2)
ACTIVATION_TIME = DEFAULTS.activation_time * np.sqrt(3.0 * np.pi / (32.0 * DENSITY_THRESHOLD))
STEPS_PER_ACTIVATION_TIME = 8
NUM_STEPS = 16
TIME_STEP = ACTIVATION_TIME / STEPS_PER_ACTIVATION_TIME

#: The largest rise of the activation in one call, as a share of the rate
#: limit Δt / τ; the run rises by at most about half of it.
LARGEST_RISE_SHARE = 0.75

#: The band in which the activation ends.
FINAL_ACTIVATION_BAND = (0.1, 0.9)

#: The steps of the central differences: relative for the overdensity, in
#: cells for the offset, in units of c_s for the speed.
FINITE_DIFFERENCE_STEPS = (1e-6 * PEAK_OVERDENSITY, 1e-6, 1e-6)

#: The largest relative difference between ``jax.jacrev`` and the central
#: differences; at the steps above they agree to about 10⁻⁸.
TOLERANCE = 1e-5

INPUT_NAMES = ("peak overdensity", "clump offset", "gas speed")
OUTPUT_NAMES = (
    "total sink mass",
    "mass-weighted x displacement",
    "mass-weighted y displacement",
    "sink momentum along x",
    "sink momentum along y",
    "total activation",
)


# -------------------------------------------------------------
# ======================= ↓ Helpers ↓ =========================
# -------------------------------------------------------------


def _setup(inputs, num_steps):
    """The clump of ``inputs``, with no sinks, to be run for ``num_steps``
    fixed steps of ``TIME_STEP``.

    Args:
        inputs: The peak overdensity, the offset of the clump along x in
            cells, and the speed of the gas along ``GAS_DIRECTION``, shape (3,).
        num_steps: The number of fixed steps of the run.

    Returns:
        ``(state, config, params, registered_variables)``.
    """
    peak_overdensity, offset, speed = inputs[0], inputs[1], inputs[2]
    config = SimulationConfig(
        backend_config=BackendConfig(backend=NATIVE_JAX),
        num_cells=StaticIntVector(NUM_CELLS, NUM_CELLS, NUM_CELLS),
        progress_bar=False,
        fixed_timestep=True,
        num_timesteps=num_steps,
        sink_particle_config=SinkParticleConfig(
            sink_particles=True,
            max_num_sinks=MAX_NUM_SINKS,
            max_num_candidates=MAX_NUM_CANDIDATES,
        ),
    )
    settings = SinkFormationSettings(
        peak_overdensity=peak_overdensity,
        overdensity_width=0.1,
        overdensity_center=(
            CENTRAL_CELL_CENTER + offset * CELL_SIZE,
            CENTRAL_CELL_CENTER,
            CENTRAL_CELL_CENTER,
        ),
        t_end=num_steps * TIME_STEP,
    )
    state, config, params = setup_sink_formation(config, SimulationParams(), settings)
    registered_variables = get_registered_variables(config)

    primitive_state = state.primitive_state
    for axis, velocity_index in enumerate(registered_variables.velocity_index):
        primitive_state = primitive_state.at[velocity_index].set(speed * GAS_DIRECTION[axis])
    state = state._replace(
        primitive_state=primitive_state,
        sink_particles=_pad_sink_particles(
            _empty_sink_particles(config, primitive_state.dtype),
            config,
        ),
    )
    return state, config, params, registered_variables


def _outputs(inputs):
    """The six outputs after ``NUM_STEPS`` steps.

    The displacements are measured from the initial centre of the clump, in
    cells.

    Args:
        inputs: The inputs of ``_setup``, shape (3,).

    Returns:
        The outputs named in ``OUTPUT_NAMES``, shape (6,).
    """
    state, config, params, registered_variables = _setup(inputs, NUM_STEPS)
    sinks = time_integration(state, config, params, registered_variables).sink_particles
    clump_center = jnp.stack(
        [
            CENTRAL_CELL_CENTER + inputs[1] * CELL_SIZE,
            CENTRAL_CELL_CENTER,
            CENTRAL_CELL_CENTER,
        ]
    )
    displacement = (sinks.position - clump_center) / CELL_SIZE
    return jnp.stack(
        [
            jnp.sum(sinks.mass),
            jnp.sum(sinks.mass * displacement[:, 0]),
            jnp.sum(sinks.mass * displacement[:, 1]),
            jnp.sum(sinks.mass * sinks.velocity[:, 0]),
            jnp.sum(sinks.mass * sinks.velocity[:, 1]),
            jnp.sum(sinks.activation),
        ]
    )


def _assert_activation_follows_the_weight(inputs):
    """Check, step by step, that the run has one active seed whose activation
    rises at every call by more than 0 and less than ``LARGEST_RISE_SHARE``
    of Δt / τ, and ends inside ``FINAL_ACTIVATION_BAND``.

    Args:
        inputs: The inputs of ``_setup``, shape (3,).
    """
    state, config, params, registered_variables = _setup(inputs, 1)
    step = jax.jit(lambda state: time_integration(state, config, params, registered_variables))
    activations = []
    for call in range(NUM_STEPS):
        state = step(state)
        activation = np.asarray(state.sink_particles.activation)
        num_active = int(np.sum(activation > 0.0))
        assert num_active == 1, (
            f"after call {call + 1} the run has {num_active} active seeds, not 1: the test no "
            "longer follows a single seed"
        )
        activations.append(float(np.max(activation)))

    rises = np.diff(np.concatenate([[0.0], activations]))
    largest_rise = LARGEST_RISE_SHARE / STEPS_PER_ACTIVATION_TIME
    assert np.all(rises > 0.0), (
        f"the activation does not rise at every call ({np.round(rises, 4)}): where the weight "
        "stops rising, the derivative of the activation jumps"
    )
    assert np.all(rises < largest_rise), (
        f"the activation rises by up to {rises.max():.4f} in one call, not less than "
        f"{largest_rise:.4f}: the run comes close to the rate limit Δt / τ, where the "
        "derivative of the activation jumps"
    )
    low, high = FINAL_ACTIVATION_BAND
    assert low < activations[-1] < high, (
        f"the activation ends at {activations[-1]:.4f}, outside ({low}, {high}): the seed "
        "does not stay partial"
    )


# -------------------------------------------------------------
# ======================= ↑ Helpers ↑ =========================
# -------------------------------------------------------------


def test_gradient_through_a_forming_seed_matches_finite_differences():
    """With 16 fixed steps, the reverse-mode Jacobian of the outputs of a
    run in which a seed forms and its activation rises is finite and agrees
    with central finite differences, entry by entry."""
    inputs = jnp.array([PEAK_OVERDENSITY, CLUMP_OFFSET_IN_CELLS, GAS_SPEED])
    _assert_activation_follows_the_weight(inputs)

    jacobian = np.asarray(jax.jit(jax.jacrev(_outputs))(inputs))
    assert np.all(np.isfinite(jacobian)), f"the Jacobian is not finite:\n{jacobian}"

    outputs = jax.jit(_outputs)
    mismatches = []
    for column, (input_name, step) in enumerate(zip(INPUT_NAMES, FINITE_DIFFERENCE_STEPS)):
        shift = jnp.zeros(3).at[column].set(step)
        finite_difference = np.asarray(
            (outputs(inputs + shift) - outputs(inputs - shift)) / (2.0 * step)
        )
        for row, output_name in enumerate(OUTPUT_NAMES):
            gradient = jacobian[row, column]
            difference = abs(gradient - finite_difference[row])
            scale = max(abs(gradient), abs(finite_difference[row]))
            if difference > TOLERANCE * scale:
                mismatches.append(
                    f"  d({output_name}) / d({input_name}): jax.jacrev {gradient:.6e}, "
                    f"central difference {finite_difference[row]:.6e}, "
                    f"{difference / scale:.1e} relative apart"
                )
    assert not mismatches, (
        f"{len(mismatches)} of the {jacobian.size} entries of the Jacobian differ from the "
        f"central differences by more than {TOLERANCE:g} relative:\n" + "\n".join(mismatches)
    )
