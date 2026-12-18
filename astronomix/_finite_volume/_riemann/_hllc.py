"""
The HLLC Riemann solver for adiabatic hydrodynamics, as in AthenaPK.

Conventions (interface frame, elementwise evaluation) and shared helpers: ``_face_state.py``.
"""

# jax
import jax.numpy as jnp

# astronomix functions
from astronomix._finite_volume._riemann._face_state import (
    HydroFaceState,
    HydroFlux,
    _TINY_NUMBER,
    _hydro_energy,
    _hydro_flux_minus_speed_times_state,
    adiabatic_sound_speed,
    roe_velocity_and_sound_speed,
)


def hllc_wave_speeds(
    left: HydroFaceState,
    right: HydroFaceState,
    gamma,
    sound_speed_left,
    sound_speed_right,
    einfeldt_speeds: bool = False,
):
    """
    The outer wave speeds of the HLLC solver: the PVRS estimate (Toro 10.5.2,
    AthenaPK) or the Roe-averaged speeds of Einfeldt (1988).

    Args:
        left: The primitive state left of the interface.
        right: The primitive state right of the interface.
        gamma: The adiabatic index.
        sound_speed_left: The sound speed of the left state.
        sound_speed_right: The sound speed of the right state.
        einfeldt_speeds: Einfeldt's speeds instead of the PVRS estimate (static).

    Returns:
        The left and right wave speeds (unclamped).
    """
    if einfeldt_speeds:
        roe_velocity_normal, roe_sound_speed = roe_velocity_and_sound_speed(left, right, gamma)
        speed_left = jnp.minimum(
            roe_velocity_normal - roe_sound_speed,
            left.velocity_normal - sound_speed_left,
        )
        speed_right = jnp.maximum(
            roe_velocity_normal + roe_sound_speed,
            right.velocity_normal + sound_speed_right,
        )
    else:
        # The middle-state pressure estimate of the primitive-variable solver.
        average_density = 0.5 * (left.density + right.density)
        average_sound_speed = 0.5 * (sound_speed_left + sound_speed_right)
        middle_pressure = 0.5 * (
            left.pressure
            + right.pressure
            + (left.velocity_normal - right.velocity_normal) * average_density * average_sound_speed
        )

        # A shock (middle pressure above the outer one) moves faster than sound;
        # these factors correct the outer wave speeds for its strength. The square
        # root's argument is at least one wherever its branch is selected; the
        # guard only keeps the discarded branch real in a strong rarefaction, whose
        # NaN derivative would otherwise leak into reverse-mode gradients.
        shock_factor_left = jnp.where(
            middle_pressure <= left.pressure,
            1.0,
            jnp.sqrt(
                jnp.maximum(
                    1.0 + (gamma + 1) / (2 * gamma) * (middle_pressure / left.pressure - 1.0),
                    1.0,
                )
            ),
        )
        shock_factor_right = jnp.where(
            middle_pressure <= right.pressure,
            1.0,
            jnp.sqrt(
                jnp.maximum(
                    1.0 + (gamma + 1) / (2 * gamma) * (middle_pressure / right.pressure - 1.0),
                    1.0,
                )
            ),
        )

        speed_left = left.velocity_normal - sound_speed_left * shock_factor_left
        speed_right = right.velocity_normal + sound_speed_right * shock_factor_right

    return speed_left, speed_right


def hllc_hydro_flux(
    left: HydroFaceState,
    right: HydroFaceState,
    gamma,
    einfeldt_speeds: bool = False,
) -> HydroFlux:
    """
    The HLLC flux for adiabatic hydrodynamics with PVRS wave-speed estimates
    (Toro 10.5.2), as AthenaPK's ``hydro_hllc.hpp``, or with the Roe-averaged
    wave speeds of Einfeldt (1988) (``einfeldt_speeds``, the ``HLLC_EINFELDT``
    solver; Batten et al. 1997, as Athena 4.2).

    The PVRS estimate takes the middle pressure from the arithmetic means of
    the two densities and of the two sound speeds. Between hot tenuous and cold
    dense gas (density contrasts of 1e4 and more, as radiative cooling makes
    them) that product is neither side's acoustic impedance: in a converging
    flow the middle pressure, the outer wave speed into the tenuous gas and the
    contact pressure can come out orders of magnitude too large, and the wave
    speed exceeds the signal speed the time step was chosen for. The Einfeldt
    speeds ``S_L = min(v_L - c_L, v_roe - c_roe)``, ``S_R = max(v_R + c_R,
    v_roe + c_roe)`` are bounded by the signal speeds of the two states and of
    their Roe average.

    Args:
        left: The primitive state left of the interface.
        right: The primitive state right of the interface.
        gamma: The adiabatic index.
        einfeldt_speeds: Take the outer wave speeds from the Roe average
            (Einfeldt) instead of the PVRS estimate (static).

    Returns:
        The hydrodynamic interface flux.
    """
    inverse_gamma_minus_one = 1.0 / (gamma - 1.0)

    # --------------- ↓ Wave speeds ↓ ----------------

    sound_speed_left = adiabatic_sound_speed(gamma, left.density, left.pressure)
    sound_speed_right = adiabatic_sound_speed(gamma, right.density, right.pressure)
    energy_left = _hydro_energy(left, inverse_gamma_minus_one)
    energy_right = _hydro_energy(right, inverse_gamma_minus_one)

    speed_left, speed_right = hllc_wave_speeds(
        left, right, gamma, sound_speed_left, sound_speed_right, einfeldt_speeds
    )

    speed_plus = jnp.where(speed_right > 0.0, speed_right, _TINY_NUMBER)
    speed_minus = jnp.where(speed_left < 0.0, speed_left, -_TINY_NUMBER)

    # --------------- ↑ Wave speeds ↑ ----------------

    # --------------- ↓ Contact wave ↓ ----------------

    # The contact speed and pressure use the unclamped outer wave speeds.
    velocity_minus_speed_left = left.velocity_normal - speed_left
    velocity_minus_speed_right = right.velocity_normal - speed_right

    momentum_term_left = (
        left.pressure + velocity_minus_speed_left * left.density * left.velocity_normal
    )
    momentum_term_right = (
        right.pressure + velocity_minus_speed_right * right.density * right.velocity_normal
    )

    mass_term_left = left.density * velocity_minus_speed_left
    mass_term_right = -(right.density * velocity_minus_speed_right)

    contact_speed = (momentum_term_left - momentum_term_right) / (mass_term_left + mass_term_right)
    contact_pressure = (
        mass_term_left * momentum_term_right + mass_term_right * momentum_term_left
    ) / (mass_term_left + mass_term_right)
    contact_pressure = jnp.where(contact_pressure > 0.0, contact_pressure, 0.0)

    # --------------- ↑ Contact wave ↑ ----------------

    # --------------- ↓ HLLC flux ↓ ----------------

    # The outer fluxes use the clamped wave speeds.
    relative_velocity_left = left.velocity_normal - speed_minus
    relative_velocity_right = right.velocity_normal - speed_plus

    flux_left = _hydro_flux_minus_speed_times_state(left, relative_velocity_left, energy_left)
    flux_right = _hydro_flux_minus_speed_times_state(right, relative_velocity_right, energy_right)

    # The weights of the left, right and contact contributions.
    contact_moves_right = contact_speed >= 0.0
    safe_left_denominator = jnp.where(contact_moves_right, contact_speed - speed_minus, 1.0)
    safe_right_denominator = jnp.where(contact_moves_right, 1.0, speed_plus - contact_speed)
    weight_left = jnp.where(contact_moves_right, contact_speed / safe_left_denominator, 0.0)
    weight_right = jnp.where(contact_moves_right, 0.0, -contact_speed / safe_right_denominator)
    weight_contact = jnp.where(
        contact_moves_right,
        -speed_minus / safe_left_denominator,
        speed_plus / safe_right_denominator,
    )

    # --------------- ↑ HLLC flux ↑ ----------------

    return HydroFlux(
        mass=weight_left * flux_left.mass + weight_right * flux_right.mass,
        momentum_normal=(
            weight_left * flux_left.momentum_normal
            + weight_right * flux_right.momentum_normal
            + weight_contact * contact_pressure
        ),
        momentum_transverse_1=(
            weight_left * flux_left.momentum_transverse_1
            + weight_right * flux_right.momentum_transverse_1
        ),
        momentum_transverse_2=(
            weight_left * flux_left.momentum_transverse_2
            + weight_right * flux_right.momentum_transverse_2
        ),
        energy=(
            weight_left * flux_left.energy
            + weight_right * flux_right.energy
            + weight_contact * contact_pressure * contact_speed
        ),
    )
