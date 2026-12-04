"""
Pallas kernels of the finite-difference flux of ``_riemann_flux.py``, for the
MHD form (ideal and isothermal gas) and the hydrodynamic form (ideal,
isothermal and polytropic gas) in three dimensions.

This module is the compiled output of the array form: it holds the same
statements, written for one tile (the values of one block of faces) instead
of the whole grid. ``_riemann_flux.py`` is the description of the scheme and
the path every derivative takes; nothing is decided here. As there, the
hydrodynamic form runs the functions of the MHD form with the field held as
the constant 0.0; its flux components are (rho, m_x, m_y, m_z(, E)) where the
MHD form has (rho, m_x, m_y, m_z, B_y, B_z(, E)).

The functions carry the names and the order of the array form, so that the
two files can be read side by side. Where a function differs, its docstring
says how. The differences are of three kinds:

  * A tile function takes the values of the stencil cells as separate
    arguments where the array form shifts whole arrays.
  * Steps 2 and 3 use the products of the eigenvector matrices with the
    transformation between conserved and primitive variables written out
    (``_characteristic_variables``, ``_primitives_from_characteristic``): the
    interface velocity drops out of them, and the 7 by 7 (6 by 6) products
    reduce to the sums and differences of the wave pairs (for the Euler
    waves, ``_hydrodynamic_characteristic_variables``). The WENO-Z values
    of the two sides of a face share their stencil differences
    (``_weno5z_point_pair``), and so do the two monotonicity-preserving
    bounds (``_mp_bounded_pair``).
  * Constants in the branches of a select are typed scalars (``setup.zero``,
    ``setup.one``): a kernel has no weak types there.

The kernels hold the choices of the array form: the ramped correction weight
(``FDSolverConfig.correction_ramp``, the standard) or the smoothness switch
(``correction_ramp=False``), the basis blend (``basis_blend``) and the smooth
limiters (``smooth_limiters``; their shock sensor sigma at the faces is an
input formed in the array form, ``_riemann_flux._limiter_sensor``, so that its
wide stencil widens no kernel window). With the smoothness switch and without
the other options the kernels hold the statements they had before the options
existed.

Two kernels per axis, both with the stencil halo of 3 cells:

  flux kernel   steps 1 to 6 of ``_interface_flux_x``: the H-corrected flux
                F_H at the face i + 1/2 from the cells i - 2 ... i + 3
  guard kernel  step 7: the guarded flux from the cells i - 2 ... i + 3 and
                F_H at the faces i - 1/2, i + 1/2, i + 3/2

The guard at a face needs F_H of three faces, so a single kernel would compute
steps 1 to 6 three times per face.

On one device and in the derivative-free calls the two kernels run through
``_interface_flux_pallas`` (on a device mesh with one halo exchange per
input); the stage on a device mesh calls the ``*_local`` builds on a padded
shard instead (``_time_integrators/_padded_stage.py``), each input with its
own halo around the faces written (``_tile_reader``).

A derivative takes the array form (``diffable_pallas_call_n`` in
``_riemann_flux.interface_flux``), except the reverse mode with
``BackendConfig.pallas_adjoint``: there the adjoint kernels run ``jax.vjp`` of
the same window functions inside the kernel (``_interface_flux_vjp_pallas``):
one for the guard (``_guarded_flux_of_window``), five stages for the steps of
the flux window (``_flux_window_adjoint``), and a gather kernel that sums the
cotangents of the windows onto the cells (no scatter). The quotients of the
array form that carry their own derivative rule (``_ratio_rules.py``) are
therefore the same functions here, and the frozen WENO weights stop the
gradient as there. The derivative rule of the MP bound is in the adjoint
kernels only (``KernelSetup.mp_derivative_rule``): the forward kernels hold
the plain bound.

With ``FDSolverConfig.ad_smooth_sibling`` the same adjoint kernels, built for
the sibling's configuration, are the reverse rule of the forward kernels of
the configured scheme (``_riemann_flux.interface_flux``).
"""

# general
import functools
import math
import threading
from typing import NamedTuple, Tuple

# jax
import jax
import jax.numpy as jnp
from jax.extend import source_info_util

# astronomix constants
from astronomix.option_classes.simulation_config import (
    HLLC,
    HLLD_BOUNDED,
    HLLEM_T,
    IDEAL_GAS,
    ISOTHERMAL,
    POLYTROPIC,
    RIEMANN_BY_EOS,
)

# astronomix containers
from astronomix.option_classes.simulation_config import SimulationConfig
from astronomix.option_classes.simulation_params import SimulationParams
from astronomix.variable_registry.registered_variables import RegisteredVariables

# astronomix functions
from astronomix._pallas_helpers import (
    _as_3tuple_block_shape,
    _tiling_grid,
    _backend_is_pallas,
    _mesh_split_axes,
    _pallas_call_sharded,
    _pallas_compiler_params,
    _shard_cells,
    pl,
)
from astronomix._finite_difference._interface_fluxes._weno_pallas import (
    _hydro_indices_for_axis,
    _mhd_indices_for_axis,
    _mhd_iso_indices_for_axis,
)
from astronomix._finite_difference._ratio_rules import _floored_ratio, _ratio

# The constants of ``_riemann_flux.py``. They are repeated here because that
# module imports this one at its bottom (the pattern of the package).
WENO_EPSILON_RELATIVE = 1e-6
WENO_EPSILON_RELATIVE_SMOOTH = 1e-2
EPSILON_FLOOR = 1e-30
MP_DERIVATIVE_TOLERANCE = 64.0
BASIS_BLEND = 0.05
HOLE_FRACTION = 0.5
FALL_ON = 0.5
FALL_OFF = 0.75
RATIO_ON = 4.0
RATIO_OFF = 6.0

# halo of the state in both kernels, and of F_H in the guard kernel
_HALO = 3
_GUARD_FLUX_HALO = 1

#: The row of a component the 1D or 2D hydrodynamic state does not carry (a momentum across the grid): it reads
#: as 0.0 and its flux is not written.
ABSENT_ROW = -1


class KernelSetup(NamedTuple):
    """
    The kernel's counterpart of ``SchemeSetup``: the static choices and the
    scalars of a kernel, the latter typed like the state.
    """

    #: ``HLL``, ``HLLEM_T``, ``HLLD_BOUNDED`` or ``HLLC`` (``RIEMANN_BY_EOS`` resolved).
    riemann_solver: int
    #: The MHD form (or the hydrodynamic form).
    mhd: bool
    ideal_gas: bool
    polytropic: bool
    #: The WENO weights are constants of the differentiation (``weno_ad_frozen_weights``).
    frozen_weights: bool
    #: The ramped correction weight (``FDSolverConfig.correction_ramp``; else the smoothness switch).
    correction_ramp: bool
    #: The basis blend (``FDSolverConfig.basis_blend``, MHD form).
    basis_blend: bool
    #: The smooth limiters (``FDSolverConfig.smooth_limiters``): the shock sensor of the face is an input.
    smooth_limiters: bool
    #: The MP bound carries the derivative rule of the array form (``_riemann_flux._mp_limit``): in the
    #: adjoint kernels. The forward kernels hold the plain bound (the same value).
    mp_derivative_rule: bool
    #: Adiabatic index (ideal gas, else None).
    gamma: object
    #: Isothermal sound speed and its square (isothermal gas, else None).
    sound_speed: object
    sound_speed_squared: object
    #: K and Gamma of P = K rho^Gamma (polytropic gas, else None).
    polytropic_constant: object
    polytropic_exponent: object
    minimum_density: object
    #: Pressure floor (ideal gas, else None).
    minimum_pressure: object
    #: The floor of ``_eigen_mhd._wave_speeds`` and of the eigenvector blocks.
    eigen_floor: object
    zero: object
    one: object
    minus_one: object
    inv_sqrt_two: object


def _kernel_setup(scalars, config: SimulationConfig, adjoint: bool = False) -> KernelSetup:
    """
    The setup from the leading scalar inputs of a kernel: (gamma, minimum
    density, minimum pressure, eigen floor) for the ideal gas, (sound speed,
    squared sound speed, minimum density, eigen floor) for the isothermal
    gas, (K, Gamma, minimum density, eigen floor) for the polytropic gas. The
    squared sound speed is an input because the array form squares the
    parameter before it takes the precision of the state: the square of the
    rounded sound speed differs from it by one unit in the last place.
    ``adjoint``: the setup of an adjoint kernel (``mp_derivative_rule``).
    """
    ideal_gas = config.equation_of_state == IDEAL_GAS
    polytropic = config.equation_of_state == POLYTROPIC
    gamma = minimum_pressure = sound_speed = sound_speed_squared = None
    polytropic_constant = polytropic_exponent = None
    if ideal_gas:
        gamma, minimum_density, minimum_pressure, eigen_floor = scalars[:4]
    elif polytropic:
        polytropic_constant, polytropic_exponent, minimum_density, eigen_floor = scalars[:4]
    else:
        sound_speed, sound_speed_squared, minimum_density, eigen_floor = scalars[:4]
    zero = minimum_density - minimum_density
    riemann_solver = config.solver_config.riemann_solver
    if riemann_solver == RIEMANN_BY_EOS:
        riemann_solver = HLLEM_T
        if ideal_gas:
            riemann_solver = HLLD_BOUNDED if config.mhd else HLLC
    return KernelSetup(
        riemann_solver=riemann_solver,
        mhd=config.mhd,
        ideal_gas=ideal_gas,
        polytropic=polytropic,
        frozen_weights=config.solver_config.weno_ad_frozen_weights,
        correction_ramp=config.solver_config.correction_ramp,
        basis_blend=config.mhd and config.solver_config.basis_blend,
        smooth_limiters=config.solver_config.smooth_limiters,
        mp_derivative_rule=adjoint,
        gamma=gamma,
        sound_speed=sound_speed,
        sound_speed_squared=sound_speed_squared,
        polytropic_constant=polytropic_constant,
        polytropic_exponent=polytropic_exponent,
        minimum_density=minimum_density,
        minimum_pressure=minimum_pressure,
        eigen_floor=eigen_floor,
        zero=zero,
        one=zero + 1.0,
        minus_one=zero - 1.0,
        inv_sqrt_two=zero + (1.0 / 2.0**0.5),
    )


# ============================== containers ===================================


class Primitives(NamedTuple):
    """
    The primitive variables V = (rho, v, B_y, B_z, P) of one cell or face side
    (B_y = B_z = 0.0 in the hydrodynamic form).
    """

    rho: object
    vx: object
    vy: object
    vz: object
    By: object
    Bz: object
    P: object


class InterfaceState(NamedTuple):
    """The interface state of the basis. Its velocity is not needed (module docstring)."""

    rho: object
    Bx: object
    By: object
    Bz: object
    a2: object


class Basis(NamedTuple):
    """
    The coefficients of the products L T (rows) and T^-1 R (columns), T the
    transformation from primitive to linearised conserved variables, in the
    frame of the transverse field direction (bt_y, bt_z).
    """

    bt_y: object
    bt_z: object
    fast_from_thermal: object
    fast_from_field: object
    fast_from_normal: object
    fast_from_parallel: object
    slow_from_thermal: object
    slow_from_field: object
    slow_from_normal: object
    slow_from_parallel: object
    alfven_from_velocity: object
    alfven_from_field: object
    entropy_from_density: object
    a2_inv: object
    a_f: object
    a_s: object
    sgn_bx: object
    inv_rho: object
    normal_from_fast: object
    normal_from_slow: object
    field_from_fast: object
    field_from_slow: object
    field_from_alfven: object
    energy_from_fast: object
    energy_from_slow: object
    By: object
    Bz: object


class HydrodynamicBasis(NamedTuple):
    """
    The coefficients of L T and T^-1 R for the Euler waves at the interface
    state (``_hydrodynamic_characteristic_variables``).
    """

    #: a, a^2 and 1 / a^2 (ideal gas) of the interface state.
    a: object
    a2: object
    a2_inv: object
    #: rho_bar / (2 a), rho_bar and 1 / rho_bar.
    half_rho_over_a: object
    rho: object
    inv_rho: object


class FluxState(NamedTuple):
    """
    A state with what the fluxes need. ``U`` and ``F`` are tuples of the
    components that carry a flux (``_components``); the speeds are None where
    they were left out.
    """

    V: Primitives
    U: Tuple
    F: Tuple
    P_T: object
    a2: object
    c_f: object
    c_f2: object


class Limiters(NamedTuple):
    """
    What steers the limiters of the face values at one face
    (``_riemann_flux.Limiters``): the relative epsilon of the WENO5-Z weights
    and the shock sensor that weights the MP bounds (None: the bound itself).
    """

    relative_epsilon: object
    sigma: object


class FanState(NamedTuple):
    """A state of the HLLD fan: density, transverse velocity and field, energy, v_t . B_t."""

    rho: object
    vy: object
    vz: object
    By: object
    Bz: object
    E: object
    vB: object


# ===================== speeds, physical flux (shared) ========================


def _components(setup: KernelSetup, rho, m_x, m_y, m_z, B_y, B_z, E):
    """
    The components that carry a flux, in the order of the kernels: (rho, m_x,
    m_y, m_z, B_y, B_z(, E)) in the MHD form, (rho, m_x, m_y, m_z(, E))
    without a field; E with the ideal gas only.
    """
    field = (B_y, B_z) if setup.mhd else ()
    energy = (E,) if setup.ideal_gas else ()
    return (rho, m_x, m_y, m_z) + field + energy


def _barotropic_pressure(rho, setup: KernelSetup):
    """P = c_s^2 rho (isothermal) or K rho^Gamma (polytropic)."""
    if setup.polytropic:
        return setup.polytropic_constant * rho**setup.polytropic_exponent
    return setup.sound_speed_squared * rho


def _sound_speed_squared(rho, P, setup: KernelSetup):
    """a^2 = gamma P / rho (ideal gas), c_s^2 (isothermal) or Gamma K rho^(Gamma - 1) (polytropic)."""
    if setup.ideal_gas:
        return setup.gamma * P / rho
    if setup.polytropic:
        exponent = setup.polytropic_exponent
        return exponent * setup.polytropic_constant * rho ** (exponent - 1.0)
    return setup.sound_speed_squared


def _wave_speeds(rho, B_x, B_y, B_z, a2, setup: KernelSetup, slow: bool = True):
    """
    The statements of ``_eigen_mhd._wave_speeds`` (the one fast-speed formula
    of the scheme), with the floors of that function: (c_f, c_s, c_f^2,
    c_s^2), or (c_f, c_f^2) with ``slow`` off.
    """
    zero, eps = setup.zero, setup.eigen_floor
    b_sq_over_rho = (B_x * B_x + B_y * B_y + B_z * B_z) / rho
    bx_sq_over_rho = (B_x * B_x) / rho
    discriminant = (b_sq_over_rho + a2) ** 2 - 4.0 * bx_sq_over_rho * a2
    root = jnp.sqrt(jnp.maximum(jnp.maximum(zero, discriminant), eps))
    c_f2 = jnp.maximum(jnp.maximum(zero, 0.5 * (b_sq_over_rho + a2 + root)), eps)
    c_f = jnp.sqrt(c_f2)
    if not slow:
        return c_f, c_f2
    c_s2 = jnp.maximum(jnp.maximum(zero, 0.5 * (b_sq_over_rho + a2 - root)), eps)
    return c_f, jnp.sqrt(c_s2), c_f2, c_s2


def _flux_state(V: Primitives, B_x, setup: KernelSetup, speeds: bool = True) -> FluxState:
    """
    Conserved variables, physical flux, total pressure and fast speed of the
    primitive state V with the normal field B_x. ``speeds`` off leaves out
    a^2 and the fast speed (the cells of the cell-flux correction).
    """
    rho, v_x, v_y, v_z, B_y, B_z, P = V
    E = F_E = None
    if setup.mhd:
        B2 = B_x * B_x + B_y * B_y + B_z * B_z
        P_T = P + 0.5 * B2
        if setup.ideal_gas:
            v2 = v_x * v_x + v_y * v_y + v_z * v_z
            E = P / (setup.gamma - 1.0) + 0.5 * rho * v2 + 0.5 * B2
            F_E = (E + P_T) * v_x - (v_x * B_x + v_y * B_y + v_z * B_z) * B_x
    else:
        P_T = P
        if setup.ideal_gas:
            v2 = v_x * v_x + v_y * v_y + v_z * v_z
            E = P / (setup.gamma - 1.0) + 0.5 * rho * v2
            F_E = (E + P_T) * v_x
    U = _components(setup, rho, rho * v_x, rho * v_y, rho * v_z, B_y, B_z, E)
    F = _components(
        setup,
        rho * v_x,
        rho * v_x * v_x + P_T - B_x * B_x,
        rho * v_x * v_y - B_x * B_y,
        rho * v_x * v_z - B_x * B_z,
        B_y * v_x - B_x * v_y,
        B_z * v_x - B_x * v_z,
        F_E,
    )
    if not speeds:
        return FluxState(V, U, F, P_T, None, None, None)
    a2 = _sound_speed_squared(rho, P, setup)
    c_f, c_f2 = _fast_speed(rho, B_x, B_y, B_z, a2, setup)
    return FluxState(V, U, F, P_T, a2, c_f, c_f2)


def _fast_speed(rho, B_x, B_y, B_z, a2, setup: KernelSetup):
    """The fast speed and its square (``_wave_speeds``); without a field a and a^2."""
    if not setup.mhd:
        return jnp.sqrt(a2), a2
    return _wave_speeds(rho, B_x, B_y, B_z, a2, setup, slow=False)


# ========================= 1. cell primitives ================================


def _cell_primitives(q, setup: KernelSetup) -> Tuple[Primitives, object]:
    """
    The primitive variables and the normal field of one cell from its
    conserved variables q = (rho, m_x, m_y, m_z, B_x, B_y, B_z(, E)), without
    a field (rho, m_x, m_y, m_z(, E)): the density raised to its floor, the
    momentum and the energy kept, the pressure raised to its floor.
    """
    rho = jnp.maximum(q[0], setup.minimum_density)
    m_x, m_y, m_z = q[1:4]
    B_x, B_y, B_z = q[4:7] if setup.mhd else (0.0, 0.0, 0.0)
    v_x, v_y, v_z = m_x / rho, m_y / rho, m_z / rho
    if setup.ideal_gas:
        thermal = q[-1] - 0.5 * (m_x * v_x + m_y * v_y + m_z * v_z)
        if setup.mhd:
            thermal = thermal - 0.5 * (B_x * B_x + B_y * B_y + B_z * B_z)
        P = jnp.maximum((setup.gamma - 1.0) * thermal, setup.minimum_pressure)
    else:
        P = _barotropic_pressure(rho, setup)
    return Primitives(rho, v_x, v_y, v_z, B_y, B_z, P), B_x


# ================= 2. interface state, characteristic basis ==================


def _interface_state(
    V_i: Primitives, V_ip1: Primitives, B_x_i, B_x_ip1, setup: KernelSetup
) -> InterfaceState:
    """The arithmetic mean of the cells i and i + 1, a^2 from the mean pressure."""
    rho = jnp.maximum(0.5 * (V_i.rho + V_ip1.rho), setup.minimum_density)
    a2 = _sound_speed_squared(rho, 0.5 * (V_i.P + V_ip1.P), setup)
    return InterfaceState(
        rho,
        0.5 * (B_x_i + B_x_ip1),
        0.5 * (V_i.By + V_ip1.By),
        0.5 * (V_i.Bz + V_ip1.Bz),
        a2,
    )


def _safe_sqrt(x, setup: KernelSetup):
    """``diff_safe_sqrt`` of the eigenvector modules."""
    return jnp.sqrt(jnp.maximum(x, setup.eigen_floor))


def _characteristic_basis(bar: InterfaceState, setup: KernelSetup) -> Basis:
    """
    The coefficients of the characteristic projection at the interface state:
    the mode weights a_f, a_s of ``_eigenvector_blocks`` (from the squared
    speeds of ``_wave_speeds``; no rounded root is squared) and the entries
    of L T and T^-1 R that do not vanish.
    """
    zero, one, eps = setup.zero, setup.one, setup.eigen_floor
    rho, B_x, B_y, B_z, a2 = bar
    c_f, c_s, c_f2, c_s2 = _wave_speeds(rho, B_x, B_y, B_z, a2, setup)
    if setup.ideal_gas:
        a = _safe_sqrt(jnp.maximum(zero, a2), setup)
    else:
        a = setup.sound_speed

    bt2 = B_y * B_y + B_z * B_z
    sgn_bx = jnp.where(B_x >= 0.0, one, setup.minus_one)
    bt2_safe = jnp.maximum(bt2, eps)
    bt_y = jnp.where(bt2 >= eps, B_y / jnp.sqrt(bt2_safe), setup.inv_sqrt_two)
    bt_z = jnp.where(bt2 >= eps, B_z / jnp.sqrt(bt2_safe), setup.inv_sqrt_two)

    # the statements of ``_eigen_mhd._mode_weightings``
    denom = c_f2 - c_s2
    root_denom = _safe_sqrt(jnp.maximum(denom, eps), setup)
    a_f = _safe_sqrt(jnp.maximum(zero, a2 - c_s2), setup) / root_denom
    a_s = _safe_sqrt(jnp.maximum(zero, c_f2 - a2), setup) / root_denom
    norm = jnp.sqrt(a_f * a_f + a_s * a_s)
    a_f = jnp.where(denom >= eps, a_f / norm, setup.inv_sqrt_two)
    a_s = jnp.where(denom >= eps, a_s / norm, setup.inv_sqrt_two)

    sqrt_rho = _safe_sqrt(rho, setup)
    a2_inv = jnp.where(a2 > 0.0, 1.0 / a2, zero)
    half_a2_inv = 0.5 * a2_inv
    momentum_fast = rho * (a_f * c_f)
    momentum_slow = rho * (a_s * c_s)
    if setup.ideal_gas:
        # thermal variable P
        fast_from_thermal = half_a2_inv * a_f
        slow_from_thermal = half_a2_inv * a_s
        entropy_from_density = jnp.where(a2 > 0.0, one, zero)
        gam2 = (setup.gamma - 2.0) / (setup.gamma - 1.0)
        energy_from_fast = a_f * (c_f2 - gam2 * a2)
        energy_from_slow = a_s * (c_s2 - gam2 * a2)
    else:
        # thermal variable rho
        fast_from_thermal = half_a2_inv * (a_f * a2)
        slow_from_thermal = half_a2_inv * (a_s * a2)
        entropy_from_density = energy_from_fast = energy_from_slow = None
    inv_rho = 1.0 / rho
    inv_sqrt_rho = 1.0 / sqrt_rho
    return Basis(
        bt_y=bt_y,
        bt_z=bt_z,
        fast_from_thermal=fast_from_thermal,
        fast_from_field=half_a2_inv * (a * a_s * sqrt_rho),
        fast_from_normal=half_a2_inv * momentum_fast,
        fast_from_parallel=half_a2_inv * (sgn_bx * momentum_slow),
        slow_from_thermal=slow_from_thermal,
        slow_from_field=half_a2_inv * (a * a_f * sqrt_rho),
        slow_from_normal=half_a2_inv * momentum_slow,
        slow_from_parallel=half_a2_inv * (sgn_bx * momentum_fast),
        alfven_from_velocity=-0.5 * rho,
        alfven_from_field=0.5 * (sgn_bx * sqrt_rho),
        entropy_from_density=entropy_from_density,
        a2_inv=a2_inv,
        a_f=a_f,
        a_s=a_s,
        sgn_bx=sgn_bx,
        inv_rho=inv_rho,
        normal_from_fast=inv_rho * (a_f * c_f),
        normal_from_slow=inv_rho * (a_s * c_s),
        field_from_fast=inv_sqrt_rho * (a * a_s),
        field_from_slow=inv_sqrt_rho * (a * a_f),
        field_from_alfven=inv_sqrt_rho * sgn_bx,
        energy_from_fast=energy_from_fast,
        energy_from_slow=energy_from_slow,
        By=B_y,
        Bz=B_z,
    )


def _zero_safe_sqrt(x, setup: KernelSetup):
    """``_eigen_mhd_baro.zero_safe_sqrt`` (derivative zero at x <= 0), with the typed constants of a kernel."""
    nonpositive = x <= 0.0
    return jnp.where(nonpositive, setup.zero, jnp.sqrt(jnp.where(nonpositive, setup.one, x)))


def _basis_weight(bar: InterfaceState, setup: KernelSetup):
    """mu = clip(|B_t| / (BASIS_BLEND |B|), 0, 1), 1 where B = 0 (``_riemann_flux._basis_weight``)."""
    B_t2 = bar.By * bar.By + bar.Bz * bar.Bz
    B2 = bar.Bx * bar.Bx + B_t2
    mu = jnp.clip(
        _floored_ratio(_zero_safe_sqrt(B_t2, setup), BASIS_BLEND * _zero_safe_sqrt(B2, setup)), 0.0, 1.0
    )
    return jnp.where(B2 > 0.0, mu, setup.one)


def _characteristic_variables(V: Primitives, basis: Basis, setup: KernelSetup) -> Tuple:
    """
    w = L T V, the characteristic variables of the primitive state of one
    cell (in place of ``_linearised_conserved`` followed by the rows): in the
    order of the eigenvector modules, fast-, Alfven-, slow-, (entropy,)
    slow+, Alfven+, fast+.
    """
    b = basis
    thermal = V.P if setup.ideal_gas else V.rho
    v_par = b.bt_y * V.vy + b.bt_z * V.vz
    v_perp = b.bt_z * V.vy - b.bt_y * V.vz
    b_par = b.bt_y * V.By + b.bt_z * V.Bz
    b_perp = b.bt_z * V.By - b.bt_y * V.Bz
    even_fast = b.fast_from_thermal * thermal + b.fast_from_field * b_par
    odd_fast = b.fast_from_normal * V.vx - b.fast_from_parallel * v_par
    even_slow = b.slow_from_thermal * thermal - b.slow_from_field * b_par
    odd_slow = b.slow_from_normal * V.vx + b.slow_from_parallel * v_par
    even_alfven = b.alfven_from_velocity * v_perp
    odd_alfven = b.alfven_from_field * b_perp
    minus = (even_fast - odd_fast, even_alfven - odd_alfven, even_slow - odd_slow)
    plus = (even_slow + odd_slow, even_alfven + odd_alfven, even_fast + odd_fast)
    if setup.ideal_gas:
        return minus + (b.entropy_from_density * V.rho - b.a2_inv * V.P,) + plus
    return minus + plus


def _hydrodynamic_basis(bar: InterfaceState, setup: KernelSetup) -> HydrodynamicBasis:
    """The coefficients of the Euler waves at the interface state (a = c_s for the isothermal gas)."""
    a2 = bar.a2
    a = setup.sound_speed if setup.sound_speed is not None else jnp.sqrt(a2)
    a2_inv = 1.0 / a2 if setup.ideal_gas else None
    return HydrodynamicBasis(a, a2, a2_inv, 0.5 * bar.rho / a, bar.rho, 1.0 / bar.rho)


def _hydrodynamic_characteristic_variables(V: Primitives, basis: HydrodynamicBasis, setup: KernelSetup) -> Tuple:
    """
    w = L T V for the Euler waves (``_riemann_flux._hydrodynamic_characteristic_basis``
    times the linearisation): with rho_bar, a of the interface state,

        w^-+ = P / (2 a^2) -+ rho_bar u / (2 a)   (ideal gas),   rho / 2 -+ rho_bar u / (2 a)   (barotropic),
        w^e  = rho - P / a^2   (ideal gas),        w^t = rho_bar v_t,

    in the order u - a, (entropy,) shear y, shear z, u + a.
    """
    b = basis
    thermal = 0.5 * (b.a2_inv * V.P) if setup.ideal_gas else 0.5 * V.rho
    acoustic = b.half_rho_over_a * V.vx
    entropy = (V.rho - b.a2_inv * V.P,) if setup.ideal_gas else ()
    return (thermal - acoustic,) + entropy + (b.rho * V.vy, b.rho * V.vz, thermal + acoustic)


def _primitives_from_hydrodynamic_characteristic(w, basis: HydrodynamicBasis, setup: KernelSetup) -> Primitives:
    """
    V = T^-1 R w for the Euler waves, by the sum S and the difference D of the
    two sound waves: u = a D / rho_bar, v_t = w^t / rho_bar, and P = a^2 S,
    rho = S + w^e (ideal gas) or rho = S (barotropic: the pressure is set by
    the caller, None here).
    """
    b = basis
    minus, plus = w[0], w[-1]
    shear_y, shear_z = w[-3], w[-2]
    total, difference = plus + minus, plus - minus
    v_x = b.a * b.inv_rho * difference
    if setup.ideal_gas:
        return Primitives(total + w[1], v_x, b.inv_rho * shear_y, b.inv_rho * shear_z, 0.0, 0.0, b.a2 * total)
    return Primitives(total, v_x, b.inv_rho * shear_y, b.inv_rho * shear_z, 0.0, 0.0, None)


def _primitives_from_characteristic(w, basis: Basis, setup: KernelSetup) -> Primitives:
    """
    V = T^-1 R w (in place of the columns followed by
    ``_primitives_from_linearised``), by the sums S and differences D of the
    wave pairs:

        rho = a_f S_f + a_s S_s (+ w_entropy),
        v_x = (a_f c_f D_f + a_s c_s D_s) / rho_bar,
        v_par = sgn(B_x) (a_f c_f D_s - a_s c_s D_f) / rho_bar,
        v_perp = -S_a / rho_bar,
        B_par = a (a_s S_f - a_f S_s) / sqrt(rho_bar),
        B_perp = sgn(B_x) D_a / sqrt(rho_bar),
        P = (gamma - 1) (a_f (c_f^2 - g a^2) S_f + a_s (c_s^2 - g a^2) S_s
                         - B_y,bar B_y - B_z,bar B_z),  g = (gamma - 2) / (gamma - 1).

    The isothermal pressure is set by the caller (None here).
    """
    b = basis
    if setup.ideal_gas:
        fast_minus, alfven_minus, slow_minus, entropy, slow_plus, alfven_plus, fast_plus = w
    else:
        fast_minus, alfven_minus, slow_minus, slow_plus, alfven_plus, fast_plus = w
    sum_fast, difference_fast = fast_plus + fast_minus, fast_plus - fast_minus
    sum_slow, difference_slow = slow_plus + slow_minus, slow_plus - slow_minus
    sum_alfven, difference_alfven = alfven_plus + alfven_minus, alfven_plus - alfven_minus
    v_par = b.sgn_bx * (b.normal_from_fast * difference_slow - b.normal_from_slow * difference_fast)
    v_perp = -b.inv_rho * sum_alfven
    b_par = b.field_from_fast * sum_fast - b.field_from_slow * sum_slow
    b_perp = b.field_from_alfven * difference_alfven
    rho = b.a_f * sum_fast + b.a_s * sum_slow
    v_x = b.normal_from_fast * difference_fast + b.normal_from_slow * difference_slow
    v_y = b.bt_y * v_par + b.bt_z * v_perp
    v_z = b.bt_z * v_par - b.bt_y * v_perp
    B_y = b.bt_y * b_par + b.bt_z * b_perp
    B_z = b.bt_z * b_par - b.bt_y * b_perp
    P = None
    if setup.ideal_gas:
        rho = rho + entropy
        P = (setup.gamma - 1.0) * (
            b.energy_from_fast * sum_fast + b.energy_from_slow * sum_slow - b.By * B_y - b.Bz * B_z
        )
    return Primitives(rho, v_x, v_y, v_z, B_y, B_z, P)


# ============================= 3. face states ================================


def _minmod2(a, b):
    """minmod of two values (zero unless both have one sign), by minima and maxima."""
    return jnp.maximum(jnp.minimum(a, b), 0.0) + jnp.minimum(jnp.maximum(a, b), 0.0)


def _minmod4(a, b, c, d):
    """minmod of four values."""
    smallest = jnp.minimum(jnp.minimum(a, b), jnp.minimum(c, d))
    largest = jnp.maximum(jnp.maximum(a, b), jnp.maximum(c, d))
    return jnp.maximum(smallest, 0.0) + jnp.minimum(largest, 0.0)


def _stencil_differences(w0, w1, w2, w3, w4, w5):
    """First and second differences of the six stencil values (shared by the two sides)."""
    e1, e2, e3, e4, e5 = w1 - w0, w2 - w1, w3 - w2, w4 - w3, w5 - w4
    return (e1, e2, e3, e4, e5), (e2 - e1, e3 - e2, e4 - e3, e5 - e4)


def _mp_bounded_pair(u_L, u_R, u, differences=None, sigma=None, derivative_rule: bool = False):
    """
    The monotonicity-preserving bound (``_mp_limit``, alpha = 4) of the two
    face values of the interface between the cells u[2] and u[3]; u holds the
    six stencil values. The two sides share the median bounds of the face and
    the stencil differences. With ``derivative_rule`` the derivative is that
    of the array form: the kept value wherever it lies within
    ``MP_DERIVATIVE_TOLERANCE`` rounding units of the kept interval (the
    primal is the bounded value). With the shock sensor ``sigma`` of the
    smooth limiters the bound is weighted, MP(u) + sigma (u - MP(u))
    (``_riemann_flux._mp_bounded_pair``).
    """
    alpha = 4.0
    w0, w1, w2, w3, w4, w5 = u
    if differences is None:
        differences = _stencil_differences(w0, w1, w2, w3, w4, w5)
    (_, e2, e3, e4, _), (d1, d2, d3, d4) = differences
    d_m4_face = _minmod4(4.0 * d2 - d3, 4.0 * d3 - d2, d2, d3)
    u_md = 0.5 * ((w2 + w3) - d_m4_face)
    lower_md = jnp.minimum(jnp.minimum(w2, w3), u_md)
    upper_md = jnp.maximum(jnp.maximum(w2, w3), u_md)
    magnitude = jnp.maximum(jnp.abs(w2), jnp.abs(w3))

    # the derivative keeps the value within the rounding of the precision (``_riemann_flux._mp_limit``)
    rounding = max(1e-20, (MP_DERIVATIVE_TOLERANCE * jnp.finfo(jnp.result_type(u_L)).eps) ** 2)

    def one_side(value, um1, u0, backward, forward, d_m, d_0):
        magnitude2 = jnp.maximum(jnp.abs(um1), magnitude) ** 2
        scale = magnitude2 * 1e-20 + EPSILON_FLOOR
        upwind_slope = alpha * backward
        u_mp = u0 + _minmod2(forward, upwind_slope)
        deviation = (value - u0) * (value - u_mp)
        keep = deviation <= scale
        d_m4_m = _minmod4(4.0 * d_m - d_0, 4.0 * d_0 - d_m, d_m, d_0)
        u_ul = u0 + upwind_slope
        u_lc = u0 + 0.5 * backward + (4.0 / 3.0) * d_m4_m
        u_min = jnp.maximum(lower_md, jnp.minimum(jnp.minimum(u0, u_ul), u_lc))
        u_max = jnp.minimum(upper_md, jnp.maximum(jnp.maximum(u0, u_ul), u_lc))
        bounded = jnp.where(keep, value, jnp.minimum(jnp.maximum(value, u_min), u_max))
        if derivative_rule:
            differentiated = jnp.where(deviation <= magnitude2 * rounding + EPSILON_FLOOR, value, bounded)
            bounded = jax.lax.stop_gradient(bounded) + (differentiated - jax.lax.stop_gradient(differentiated))
        if sigma is None:
            return bounded
        return bounded + sigma * (value - bounded)

    return (
        one_side(u_L, w1, w2, e2, e3, d1, d2),
        one_side(u_R, w4, w3, -e4, -e3, d4, d3),
    )


def _weno5z_point_pair(w2, w3, differences, epsilon, frozen_weights: bool):
    """
    The WENO5-Z point values of the two sides of the face between w2 and w3
    (``_weno5z_point_interpolation`` for both sides), written with the
    stencil differences: both values are the mean of w2 and w3 less a
    weighted second difference. With ``frozen_weights`` the weights are
    constants of the differentiation.
    """
    (e1, e2, e3, e4, e5), (d1, d2, d3, d4) = differences
    half_sum = 0.5 * (w2 + w3)
    curvature1, curvature2, curvature3, curvature4 = (
        (13.0 / 3.0) * (d * d) for d in (d1, d2, d3, d4)
    )
    three_e3 = 3.0 * e3
    epsilon4 = 4.0 * epsilon

    def one_side(beta0, beta1, beta2, d_far, d_near, d_other):
        tau = jnp.abs(beta0 - beta2)
        alpha0 = 1.0 + _ratio(tau, beta0 + epsilon4)
        alpha1 = 10.0 * (1.0 + _ratio(tau, beta1 + epsilon4))
        alpha2 = 5.0 * (1.0 + _ratio(tau, beta2 + epsilon4))
        if frozen_weights:
            alpha0, alpha1, alpha2 = (jax.lax.stop_gradient(alpha) for alpha in (alpha0, alpha1, alpha2))
        weighted = alpha0 * (4.0 * d_near - 3.0 * d_far) + alpha1 * d_near + alpha2 * d_other
        return half_sum - 0.125 * (weighted / (alpha0 + alpha1 + alpha2))

    left = one_side(
        curvature1 + (3.0 * e2 - e1) ** 2,
        curvature2 + (e2 + e3) ** 2,
        curvature3 + (e4 - three_e3) ** 2,
        d1,
        d2,
        d3,
    )
    right = one_side(
        curvature4 + (e5 - 3.0 * e4) ** 2,
        curvature3 + (e3 + e4) ** 2,
        curvature2 + (three_e3 - e2) ** 2,
        d4,
        d3,
        d2,
    )
    return left, right


def _weno5z_face_values(w, differences, relative_epsilon, frozen_weights: bool):
    """
    The WENO5-Z values of one characteristic variable at the two sides of the
    face; w holds its six stencil values. The epsilon of the weights is
    ``relative_epsilon`` (``Limiters.relative_epsilon``) times the largest
    square in the stencil.
    """
    scale2 = w[0] * w[0]
    for value in w[1:]:
        scale2 = jnp.maximum(scale2, value * value)
    epsilon = relative_epsilon * scale2 + EPSILON_FLOOR
    return _weno5z_point_pair(w[2], w[3], differences, epsilon, frozen_weights)


def _limiters(sigma, setup: KernelSetup) -> Limiters:
    """
    The limiters of the face values at one face (``_riemann_flux._limiters``):
    the default ones, or with the smooth limiters and the shock sensor
    ``sigma`` of the face

        epsilon_rel = exp((1 - sigma) ln(1e-6) + sigma ln(1e-2))

    and the MP bounds weighted by sigma.
    """
    if not setup.smooth_limiters:
        return Limiters(WENO_EPSILON_RELATIVE, None)
    log_sharp = math.log(WENO_EPSILON_RELATIVE)
    log_smooth = math.log(WENO_EPSILON_RELATIVE_SMOOTH)
    return Limiters(jnp.exp(log_sharp + sigma * (log_smooth - log_sharp)), sigma)


def _admissible(
    V_face: Primitives, V_own: Primitives, V_other: Primitives, setup: KernelSetup
) -> Primitives:
    """
    Scales the face state toward its own cell until its density (and
    pressure) is at least half the smaller of the two adjacent cell values.
    """
    one = setup.one
    rho_floor = 0.5 * jnp.minimum(V_own.rho, V_other.rho)
    vartheta = jnp.where(
        V_face.rho < rho_floor,
        _floored_ratio(V_own.rho - rho_floor, V_own.rho - V_face.rho),
        one,
    )
    if setup.ideal_gas:
        P_floor = 0.5 * jnp.minimum(V_own.P, V_other.P)
        vartheta_P = jnp.where(
            V_face.P < P_floor,
            _floored_ratio(V_own.P - P_floor, V_own.P - V_face.P),
            one,
        )
        vartheta = jnp.minimum(vartheta, vartheta_P)
    vartheta = jnp.clip(vartheta, 0.0, 1.0)
    return Primitives(
        *(own + vartheta * (face - own) if setup.mhd or n not in (4, 5) else own
          for n, (face, own) in enumerate(zip(V_face, V_own)))
    )


def _characteristic_stencils(V, basis, setup: KernelSetup) -> Tuple:
    """Per characteristic variable its six stencil values, from the primitives V of the cells i - 2 ... i + 3."""
    if setup.mhd:
        w = [_characteristic_variables(V_cell, basis, setup) for V_cell in V]
    else:
        w = [_hydrodynamic_characteristic_variables(V_cell, basis, setup) for V_cell in V]
    return tuple(zip(*w))


def _wave_face_values(wave, limiters: Limiters, setup: KernelSetup) -> Tuple:
    """The two face values of one characteristic variable from its six stencil values: WENO5-Z, MP bound."""
    differences = _stencil_differences(*wave)
    left, right = _weno5z_face_values(wave, differences, limiters.relative_epsilon, setup.frozen_weights)
    return _mp_bounded_pair(left, right, wave, differences, limiters.sigma, setup.mp_derivative_rule)


def _face_states(V, basis, mu, limiters: Limiters, setup: KernelSetup) -> Tuple[Primitives, Primitives]:
    """
    The two primitive states at the face i + 1/2 from the primitives V of the
    cells i - 2 ... i + 3: WENO5-Z of the characteristic variables with the
    monotonicity-preserving bound, then ``_face_states_of_waves``.
    """
    stencils = _characteristic_stencils(V, basis, setup)
    w_L, w_R = zip(*(_wave_face_values(wave, limiters, setup) for wave in stencils))
    return _face_states_of_waves(w_L, w_R, V, basis, mu, limiters, setup)


def _face_states_of_waves(
    w_L, w_R, V, basis, mu, limiters: Limiters, setup: KernelSetup
) -> Tuple[Primitives, Primitives]:
    """
    The two primitive states at the face from the face values w_L, w_R of the
    characteristic variables: back to primitives (``_raw_face_states``), with
    the basis blend blended with the component-wise values
    (``_blended_face_states``, basis weight ``mu``), then
    ``_bounded_face_states``.
    """
    V_L, V_R = _raw_face_states(w_L, w_R, basis, setup)
    if setup.basis_blend:
        V_L, V_R = _blended_face_states(V_L, V_R, _component_face_values(V, limiters, setup), mu, setup)
    return _bounded_face_states(V_L, V_R, V, limiters.sigma, setup)


def _component_face_values(V, limiters: Limiters, setup: KernelSetup) -> Tuple:
    """Per primitive component of ``_bounded_component`` the WENO5-Z values with the MP bound of its cell values."""
    components = range(_num_bounded_components(setup))
    return tuple(_wave_face_values(tuple(V_cell[index] for V_cell in V), limiters, setup) for index in components)


def _blended_face_states(V_L, V_R, components, mu, setup: KernelSetup) -> Tuple[Primitives, Primitives]:
    """
    V = V^c + mu (V - V^c) on both sides where mu < 1, V itself where mu = 1
    (``_riemann_flux._blended_with_components``), V^c the component-wise
    values ``components`` (every component the gas carries), mu the basis
    weight.
    """
    blended_L, blended_R = list(V_L), list(V_R)
    for index, (left, right) in enumerate(components):
        blended_L[index] = jnp.where(mu < 1.0, left + mu * (V_L[index] - left), V_L[index])
        blended_R[index] = jnp.where(mu < 1.0, right + mu * (V_R[index] - right), V_R[index])
    return Primitives(*blended_L), Primitives(*blended_R)


def _raw_face_states(w_L, w_R, basis, setup: KernelSetup) -> Tuple[Primitives, Primitives]:
    """The face values of the characteristic variables back to primitives (the pressure None for a barotropic gas)."""
    if setup.mhd:
        return _primitives_from_characteristic(w_L, basis, setup), _primitives_from_characteristic(w_R, basis, setup)
    return (
        _primitives_from_hydrodynamic_characteristic(w_L, basis, setup),
        _primitives_from_hydrodynamic_characteristic(w_R, basis, setup),
    )


def _bounded_face_states(V_L, V_R, V, sigma, setup: KernelSetup) -> Tuple[Primitives, Primitives]:
    """
    The face states from the primitives of ``_raw_face_states``: the bound
    once more on the primitives (not on a field the form does not carry;
    weighted by the shock sensor ``sigma`` of the smooth limiters, else None),
    the barotropic pressure, the admissibility scaling. The pressure of the
    polytropic gas is P(rho) of the admissible density (before the scaling the
    density can be negative).
    """
    bounded = [
        _bounded_component(index, V_L[index], V_R[index], tuple(V_cell[index] for V_cell in V), sigma, setup)
        for index in range(_num_bounded_components(setup))
    ]
    return _admissible_face_states([pair[0] for pair in bounded], [pair[1] for pair in bounded], V[2], V[3], setup)


def _num_bounded_components(setup: KernelSetup) -> int:
    """The primitive components of ``_bounded_component`` (all but the pressure of a barotropic gas)."""
    return 7 if setup.ideal_gas else 6


def _bounded_component(index: int, left, right, cells, sigma, setup: KernelSetup) -> Tuple:
    """
    The MP bound of the two face values of the primitive component ``index``
    with its six cell values (weighted by the shock sensor ``sigma`` of the
    smooth limiters, else None); a field the form does not carry is kept.
    """
    if setup.mhd or index not in (4, 5):
        return _mp_bounded_pair(left, right, cells, None, sigma, setup.mp_derivative_rule)
    return left, right


def _admissible_face_states(bounded_L, bounded_R, V_i, V_ip1, setup: KernelSetup) -> Tuple[Primitives, Primitives]:
    """The face states from the bounded components: the barotropic pressure, the admissibility scaling."""
    bounded_L, bounded_R = list(bounded_L), list(bounded_R)
    if setup.polytropic:
        bounded_L.append(V_i.P)  # replaced below
        bounded_R.append(V_ip1.P)
    elif not setup.ideal_gas:
        bounded_L.append(setup.sound_speed_squared * bounded_L[0])
        bounded_R.append(setup.sound_speed_squared * bounded_R[0])
    V_L = _admissible(Primitives(*bounded_L), V_i, V_ip1, setup)
    V_R = _admissible(Primitives(*bounded_R), V_ip1, V_i, setup)
    if setup.polytropic:
        V_L, V_R = (V_side._replace(P=_barotropic_pressure(V_side.rho, setup)) for V_side in (V_L, V_R))
    return V_L, V_R


# ============================ 4. Riemann flux ================================


def _hll_flux(L: FluxState, R: FluxState, S_L, S_R, inv) -> Tuple:
    """F_HLL = (S_R F_L - S_L F_R + S_L S_R (U_R - U_L)) / (S_R - S_L)."""
    return tuple(
        (S_R * F_L - S_L * F_R + S_L * S_R * (U_R - U_L)) * inv
        for F_L, F_R, U_L, U_R in zip(L.F, R.F, L.U, R.U)
    )


def _anti_diffusion(mu, S_L, S_R, inv):
    """The HLLEM coefficient of a wave of speed mu (clipped into the fan)."""
    mu = jnp.clip(mu, S_L, S_R)
    return (S_R * jnp.minimum(mu, 0.0) + S_L * jnp.maximum(mu, 0.0) - S_L * S_R) * inv


def _hllem_t_flux(L: FluxState, R: FluxState, B_x, S_L, S_R, inv, setup: KernelSetup) -> Tuple:
    """
    The isothermal HLLEM flux with the two Alfven waves restored (the
    statements of the array form; components rho, m_x, m_y, m_z, B_y, B_z).
    Without a field the two shear waves at u^*, one coefficient c(u^*).
    """

    def hll_state(n):
        return (S_R * R.U[n] - S_L * L.U[n] - (R.F[n] - L.F[n])) * inv

    rho = hll_state(0)
    u = hll_state(1) / rho
    if not setup.mhd:
        c = _anti_diffusion(u, S_L, S_R, inv)
        d_rho = R.U[0] - L.U[0]
        F = list(_hll_flux(L, R, S_L, S_R, inv))
        for n in (2, 3):
            F[n] = F[n] + c * (R.U[n] - L.U[n] - hll_state(n) / rho * d_rho)
        return tuple(F)
    sqrt_rho = jnp.sqrt(rho)
    v_y = hll_state(2) / rho
    v_z = hll_state(3) / rho
    s = jnp.where(B_x >= 0.0, setup.one, setup.minus_one)

    d_rho = R.U[0] - L.U[0]
    d_v_y = (R.U[2] - L.U[2] - v_y * d_rho) / sqrt_rho
    d_v_z = (R.U[3] - L.U[3] - v_z * d_rho) / sqrt_rho
    d_B_y = R.U[4] - L.U[4]
    d_B_z = R.U[5] - L.U[5]

    c_a = jnp.abs(B_x) / sqrt_rho
    c_plus = _anti_diffusion(u + c_a, S_L, S_R, inv)
    c_minus = _anti_diffusion(u - c_a, S_L, S_R, inv)
    plus_y = 0.5 * c_plus * (d_v_y - s * d_B_y)
    minus_y = 0.5 * c_minus * (d_v_y + s * d_B_y)
    plus_z = 0.5 * c_plus * (d_v_z - s * d_B_z)
    minus_z = 0.5 * c_minus * (d_v_z + s * d_B_z)

    F = list(_hll_flux(L, R, S_L, S_R, inv))
    F[2] = F[2] + sqrt_rho * (plus_y + minus_y)
    F[3] = F[3] + sqrt_rho * (plus_z + minus_z)
    F[4] = F[4] + s * (minus_y - plus_y)
    F[5] = F[5] + s * (minus_z - plus_z)
    return tuple(F)


def _fast_alfven_gap(rho, B_x, B_y, B_z, a2, setup: KernelSetup):
    """G = rho (c_f^2 - B_x^2 / rho) >= B_t^2 without cancellation."""
    B_x2 = B_x * B_x
    B_t2 = B_y * B_y + B_z * B_z
    d = rho * a2 + B_t2 - B_x2
    r = jnp.sqrt(d * d + 4.0 * B_x2 * B_t2)
    falling = d < 0.0
    return jnp.where(
        falling, 2.0 * B_x2 * B_t2 / jnp.where(falling, r - d, setup.one), 0.5 * (d + r)
    )


def _hlld_star_state(
    side: FluxState, j, w, du, nu: float, B_x, S_M, P_T_star, Gamma, setup: KernelSetup
) -> FanState:
    """
    The state behind the outer wave of one side; nu = +1 on the left, -1 on
    the right. Without a field the star state of HLLC (v_t kept, J = 0).
    """
    V = side.V
    E = side.U[-1]
    if not setup.mhd:
        E_star = E + (du * E + nu * (side.P_T * V.vx - P_T_star * S_M)) / (w - du)
        return FanState(j / (w - du), V.vy, V.vz, 0.0, 0.0, E_star, 0.0)
    G = _fast_alfven_gap(V.rho, B_x, V.By, V.Bz, side.a2, setup)
    dP = j * du
    N = G + V.rho * (w - side.c_f) * (w + side.c_f)
    M = jnp.maximum(N - dP, G + (Gamma - 1.0) * jnp.maximum(dP, 0.0))
    positive = M > 0.0
    xi = jnp.where(positive, dP / jnp.where(positive, M, setup.one), setup.zero)
    shear = nu * (B_x / j) * xi
    v_y = V.vy + shear * V.By
    v_z = V.vz + shear * V.Bz
    B_y = (1.0 + xi) * V.By
    B_z = (1.0 + xi) * V.Bz
    rho = j / (w - du)
    vB = V.vy * V.By + V.vz * V.Bz
    vB_star = v_y * B_y + v_z * B_z
    J = nu * du * B_x + vB - vB_star
    E_star = E + (du * E + nu * (side.P_T * V.vx - P_T_star * S_M - B_x * J)) / (w - du)
    return FanState(rho, v_y, v_z, B_y, B_z, E_star, vB_star)


def _fan_flux(state: FanState, S_M, P_T_star, B_x, setup: KernelSetup) -> Tuple:
    """The physical flux of a state of the Riemann fan."""
    rho, v_y, v_z, B_y, B_z, E, vB = state
    energy_flux = (E + P_T_star) * S_M
    if setup.mhd:
        energy_flux = energy_flux - B_x * (S_M * B_x + vB)
    return _components(
        setup,
        rho * S_M,
        rho * S_M * S_M + P_T_star - B_x * B_x,
        rho * S_M * v_y - B_x * B_y,
        rho * S_M * v_z - B_x * B_z,
        B_y * S_M - B_x * v_y,
        B_z * S_M - B_x * v_z,
        energy_flux,
    )


def _hlld_bounded_flux(L: FluxState, R: FluxState, B_x, setup: KernelSetup) -> Tuple:
    """
    The HLLD flux with bounded outer speeds (ideal gas; the statements of the
    array form). Without a field the HLLC flux with the same speeds.
    """
    Gamma = 0.5 * (setup.gamma + 1.0)
    rho_L, u_L, P_T_L = L.V.rho, L.V.vx, L.P_T
    rho_R, u_R, P_T_R = R.V.rho, R.V.vx, R.P_T

    # outer speeds relative to the gas
    D = u_L - u_R
    d_L = jnp.maximum(L.c_f, R.c_f + D)
    d_R = jnp.maximum(R.c_f, L.c_f + D)
    h = 0.5 * Gamma * jnp.maximum(D, 0.0)
    D_minus = jnp.minimum(D, 0.0)
    Pi_L = Gamma * jnp.maximum(P_T_R - P_T_L + rho_R * d_R * D_minus, 0.0)
    Pi_R = Gamma * jnp.maximum(P_T_L - P_T_R + rho_L * d_L * D_minus, 0.0)
    h_L = h + 0.5 * Pi_L / (rho_R * d_R)
    h_R = h + 0.5 * Pi_R / (rho_L * d_L)
    sigma_L = jnp.minimum(
        h + jnp.sqrt(h * h + L.c_f2 + Pi_L / rho_L), h_L + jnp.sqrt(h_L * h_L + L.c_f2)
    )
    sigma_R = jnp.minimum(
        h + jnp.sqrt(h * h + R.c_f2 + Pi_R / rho_R), h_R + jnp.sqrt(h_R * h_R + R.c_f2)
    )
    w_L = jnp.maximum(d_L, jnp.maximum(u_L, sigma_L))
    w_R = jnp.maximum(d_R, jnp.maximum(-u_R, sigma_R))
    S_L = u_L - w_L
    S_R = u_R + w_R
    j_L = rho_L * w_L
    j_R = rho_R * w_R

    # middle wave, total pressure of the fan, Delta u of the two sides
    inv = 1.0 / (j_L + j_R)
    S_M = (j_L * u_L + j_R * u_R + P_T_L - P_T_R) * inv
    P_T_star = (j_R * P_T_L + j_L * P_T_R + j_L * j_R * D) * inv
    du_L = ((P_T_R - P_T_L) + j_R * D) * inv
    du_R = ((P_T_L - P_T_R) + j_L * D) * inv

    # star states
    star_L = _hlld_star_state(L, j_L, w_L, du_L, 1.0, B_x, S_M, P_T_star, Gamma, setup)
    star_R = _hlld_star_state(R, j_R, w_R, du_R, -1.0, B_x, S_M, P_T_star, Gamma, setup)
    fan = (S_M, P_T_star, B_x, setup)
    F_star_L, F_star_R = _fan_flux(star_L, *fan), _fan_flux(star_R, *fan)
    if not setup.mhd:
        out = []
        for n in range(len(L.F)):
            F = jnp.where(S_R > 0.0, F_star_R[n], R.F[n])
            F = jnp.where(S_M >= 0.0, F_star_L[n], F)
            out.append(jnp.where(S_L >= 0.0, L.F[n], F))
        return tuple(out)

    # double-star states
    s = jnp.where(B_x >= 0.0, setup.one, setup.minus_one)
    sqrt_L = jnp.sqrt(star_L.rho)
    sqrt_R = jnp.sqrt(star_R.rho)
    inv_sqrt = 1.0 / (sqrt_L + sqrt_R)
    S_star_L = S_M - jnp.abs(B_x) / sqrt_L
    S_star_R = S_M + jnp.abs(B_x) / sqrt_R

    def double_star(v_L, v_R, B_L, B_R):
        v = (sqrt_L * v_L + sqrt_R * v_R + (B_R - B_L) * s) * inv_sqrt
        B = (sqrt_L * B_R + sqrt_R * B_L + sqrt_L * sqrt_R * (v_R - v_L) * s) * inv_sqrt
        return v, B

    v_y, B_y = double_star(star_L.vy, star_R.vy, star_L.By, star_R.By)
    v_z, B_z = double_star(star_L.vz, star_R.vz, star_L.Bz, star_R.Bz)
    vB = v_y * B_y + v_z * B_z
    E_L = star_L.E - sqrt_L * (star_L.vB - vB) * s
    E_R = star_R.E + sqrt_R * (star_R.vB - vB) * s
    dstar_L = FanState(star_L.rho, v_y, v_z, B_y, B_z, E_L, vB)
    dstar_R = FanState(star_R.rho, v_y, v_z, B_y, B_z, E_R, vB)

    # the flux of the state at x / t = 0
    F_dstar_L, F_dstar_R = _fan_flux(dstar_L, *fan), _fan_flux(dstar_R, *fan)
    out = []
    for n in range(7):
        F = jnp.where(S_R > 0.0, F_star_R[n], R.F[n])
        F = jnp.where(S_star_R >= 0.0, F_dstar_R[n], F)
        F = jnp.where(S_M >= 0.0, F_dstar_L[n], F)
        F = jnp.where(S_star_L >= 0.0, F_star_L[n], F)
        out.append(jnp.where(S_L >= 0.0, L.F[n], F))
    return tuple(out)


def _riemann_flux(L: FluxState, R: FluxState, B_x, setup: KernelSetup) -> Tuple:
    """The Riemann flux of the two face states (the static choice of the solver)."""
    if setup.riemann_solver in (HLLD_BOUNDED, HLLC):
        return _hlld_bounded_flux(L, R, B_x, setup)
    S_L = jnp.minimum(L.V.vx - L.c_f, R.V.vx - R.c_f)
    S_R = jnp.maximum(L.V.vx + L.c_f, R.V.vx + R.c_f)
    S_L = jnp.minimum(S_L, 0.0)
    S_R = jnp.maximum(S_R, 0.0)
    inv = _floored_ratio(1.0, S_R - S_L)
    if setup.riemann_solver == HLLEM_T:
        return _hllem_t_flux(L, R, B_x, S_L, S_R, inv, setup)
    return _hll_flux(L, R, S_L, S_R, inv)


# ===== 5. cell-flux correction: smoothness switch or correction weight =======


def _window_not_smooth(a, b, c, d, e):
    """True where the five cell fluxes of one component are not smooth (eq. ``switch``)."""
    IS_0 = 13.0 / 12.0 * (a - 2.0 * b + c) ** 2 + 0.25 * (a - 4.0 * b + 3.0 * c) ** 2
    IS_1 = 13.0 / 12.0 * (b - 2.0 * c + d) ** 2 + 0.25 * (b - d) ** 2
    IS_2 = 13.0 / 12.0 * (c - 2.0 * d + e) ** 2 + 0.25 * (3.0 * c - 4.0 * d + e) ** 2
    IS_min = jnp.minimum(jnp.minimum(IS_0, IS_1), IS_2)
    IS_max = jnp.maximum(jnp.maximum(IS_0, IS_1), IS_2)
    return IS_max - IS_min > IS_min


def _correction_weight(rho, fall):
    """
    The weight s of the correction (``_riemann_flux._correction_weight``) from
    the densities and the velocity falls of the cells i - 2 ... i + 3.
    """
    phi, rho_min, rho_max = fall[0], rho[0], rho[0]
    for fall_m, rho_m in zip(fall[1:], rho[1:]):
        phi = jnp.maximum(phi, fall_m)
        rho_min = jnp.minimum(rho_min, rho_m)
        rho_max = jnp.maximum(rho_max, rho_m)
    s_fall = jnp.clip((FALL_OFF - phi) * (1.0 / (FALL_OFF - FALL_ON)), 0.0, 1.0)
    s_ratio = jnp.clip((RATIO_OFF - _floored_ratio(rho_max, rho_min)) * (1.0 / (RATIO_OFF - RATIO_ON)), 0.0, 1.0)
    return jnp.minimum(s_fall, s_ratio)


def _cell_flux_correction(F_RS, F, weight) -> Tuple:
    """
    F^c = F^RS + s (-Delta^2 f / 24 + 7 Delta^4 f / 5760) per component, s
    the correction weight; with ``weight`` None (the smoothness switch) the
    full correction, or F^RS where the cell fluxes of the component are not
    smooth. F holds the flux tuples of the cells i - 2 ... i + 3. The two
    differences are collected over the denominator 3840:

        -Delta^2 f / 24 + 7 Delta^4 f / 5760 = (19 outer - 137 inner) / 3840,
        outer = f_{i-2} + f_{i+3} - (f_i + f_{i+1}),
        inner = f_{i-1} + f_{i+2} - (f_i + f_{i+1}).
    """
    out = []
    for n, F_RS_n in enumerate(F_RS):
        f_m2, f_m1, f_0, f_p1, f_p2, f_p3 = (F_cell[n] for F_cell in F)
        centre = f_0 + f_p1
        outer = (f_m2 + f_p3) - centre
        inner = (f_m1 + f_p2) - centre
        if weight is not None:
            out.append(F_RS_n + weight * ((19.0 * outer - 137.0 * inner) * (1.0 / 3840.0)))
            continue
        F_c = F_RS_n + (19.0 * outer - 137.0 * inner) * (1.0 / 3840.0)
        not_smooth_left = _window_not_smooth(f_m2, f_m1, f_0, f_p1, f_p2)
        not_smooth_right = _window_not_smooth(f_m1, f_0, f_p1, f_p2, f_p3)
        out.append(jnp.where(not_smooth_left | not_smooth_right, F_RS_n, F_c))
    return tuple(out)


# ============================ 6. H-correction ================================


def _h_correction(F_c, U_L, U_R, eta_face) -> Tuple:
    """F^H = F^c - eta_face (U_R - U_L) / 2, eta_face = max(eta_i, eta_{i+1})."""
    return tuple(
        F_c_n - 0.5 * eta_face * (U_R_n - U_L_n) for F_c_n, U_L_n, U_R_n in zip(F_c, U_L, U_R)
    )


# ================================ 7. guard ===================================


def _lax_friedrichs_flux(cell: FluxState, cell_next: FluxState, a, a_next, count: int) -> Tuple:
    """
    The first ``count`` components of the first-order Lax-Friedrichs flux at
    the face between two cells, a = |v_x| + c_f their signal speeds. (The
    three-cell maximum of a is taken in ``_guard``.)
    """
    a_face = jnp.maximum(a, a_next)
    return tuple(
        0.5 * (cell.F[n] + cell_next.F[n]) - 0.5 * a_face * (cell_next.U[n] - cell.U[n])
        for n in range(count)
    )


def _pressure_of_conserved(q, B_x, setup: KernelSetup):
    """
    The pressure of a trial conserved vector q = (rho, m_x, m_y, m_z, B_y,
    B_z, E) of the guard with the normal field B_x of its cell, without
    floors; without a field q = (rho, m_x, m_y, m_z, E).
    """
    rho, m_x, m_y, m_z = q[:4]
    E = q[-1]
    m2 = m_x * m_x + m_y * m_y + m_z * m_z
    thermal = E - _floored_ratio(0.5 * m2, rho)
    if setup.mhd:
        B_y, B_z = q[4:6]
        thermal = thermal - 0.5 * (B_x * B_x + B_y * B_y + B_z * B_z)
    return (setup.gamma - 1.0) * thermal


def _budget_factors(t, g_low, l_plus, l_minus):
    """One linear bound g(q) >= 0 of the guard on the factors t = (t^+, t^-) of a cell."""
    t_plus, t_minus = t
    budget = jnp.maximum(g_low, 0.0)
    draw_plus = jnp.maximum(-l_plus, 0.0)
    draw_minus = jnp.maximum(-l_minus, 0.0)
    ratio = jnp.minimum(_floored_ratio(budget, draw_plus + draw_minus), 1.0)
    t_plus = jnp.where(draw_plus > 0.0, jnp.minimum(t_plus, ratio), t_plus)
    t_minus = jnp.where(draw_minus > 0.0, jnp.minimum(t_minus, ratio), t_minus)
    return t_plus, t_minus


def _guard(F_H, F_LF, q, rho, B2, B_x, v, a, reference_step, setup: KernelSetup) -> Tuple:
    """
    The guarded flux F = F^LF + theta (F^H - F^LF) at the face i + 1/2,
    theta = min(t^+_i, t^-_{i+1}): the statements of the array form for the
    two cells i and i + 1.

    Args:
        F_H, F_LF: The fluxes at the faces i - 1/2, i + 1/2, i + 3/2 (list
            positions 0, 1, 2): all components at i + 1/2, at the other two
            the components the bounds read (density and momentum; with the
            ideal gas all).
        q: The flux components (``_components``) of the cells i, i + 1 as
            stored (density not floored).
        rho, B2: Floored density and B^2 of the cells i - 2 ... i + 3 (the
            hole bound; None without a field, where the bound is rho >= rho_min).
        B_x: The cell-centred normal field of the cells i, i + 1.
        v: The velocities (v_x, v_y, v_z) of the cells i - 1 ... i + 2.
        a: The signal speeds of the cells i - 1 ... i + 2.
        reference_step: 1 / lambda.
    """
    count = len(F_H[0])  # the components of the bounds
    A = [tuple(F_H_n - F_LF_n for F_H_n, F_LF_n in zip(F_H[face], F_LF[face])) for face in range(3)]
    if setup.mhd:
        v_A2 = [B2_cell / rho_cell for B2_cell, rho_cell in zip(B2, rho)]

    def factors(k):
        """(t^+, t^-) of the cell i + k, k = 0 or 1."""
        updates = (
            # q_low, c_plus, c_minus
            tuple(q[k][n] - reference_step * (F_LF[k + 1][n] - F_LF[k][n]) for n in range(count)),
            tuple(-reference_step * A[k + 1][n] for n in range(count)),
            tuple(reference_step * A[k][n] for n in range(count)),
        )
        q_low, c_plus, c_minus = updates
        t = (setup.one, setup.one)

        # density with the hole bound (cell i + k is at position k + 2 of rho, B2)
        rho_lower = setup.minimum_density
        if setup.mhd:
            rho_ref = None
            for left, right in ((-1, 1), (-1, 2), (-2, 1)):
                v_A2_pair = jnp.maximum(v_A2[k + 2 + left], v_A2[k + 2 + right])
                rho_pair = jnp.minimum(rho[k + 2 + left], rho[k + 2 + right])
                rho_pair = jnp.minimum(rho_pair, _floored_ratio(B2[k + 2], v_A2_pair))
                rho_ref = rho_pair if rho_ref is None else jnp.maximum(rho_ref, rho_pair)
            rho_lower = jnp.maximum(
                setup.minimum_density, jnp.minimum(q_low[0], HOLE_FRACTION * rho_ref)
            )
        t = _budget_factors(t, q_low[0] - rho_lower, c_plus[0], c_minus[0])

        # velocity components (cell i + k is at position k + 1 of v, a)
        a3 = jnp.maximum(jnp.maximum(a[k], a[k + 1]), a[k + 2])
        for index in (1, 2, 3):
            v_m, v_0, v_p = (v[k + position][index - 1] for position in range(3))
            v_max = jnp.maximum(jnp.maximum(v_m, v_0), v_p) + 2.0 * a3
            v_min = jnp.minimum(jnp.minimum(v_m, v_0), v_p) - 2.0 * a3
            t = _budget_factors(t, *(v_max * u[0] - u[index] for u in updates))
            t = _budget_factors(t, *(u[index] - v_min * u[0] for u in updates))
        t_plus, t_minus = t

        # pressure of the ideal gas
        if setup.ideal_gas:
            P_min = setup.minimum_pressure
            P_low = _pressure_of_conserved(q_low, B_x[k], setup)

            def chord(t_side, change):
                trial = tuple(q_low[n] + 2.0 * (t_side * change[n]) for n in range(count))
                P_end = _pressure_of_conserved(trial, B_x[k], setup)
                psi = jnp.where(
                    P_end < P_min,
                    _floored_ratio(P_low - P_min, P_low - P_end),
                    setup.one,
                )
                return jnp.clip(psi, 0.0, 1.0)

            t_plus = t_plus * chord(t_plus, c_plus)
            t_minus = t_minus * chord(t_minus, c_minus)
        return t_plus, t_minus

    t_plus, _ = factors(0)
    _, t_minus = factors(1)
    theta = jnp.minimum(t_plus, t_minus)
    return tuple(F_LF_n + theta * A_n for F_LF_n, A_n in zip(F_LF[1], A[1]))


# ============================ window functions ===============================


def _window_cells(q, setup: KernelSetup) -> Tuple:
    """Step 1: the primitives V and the normal fields B_x of the cells of a window."""
    return tuple(zip(*(_cell_primitives(q_cell, setup) for q_cell in q)))


def _window_basis(V_pair, B_x_pair, setup: KernelSetup) -> Tuple:
    """
    Step 2: the characteristic basis at the interface of the cells i and
    i + 1 and the basis weight mu of the blend (None without the blend).
    """
    bar = _interface_state(V_pair[0], V_pair[1], B_x_pair[0], B_x_pair[1], setup)
    if not setup.mhd:
        return _hydrodynamic_basis(bar, setup), None
    return _characteristic_basis(bar, setup), _basis_weight(bar, setup) if setup.basis_blend else None


def _flux_of_face_states(V_L, V_R, V, B_x, face_field, eta, fall, setup: KernelSetup) -> Tuple:
    """
    Steps 4 to 6: F_H from the face states, the cells i - 2 ... i + 3, eta of
    the cells i, i + 1 and, with the ramped correction weight, the velocity
    falls of the cells i - 2 ... i + 3 (else None).
    """
    # 4. Riemann flux
    L = _flux_state(V_L, face_field, setup)
    R = _flux_state(V_R, face_field, setup)
    F_RS = _riemann_flux(L, R, face_field, setup)

    # 5. cell-flux correction with the smoothness switch or the correction weight
    cell_F = [_flux_state(V[k], B_x[k], setup, speeds=False).F for k in range(6)]
    weight = _correction_weight([V_k.rho for V_k in V], fall) if setup.correction_ramp else None
    F_c = _cell_flux_correction(F_RS, cell_F, weight)

    # 6. H-correction
    return _h_correction(F_c, L.U, R.U, jnp.maximum(eta[0], eta[1]))


def _interface_flux_of_window(q, face_field, eta, fall, sigma, setup: KernelSetup) -> Tuple:
    """
    Steps 1 to 6 at one face i + 1/2: F_H, the flux components
    (``_components``), from the state rows of the cells i - 2 ... i + 3
    (``_read_cell``), the normal field at the face (0.0 without a field), eta
    of the cells i and i + 1, the velocity falls (``velocity_fall``) of the
    cells i - 2 ... i + 3 (the ramped correction weight; else None) and the
    shock sensor of the face (the smooth limiters; else None). The flux
    kernel and its adjoint kernels (``_flux_adjoint_stage_local``) share its
    steps.
    """
    V, B_x = _window_cells(q, setup)
    basis, mu = _window_basis((V[2], V[3]), (B_x[2], B_x[3]), setup)
    V_L, V_R = _face_states(V, basis, mu, _limiters(sigma, setup), setup)
    return _flux_of_face_states(V_L, V_R, V, B_x, face_field, eta, fall, setup)


def _sum_trees(a, b):
    """The sum of two cotangent trees of one structure."""
    return jax.tree_util.tree_map(lambda x, y: x + y, a, b)


def _guarded_flux_of_window(q, outer, F_H, reference_step, setup: KernelSetup) -> Tuple:
    """
    Step 7 at one face i + 1/2: the guarded flux components from the state
    rows of the cells i - 1 ... i + 2 (``_read_cell``), the (density, B_x,
    B_y, B_z) of the cells i - 2 and i + 3 (the hole bound; empty without a
    field), F_H at the faces i - 1/2, i + 1/2, i + 3/2 (the components of
    ``_guard_counts``) and 1 / lambda. The guard kernel and its adjoint kernel
    share it.
    """
    counts = tuple(len(F_H_face) for F_H_face in F_H)

    def outer_cell(values):
        """Floored density and B^2 of the cell i - 2 or i + 3."""
        density, B_x_cell, B_y_cell, B_z_cell = values
        return (
            jnp.maximum(density, setup.minimum_density),
            B_x_cell * B_x_cell + B_y_cell * B_y_cell + B_z_cell * B_z_cell,
        )

    # The cells i - 2 ... i + 3: floored density and B^2 (the hole bound, MHD only);
    # the cells i - 1 ... i + 2: primitives, flux state, signal speed.
    rho, B2 = ([], []) if setup.mhd else (None, None)
    if setup.mhd:
        rho_cell, B2_cell = outer_cell(outer[0])
        rho.append(rho_cell)
        B2.append(B2_cell)
    cells, a, v, q_own, B_x = [], [], [], [], []
    for position, q_cell in enumerate(q):
        V, B_x_cell = _cell_primitives(q_cell, setup)
        cell = _flux_state(V, B_x_cell, setup)
        if setup.mhd:
            rho.append(V.rho)
            B2.append(B_x_cell * B_x_cell + V.By * V.By + V.Bz * V.Bz)
        cells.append(cell)
        a.append(jnp.abs(V.vx) + cell.c_f)
        v.append((V.vx, V.vy, V.vz))
        if position in (1, 2):
            q_own.append(q_cell[:4] + q_cell[5:] if setup.mhd else q_cell)
            B_x.append(B_x_cell)
    if setup.mhd:
        rho_cell, B2_cell = outer_cell(outer[1])
        rho.append(rho_cell)
        B2.append(B2_cell)

    # the faces i - 1/2, i + 1/2, i + 3/2
    F_LF = [
        _lax_friedrichs_flux(cells[face], cells[face + 1], a[face], a[face + 1], counts[face])
        for face in range(3)
    ]
    return _guard(F_H, F_LF, q_own, rho, B2, B_x, v, a, reference_step, setup)


# ============================== the kernels ==================================


class _Tiles(NamedTuple):
    """The grid of blocks of a kernel and the state slots of its components."""

    num_vars: int
    spatial_shape: Tuple[int, int, int]
    block: Tuple[int, int, int]
    grid: Tuple[int, int, int]
    #: The state rows (rho, m_x, m_y, m_z, B_x, B_y, B_z(, E)) of the sweep along the axis; without a field
    #: (rho, m_x, m_y, m_z(, E)), with ``ABSENT_ROW`` for a momentum across a 1D or 2D grid.
    rows: Tuple[int, ...]
    #: The state rows of the flux components (the rows without B_x).
    slots: Tuple[int, ...]


def _tiles(conserved_state, config: SimulationConfig, registered_variables, axis: int) -> _Tiles:
    _, spatial_shape = _shard_cells(conserved_state.shape[1:])
    block = _as_3tuple_block_shape(
        config.backend_config.pallas_block_shape, 3, spatial_shape=spatial_shape
    )
    grid = _tiling_grid(spatial_shape, block, "Riemann-flux kernel")
    if not config.mhd:
        rows = tuple(_hydro_indices_for_axis(config, registered_variables, axis))
        if config.equation_of_state != IDEAL_GAS:
            rows = rows[:-1]  # no energy row
        # 1D and 2D: no momentum across the grid
        momenta = int(config.dimensionality)
        rows = rows[: 1 + momenta] + (ABSENT_ROW,) * (3 - momenta) + rows[1 + momenta :]
        return _Tiles(int(conserved_state.shape[0]), spatial_shape, block, grid, rows, rows)
    if config.equation_of_state == IDEAL_GAS:
        rows = tuple(_mhd_indices_for_axis(config, registered_variables, axis))
    else:
        rows = tuple(_mhd_iso_indices_for_axis(config, registered_variables, axis))
    slots = rows[:4] + rows[5:]
    return _Tiles(int(conserved_state.shape[0]), spatial_shape, block, grid, rows, slots)


def _guard_counts(tiles: _Tiles, config: SimulationConfig) -> Tuple[int, int, int]:
    """
    The components of F_H that the guard reads at the faces i - 1/2, i + 1/2,
    i + 3/2: all at i + 1/2; at the other two the components of the bounds
    (density and momentum; with the ideal gas all).
    """
    num_components = len(tiles.slots)
    num_bounded = num_components if config.equation_of_state == IDEAL_GAS else 4
    return num_bounded, num_components, num_bounded


def _tile_reader(tiles: _Tiles, axis: int):
    """
    ``read(ref, row, offset)``: the values of one row of an input at the
    cells (faces) of this block shifted by ``offset`` along the sweep axis,
    periodic in the array. On the shard of a device mesh an input padded by
    a halo holds the cells of the block after it (``_shard_cells``).
    """
    nx, ny, nz = tiles.spatial_shape
    bx_, by_, bz_ = tiles.block

    def periodic(index, extent):
        # index mod extent for index >= -extent with the primitive rem: the ``%`` of jax.numpy is a jitted function,
        # whose cached inner jaxpr keeps the source of its first trace in the kernel's Triton module (see
        # ``_KERNEL_TRACEBACK``)
        return jax.lax.rem(index + extent, index.dtype.type(extent))

    ii = periodic(pl.program_id(0) * bx_ + jnp.arange(bx_)[:, None, None], nx)
    jj = periodic(pl.program_id(1) * by_ + jnp.arange(by_)[None, :, None], ny)
    kk = periodic(pl.program_id(2) * bz_ + jnp.arange(bz_)[None, None, :], nz)

    def read(ref, row, offset):
        extents = ref.shape[1:]
        if extents != tiles.spatial_shape:
            indices = [
                index + (extent - cells) // 2 for index, extent, cells in zip((ii, jj, kk), extents, (nx, ny, nz))
            ]
            if offset != 0:
                indices[axis] = periodic(indices[axis] + offset, extents[axis])
            return ref[(row, *indices)]
        if offset == 0:
            return ref[row, ii, jj, kk]
        if axis == 0:
            return ref[row, periodic(ii + offset, nx), jj, kk]
        if axis == 1:
            return ref[row, ii, periodic(jj + offset, ny), kk]
        return ref[row, ii, jj, periodic(kk + offset, nz)]

    return read


def _read_cell(read, q_ref, tiles: _Tiles, offset: int) -> Tuple:
    """The components of the state rows ``tiles.rows`` at the cells shifted by ``offset`` (0.0 for an absent row)."""
    return tuple(0.0 if row == ABSENT_ROW else read(q_ref, row, offset) for row in tiles.rows)


def _whole_array_spec(array):
    """Every block sees the whole input."""
    return pl.BlockSpec(array.shape, lambda bi, bj, bk: (0,) * array.ndim)


def _thread_traceback():
    """A traceback taken in a thread of its own: no frame of the caller's stack (only this module's line)."""
    tracebacks = []
    thread = threading.Thread(target=lambda: tracebacks.append(source_info_util.current().traceback))
    thread.start()
    thread.join()
    return tracebacks[0]


# The source of every operation that a ``pl.pallas_call`` of this module traces (the kernel, its index maps and its
# grid). The MLIR locations of the operations carry the Python call stack of their trace (jax_include_full_
# tracebacks_in_locations, on by default), and the Triton module of a kernel embeds them: one kernel called from two
# places (the stages of a step, the forward and the rematerialised forward, the sweeps of the adjoint on a mesh)
# gave two different modules, and XLA built the same kernel once per call site (counted:
# 28 instead of 20 builds in the VJP of one step on one device, 43 instead of 27 on a mesh).
_KERNEL_TRACEBACK = _thread_traceback()


def _call_site_free(kernel):
    """
    ``kernel`` traced with an empty name stack and without jit: the jitted
    functions of jax.numpy (``jnp.where``, ``%``) otherwise enter the kernel
    as calls of their cached inner jaxprs, which keep the source of their
    first trace; here every operation is traced in place with
    ``_KERNEL_TRACEBACK``.
    """

    @functools.wraps(kernel)
    def traced(*refs):
        with (
            jax.disable_jit(),
            source_info_util.user_context(_KERNEL_TRACEBACK, name_stack=source_info_util.new_name_stack()),
        ):
            return kernel(*refs)

    return traced


def _pallas_call(kernel, out_rows, tiles: _Tiles, inputs, num_scalars, dtype, config: SimulationConfig, name):
    """``pl.pallas_call`` of a kernel of this module: whole-array inputs, scalars, one output of ``out_rows`` rows."""
    compiler_params = _pallas_compiler_params(config)
    kwargs = {} if compiler_params is None else {"compiler_params": compiler_params}
    scalar_spec = pl.BlockSpec((), lambda bi, bj, bk: ())
    call = pl.pallas_call(
        _call_site_free(kernel),
        out_shape=jax.ShapeDtypeStruct((out_rows,) + tiles.spatial_shape, dtype),
        grid=tiles.grid,
        in_specs=[_whole_array_spec(array) for array in inputs[: len(inputs) - num_scalars]]
        + [scalar_spec] * num_scalars,
        out_specs=pl.BlockSpec((out_rows,) + tiles.block, lambda bi, bj, bk: (0, bi, bj, bk)),
        interpret=config.backend_config.pallas_interpret,
        name=name,
        **kwargs,
    )
    with source_info_util.user_context(_KERNEL_TRACEBACK):
        return call(*inputs)


#: The inputs of the flux kernel and of its adjoint stages next to the state (``_auxiliary_names``).
FIELD, ETA, FALL, SIGMA = "face field", "eta", "velocity fall", "limiter sensor"


def _auxiliary_names(config: SimulationConfig) -> Tuple[str, ...]:
    """
    The fields the flux kernel of the configured scheme reads next to the
    state, in the order of its inputs: the face field (MHD form), eta, the
    velocity falls (the ramped correction weight) and the shock sensor of the
    faces (the smooth limiters).
    """
    solver = config.solver_config
    names = ((FIELD,) if config.mhd else ()) + (ETA,)
    if solver.correction_ramp:
        names += (FALL,)
    if solver.smooth_limiters:
        names += (SIGMA,)
    return names


def _read_auxiliary(read, auxiliary_refs, config: SimulationConfig):
    """
    The window values of the auxiliary inputs at the faces of a block: the
    face field (None without a field), eta of the cells i and i + 1, the
    velocity falls of the cells i - 2 ... i + 3 and the shock sensor of the
    face (None where the scheme reads none).
    """
    refs = dict(zip(_auxiliary_names(config), auxiliary_refs, strict=True))
    face_field = read(refs[FIELD], 0, 0) if FIELD in refs else None
    eta = (read(refs[ETA], 0, 0), read(refs[ETA], 0, 1))
    fall = tuple(read(refs[FALL], 0, offset) for offset in range(-2, 4)) if FALL in refs else None
    sigma = read(refs[SIGMA], 0, 0) if SIGMA in refs else None
    return face_field, eta, fall, sigma


def _interface_flux_pallas_local(
    conserved_state,
    auxiliary,
    *scalars,
    config: SimulationConfig,
    registered_variables: RegisteredVariables,
    axis: int,
):
    """
    The flux kernel of one shard: steps 1 to 6 of ``_interface_flux_x``.

    Args:
        conserved_state: The conserved state (possibly halo-padded).
        auxiliary: The fields of ``_auxiliary_names`` (with the smoothness
            switch: face field and eta, without a field eta), each with a leading
            axis of length 1.
        scalars: The four scalars of ``_kernel_setup``.

    Returns:
        F_H at the faces i + 1/2 (index i): the flux components
        (``_components``) of the sweep, stacked.
    """
    tiles = _tiles(conserved_state, config, registered_variables, axis)
    auxiliary = tuple(auxiliary)

    def kernel(q_ref, *other_refs):
        auxiliary_refs = other_refs[: len(auxiliary)]
        scalar_refs, out_ref = other_refs[len(auxiliary) : -1], other_refs[-1]
        setup = _kernel_setup(tuple(ref[()] for ref in scalar_refs), config)
        read = _tile_reader(tiles, axis)
        q = [_read_cell(read, q_ref, tiles, offset) for offset in range(-2, 4)]
        face_field, eta, fall, sigma = _read_auxiliary(read, auxiliary_refs, config)
        F_H = _interface_flux_of_window(q, 0.0 if face_field is None else face_field, eta, fall, sigma, setup)
        for n, value in enumerate(F_H):
            out_ref[n, ...] = value

    inputs = (conserved_state, *auxiliary, *scalars)
    return _pallas_call(
        kernel, len(tiles.slots), tiles, inputs, len(scalars), conserved_state.dtype, config,
        f"riemann_flux_axis_{axis}",
    )


def _guard_pallas_local(
    conserved_state,
    flux_high,
    *scalars,
    config: SimulationConfig,
    registered_variables: RegisteredVariables,
    axis: int,
):
    """
    The guard kernel of one shard: step 7 of ``_interface_flux_x``.

    Args:
        conserved_state: The conserved state (possibly halo-padded).
        flux_high: F_H of the flux kernel (possibly halo-padded).
        scalars: The scalars of the flux kernel and the reference step.

    Returns:
        The guarded flux at the faces i + 1/2 (index i), shaped like the
        state (zero in the row of the normal field and in any further row).
    """
    tiles = _tiles(conserved_state, config, registered_variables, axis)
    counts = _guard_counts(tiles, config)

    def kernel(q_ref, F_H_ref, *other_refs):
        scalar_refs, out_ref = other_refs[:-1], other_refs[-1]
        *setup_scalars, reference_step = (ref[()] for ref in scalar_refs)
        setup = _kernel_setup(tuple(setup_scalars), config)
        read = _tile_reader(tiles, axis)
        q = [_read_cell(read, q_ref, tiles, offset) for offset in range(-1, 3)]
        outer_rows = (tiles.rows[0],) + tiles.rows[4:7]
        outer = [tuple(read(q_ref, row, offset) for row in outer_rows) for offset in (-2, 3)] if setup.mhd else []
        F_H = [tuple(read(F_H_ref, n, face - 1) for n in range(counts[face])) for face in range(3)]
        F = _guarded_flux_of_window(q, outer, F_H, reference_step, setup)

        zero_tile = F[0] * 0.0
        for row in range(tiles.num_vars):
            if row not in tiles.slots:
                out_ref[row, ...] = zero_tile
        for n, row in enumerate(tiles.slots):
            if row != ABSENT_ROW:
                out_ref[row, ...] = F[n]

    inputs = (conserved_state, flux_high, *scalars)
    return _pallas_call(
        kernel, tiles.num_vars, tiles, inputs, len(scalars), conserved_state.dtype, config,
        f"riemann_flux_guard_axis_{axis}",
    )


# ============================ adjoint kernels ================================
#
# The reverse mode of the two kernels with ``BackendConfig.pallas_adjoint``.
# Every face gathers the window of its forward kernel and runs ``jax.vjp`` of
# the window function against its cotangent; the cotangents of the window
# values go to one buffer row per (window position, input row). A cell is in
# the windows of six faces, so the gather kernel sums the rows of those faces
# shifted back to the cell (no scatter).


class _AdjointLayout(NamedTuple):
    """The rows of the buffers of the adjoint kernels."""

    #: The state rows the kernels read (``_Tiles.rows`` without ``ABSENT_ROW``).
    present: Tuple[int, ...]
    #: The rows of the cells i - 2 and i + 3 the guard reads (MHD: density and field; else none).
    outer: Tuple[int, ...]
    #: ``_guard_counts``.
    counts: Tuple[int, int, int]
    #: First rows in the guard buffer of the cotangents of F_H at the three faces, and of 1 / lambda.
    guard_flux_rows: Tuple[int, int, int]
    guard_step_row: int
    guard_rows: int
    #: First rows in the flux buffer of the cotangents of the face field (MHD), of eta (cells i, i + 1), of
    #: the velocity falls (cells i - 2 ... i + 3; the ramped correction weight) and of the shock sensor of the
    #: face (the smooth limiters); the number of fall rows (6 or 0) and of sensor rows (1 or 0).
    flux_field_row: int
    flux_eta_row: int
    flux_fall_row: int
    flux_sigma_row: int
    fall_rows: int
    sigma_rows: int
    flux_rows: int


def _adjoint_layout(tiles: _Tiles, config: SimulationConfig) -> _AdjointLayout:
    present = tuple(row for row in tiles.rows if row != ABSENT_ROW)
    outer = ((tiles.rows[0],) + tiles.rows[4:7]) if config.mhd else ()
    counts = _guard_counts(tiles, config)
    # guard buffer: the cells i - 1 ... i + 2, the outer cells i - 2 and i + 3, F_H, 1 / lambda
    first = 4 * len(present) + 2 * len(outer)
    guard_flux_rows = (first, first + counts[0], first + counts[0] + counts[1])
    guard_step_row = first + sum(counts)
    # flux buffer: the cells i - 2 ... i + 3, the face field, eta, the velocity falls, the shock sensor
    flux_field_row = 6 * len(present)
    flux_eta_row = flux_field_row + (1 if config.mhd else 0)
    fall_rows = 6 if config.solver_config.correction_ramp else 0
    sigma_rows = 1 if config.solver_config.smooth_limiters else 0
    flux_fall_row = flux_eta_row + 2
    flux_sigma_row = flux_fall_row + fall_rows
    return _AdjointLayout(
        present, outer, counts, guard_flux_rows, guard_step_row, guard_step_row + 1,
        flux_field_row, flux_eta_row, flux_fall_row, flux_sigma_row, fall_rows, sigma_rows,
        flux_sigma_row + sigma_rows,
    )


def _cell_of_present(values, tiles: _Tiles) -> Tuple:
    """The cell of ``_read_cell`` from the values of the present rows (0.0 for an absent row)."""
    values = iter(values)
    return tuple(0.0 if row == ABSENT_ROW else next(values) for row in tiles.rows)


def _write_rows(out_ref, groups):
    """Writes the tiles of ``groups`` (sequences of tiles) to consecutive rows."""
    row = 0
    for group in groups:
        for value in group:
            out_ref[row, ...] = value
            row += 1


def _guard_vjp_pallas_local(
    conserved_state,
    flux_high,
    flux_cotangent,
    *scalars,
    config: SimulationConfig,
    registered_variables: RegisteredVariables,
    axis: int,
):
    """
    The adjoint of the guard kernel on one shard: per face the cotangents of
    the window of ``_guarded_flux_of_window`` (``_AdjointLayout``: the cells
    i - 1 ... i + 2 by position and present row, the outer cells, F_H at the
    three faces, 1 / lambda) for the cotangent of the guarded flux.
    """
    tiles = _tiles(conserved_state, config, registered_variables, axis)
    layout = _adjoint_layout(tiles, config)

    def kernel(q_ref, F_H_ref, cotangent_ref, *other_refs):
        scalar_refs, out_ref = other_refs[:-1], other_refs[-1]
        *setup_scalars, reference_step = (ref[()] for ref in scalar_refs)
        setup = _kernel_setup(tuple(setup_scalars), config, adjoint=True)
        read = _tile_reader(tiles, axis)
        q = [tuple(read(q_ref, row, offset) for row in layout.present) for offset in range(-1, 3)]
        outer = [tuple(read(q_ref, row, offset) for row in layout.outer) for offset in (-2, 3)] if setup.mhd else []
        F_H = [tuple(read(F_H_ref, n, face - 1) for n in range(layout.counts[face])) for face in range(3)]
        zero_tile = q[0][0] * 0.0
        step = zero_tile + reference_step
        cotangent = tuple(zero_tile if row == ABSENT_ROW else read(cotangent_ref, row, 0) for row in tiles.slots)

        def guarded(q_window, outer_window, F_H_window, step_tile):
            cells = [_cell_of_present(values, tiles) for values in q_window]
            return _guarded_flux_of_window(cells, outer_window, F_H_window, step_tile, setup)

        _, guarded_vjp = jax.vjp(guarded, q, outer, F_H, step)
        q_bar, outer_bar, F_H_bar, step_bar = guarded_vjp(cotangent)
        _write_rows(out_ref, (*q_bar, *outer_bar, *F_H_bar, (step_bar,)))

    inputs = (conserved_state, flux_high, flux_cotangent, *scalars)
    return _pallas_call(
        kernel, layout.guard_rows, tiles, inputs, len(scalars), conserved_state.dtype, config,
        f"riemann_flux_guard_vjp_axis_{axis}",
    )


#: The stages of the adjoint of the flux window (``_flux_window_adjoint``), in their order.
RIEMANN_STAGE, BOUND_STAGE, BACK_STAGE, FIRST_WAVES_STAGE, LAST_WAVES_STAGE = range(5)
FLUX_ADJOINT_STAGES = (RIEMANN_STAGE, BOUND_STAGE, BACK_STAGE, FIRST_WAVES_STAGE, LAST_WAVES_STAGE)


def _gathered_flux_cotangent(read, guard_ref, layout: _AdjointLayout) -> Tuple:
    """
    The cotangent of F_H at the face i + 1/2 from the guard buffer: it is the
    face i + 1/2 of the guard at i, the face i + 3/2 of the guard at i - 1 and
    the face i - 1/2 of the guard at i + 1.
    """
    num_bounded, num_components, _ = layout.counts
    cotangent = []
    for n in range(num_components):
        value = read(guard_ref, layout.guard_flux_rows[1] + n, 0)
        if n < num_bounded:
            value = value + read(guard_ref, layout.guard_flux_rows[2] + n, -1)
            value = value + read(guard_ref, layout.guard_flux_rows[0] + n, 1)
        cotangent.append(value)
    return tuple(cotangent)


def _num_waves(config: SimulationConfig) -> int:
    """The characteristic variables of the reconstruction (``_characteristic_stencils``)."""
    ideal_gas = config.equation_of_state == IDEAL_GAS
    if config.mhd:
        return 7 if ideal_gas else 6
    return 5 if ideal_gas else 4


def _num_raw_fields(config: SimulationConfig) -> int:
    """The fields of ``_raw_face_states`` (without the pressure of a barotropic gas)."""
    return len(Primitives._fields) if config.equation_of_state == IDEAL_GAS else len(Primitives._fields) - 1


def _num_stencil_items(config: SimulationConfig) -> int:
    """
    The interpolations the waves stages differentiate: the waves, and with
    the basis blend the primitive components of the blend
    (``_component_face_values``).
    """
    blend = config.mhd and config.solver_config.basis_blend
    return _num_waves(config) + (_num_raw_fields(config) if blend else 0)


def _flux_adjoint_rows(layout: _AdjointLayout, config: SimulationConfig, stage: int) -> int:
    """
    The rows of the buffer a stage writes: the window cotangent of the cells
    (6 x the present rows), what the next stages take (Riemann stage: the
    cotangents of the two face states, the values of the two face states
    before the bound and after it and of the face values w_L, w_R of the
    waves; bound stage: the cotangents of the face states before the bound
    and the values w_L, w_R; back stage: the cotangents of the face values of
    every stencil item (``_num_stencil_items``); first waves stage: those of
    the last items), and last the closing rows: the cotangents of the face
    field (MHD), of eta, of the velocity falls and of the shock sensor
    (``_AdjointLayout``), which the last waves stage leaves in the layout of
    the flux buffer. The row of the shock sensor is a running sum: the bound
    stage and the two waves stages add their part to it.
    """
    raw, waves, items = 2 * _num_raw_fields(config), 2 * _num_waves(config), _num_stencil_items(config)
    passed = {
        RIEMANN_STAGE: 2 * len(Primitives._fields) + 2 * raw + waves,
        BOUND_STAGE: raw + waves,
        BACK_STAGE: 2 * items,
        FIRST_WAVES_STAGE: 2 * (items - items // 2),
        LAST_WAVES_STAGE: 0,
    }[stage]
    return layout.flux_rows + passed


def _as_tiles(tree, zero_tile):
    """
    ``tree`` with every number that is not a tile (a field or momentum the
    form does not carry, a scalar of the setup such as the isothermal a^2) as
    a tile, so that ``jax.vjp`` differentiates tiles only.
    """
    return jax.tree_util.tree_map(lambda leaf: zero_tile + leaf if jnp.ndim(leaf) == 0 else leaf, tree)


class _TapeRows:
    """
    The rows of the buffer of the stage before at the faces of a block, read
    where a stage uses them (a row read at the start would stay live through
    the stage's ``jax.vjp``); indexed and sliced like a list.
    """

    def __init__(self, read, tape_ref, num_rows: int):
        self.read, self.tape_ref, self.num_rows = read, tape_ref, num_rows

    def __len__(self):
        return self.num_rows

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self.read(self.tape_ref, row, 0) for row in range(*index.indices(self.num_rows))]
        return self.read(self.tape_ref, index, 0)


def _flux_window_adjoint(
    stage: int, q, face_field, eta, fall, sigma, tape, emit, setup: KernelSetup, tiles: _Tiles
):
    """
    One stage of the adjoint of the flux window at one face, on tiles (or on
    arrays of faces): ``emit(first_row, values)`` receives the rows the stage
    writes (``_flux_adjoint_rows``), each block as early as it is known, so
    that its values need not stay live through the stage's ``jax.vjp``.
    Every stage recomputes the forward window up to its step, takes
    ``jax.vjp`` of one step and adds the cotangents of the cells (through
    ``jax.vjp`` of ``_window_cells``) to the window cotangent of the stage
    before:

    RIEMANN_STAGE      steps 4 to 6 (``_flux_of_face_states``, the correction
                       weight included), against the cotangent of F_H;
    BOUND_STAGE        ``_admissible_face_states``, then per primitive component
                       ``_bounded_component``;
    BACK_STAGE         the blend (``_blended_face_states``, with the basis
                       blend), ``_raw_face_states``, the basis and its weight;
    FIRST_WAVES_STAGE  per stencil item (the waves, then the components of the
    LAST_WAVES_STAGE   blend) of the first half its stencil values and face
                       values (``_characteristic_stencils``,
                       ``_wave_face_values``), and the basis; the second half.

    With the smooth limiters the shock sensor of the face is a primal of the
    bound stage (the weight of the bound on the primitive components) and of
    the two waves stages (the relative epsilon of the weights and the weight
    of the bound, ``_limiters``): each adds its cotangent to the last closing
    row, which the Riemann stage starts at zero.

    Args:
        stage: One of ``FLUX_ADJOINT_STAGES``.
        q: The present rows (``_AdjointLayout.present``) of the cells i - 2 ... i + 3.
        face_field: The normal field at the face (MHD; None without a field).
        eta: eta of the cells i and i + 1.
        fall: The velocity falls of the cells i - 2 ... i + 3 (the ramped
            correction weight; else None).
        sigma: The shock sensor of the face (the smooth limiters; else None).
        tape: The Riemann stage: the cotangent of F_H; else the rows of the
            buffer of the stage before (``_TapeRows`` or a list).
        emit: ``emit(first_row, values)`` writes rows of the stage's buffer.
        setup: The kernel setup (of an adjoint kernel).
        tiles: The tiles of the kernel (the rows of the cells).
    """
    zero_tile = q[0][0] * 0.0
    window = 6 * len(q[0])
    num_fields = len(Primitives._fields)
    # the fields of the face states before the bound (no pressure of a barotropic gas)
    num_raw = num_fields if setup.ideal_gas else num_fields - 1
    components = range(_num_bounded_components(setup))
    limiters = _limiters(sigma, setup)

    def cells(q_window):
        return _as_tiles(_window_cells([_cell_of_present(values, tiles) for values in q_window], setup), zero_tile)

    def basis_of(pair, field_pair):
        return _as_tiles(_window_basis(pair, field_pair, setup), zero_tile)

    V, B_x = cells(q)
    V_pair, B_x_pair = (V[2], V[3]), (B_x[2], B_x[3])
    basis, mu = basis_of(V_pair, B_x_pair)
    waves = _characteristic_stencils(V, basis, setup)
    num_waves = len(waves)
    # the stencil items of the waves stages: the waves, then the primitive components of the blend
    num_items = num_waves + (len(components) if setup.basis_blend else 0)
    first_items = range(num_items // 2)
    no_weight_bar = zero_tile if setup.basis_blend else None

    def cell_cotangent(V_bar, B_x_bar, basis_bar=None):
        """
        The window cotangent of the cells for V_bar, B_x_bar and (basis, weight)
        ``basis_bar``, plus that of the stage before.
        """
        V_bar, B_x_bar = list(V_bar), list(B_x_bar)
        if basis_bar is not None:
            _, basis_vjp = jax.vjp(basis_of, V_pair, B_x_pair)
            V_pair_bar, B_x_pair_bar = basis_vjp(basis_bar)
            for position, V_cell_bar, B_x_cell_bar in zip((2, 3), V_pair_bar, B_x_pair_bar):
                V_bar[position] = _sum_trees(V_bar[position], V_cell_bar)
                B_x_bar[position] = B_x_bar[position] + B_x_cell_bar
        _, cells_vjp = jax.vjp(cells, q)
        (q_bar,) = cells_vjp((tuple(V_bar), tuple(B_x_bar)))
        flat = [value for cell in q_bar for value in cell]
        return flat if stage == RIEMANN_STAGE else [value + before for value, before in zip(flat, tape[:window])]

    def pass_on(first_row, start):
        """
        The rows of the tape from ``start`` on go on unchanged to the rows
        from ``first_row`` on, except the running cotangent of the shock
        sensor (the last row, with the smooth limiters), whose row is
        returned for ``close_sensor``.
        """
        stop = len(tape) - (1 if setup.smooth_limiters else 0)
        emit(first_row, tape[start:stop])
        return first_row + (stop - start)

    def close_sensor(row, sigma_bar):
        """The running cotangent of the shock sensor plus the part of this stage."""
        if setup.smooth_limiters:
            emit(row, [tape[len(tape) - 1] + sigma_bar])

    def added(total, part):
        """A running sum of cotangent trees (None: nothing yet, or nothing to add)."""
        if part is None:
            return total
        return part if total is None else _sum_trees(total, part)

    def raw_states(w_L, w_R, basis):
        return _as_tiles(_raw_face_states(w_L, w_R, basis, setup), zero_tile)

    def raw_from(rows):
        return Primitives(*rows, *([None] * (num_fields - num_raw)))

    zero_cells = [zero_tile] * 6
    cell_values = [tuple(V_cell[index] for V_cell in V) for index in components]
    if stage == RIEMANN_STAGE:
        # _face_states_of_waves step by step: the bound and the back stage linearise at these values
        w_L, w_R = zip(*(_wave_face_values(wave, limiters, setup) for wave in waves))
        pre_L, pre_R = raw_states(w_L, w_R, basis)
        if setup.basis_blend:
            pre_L, pre_R = _blended_face_states(
                pre_L, pre_R, _component_face_values(V, limiters, setup), mu, setup
            )
        bounded = [_bounded_component(k, pre_L[k], pre_R[k], cell_values[k], sigma, setup) for k in components]
        bounded_L, bounded_R = [pair[0] for pair in bounded], [pair[1] for pair in bounded]
        V_L, V_R = _as_tiles(_admissible_face_states(bounded_L, bounded_R, V[2], V[3], setup), zero_tile)
        pre_values = [value for value in (*pre_L, *pre_R) if value is not None]
        emit(window + 2 * num_fields, pre_values + bounded_L + bounded_R + list(w_L) + list(w_R))

        def face_flux(V_L, V_R, V, B_x, field, eta, fall):
            return _flux_of_face_states(V_L, V_R, V, B_x, field, eta, fall, setup)

        field = zero_tile if face_field is None else face_field
        _, face_flux_vjp = jax.vjp(face_flux, V_L, V_R, V, B_x, field, eta, fall)
        V_L_bar, V_R_bar, V_bar, B_x_bar, field_bar, eta_bar, fall_bar = face_flux_vjp(tuple(tape))
        closing = ([] if face_field is None else [field_bar]) + list(eta_bar)
        closing += [] if fall is None else list(fall_bar)
        # the cotangent of the shock sensor starts at zero (this stage does not read the sensor's derivative)
        closing += [zero_tile] if setup.smooth_limiters else []
        emit(window + 2 * num_fields + 4 * num_raw + 2 * num_waves, closing)
        emit(window, list(V_L_bar) + list(V_R_bar))
        emit(0, cell_cotangent(V_bar, B_x_bar))
        return

    if stage == BOUND_STAGE:
        V_L_bar = Primitives(*tape[window : window + num_fields])
        V_R_bar = Primitives(*tape[window + num_fields : window + 2 * num_fields])
        first = window + 2 * num_fields
        pre_L = raw_from(tape[first : first + num_raw])
        pre_R = raw_from(tape[first + num_raw : first + 2 * num_raw])
        # the bounded values from the tape: a forward of the bound here would be merged with the forward inside
        # the jax.vjp of each component below and keep the values of every component live (registers spill)
        bounded_L = list(tape[first + 2 * num_raw : first + 3 * num_raw])
        bounded_R = list(tape[first + 3 * num_raw : first + 4 * num_raw])
        # the values w_L, w_R and the closing rows go on to the back stage
        sensor_row = pass_on(window + 2 * num_raw, first + 4 * num_raw)

        def admissible(bounded_L, bounded_R, V_i, V_ip1):
            return _as_tiles(_admissible_face_states(bounded_L, bounded_R, V_i, V_ip1, setup), zero_tile)

        _, admissible_vjp = jax.vjp(admissible, bounded_L, bounded_R, V[2], V[3])
        bounded_L_bar, bounded_R_bar, V_i_bar, V_ip1_bar = admissible_vjp((V_L_bar, V_R_bar))
        # the bound component by component (one jax.vjp each keeps few values live)
        V_bar = [[zero_tile] * num_fields for _ in range(6)]
        V_bar[2], V_bar[3] = list(V_i_bar), list(V_ip1_bar)
        pre_L_bar, pre_R_bar, sigma_bar = [], [], None
        for k in components:

            def bound(left, right, cells, sensor, k=k):
                return _bounded_component(k, left, right, cells, sensor, setup)

            _, bound_vjp = jax.vjp(bound, pre_L[k], pre_R[k], cell_values[k], sigma)
            left_bar, right_bar, cells_bar, sensor_bar = bound_vjp((bounded_L_bar[k], bounded_R_bar[k]))
            pre_L_bar.append(left_bar)
            pre_R_bar.append(right_bar)
            sigma_bar = added(sigma_bar, sensor_bar)
            for position in range(6):
                V_bar[position][k] = V_bar[position][k] + cells_bar[position]
        V_bar = [Primitives(*values) for values in V_bar]
        emit(window, pre_L_bar + pre_R_bar)
        close_sensor(sensor_row, sigma_bar)
        emit(0, cell_cotangent(V_bar, zero_cells))
        return

    if stage == BACK_STAGE:
        pre_L_bar = raw_from(tape[window : window + num_raw])
        pre_R_bar = raw_from(tape[window + num_raw : window + 2 * num_raw])
        first = window + 2 * num_raw
        w_L = tuple(tape[first : first + num_waves])
        w_R = tuple(tape[first + num_waves : first + 2 * num_waves])
        # the closing rows go on as they are (this stage reads the sensor as a constant of its values)
        emit(window + 2 * num_items, tape[first + 2 * num_waves :])
        component_bars, weight_bar = [], no_weight_bar
        raw_L_bar, raw_R_bar = pre_L_bar, pre_R_bar
        if setup.basis_blend:
            # the blend: the cotangents of the raw states, of the component-wise values and of the weight
            raw_L, raw_R = raw_states(w_L, w_R, basis)

            def blend(raw_L, raw_R, values, mu):
                return _blended_face_states(raw_L, raw_R, values, mu, setup)

            _, blend_vjp = jax.vjp(blend, raw_L, raw_R, _component_face_values(V, limiters, setup), mu)
            raw_L_bar, raw_R_bar, component_bars, weight_bar = blend_vjp((pre_L_bar, pre_R_bar))
        _, raw_vjp = jax.vjp(raw_states, w_L, w_R, basis)
        w_L_bar, w_R_bar, basis_bar = raw_vjp((raw_L_bar, raw_R_bar))
        item_L_bar = list(w_L_bar) + [pair[0] for pair in component_bars]
        item_R_bar = list(w_R_bar) + [pair[1] for pair in component_bars]
        emit(window, item_L_bar + item_R_bar)
        zero_primitives = [Primitives(*(zero_tile,) * num_fields)] * 6
        emit(0, cell_cotangent(zero_primitives, zero_cells, (basis_bar, weight_bar)))
        return

    # the waves stages: the cotangents of the face values of the items this stage differentiates
    if stage == FIRST_WAVES_STAGE:
        indices = list(first_items)
        item_L_bar = tape[window : window + num_items]
        item_R_bar = tape[window + num_items : window + 2 * num_items]
        passed = [item_L_bar[index] for index in range(num_items) if index not in indices]
        passed += [item_R_bar[index] for index in range(num_items) if index not in indices]
        emit(window, passed)
        sensor_row = pass_on(window + len(passed), window + 2 * num_items)
        cotangents = [(item_L_bar[index], item_R_bar[index]) for index in indices]
    else:
        indices = [index for index in range(num_items) if index not in first_items]
        last = len(indices)
        cotangents = [(tape[window + k], tape[window + last + k]) for k in range(last)]
        sensor_row = pass_on(window, window + 2 * last)

    def item_values(V, basis, sensor, index):
        item_limiters = _limiters(sensor, setup)
        if index < num_waves:
            return _wave_face_values(_characteristic_stencils(V, basis, setup)[index], item_limiters, setup)
        return _wave_face_values(tuple(V_cell[index - num_waves] for V_cell in V), item_limiters, setup)

    V_bar = basis_bar = sigma_bar = None
    for index, item_cotangent in zip(indices, cotangents):
        _, item_vjp = jax.vjp(
            lambda V, basis, sensor, index=index: item_values(V, basis, sensor, index), V, basis, sigma
        )
        V_item_bar, basis_item_bar, sensor_bar = item_vjp(item_cotangent)
        V_bar, basis_bar = added(V_bar, V_item_bar), added(basis_bar, basis_item_bar)
        sigma_bar = added(sigma_bar, sensor_bar)
    close_sensor(sensor_row, sigma_bar)
    emit(0, cell_cotangent(V_bar, zero_cells, (basis_bar, no_weight_bar)))


def _flux_adjoint_stage_local(
    conserved_state,
    auxiliary,
    tape,
    *scalars,
    stage: int,
    config: SimulationConfig,
    registered_variables: RegisteredVariables,
    axis: int,
):
    """
    One stage of the adjoint of the flux window on one shard
    (``_flux_window_adjoint``). ``jax.vjp`` of the whole window keeps the
    intermediates of every step live in one kernel, which spills its
    registers (75 times the forward kernel at 128^3, isothermal MHD); the
    reverse pass is therefore cut into the kernels of ``FLUX_ADJOINT_STAGES``,
    each of which recomputes the forward window up to its step and passes its
    cotangents on through a buffer (``_flux_adjoint_rows``) to the next one.
    The Riemann stage reads the guard buffer (``tape``) and gathers the
    cotangent of F_H from it; the last stage writes the flux buffer of
    ``_AdjointLayout``.
    """
    tiles = _tiles(conserved_state, config, registered_variables, axis)
    layout = _adjoint_layout(tiles, config)
    auxiliary = tuple(auxiliary)
    rows_in = 0 if stage == RIEMANN_STAGE else _flux_adjoint_rows(layout, config, stage - 1)

    def kernel(q_ref, *other_refs):
        auxiliary_refs = other_refs[: len(auxiliary)]
        tape_ref = other_refs[len(auxiliary)]
        scalar_refs, out_ref = other_refs[len(auxiliary) + 1 : -1], other_refs[-1]
        setup = _kernel_setup(tuple(ref[()] for ref in scalar_refs), config, adjoint=True)
        read = _tile_reader(tiles, axis)
        q = [tuple(read(q_ref, row, offset) for row in layout.present) for offset in range(-2, 4)]
        face_field, eta, fall, sigma = _read_auxiliary(read, auxiliary_refs, config)
        if stage == RIEMANN_STAGE:
            stage_tape = _gathered_flux_cotangent(read, tape_ref, layout)
        else:
            stage_tape = _TapeRows(read, tape_ref, rows_in)

        def emit(first_row, values):
            for row, value in enumerate(values, start=first_row):
                out_ref[row, ...] = value

        _flux_window_adjoint(stage, q, face_field, eta, fall, sigma, stage_tape, emit, setup, tiles)

    inputs = (conserved_state, *auxiliary, tape, *scalars)
    return _pallas_call(
        kernel, _flux_adjoint_rows(layout, config, stage), tiles, inputs, len(scalars), conserved_state.dtype,
        config, f"riemann_flux_vjp_stage_{stage}_axis_{axis}",
    )


def _window_gather_pallas_local(
    guard_cotangents,
    flux_cotangents,
    *,
    num_vars: int,
    config: SimulationConfig,
    registered_variables: RegisteredVariables,
    axis: int,
):
    """
    The cotangent of the state, of eta and of the velocity falls from the
    window cotangents of the adjoint kernels: a cell is at the window position
    ``offset`` of the face i = cell - offset, so every row of a position is
    read shifted back by its offset. Rows of the state the kernels do not read
    are zero.

    Returns:
        The state cotangent (``num_vars`` rows), the eta and (with the ramped
        correction weight) the fall cotangents in one array of
        ``num_vars + 1`` or ``num_vars + 2`` rows.
    """
    probe = jax.ShapeDtypeStruct((num_vars,) + guard_cotangents.shape[1:], guard_cotangents.dtype)
    tiles = _tiles(probe, config, registered_variables, axis)
    layout = _adjoint_layout(tiles, config)
    num_present = len(layout.present)

    def kernel(guard_ref, flux_ref, out_ref):
        read = _tile_reader(tiles, axis)
        total = {}

        def add(row, value):
            total[row] = value if row not in total else total[row] + value

        for position, offset in enumerate(range(-2, 4)):
            for slot, row in enumerate(layout.present):
                add(row, read(flux_ref, position * num_present + slot, -offset))
        for position, offset in enumerate(range(-1, 3)):
            for slot, row in enumerate(layout.present):
                add(row, read(guard_ref, position * num_present + slot, -offset))
        for position, offset in enumerate((-2, 3)):
            for slot, row in enumerate(layout.outer):
                add(row, read(guard_ref, 4 * num_present + position * len(layout.outer) + slot, -offset))
        zero_tile = total[layout.present[0]] * 0.0
        for row in range(num_vars):
            out_ref[row, ...] = total.get(row, zero_tile)
        out_ref[num_vars, ...] = read(flux_ref, layout.flux_eta_row, 0) + read(flux_ref, layout.flux_eta_row + 1, -1)
        if layout.fall_rows:
            fall_bar = None
            for position, offset in enumerate(range(-2, 4)):
                value = read(flux_ref, layout.flux_fall_row + position, -offset)
                fall_bar = value if fall_bar is None else fall_bar + value
            out_ref[num_vars + 1, ...] = fall_bar

    out_rows = num_vars + 1 + (1 if layout.fall_rows else 0)
    return _pallas_call(
        kernel, out_rows, tiles, (guard_cotangents, flux_cotangents), 0, guard_cotangents.dtype, config,
        f"riemann_flux_window_gather_axis_{axis}",
    )


# ============================ dispatch targets ===============================


def _riemann_flux_pallas_supported(conserved_state, config: SimulationConfig) -> bool:
    """
    Whether the kernels can run in place of ``_interface_flux_x``: the Pallas
    backend, the MHD form with the ideal or the isothermal gas in 3D or the
    hydrodynamic form with any gas in 1D to 3D (a 1D or 2D grid as a layer of
    one cell across), compiled on a GPU (or the interpreter on any device), in
    single or double precision, and a block shape that divides the grid. What
    is refused runs in the array form. The kernels hold every branch of these
    forms and gases that ``_riemann_flux._scheme_setup`` accepts. The stage
    (``_ssprk._riemann_flux_increment``) and the constrained transport
    (``_flux_form_ct_pallas_supported``) ask the same question, so one stage
    never mixes kernels with a refused condition.
    """
    if pl is None or not _backend_is_pallas(config):
        return False
    if config.mhd and config.equation_of_state not in (IDEAL_GAS, ISOTHERMAL):
        return False
    compiled = not config.backend_config.pallas_interpret
    if compiled and jax.default_backend() == "cpu":
        return False
    dimensionality = int(config.dimensionality)
    if dimensionality not in ((3,) if config.mhd else (1, 2, 3)) or conserved_state.ndim != dimensionality + 1:
        return False
    spatial_shape = tuple(conserved_state.shape[1:]) + (1,) * (3 - dimensionality)
    block_shape = _as_3tuple_block_shape(config.backend_config.pallas_block_shape, 3, spatial_shape=spatial_shape)
    return all(int(extent) % int(block) == 0 for extent, block in zip(spatial_shape, block_shape, strict=True))


def _kernel_scalars(params: SimulationParams, config: SimulationConfig, dtype) -> Tuple:
    """The four scalar inputs of the flux and the guard kernel (``_kernel_setup``), typed ``dtype``."""
    # the floor of ``_eigen_mhd._wave_speeds`` and of the eigenvector blocks
    eigen_floor = 1e-30 if jax.config.jax_enable_x64 else 1e-20
    if config.equation_of_state == IDEAL_GAS:
        scalars = (params.gamma, params.minimum_density, params.minimum_pressure, eigen_floor)
    elif config.equation_of_state == POLYTROPIC:
        scalars = (params.polytropic_constant, params.polytropic_exponent, params.minimum_density, eigen_floor)
    else:
        scalars = (
            params.isothermal_sound_speed,
            params.isothermal_sound_speed**2,
            params.minimum_density,
            eigen_floor,
        )
    return tuple(jnp.asarray(value, dtype=dtype) for value in scalars)


class _KernelInputs(NamedTuple):
    """The inputs of the kernels of one axis, in the layout of the state."""

    #: The fields of ``_auxiliary_names`` (face field, eta, velocity fall, limiter sensor: those the scheme
    #: reads), each with a leading axis of length 1.
    auxiliary: Tuple
    #: The halo of each auxiliary field in the adjoint stages along the axis: the face field and eta are read
    #: at i and i + 1, the velocity falls at i - 2 ... i + 3, the sensor at the face itself.
    auxiliary_halos: Tuple
    scalars: Tuple
    reference_step: object
    block_shape: Tuple[int, int, int]
    #: The stencil halo along the axis (the state) and the halo of F_H in the guard.
    halo: Tuple[int, int, int]
    flux_halo: Tuple[int, int, int]


def _kernel_inputs(
    conserved_state, face_field, reference_step, eta, fall, sigma, params, config, axis: int
) -> _KernelInputs:
    dtype = conserved_state.dtype
    halo = tuple(_HALO if d == int(axis) else 0 for d in range(3))
    flux_halo = tuple(_GUARD_FLUX_HALO if d == int(axis) else 0 for d in range(3))
    fields = {FIELD: (face_field, flux_halo), ETA: (eta, flux_halo), FALL: (fall, halo), SIGMA: (sigma, (0, 0, 0))}
    names = _auxiliary_names(config)
    for name in names:
        if fields[name][0] is None:
            raise ValueError(f"The kernels of the configured scheme read the {name} of the sweep.")
    return _KernelInputs(
        auxiliary=tuple(jnp.asarray(fields[name][0], dtype=dtype)[None] for name in names),
        auxiliary_halos=tuple(fields[name][1] for name in names),
        scalars=_kernel_scalars(params, config, dtype),
        reference_step=jnp.asarray(reference_step, dtype=dtype),
        block_shape=_as_3tuple_block_shape(
            config.backend_config.pallas_block_shape, 3, spatial_shape=conserved_state.shape[1:]
        ),
        halo=halo,
        flux_halo=flux_halo,
    )


def _flux_high_pallas(conserved_state, inputs: _KernelInputs, config, registered_variables, axis: int):
    """F_H of the flux kernel (steps 1 to 6), on a device mesh with one halo exchange per input."""
    auxiliary = inputs.auxiliary

    def build_flux(state_local, *others):
        return _interface_flux_pallas_local(
            state_local,
            others[: len(auxiliary)],
            *others[len(auxiliary) :],
            config=config,
            registered_variables=registered_variables,
            axis=axis,
        )

    return _pallas_call_sharded(
        build_flux,
        state_inputs=(conserved_state,) + auxiliary,
        other_args=inputs.scalars,
        halo=inputs.halo,
        block_shape=inputs.block_shape,
        local_output=True,
    )


def _interface_flux_pallas(
    conserved_state,
    face_field,
    reference_step,
    eta,
    fall,
    params: SimulationParams,
    config: SimulationConfig,
    registered_variables: RegisteredVariables,
    *,
    axis: int,
    sigma=None,
):
    """
    ``_riemann_flux.interface_flux`` through the two kernels (the arguments
    and the result of that function, in the layout of the state: the kernels
    read along ``axis`` instead of moving it to the front; ``face_field`` is
    None in the hydrodynamic form, ``fall`` without the ramped correction
    weight). ``sigma``: the shock sensor of the faces along ``axis``
    (``_riemann_flux._limiter_sensor`` in the layout of the state) for a
    configuration with the smooth limiters.
    """
    inputs = _kernel_inputs(conserved_state, face_field, reference_step, eta, fall, sigma, params, config, axis)
    flux_high = _flux_high_pallas(conserved_state, inputs, config, registered_variables, axis)

    def build_guard(state_local, flux_local, *guard_scalars):
        return _guard_pallas_local(
            state_local,
            flux_local,
            *guard_scalars,
            config=config,
            registered_variables=registered_variables,
            axis=axis,
        )

    return _pallas_call_sharded(
        build_guard,
        state_inputs=(conserved_state, flux_high),
        other_args=inputs.scalars + (inputs.reference_step,),
        halo=inputs.halo,
        block_shape=inputs.block_shape,
        input_halos=(inputs.halo, inputs.flux_halo),
        local_output=True,
    )


def _canonical_sweep_axis(conserved_state, axis: int) -> int:
    """
    The axis whose sweep stands in for the sweep along ``axis`` in the
    adjoint (``_interface_flux_vjp_pallas``): the first spatial axis that the
    active device mesh does not split if ``axis`` is not split, else ``axis``.
    """
    split = {split_axis for split_axis, _ in _mesh_split_axes(conserved_state)}
    if axis in split:
        return axis
    return min(candidate for candidate in range(3) if candidate not in split)


def _interface_flux_vjp_pallas(
    conserved_state,
    face_field,
    reference_step,
    eta,
    fall,
    sigma,
    flux_cotangent,
    params: SimulationParams,
    config: SimulationConfig,
    registered_variables: RegisteredVariables,
    *,
    axis: int,
):
    """
    The reverse mode of ``_interface_flux_pallas``: the cotangents of the
    state, the face field (None in the hydrodynamic form), the reference step,
    eta, the velocity falls (None without the ramped correction weight) and
    the shock sensor of the faces (None without the smooth limiters) for the
    cotangent ``flux_cotangent`` of the flux; ``params`` are constants of the
    derivative. F_H once more, the adjoint of the guard, the adjoint stages of
    the flux window, and the gather of the window cotangents onto the cells,
    each kernel with its own halo on a device mesh.

    The sweep along an axis that no device mesh splits runs as the sweep along
    the first such axis (``_canonical_sweep_axis``: on one device x), of the
    state with the two axes exchanged and the components in the order of that
    sweep: XLA compiles one build of each adjoint kernel for those axes (three
    calls of one kernel compile as fast as one, three axes three times as
    long), at the cost of the transposes, which keep the sharding of a mesh.
    """
    canonical = _canonical_sweep_axis(conserved_state, axis)
    if canonical != axis:
        num_vars = int(conserved_state.shape[0])
        rows_axis = _tiles(conserved_state, config, registered_variables, axis).rows
        rows_canonical = _tiles(conserved_state, config, registered_variables, canonical).rows
        order = list(range(num_vars))
        for row_canonical, row_axis in zip(rows_canonical, rows_axis):
            if row_canonical != ABSENT_ROW:
                order[row_canonical] = row_axis
        inverse = [order.index(row) for row in range(num_vars)]

        def exchanged(array, rows=None):
            if array is None:
                return None
            swapped = jnp.swapaxes(array, -3 + canonical, -3 + axis)
            return swapped if rows is None else swapped[jnp.asarray(rows)]

        state_bar, field_bar, step_bar, eta_bar, fall_bar, sigma_bar = _interface_flux_vjp_pallas(
            exchanged(conserved_state, order),
            exchanged(face_field),
            reference_step,
            exchanged(eta),
            exchanged(fall),
            exchanged(sigma),
            exchanged(flux_cotangent, order),
            params,
            config,
            registered_variables,
            axis=canonical,
        )
        return (
            exchanged(state_bar, inverse),
            exchanged(field_bar),
            step_bar,
            exchanged(eta_bar),
            exchanged(fall_bar),
            exchanged(sigma_bar),
        )
    inputs = _kernel_inputs(conserved_state, face_field, reference_step, eta, fall, sigma, params, config, axis)
    flux_high = _flux_high_pallas(conserved_state, inputs, config, registered_variables, axis)
    num_vars = int(conserved_state.shape[0])
    probe = jax.ShapeDtypeStruct(conserved_state.shape, conserved_state.dtype)
    layout = _adjoint_layout(_tiles(probe, config, registered_variables, axis), config)
    no_halo = (0, 0, 0)
    common = dict(config=config, registered_variables=registered_variables, axis=axis)

    def build_guard_vjp(state_local, flux_local, cotangent_local, *guard_scalars):
        return _guard_vjp_pallas_local(state_local, flux_local, cotangent_local, *guard_scalars, **common)

    guard_cotangents = _pallas_call_sharded(
        build_guard_vjp,
        state_inputs=(conserved_state, flux_high, flux_cotangent),
        other_args=inputs.scalars + (inputs.reference_step,),
        halo=inputs.halo,
        block_shape=inputs.block_shape,
        input_halos=(inputs.halo, inputs.flux_halo, no_halo),
        local_output=True,
    )

    # the stages of the adjoint of the flux window, each reading the buffer of the one before
    auxiliary = inputs.auxiliary
    buffer, tape_halo = guard_cotangents, inputs.flux_halo
    for stage in FLUX_ADJOINT_STAGES:

        def build_stage(state_local, *others, stage=stage):
            return _flux_adjoint_stage_local(
                state_local,
                others[: len(auxiliary)],
                others[len(auxiliary)],
                *others[len(auxiliary) + 1 :],
                stage=stage,
                **common,
            )

        buffer = _pallas_call_sharded(
            build_stage,
            state_inputs=(conserved_state,) + auxiliary + (buffer,),
            other_args=inputs.scalars,
            halo=inputs.halo,
            block_shape=inputs.block_shape,
            input_halos=(inputs.halo,) + inputs.auxiliary_halos + (tape_halo,),
            local_output=True,
        )
        tape_halo = no_halo
    flux_cotangents = buffer

    def build_gather(guard_local, flux_local):
        return _window_gather_pallas_local(guard_local, flux_local, num_vars=num_vars, **common)

    gathered = _pallas_call_sharded(
        build_gather,
        state_inputs=(guard_cotangents, flux_cotangents),
        halo=inputs.halo,
        block_shape=inputs.block_shape,
        local_output=True,
    )
    field_cotangent = flux_cotangents[layout.flux_field_row] if config.mhd else None
    step_cotangent = jnp.sum(guard_cotangents[layout.guard_step_row]).astype(inputs.reference_step.dtype)
    fall_cotangent = gathered[num_vars + 1] if layout.fall_rows else None
    sigma_cotangent = flux_cotangents[layout.flux_sigma_row] if layout.sigma_rows else None
    return gathered[:num_vars], field_cotangent, step_cotangent, gathered[num_vars], fall_cotangent, sigma_cotangent
