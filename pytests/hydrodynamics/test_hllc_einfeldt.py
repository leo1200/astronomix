"""
HLLC with the wave speeds of Einfeldt (``riemann_solver = HLLC_EINFELDT``).

AthenaPK's HLLC estimates the outer wave speeds from the PVRS middle pressure, built from the arithmetic means of the
two densities and sound speeds. Between hot tenuous and cold dense gas that pressure can be wrong by orders of
magnitude, and with it the wave speed, far beyond the signal speed of the time step (reported for VL2 runs with
radiative cooling). The Einfeldt speeds are bounded by the signal speeds of the two states and of their Roe average.

    JAX_PLATFORMS=cpu python -m pytest -m "" pytests/hydrodynamics/test_hllc_einfeldt.py
"""

# numerics
import numpy as np

# testing
import pytest

# jax
import jax
import jax.numpy as jnp

# astronomix constants
from astronomix.option_classes.simulation_config import (
    BACKWARDS,
    FINITE_DIFFERENCE,
    FINITE_VOLUME,
    HLLC,
    HLLC_EINFELDT,
    ISOTHERMAL,
    NATIVE_JAX,
    OPEN_BOUNDARY,
    PALLAS,
    PERIODIC_BOUNDARY,
    PIECEWISE_LINEAR,
    RIEMANN_FLUX,
    VAN_LEER,
    VL2,
)

# astronomix containers
from astronomix.option_classes.simulation_config import (
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    FDSolverConfig,
    FVSolverConfig,
    SimulationConfig,
)
from astronomix.option_classes.simulation_params import SimulationParams

# astronomix functions
from astronomix._finite_volume._riemann._face_state import (
    HydroFaceState,
    adiabatic_sound_speed,
    roe_velocity_and_sound_speed,
)
from astronomix._finite_volume._riemann._hllc import hllc_hydro_flux, hllc_wave_speeds
from astronomix.initial_condition_generation.construct_primitive_state import construct_primitive_state
from astronomix.option_classes.simulation_config import finalize_config
from astronomix.time_stepping.time_integration import time_integration
from astronomix.variable_registry.registered_variables import get_registered_variables

GAMMA = 5.0 / 3.0


def _face(density, velocity, pressure, transverse=(0.0, 0.0)):
    return HydroFaceState(*(jnp.asarray(v, jnp.float32) for v in (density, velocity, *transverse, pressure)))


def test_pvrs_speed_exceeds_the_signal_speed_einfeldt_is_bounded():
    """
    Hot tenuous gas running into cold dense gas (contrast 1e5, as below a cooling disk): the PVRS middle pressure is
    about 475 instead of 0.1 and the left wave speed about -379 against a signal speed of 6.9; the Einfeldt speeds are
    the bounds of the two states and the Roe average.
    """
    left = _face(0.0044, 0.7, 0.1)
    right = _face(440.0, -0.7, 0.1)
    sound_left = adiabatic_sound_speed(GAMMA, left.density, left.pressure)
    sound_right = adiabatic_sound_speed(GAMMA, right.density, right.pressure)
    signal_speed = float(max(abs(left.velocity_normal) + sound_left, abs(right.velocity_normal) + sound_right))

    pvrs_left, _ = hllc_wave_speeds(left, right, GAMMA, sound_left, sound_right, einfeldt_speeds=False)
    assert float(pvrs_left) < -50.0 * signal_speed

    speed_left, speed_right = hllc_wave_speeds(left, right, GAMMA, sound_left, sound_right, einfeldt_speeds=True)
    roe_velocity, roe_sound = roe_velocity_and_sound_speed(left, right, GAMMA)
    assert float(speed_left) == float(jnp.minimum(roe_velocity - roe_sound, left.velocity_normal - sound_left))
    assert float(speed_right) == float(jnp.maximum(roe_velocity + roe_sound, right.velocity_normal + sound_right))
    assert -signal_speed <= float(speed_left) <= float(speed_right) <= signal_speed


@pytest.mark.parametrize("einfeldt_speeds", [False, True], ids=["pvrs", "einfeldt"])
def test_equal_states_give_the_physical_flux(einfeldt_speeds):
    """Consistency: on equal face states both estimates give the Euler flux."""
    rng = np.random.default_rng(3)
    for _ in range(5):
        density, pressure = 10.0 ** rng.uniform(-3, 2, 2)
        velocity, transverse_1, transverse_2 = rng.uniform(-2, 2, 3)
        state = _face(density, velocity, pressure, (transverse_1, transverse_2))
        flux = hllc_hydro_flux(state, state, GAMMA, einfeldt_speeds=einfeldt_speeds)
        density, velocity, transverse_1, transverse_2, pressure = (float(v) for v in state)
        energy = pressure / (GAMMA - 1.0) + 0.5 * density * (velocity**2 + transverse_1**2 + transverse_2**2)
        expected = (
            density * velocity,
            density * velocity**2 + pressure,
            density * velocity * transverse_1,
            density * velocity * transverse_2,
            (energy + pressure) * velocity,
        )
        np.testing.assert_allclose([float(v) for v in flux], expected, rtol=2e-5, atol=1e-6 * max(map(abs, expected)))


def _vl2_config(dimensionality, cells, boundary, riemann_solver, backend=NATIVE_JAX, **settings):
    """VL2 hydrodynamics (PLM, first-order flux correction) with ``riemann_solver``."""
    side = BoundarySettings1D(boundary, boundary)
    return SimulationConfig(
        solver_mode=FINITE_VOLUME,
        dimensionality=dimensionality,
        num_cells=cells,
        box_size=1.0,
        boundary_settings=side if dimensionality == 1 else BoundarySettings(*(side,) * dimensionality),
        solver_config=FVSolverConfig(
            time_integrator=VL2,
            reconstruction=PIECEWISE_LINEAR,
            limiter=VAN_LEER,
            riemann_solver=riemann_solver,
            first_order_flux_correction=True,
        ),
        backend_config=BackendConfig(backend=backend, pallas_interpret=True),
        progress_bar=False,
        **settings,
    )


def _sod(riemann_solver, cells=128):
    config = _vl2_config(1, cells, OPEN_BOUNDARY, riemann_solver)
    registered_variables = get_registered_variables(config)
    x = (np.arange(cells) + 0.5) / cells
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=jnp.asarray(np.where(x < 0.5, 1.0, 0.125)),
        velocity_x=jnp.zeros(cells),
        gas_pressure=jnp.asarray(np.where(x < 0.5, 1.0, 0.1)),
    )
    config = finalize_config(config, state.shape)
    params = SimulationParams(t_end=0.2, gamma=1.4, C_cfl=0.4)
    return np.asarray(time_integration(state, config, params, registered_variables))


def test_finalize_config_keeps_the_solver_for_vl2_hydro():
    config = finalize_config(_vl2_config(1, 16, OPEN_BOUNDARY, HLLC_EINFELDT), (3, 16))
    assert config.solver_config.riemann_solver == HLLC_EINFELDT


def test_rejected_without_an_energy_equation_and_by_the_riemann_flux_scheme():
    with pytest.raises(ValueError, match="riemann_solver=HLL"):
        finalize_config(_vl2_config(1, 16, OPEN_BOUNDARY, HLLC_EINFELDT, equation_of_state=ISOTHERMAL), (2, 16))
    fd = SimulationConfig(
        solver_mode=FINITE_DIFFERENCE,
        dimensionality=1,
        num_cells=16,
        solver_config=FDSolverConfig(scheme=RIEMANN_FLUX, riemann_solver=HLLC_EINFELDT),
        boundary_settings=BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY),
        progress_bar=False,
    )
    with pytest.raises(ValueError, match="riemann_solver must be"):
        finalize_config(fd, (3, 16))


def test_sod_shock_tube_close_to_hllc():
    """On Sod's problem the two estimates differ only at the level of the scheme's own error."""
    einfeldt = _sod(HLLC_EINFELDT)
    pvrs = _sod(HLLC)
    assert np.all(np.isfinite(einfeldt))
    assert np.mean(np.abs(einfeldt[0] - pvrs[0])) < 5e-3
    assert np.max(np.abs(einfeldt[0] - pvrs[0])) < 0.1


def test_hot_tenuous_gas_onto_cold_dense_gas_stays_positive():
    """
    1D VL2: tenuous hot gas streaming at 0.7 onto gas 1e5 times denser at rest, pressure balance: the run stays
    finite and positive and conserves the mass up to the outflow through the open boundaries.
    """
    cells = 64
    config = _vl2_config(1, cells, OPEN_BOUNDARY, HLLC_EINFELDT)
    registered_variables = get_registered_variables(config)
    x = (np.arange(cells) + 0.5) / cells
    dense = x > 0.5
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=jnp.asarray(np.where(dense, 440.0, 0.0044), jnp.float32),
        velocity_x=jnp.asarray(np.where(dense, 0.0, 0.7), jnp.float32),
        gas_pressure=jnp.full(cells, 0.1, jnp.float32),
    )
    config = finalize_config(config, state.shape)
    params = SimulationParams(t_end=0.02, gamma=GAMMA, C_cfl=0.4)
    final = np.asarray(time_integration(state, config, params, registered_variables))
    assert np.all(np.isfinite(final))
    assert np.all(final[0] > 0.0) and np.all(final[registered_variables.pressure_index] > 0.0)
    np.testing.assert_allclose(final[0][dense].sum(), np.asarray(state[0])[dense].sum(), rtol=1e-3)


def _rough_2d(riemann_solver, backend, pallas_adjoint=False):
    config = _vl2_config(2, 8, PERIODIC_BOUNDARY, riemann_solver, backend=backend, differentiation_mode=BACKWARDS)
    config = config._replace(backend_config=config.backend_config._replace(pallas_adjoint=pallas_adjoint))
    registered_variables = get_registered_variables(config)
    rng = np.random.default_rng(11)
    shape = (8, 8)
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=jnp.asarray(10.0 ** rng.uniform(-3.0, 0.0, shape)),
        velocity_x=jnp.asarray(rng.uniform(-0.6, 0.6, shape)),
        velocity_y=jnp.asarray(rng.uniform(-0.6, 0.6, shape)),
        gas_pressure=jnp.asarray(10.0 ** rng.uniform(-0.5, 0.0, shape)),
    )
    config = finalize_config(config._replace(fixed_timestep=True, num_timesteps=2), state.shape)
    return config, registered_variables, state


@pytest.mark.parametrize("pallas_adjoint", [False, True], ids=["native_tangent", "adjoint_kernels"])
def test_pallas_kernels_equal_the_native_stage(pallas_adjoint):
    """Two steps on a rough 2D state (contrast 1e3): the fused stage kernel and its gradient equal the native ones."""
    with jax.enable_x64(True):
        params = SimulationParams(gamma=GAMMA, t_end=0.004)
        results, gradients = {}, {}
        for backend in (PALLAS, NATIVE_JAX):
            config, registered_variables, state = _rough_2d(HLLC_EINFELDT, backend, pallas_adjoint)
            weights = jnp.asarray(np.random.default_rng(5).normal(size=state.shape))

            def loss(initial_state):
                return jnp.sum(weights * time_integration(initial_state, config, params, registered_variables))

            results[backend] = np.asarray(time_integration(state, config, params, registered_variables))
            gradients[backend] = np.asarray(jax.jit(jax.grad(loss))(state))
        scale = np.max(np.abs(results[NATIVE_JAX]))
        assert np.max(np.abs(results[PALLAS] - results[NATIVE_JAX])) <= 1e-12 * scale
        assert np.all(np.isfinite(gradients[PALLAS]))
        difference = np.max(np.abs(gradients[PALLAS] - gradients[NATIVE_JAX])) / np.max(np.abs(gradients[NATIVE_JAX]))
        assert difference < 1e-10
