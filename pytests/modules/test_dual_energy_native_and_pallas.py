"""
The native WENO flux against its Pallas kernels where the dual-energy switch is active.

Where the internal energy recovered from the total energy, ``e_E = E - KE (- ME)``, is below ``DUAL_ENERGY_ETA`` of the
total energy, both backends take the pressure from the separately advected ``g``. The energy flux ``(E + p) v`` still
carries the evolved ``E``. A comparison of the backends sees this only if the switch is active and ``g`` differs from
``e_E``, so in every state here a part of the gas is cold and supersonic and has ``g = 2 e_E``. What is checked, in
float64, for hydrodynamics and ideal MHD, with and without the positivity preservation:

* the interface fluxes along every axis;
* the reverse-mode gradient with respect to the state and to ``g``: the native flux against the Pallas adjoint kernels;
* one full step through ``time_integration``.

The kernels are compiled on a GPU and run in Pallas interpret mode on the CPU::

    JAX_PLATFORMS=cpu python -m pytest -m "" pytests/modules/test_dual_energy_native_and_pallas.py
"""

# jax
import jax
import jax.numpy as jnp

# numerics
import numpy as np

# testing
import pytest

# astronomix constants
from astronomix import BACKWARDS, FORWARDS, LSRK4, NATIVE_JAX, PALLAS, PERIODIC_BOUNDARY
from astronomix._fluid_equations._dual_energy_switch import DUAL_ENERGY_ETA
from astronomix.option_classes.simulation_config import FINITE_DIFFERENCE, StaticFloatVector, StaticIntVector

# astronomix containers
from astronomix import (
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    FDSolverConfig,
    SimulationConfig,
    SimulationParams,
)

# astronomix functions
from astronomix import (
    construct_primitive_state,
    finalize_config,
    get_registered_variables,
    initialize_interface_fields,
    time_integration,
)
from astronomix._finite_difference._interface_fluxes._weno import _weno_flux

pytestmark = pytest.mark.x64

GAMMA = 5.0 / 3.0
GRIDS = {2: (8, 12), 3: (8, 8, 12)}

#: Mach number of the cold gas (``e_E / E`` about 2e-4) and ``g / e_E`` in it.
COLD_MACH_NUMBER = 100.0
INTERNAL_ENERGY_RATIO = 2.0

#: Agreement asked of the two backends, relative to the largest value of each variable.
FLUX_TOLERANCE = 1e-10
GRADIENT_TOLERANCE = 1e-9
STEP_TOLERANCE = 1e-9

#: Dimensionality, MHD, positivity preservation.
SCHEMES = [
    pytest.param(2, False, False, id="hydro_2d"),
    pytest.param(2, False, True, id="hydro_2d_positivity"),
    pytest.param(3, False, False, id="hydro_3d", marks=pytest.mark.slow),
    pytest.param(3, False, True, id="hydro_3d_positivity", marks=pytest.mark.slow),
    pytest.param(3, True, False, id="mhd_3d", marks=pytest.mark.slow),
    pytest.param(3, True, True, id="mhd_3d_positivity", marks=pytest.mark.slow),
]


def dual_energy_config(backend, dimensionality, mhd, positivity_preserving, differentiation_mode=FORWARDS):
    """
    A periodic finite-difference configuration with dual energy and one fixed time step.

    Args:
        backend: ``NATIVE_JAX`` or ``PALLAS``.
        dimensionality: The number of dimensions.
        mhd: Ideal MHD instead of hydrodynamics.
        positivity_preserving: The positivity-preserving WENO.
        differentiation_mode: ``BACKWARDS`` selects the Pallas adjoint kernels.

    Returns:
        The configuration, not finalized.
    """
    periodic = BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY)
    num_cells = GRIDS[dimensionality]
    return SimulationConfig(
        solver_mode=FINITE_DIFFERENCE,
        dimensionality=dimensionality,
        mhd=mhd,
        num_cells=StaticIntVector(*(num_cells + (-1,))[:3]),
        box_size=StaticFloatVector(*(cells / 16.0 for cells in (num_cells + (16,))[:3])),
        boundary_settings=BoundarySettings(*[periodic] * dimensionality),
        backend_config=BackendConfig(
            backend=backend,
            pallas_interpret=jax.default_backend() == "cpu",
            pallas_block_shape=(4, 4, 4) if dimensionality == 3 else (4, 4, 1),
            pallas_adjoint=backend == PALLAS and differentiation_mode == BACKWARDS,
        ),
        solver_config=FDSolverConfig(
            time_integrator=LSRK4,
            weno_positivity_preserving=positivity_preserving,
            dual_energy=True,
        ),
        differentiation_mode=differentiation_mode,
        fixed_timestep=True,
        num_timesteps=1,
        progress_bar=False,
    )


def flux_problem(backend, dimensionality, mhd, positivity_preserving, differentiation_mode=FORWARDS):
    """
    The interface flux of a backend and a random state with a third of its cells cold.

    Args:
        backend: ``NATIVE_JAX`` or ``PALLAS``.
        dimensionality: The number of dimensions.
        mhd: Ideal MHD instead of hydrodynamics.
        positivity_preserving: The positivity-preserving WENO.
        differentiation_mode: ``BACKWARDS`` selects the Pallas adjoint kernels.

    Returns:
        The function ``flux(conserved_state, internal_energy, axis)``, the
        conserved state and the dual-energy ``g``.
    """
    config = dual_energy_config(backend, dimensionality, mhd, positivity_preserving, differentiation_mode)
    registered_variables = get_registered_variables(config)
    num_cells = GRIDS[dimensionality]
    config = finalize_config(config, (registered_variables.num_vars,) + num_cells)
    params = SimulationParams(gamma=GAMMA, minimum_density=1e-10, minimum_pressure=1e-14)
    # the WENO flux sees the state without the interface fields and the dual-energy row (_evolve_state)
    num_components = 3 if mhd else dimensionality
    num_flux_variables = 8 if mhd else dimensionality + 2
    registered_variables = registered_variables._replace(num_vars=num_flux_variables, internal_energy_index=-1)

    rng = np.random.default_rng(0)
    density = np.exp(0.5 * rng.standard_normal(num_cells))
    velocity = 1.0 + 0.3 * rng.standard_normal((num_components,) + num_cells)
    kinetic_energy = 0.5 * density * np.sum(velocity ** 2, axis=0)
    cold = rng.random(num_cells) < 1.0 / 3.0
    cold_internal_energy = kinetic_energy / (0.5 * GAMMA * (GAMMA - 1.0) * COLD_MACH_NUMBER ** 2)
    recovered_internal_energy = np.where(cold, cold_internal_energy, 0.4 * kinetic_energy)
    total_energy = kinetic_energy + recovered_internal_energy

    state = np.zeros((num_flux_variables,) + num_cells)
    state[registered_variables.density_index] = density
    for component in range(num_components):
        state[registered_variables.momentum_index[component]] = density * velocity[component]
    if mhd:
        magnetic_field = 0.05 * rng.standard_normal((3,) + num_cells)
        total_energy = total_energy + 0.5 * np.sum(magnetic_field ** 2, axis=0)
        for component in range(3):
            state[registered_variables.magnetic_index[component]] = magnetic_field[component]
    state[registered_variables.energy_index] = total_energy

    # the switch takes g in exactly the cold cells
    np.testing.assert_array_equal(recovered_internal_energy < DUAL_ENERGY_ETA * total_energy, cold)
    internal_energy = np.where(cold, INTERNAL_ENERGY_RATIO, 1.0) * recovered_internal_energy

    def flux(conserved_state, internal_energy_density, axis):
        return _weno_flux(
            conserved_state,
            params,
            config,
            registered_variables,
            axis=axis,
            internal_energy_density=internal_energy_density,
        )

    return flux, jnp.asarray(state), jnp.asarray(internal_energy)


def largest_relative_difference(reference, other):
    """The largest difference of two arrays (variables first), relative to the largest value of each variable."""
    spatial_axes = tuple(range(1, reference.ndim))
    scale = np.max(np.abs(reference), axis=spatial_axes)
    difference = np.max(np.abs(other - reference), axis=spatial_axes)
    return float(np.max(difference / np.where(scale > 0.0, scale, 1.0)))


@pytest.mark.parametrize("dimensionality, mhd, positivity_preserving", SCHEMES)
def test_interface_flux(dimensionality, mhd, positivity_preserving):
    fluxes = {}
    for backend in (NATIVE_JAX, PALLAS):
        flux, state, internal_energy = flux_problem(backend, dimensionality, mhd, positivity_preserving)
        fluxes[backend] = [np.asarray(flux(state, internal_energy, axis)) for axis in range(dimensionality)]
    for axis in range(dimensionality):
        difference = largest_relative_difference(fluxes[NATIVE_JAX][axis], fluxes[PALLAS][axis])
        assert difference < FLUX_TOLERANCE, (axis, difference)


@pytest.mark.slow
@pytest.mark.parametrize("dimensionality, mhd, positivity_preserving", SCHEMES)
def test_gradient(dimensionality, mhd, positivity_preserving):
    axis = dimensionality - 1
    gradients = {}
    for backend in (NATIVE_JAX, PALLAS):
        flux, state, internal_energy = flux_problem(
            backend,
            dimensionality,
            mhd,
            positivity_preserving,
            differentiation_mode=BACKWARDS,
        )
        weights = jnp.asarray(np.random.default_rng(1).standard_normal(state.shape))

        def weighted_flux(conserved_state, internal_energy_density, flux=flux, weights=weights):
            return jnp.sum(weights * flux(conserved_state, internal_energy_density, axis))

        gradients[backend] = jax.grad(weighted_flux, argnums=(0, 1))(state, internal_energy)
    for native, pallas in zip(gradients[NATIVE_JAX], gradients[PALLAS]):
        assert float(jnp.max(jnp.abs(native))) > 0.0
        difference = float(jnp.max(jnp.abs(pallas - native)) / jnp.max(jnp.abs(native)))
        assert difference < GRADIENT_TOLERANCE, difference


@pytest.mark.parametrize("dimensionality, mhd, positivity_preserving", SCHEMES)
def test_one_step(dimensionality, mhd, positivity_preserving):
    num_cells = GRIDS[dimensionality]
    phases = np.meshgrid(*[2.0 * np.pi * np.arange(cells) / cells for cells in num_cells], indexing="ij")
    velocity_names = ("velocity_x", "velocity_y", "velocity_z")[: 3 if mhd else dimensionality]
    fields = {
        name: jnp.asarray(1.0 + 0.2 * np.sin(phases[0] + phases[-1] + shift))
        for shift, name in enumerate(velocity_names)
    }
    fields["density"] = jnp.asarray(np.exp(0.4 * np.sin(phases[0] - phases[-1])))
    speed_squared = sum(fields[name] ** 2 for name in velocity_names)
    # a cold stream: the Mach number runs from 10 (switch off) to 100 (switch on)
    mach_number = 10.0 ** (1.5 + 0.5 * np.sin(phases[1]))
    fields["gas_pressure"] = fields["density"] * speed_squared / (GAMMA * mach_number ** 2)
    if mhd:
        for name, strength in (("magnetic_field_x", 0.02), ("magnetic_field_y", 0.03), ("magnetic_field_z", 0.01)):
            fields[name] = jnp.full(num_cells, strength)
        fields.update(
            zip(
                ("interface_magnetic_field_x", "interface_magnetic_field_y", "interface_magnetic_field_z"),
                initialize_interface_fields(
                    fields["magnetic_field_x"],
                    fields["magnetic_field_y"],
                    fields["magnetic_field_z"],
                ),
            )
        )
    params = SimulationParams(gamma=GAMMA, t_end=0.004, minimum_density=1e-10, minimum_pressure=1e-14)
    final_states = {}
    for backend in (NATIVE_JAX, PALLAS):
        config = dual_energy_config(backend, dimensionality, mhd, positivity_preserving)
        registered_variables = get_registered_variables(config)
        initial_state = construct_primitive_state(
            config=config,
            registered_variables=registered_variables,
            **fields,
        )
        # g away from the recovered internal energy, which it equals after the construction
        initial_state = initial_state.at[registered_variables.internal_energy_index].multiply(INTERNAL_ENERGY_RATIO)
        config = finalize_config(config, initial_state.shape)
        final_states[backend] = np.asarray(time_integration(initial_state, config, params, registered_variables))
    assert np.all(np.isfinite(final_states[NATIVE_JAX]))
    difference = largest_relative_difference(final_states[NATIVE_JAX], final_states[PALLAS])
    assert difference < STEP_TOLERANCE, difference
