"""
astronomix: a differentiable finite-volume / finite-difference (magneto)hydrodynamics code.

This top-level package re-exports the most commonly used entry points — the
configuration and parameter containers, the state struct and the sink particle
containers, the variable registry, the initial condition helpers and the
``time_integration`` driver — so that user scripts can import them directly
from ``astronomix``.
"""

# astronomix constants
from astronomix.option_classes.simulation_config import (
    NATIVE_JAX,
    PALLAS,
    OPTIMAL_BACKEND,
    FINITE_VOLUME,
    FINITE_DIFFERENCE,
    RK2_SSP,
    MUSCL_HANCOCK,
    VL2,
    SSPRK54,
    SSPRK33,
    LSRK4,
    WENO_FLUX_SPLITTING,
    RIEMANN_FLUX,
    IDEAL_GAS,
    ISOTHERMAL,
    POLYTROPIC,
    DONOR_CELL,
    PIECEWISE_LINEAR,
    MINMOD,
    VAN_LEER,
    SUPERBEE,
    DOUBLE_MINMOD,
    HLL,
    HLLC,
    HLLC_EINFELDT,
    LAX_FRIEDRICHS,
    HLLD,
    HLL5R,
    RIEMANN_BY_EOS,
    HLLEM_T,
    HLLD_BOUNDED,
    GLM,
    CONSTRAINED_TRANSPORT,
    INDUCTION_SOURCE,
    FORWARDS,
    BACKWARDS,
    OPEN_BOUNDARY,
    REFLECTIVE_BOUNDARY,
    PERIODIC_BOUNDARY,
    CARTESIAN,
    SPHERICAL,
    ON_DEVICE,
    TO_DISK,
)

# astronomix containers
from astronomix.option_classes.simulation_config import (
    SimulationConfig,
    FVSolverConfig,
    FDSolverConfig,
    PassiveScalarConfig,
    DiffusionConfig,
    BoundarySettings,
    BoundarySettings1D,
    SnapshotSettings,
    PositivityConfig,
    GravityConfig,
    BackendConfig,
)
from astronomix.option_classes.presets import (
    ATHENAPK_VL2,
    BEATTIE_REFERENCE,
    FD_PAPER,
    FD_RIEMANN_IDEAL_GAS,
    FD_RIEMANN_ISOTHERMAL,
)
from astronomix.option_classes.simulation_params import SimulationParams
from astronomix._modules._stellar_wind.stellar_wind_options import WindParams
from astronomix._modules._sink_particles._sink_particle_options import SinkParticleConfig
from astronomix.data_classes.simulation_state_struct import (
    SinkParticles,
    StateStruct,
)
from astronomix._modules._turbulence_driving import TurbulenceDrivingConfig, TurbulenceDrivingParams
from astronomix.units import CodeUnits

# astronomix functions
from astronomix.data_classes.simulation_helper_data import get_helper_data
from astronomix.variable_registry.registered_variables import get_registered_variables
from astronomix.option_classes.simulation_config import finalize_config
from astronomix.data_classes.simulation_state_struct import finalize_state
from astronomix.initial_condition_generation.construct_primitive_state import (
    construct_primitive_state,
)
from astronomix._finite_difference._magnetic_update._constrained_transport import (
    initialize_interface_fields,
)
from astronomix.time_stepping.time_integration import time_integration
from astronomix.setup_helpers import restart_from_latest_checkpoint
from astronomix.initial_condition_generation.magnetic_field_from_vector_potential import (
    setup_magnetic_fields_from_vector_potential,
)
