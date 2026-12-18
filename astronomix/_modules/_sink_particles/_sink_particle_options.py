"""
Configuration container for sink particles.

Sink particles grow from seeds, one in every cell, whose activation rises
from 0 to 1 with smooth versions of the creation checks of Federrath et al.
(2010), ApJ 713, 269, Section 2.2. They accrete the gas above the density
threshold within their accretion radius (Section 2.3), at a rate that rises
with their activation, and a seed merges into a more active seed within its
accretion radius. The density threshold is derived from the Jeans length
resolution (Eq. 32 of the paper). All options here are static: changing them
triggers recompilation.
"""

# typing
from typing import NamedTuple


class SinkParticleConfig(NamedTuple):
    """
    Static configuration of the sink particles: their formation, their
    accretion of gas and their motion.

    The checks are smooth by default. The hard scheme of Federrath et al.
    (2010) needs ``check_width``, ``spatial_width_in_cells``,
    ``position_update_mass`` and ``activation_time`` all set to 0.

    A sink moves once per hydro step, under the gravity of the gas, of the
    other sinks and of the external potential (``_sink_particle_dynamics.py``).
    Adaptive steps keep every sink from moving more than half a cell per step.

    Along a non-periodic axis a sink can leave the box. It keeps its slot, a
    warning is printed, and its gravity fades out between one cell inside and
    one cell outside the edge; beyond that it moves in a straight line. Where
    the Poisson solve treats the edge of the box differently from the gas
    boundaries (periodic gas with ``poisson_manual_open_boundaries``, mixed
    boundaries), a sink within 4 cells of the edge (2 with VL2) feels a force
    from itself, and the forces between masses are not exactly equal and
    opposite.
    """

    #: Switch sink particles on or off.
    sink_particles: bool = False

    #: Size of the sink particle arrays. JIT requires fixed array sizes, so
    #: this many slots are allocated up front; every seed of activation above
    #: 0 holds one, until it has merged completely into another seed. When a
    #: new seed would need more slots, the run stops with an error. Sinks
    #: passed into a run, or restored from a checkpoint, with fewer slots get
    #: empty slots appended; with more slots, the run does not start.
    max_num_sinks: int = 256

    #: Length of the list of cells whose inactive seed can get a creation
    #: weight above 0: the interior cells that pass the density,
    #: converging-flow and potential-minimum checks and are not blocked by a
    #: sink or by an earlier seed of their cell. Only these get the checks
    #: that need a control volume (Jeans instability, bound state). Cells
    #: beyond this number are skipped for that step, with a warning.
    max_num_candidates: int = 128

    #: Accretion radius r_acc in units of the grid spacing. It sets both the
    #: radius of the control volume and the density threshold. Federrath et
    #: al. (2010), Section 4.2.1, use r_acc = 2.5 grid cells. With ghost cells,
    #: its integer part must not exceed num_ghost_cells.
    accretion_radius_in_cells: float = 2.5

    #: Width ω of the smooth steps that replace the yes/no creation and
    #: accretion checks, in units of each check's own margin (e.g. ρ / ρ_res − 1
    #: for the density check). A strict check (>: density, Jeans instability,
    #: bound state) contributes 0 up to its threshold and 1 from ω beyond it.
    #: The other checks (converging flow, potential minimum, gas moving toward
    #: the sink) contribute 1 up to their threshold and 0 from ω past it, on
    #: the failing side. ω is also the width of
    #:
    #: * the sharing of a cell's gas between seeds (``_sink_particle_accretion.py``);
    #: * the merging of seeds by their activations (``_sink_particle_merging.py``).
    #:
    #: 0 gives the hard checks: the most bound seed takes all of a cell's gas,
    #: and any less active seed merges completely. Must lie in [0, 1).
    check_width: float = 0.1

    #: Width ℓ, in cells, over which spatial weights pass from 1 to 0: the edge
    #: of the accretion radius, the passage from a cell to its neighbour, and
    #: the softening of a sink's potential in the accretion bound check. 0
    #: gives sharp edges. Must lie in [0, 1].
    spatial_width_in_cells: float = 0.5

    #: Mass ε, in units of ρ_res ΔV, added to a seed's mass in the denominator
    #: of its position update, so that a light seed moves little towards the
    #: gas it takes; a full sink holds far more mass and moves almost as
    #: without it. With much smaller values than 1, the derivatives of the
    #: position and velocity of a light seed grow from step to step. 0 moves a
    #: seed to the centre of mass of itself and the accreted gas. Must be ≥ 0.
    position_update_mass: float = 1.0

    #: Activation time in units of the free-fall time at the density threshold,
    #: t_ff = (3π / (32 G ρ_res))^½, so that the physical time is
    #: τ = ``activation_time`` × t_ff. The activation of a seed rises towards
    #: its creation weight by at most Δt / τ per step, and a partial seed
    #: accretes and merges at a rate per τ, so that none of them depends on the
    #: step size. 0 raises the activation to the weight at once, and accretes
    #: and merges fixed fractions per step. Must be ≥ 0.
    activation_time: float = 0.05
