"""
Configuration container for sink particles.

Sink particles grow from seeds, one in every cell, whose activation rises
from 0 to 1 with smooth versions of the creation checks of Federrath et al.
(2010), ApJ 713, 269, Section 2.2, and they accrete the gas above the density
threshold within their accretion radius (Section 2.3), at a rate that rises
with the smooth step 3a² − 2a³ of their activation a. A seed merges into a
more active seed within its accretion radius. The widths of the smooth
checks and the activation time are set here; with ``check_width``,
``spatial_width_in_cells``, ``position_update_mass`` and ``activation_time``
all 0 the scheme is the hard scheme of the paper. The density threshold is
derived from the Jeans length resolution (Eq. 32 of the paper).
They move with a kick-drift-kick leapfrog, once per hydro step, and all their
gravity goes through the grid (Gong & Ostriker 2013, ApJS 204, 8). All options
here are static: changing them triggers recompilation.
"""

# typing
from typing import NamedTuple


class SinkParticleConfig(NamedTuple):
    """
    Static configuration of the sink particles: their formation, their
    accretion of gas and their motion.

    A sink moves with a kick-drift-kick leapfrog, once per hydro step, under
    the gravity of the gas, of the other sinks and of the external potential.
    All of it goes through the grid: the sink's mass is spread over the 3×3×3
    cells around it with triangular-shaped-cloud weights and added to the gas
    density of the Poisson solve, and its acceleration is read back from the
    same cells with the same weights, so a sink feels no force from itself
    and the forces between two masses are equal and opposite. Adaptive steps
    keep every sink from moving more than half a cell per step.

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
    #: new seed would need more slots,
    #: the run stops with an error. Sinks passed into a run, or
    #: restored from a checkpoint, with fewer slots get empty slots appended;
    #: with more slots, the run does not start.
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
    #: for the density check). A check contributes 0 below its threshold and 1
    #: beyond threshold + ω. ω also sets two derived widths:
    #:
    #: * the sharpness β = 1 / ω of the sharing of a cell's gas between the
    #:   seeds that can accrete it: each seed's share is weighted by e^(−β η),
    #:   with η the specific energy of the gas relative to the seed in units
    #:   of c_s², so the weight falls by a factor e over the energy ω c_s² over
    #:   which the potential-minimum check falls from 1 to 0;
    #: * the merging width δ = ω: a seed of activation a merges into one of
    #:   activation a' within its accretion radius with a fraction that rises
    #:   from 0 at a = a' to 1 at a ≤ (1 − δ) a', taken at a rate set by the
    #:   activation time; within a home cell the earlier seed counts as
    #:   1 / (1 − δ) times as active. Over the same width, a neighbour stops
    #:   holding a seed back in f_prox as its activation falls below the
    #:   seed's own weight.
    #:
    #: ω = 0 gives the hard checks, β = ∞ (the most bound seed takes all of a
    #: cell's gas) and δ = 0 (any less active seed merges completely). The hard
    #: scheme needs ω = 0 together with ``spatial_width_in_cells``,
    #: ``position_update_mass`` and ``activation_time`` set to 0. Must lie in
    #: [0, 1).
    check_width: float = 0.1

    #: Width ℓ, in cells, over which spatial weights pass from 1 to 0: the edge
    #: of the accretion radius, the passage from a cell to its neighbour, and
    #: the softening of a sink's potential in the accretion bound check. 0
    #: gives sharp edges. The hard scheme needs ℓ = 0, together with
    #: ``check_width``, ``position_update_mass`` and ``activation_time`` set
    #: to 0. Must lie in [0, 1].
    spatial_width_in_cells: float = 0.5

    #: Mass ε, in units of ρ_res ΔV, added to a seed's mass in the
    #: denominator of its position update, so that a seed that has accreted
    #: little moves little. With ε = 1 a seed moves as if it held at least the
    #: gas of one cell at the density threshold: a light seed moves little
    #: towards the small amounts of gas it takes, while a full sink, which
    #: holds far more, moves almost as without it. Much smaller values let a
    #: light seed follow the gas it takes so closely that the derivatives of
    #: its position and velocity grow from step to step. 0 moves a seed to the
    #: centre of mass of itself and the accreted gas. The hard scheme needs
    #: ε = 0, together with ``check_width``, ``spatial_width_in_cells`` and
    #: ``activation_time`` set to 0. Must be ≥ 0.
    position_update_mass: float = 1.0

    #: Activation time τ, in units of the free-fall time at the density
    #: threshold, (3π / (32 G ρ_res))^½: the activation of a seed rises
    #: towards its creation weight by at most Δt / τ per step, so that the
    #: rise spans the same physical time at every step size. τ also sets the
    #: rates at which a partial seed accretes and merges: it takes the
    #: fraction f of a per-step accretion at the rate f / (1 − f) per τ, and
    #: gives the fraction μ of a per-step merge at the rate μ per τ. 0 raises
    #: the activation to the weight at once, and keeps the per-step
    #: fractions. The hard scheme needs τ = 0, together with ``check_width``,
    #: ``spatial_width_in_cells`` and ``position_update_mass`` set to 0. Must
    #: be ≥ 0.
    activation_time: float = 0.05
