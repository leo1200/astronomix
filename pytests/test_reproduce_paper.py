"""Regenerate every methods-paper figure from the ``examples/`` generators.

The faithful figure generators live under ``examples/scripts/`` (the same
scripts a user runs to reproduce a figure by hand). This module drives them:
each entry in :data:`PAPER_FIGURES` names one paper figure, the ordered
generator invocation(s) that build it, and the output file(s) it must produce.
The figures are outputs, not tracked files: a case passes when its steps
write every listed file.

Run the whole set (slow, needs a GPU)::

    pytest pytests/test_reproduce_paper.py --reproduce-paper

Without ``--reproduce-paper`` every case is skipped, so a normal ``pytest`` run
stays fast. Each generator is executed as a subprocess with the repository root
on ``PYTHONPATH`` (so it imports this worktree's ``astronomix``) and its own
directory as the working directory (so ``from _common import ...`` and the
relative ``data/`` / ``figures/`` directories resolve). ``autocvd`` inside each
generator selects a free GPU.

Hardware-gated cases are intentionally excluded from the automated set because
they need resources beyond a single node (run them by hand — see each module's
docstring):

* ``differentiability/kh_recon.py`` — heavy reconstruction optimisation campaign
  (with the diagnostics ``kh_reversal_error.py``, ``kh_node_refinement.py`` and
  ``kh_coarse_target.py``); its figures (``kh_horizon.svg``,
  ``kh_example_T120.svg``) are drawn from the stored results by
  ``kh_paper_figures.py``.
* ``scaling/strong_scaling_speedup.py`` — the combined hydro+MHD speedup figure
  is measured across separate 4-/8-GPU H100/H200 machines, then assembled with
  ``--plot``.
* ``scaling/scaling_campaign.py`` — single-GPU / block-shape / strong-scaling
  measurement driver (writes NPZ+JSON caches, not a single figure).
* ``scaling/weak_scaling_hydro.py`` / ``weak_scaling_mhd.py`` — multi-node
  weak scaling of both schemes launched under Slurm (up to 128 GPUs on 32
  nodes; ``pytests/runners/weak_{hydro,mhd}.sh``, tables and figure by
  ``scaling/make_weak_tables.py``).
* ``scaling/strong_scaling_speedup.py`` on GH200 nodes
  (``pytests/runners/strong_scaling.sh``).
* ``scaling/pallas_speedup.py --measure`` — single-GPU sweeps of R5-FD and
  VL2-FV on both backends (N = 64 to 256, about an hour on one GH200); the
  figure ``pallas_speedup.svg`` is then drawn from the caches without
  ``--measure``.
* ``forward/mhd/alfven_spdp_runtime.py --sp`` / ``--dp`` / ``--athenapk`` — the
  single-GPU measurements behind the performance figure (about an hour on
  one GH200; AthenaPK needs its own build). Their results are tracked under
  ``pytests/mhd/data/astronomix/gh200/``, and the automated set below draws
  the figure from them.
* ``forward/mhd/mhd_jet.py --res 512`` — the jet figure of the paper, 512^3
  with R5-FD on one GH200 (43 min, 42 GiB).
* the paper's turbulence runs at 256^3 and 512^3 (``pytests/runners/turb_paper.sh``;
  the 512^3 runs take 10-20 h and resume across jobs). The automated set below
  runs the same setups at 128^3 and 256^3.
* ``forward/mhd/turbulence/dynamo_convergence.py`` — the FD vs FV Reynolds and
  Prandtl number study (``run_dynamo_ladder.sh``; the 256^3 runs take hours).

The single-node ``checkpoint_scaling`` and 2-GPU ``extended_strong_scaling``
figures ARE included above.
"""

# general
import os
import subprocess
import sys
import time
from pathlib import Path

# typing
from typing import NamedTuple, Sequence, Tuple

# testing
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / "examples" / "scripts"


class Step(NamedTuple):
    """One generator invocation: a script (relative to ``examples/scripts``)
    and its command-line arguments."""

    script: str
    args: Tuple[str, ...] = ()


class PaperFigure(NamedTuple):
    """One paper figure: the ordered generator steps that build it and the
    output files (relative to each step's directory) it must produce."""

    name: str
    steps: Sequence[Step]
    outputs: Sequence[str]


# The turbulence figures need the ISM and ICM regimes at both resolutions before
# the figure assemblers (make_fig14 / make_fig15) run; most other figures are a
# single generator call (some with a ``--double`` / ``--rerun`` flag).
# NOTE: these steps and figures are those of the previous turbulence section
# (WENO-Z finite differences against VL2-FV). The paper's turbulence figures
# for R5-FD and VL2-FV (slices, dissipation and spectra per regime) are drawn
# from the production runs (up to 2048^3 cells) by scripts that are not in the
# repository yet, so they are not part of the automated set.
_TURB = "forward/mhd/turbulence"
_TURB_STEPS = [
    Step(f"{_TURB}/paper_turbulence.py",
         ("--mturb", "10", "--beta", "0.1", "--eos", "iso", "--tcross", "5",
          "--cfl", "0.75", "--rhomin", "1e-3", "--floor", "1", "--alfven-ceiling", "10",
          "--N", str(N), "--tag", f"ISM_N{N}"))
    for N in (128, 256)
] + [
    Step(f"{_TURB}/paper_turbulence.py",
         ("--mturb", "0.5", "--beta", "1e6", "--eos", "iso", "--tcross", "30",
          "--F0", "2.4", "--N", str(N), "--tag", f"ICM_N{N}"))
    for N in (128, 256)
] + [
    Step(f"{_TURB}/make_fig14.py"),
    Step(f"{_TURB}/make_fig15.py"),
]

# The growth of grid-scale perturbations on a uniform field oblique to the grid:
# HOW-MHD, R5-FD and VL2-FV for the field directions (1, 1) and (2, 1) in double
# precision (256 x 256 x 8 cells, five Alfven crossing times), then the figure.
_OBLIQUE = "validation/ct_upwind_dissipation/oblique_field_stability.py"
_OBLIQUE_STEPS = [
    Step(_OBLIQUE, ("--scheme", scheme, "--direction", direction, "--N", "256", "--chunks", "100"))
    for scheme in ("how-mhd", "r5-fd", "vl2-fv")
    for direction in ("1,1", "2,1")
] + [Step(_OBLIQUE, ("--plot",))]


PAPER_FIGURES = [
    # --- differentiability ------------------------------------------------
    # NOTE: the differentiability figures below are those of the paper's current
    # Secs. 5 and 6, generated with the WENO-Z finite-difference scheme.
    PaperFigure(
        "eigen_initialization",
        # the scheme with a Riemann flux, linearized in double precision
        [Step("differentiability/eigen_initialization.py", ("--scheme", "riemann", "--double"))],
        ["figures/eigenvalue_spectrum_riemann_fp64.png",  # paper: eigenvalue_spectrum_final
         "figures/eigenmode_final_states_riemann_fp64.png",
         "figures/eigenmode_transient_test_riemann_fp64.png"],
    ),
    PaperFigure(
        "sensitivity",
        [Step("differentiability/sensitivity.py")],
        ["figures/gradient_3d_gaussian.svg", "figures/gradient_convergence_test.svg"],
    ),
    PaperFigure(
        "shock_tube_sensitivity",
        [Step("differentiability/shock_tube_sensitivity.py")],
        ["figures/shock_tube_sensitivity.svg",
         "figures/shock_tube_sensitivity_step_sweep.svg"],
    ),
    # Plain Adam on the 3 x 128^3 initial velocity with the Pallas adjoint of the
    # WENO flux (~7 min per step, 9.9 GiB, one GH200; the paper's run took 119
    # steps / 15.4 h to the 600x loss reduction; optimize_velocity.py resumes, so
    # run it as a chain of jobs), then the panel snapshots and the rendering
    # (pyvista + vtk; needs an OpenGL context, see make_panels_fig.py).
    PaperFigure(
        "field_level_inference",
        [Step("differentiability/field_level_inference/optimize_velocity.py",
              ("--resolution", "128", "--num-steps", "300", "--learning-rate", "3e-3",
               "--target-reduction", "600", "--flux-adjoint", "pallas",
               "--run-directory", "adam_N128")),
         Step("differentiability/field_level_inference/make_panel_snaps.py",
              ("--resolution", "128", "--state", "adam_N128/best_state.npy",
               "--summary", "adam_N128/run_summary.json", "--out", "panel_snaps.npz")),
         Step("differentiability/field_level_inference/make_panels_fig.py",
              ("--snaps", "panel_snaps.npz", "--out", "field_level_inference.png"))],
        ["field_level_inference.png"],
    ),
    # --- forward hydro ----------------------------------------------------
    PaperFigure(
        "double_blast",
        [Step("forward/hydro/double_blast.py", ("--rerun",))],
        ["figures/double_blast.pdf"],
    ),
    PaperFigure(
        "sedov_blast",
        [Step("forward/hydro/sedov_blast.py", ("--rerun", "--res", "256"))],
        ["figures/sedov_blast_256.png"],
    ),
    PaperFigure(
        "shock_tube1D",
        [Step("forward/hydro/shock_tube1D.py")],
        ["figures/shock_tube1D_test.svg"],
    ),
    PaperFigure(
        "sound_wave_convergence",
        [Step("forward/hydro/sound_wave_convergence.py")],
        ["figures/sound_wave3D_convergence.svg"],
    ),
    # --- forward mhd ------------------------------------------------------
    PaperFigure(
        "mhd_blast",
        [Step("forward/mhd/mhd_blast.py", ("--rerun", "--res", "128", "256"))],
        ["figures/mhd_blast_test1_256cells.png"],
    ),
    PaperFigure(
        "orszag_tang",
        [Step("forward/mhd/orszag_tang.py", ("--rerun",))],
        ["figures/orszag_tang.svg"],
    ),
    PaperFigure(
        "alfven_convergence",
        [Step("forward/mhd/alfven_convergence.py", ("--node", "gh200"))],
        ["../../../../pytests/mhd/figures/gh200/alfven_wave3D_dp_convergence.svg"],
    ),
    # Drawn from the tracked single-GPU measurements (see the module docstring).
    PaperFigure(
        "alfven_performance",
        [Step("forward/mhd/alfven_spdp_runtime.py", ("--plot", "--node", "gh200"))],
        ["../../../../pytests/mhd/figures/gh200/alfven_wave3D_dp_runtime.svg"],
    ),
    PaperFigure(
        "isothermal_shock_tube",
        [Step("forward/mhd/isothermal_shock_tube.py", ("--rerun",))],
        ["figures/isothermal_shock_tube.svg"],
    ),
    PaperFigure(
        "colliding_stream_slab",
        [Step("forward/mhd/colliding_stream_slab.py", ("--rerun",))],
        ["figures/colliding_stream_slab.svg"],
    ),
    PaperFigure(
        "oblique_field_growth",
        _OBLIQUE_STEPS,
        ["figures/oblique_field_growth.svg"],
    ),
    PaperFigure(
        "turbulence",
        _TURB_STEPS,
        ["figures/turbulence_slices.svg", "figures/turbulence_spectra_smooth.svg"],
    ),
    # --- forward self-gravity --------------------------------------------
    PaperFigure(
        "jeans_convergence",
        [Step("forward/self_gravity/jeans_convergence.py", ("--rerun",))],
        ["figures/jeans_waves_error_convergence.svg"],
    ),
    PaperFigure(
        "slab_convergence",
        [Step("forward/self_gravity/slab_convergence.py", ("--rerun",))],
        ["figures/slab_error_convergence.svg"],
    ),
    PaperFigure(
        "energy_conservation_comparison",
        [Step("forward/self_gravity/energy_conservation_comparison.py",
              ("--double", "--rerun"))],
        ["figures/energy_conservation_comparison_fp64.svg"],
    ),
    PaperFigure(
        "evrard_energy_convergence",
        [Step("forward/self_gravity/evrard_energy_convergence.py",
              ("--double", "--rerun"))],
        ["figures/evrard_energy_convergence_fp64.svg"],
    ),
    PaperFigure(
        "evrard_timestep_convergence",
        [Step("forward/self_gravity/evrard_timestep_convergence.py",
              ("--double", "--rerun"))],
        ["figures/evrard_timestep_convergence_fp64.svg"],
    ),
    PaperFigure(
        "radial_profiles_comparison",
        [Step("forward/self_gravity/radial_profiles_comparison.py",
              ("--double", "--rerun"))],
        ["figures/collapse_radial_profiles_comparison_fp64.svg"],
    ),
    # --- scaling ----------------------------------------------------------
    PaperFigure(
        "checkpoint_scaling",
        [Step("scaling/checkpoint_scaling.py")],
        ["figures/checkpoint_scaling.svg"],
    ),
    # Single-node 2-GPU strong-scaling sweep (FV/FD-JAX/FD-Pallas up to N=256).
    PaperFigure(
        "extended_strong_scaling",
        [Step("scaling/extended_strong_scaling.py")],
        ["figures/sound_wave3D_extended_strong_scaling.svg"],
    ),
]


@pytest.mark.parametrize(
    "figure", PAPER_FIGURES, ids=lambda figure: figure.name
)
def test_reproduce_paper_figure(figure, request):
    """Run one paper figure's generator step(s) and assert its outputs appear.

    Skipped unless ``--reproduce-paper`` is passed, so a normal ``pytest`` run
    stays fast. Each step is executed with the repository root on PYTHONPATH and
    its own directory as cwd; afterwards every declared output file must have
    been written by the steps (the figures are outputs, not tracked files).

    Args:
        figure: The :class:`PaperFigure` describing one paper figure.
        request: The pytest request, used to read the ``--reproduce-paper`` flag.
    """
    if not request.config.getoption("--reproduce-paper"):
        pytest.skip("pass --reproduce-paper to regenerate the paper figures")

    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    started = time.time()
    for step in figure.steps:
        script = EXAMPLES / step.script
        assert script.exists(), f"generator missing: {script}"
        subprocess.run(
            [sys.executable, str(script), *step.args],
            cwd=str(script.parent),
            check=True,
            env=env,
        )

    # Outputs are resolved relative to the last step's directory.
    out_dir = (EXAMPLES / figure.steps[-1].script).parent
    for rel in figure.outputs:
        produced = out_dir / rel
        assert produced.exists(), f"{figure.name}: expected output missing: {produced}"
        assert produced.stat().st_mtime >= started, f"{figure.name}: output not written by this run: {produced}"
