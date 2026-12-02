"""
The straight-through derivative of the finite-difference scheme with a Riemann
flux (``FDSolverConfig.ad_smooth_sibling``): values of the configured scheme,
derivative of its smooth sibling at the same state.

The limiters of the scheme (the WENO-Z weights with a relative epsilon of
1e-6, the MP bounds and, with ``correction_ramp=False``, the smoothness switch
of the cell-flux correction) decide between consistent values at ripple
amplitude. Differentiated, each decision
becomes the stencil of the branch that was active, and the exact derivative of
a turbulent run is carried by a few cells and predicts no finite difference of
the result. The smooth sibling (``sibling_config``) is the same scheme with

    the ramped correction weight      ``FDSolverConfig.correction_ramp``,
    the basis blend                   ``FDSolverConfig.basis_blend``,
    the smooth limiters               ``FDSolverConfig.smooth_limiters``,

a scheme of the same order whose exact derivative follows finite differences.
It is not the scheme of the forward run: it leaves small ripples at jumps its
sensor does not mark. The rule keeps both properties: for a flux F of the
configured scheme and F~ of the sibling,

    value       F(q)                bit for bit the run without the option,
    derivative  dF~/dq at q         the exact derivative of the sibling,

at the two places where the limiters act: the interface flux of every axis
(``_riemann_flux.interface_flux``) and the edge EMFs of the constrained
transport (``_flux_form_ct._edge_emfs_of_the_scheme``). Everything behind them
(flux differences, the curl of the EMFs, the energy fluxes, the stage
combination) is differentiated as it is, at the values of the run.

The derivative is not the gradient of the forward map; it is the tangent of a
neighbouring consistent scheme along the trajectory of the configured one.
"""

# jax
import jax

# astronomix containers
from astronomix.option_classes.simulation_config import SimulationConfig


def sibling_config(config: SimulationConfig) -> SimulationConfig:
    """
    The configuration of the smooth sibling of the configured scheme: the
    ramped correction weight, the basis blend and the smooth limiters, and no
    straight-through rule of its own (the sibling is differentiated exactly).
    It is not passed through ``finalize_config``: the grid, the ghost layers
    (those of ``ad_smooth_sibling``, which cover the sibling's stencil) and the
    backend are the ones of the run.
    """
    solver = config.solver_config._replace(
        correction_ramp=True, basis_blend=True, smooth_limiters=True, ad_smooth_sibling=False
    )
    return config._replace(solver_config=solver)


def with_derivative_of_sibling(primals, *, scheme, sibling):
    """
    ``scheme(*primals)`` with the derivative of ``sibling(*primals)``: the
    value passes through as it is, and ``sibling`` is traced under a
    differentiation only, so that the program of a run that is not
    differentiated is the one of the scheme alone.

    Both functions take the same positional arguments and return the same
    pytree structure; anything static (configuration, axis) is closed over.
    The rule is a ``jax.custom_jvp``: forward mode takes the tangent of the
    sibling, reverse mode its transpose. The value the rule returns is the
    ruled function itself, so the rule holds in every order: under a second
    differentiation (a Hessian-vector product) the derivative of the value is
    again the sibling's tangent, not the scheme's own derivative, and the
    tangent is differentiated as the sibling's.

    Args:
        primals: The tuple of differentiable arguments.
        scheme: The function that gives the values.
        sibling: The function that gives the derivative.

    Returns:
        ``scheme(*primals)``.
    """

    @jax.custom_jvp
    def straight_through(*arguments):
        return scheme(*arguments)

    @straight_through.defjvp
    def sibling_tangent(arguments, tangents):
        _, tangent = jax.jvp(sibling, arguments, tangents)
        return straight_through(*arguments), tangent

    return straight_through(*primals)
