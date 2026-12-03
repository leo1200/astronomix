"""
Single-precision safety of the time integration.

1. The SSPRK drivers (``_integrators/_explicit_rk.py``) must not scale the
   state. In float32 the SSPRK(3,3) pair (1/3, 2/3) rounds to a sum of
   1 + 2^-25; formed as ``k0 u_0 + kcurr u_curr`` every step multiplied the
   state by that factor (+3.0e-8 per step in mass, measured in the Mach 4
   ladder of the R5-FD scheme: +0.46 % over 1.5e5 steps). With a zero
   right-hand side every stage must give back its state bit for bit.
2. Float64 results are those of the weighted form (checked against an inline implementation to rounding; that the
   compiled float64 step is bit for bit the previous code's was checked when the fix was made, commit message).
3. The float32 loop clock (``time_stepping/_time_loop.py``) must follow the
   integrated time when dt is a few units in the last place of t (late in a
   long run): a plain sum advanced it by whole units per step, off by up to
   tens of per cent.
4. A kernel grid that the block does not tile is refused
   (``_pallas_helpers._tiling_grid``), instead of leaving cells unwritten.
"""

# general
import numpy as np
import pytest

# jax
import jax
import jax.numpy as jnp

# astronomix
from astronomix._integrators import _explicit_rk as rk
from astronomix._pallas_helpers import _tiling_grid
from astronomix.time_stepping._time_loop import ADAPTIVE_WHILE, FIXED_STEP, integrate


def _zero_rhs(u, dt_stage):
    return jax.tree_util.tree_map(jnp.zeros_like, u)


def _random_state(dtype):
    key = jax.random.key(7)
    q = 1.0 + 0.3 * jax.random.uniform(key, (5, 16, 8), dtype=jnp.float32)
    fields = tuple(0.5 * jax.random.normal(k, (16, 8), dtype=jnp.float32) for k in jax.random.split(key, 3))
    return jax.tree_util.tree_map(lambda a: a.astype(dtype), (q, fields))


@pytest.mark.parametrize("scheme", ["ssprk33", "ssprk4"])
def test_float32_stages_with_a_zero_increment_give_back_the_state_bit_for_bit(scheme):
    u0 = _random_state(jnp.float32)
    step = jax.jit(lambda u: getattr(rk, scheme)(u, jnp.float32(1e-3), rhs=_zero_rhs))
    u = u0
    for _ in range(200):
        u = step(u)
    for a, b in zip(jax.tree_util.tree_leaves(u), jax.tree_util.tree_leaves(u0)):
        assert a.dtype == jnp.float32
        assert np.array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("scheme", ["ssprk33", "ssprk4"])
def test_float32_mass_of_a_linear_advection_does_not_drift(scheme):
    """A conservative right-hand side (periodic upwind advection): the sum of the state must not grow by 2^-25
    per step (the old weighted form: +3e-8 per step)."""
    n = 256
    x = (np.arange(n) + 0.5) / n
    u0 = jnp.asarray(1.0 + 0.3 * np.sin(2 * np.pi * x) + 0.1 * np.cos(6 * np.pi * x), dtype=jnp.float32)

    def rhs(u, dt_stage):
        return -dt_stage * n * (u - jnp.roll(u, 1))

    step = jax.jit(lambda u: getattr(rk, scheme)(u, jnp.float32(0.3 / n), rhs=rhs))
    u = u0
    steps = 2000
    for _ in range(steps):
        u = step(u)
    drift_per_step = (np.asarray(u, dtype=np.float64).sum() / np.asarray(u0, dtype=np.float64).sum() - 1.0) / steps
    assert abs(drift_per_step) < 3e-9, f"mass drift {drift_per_step:.2e} per step (old weighted form: +3e-8)"


@pytest.mark.parametrize("scheme", ["ssprk33", "ssprk4"])
def test_float64_results_are_those_of_the_weighted_form(scheme):
    """The float64 path is the weighted form k0 u0 + kcurr u + du (one step with a nonzero increment, against an
    inline eager implementation of that form; XLA may contract the compiled form into fused multiply-adds, so the
    comparison is to a few units in the last place)."""
    with jax.enable_x64(True):
        u0 = jnp.asarray(np.linspace(0.5, 2.0, 64), dtype=jnp.float64)

        def rhs(u, dt_stage):
            return dt_stage * jnp.sin(3.0 * u)

        dt = 0.01
        got = getattr(rk, scheme)(u0, dt, rhs=rhs)
        if scheme == "ssprk33":
            u = u0
            for k0, kcurr, krhs in rk._SSPRK33_STAGES:
                u = k0 * u0 + kcurr * u + rhs(u, krhs * dt)
            expected = u
        else:
            k0s, krhs, kcurrs, finals = rk._SSPRK4_K0, rk._SSPRK4_KRHS, rk._SSPRK4_KCURR, rk._SSPRK4_FINAL
            u, u_final = u0, finals[0] * u0
            for i in range(4):
                u = k0s[i] * u0 + kcurrs[i] * u + rhs(u, krhs[i] * dt)
                u_final = u_final + finals[i + 1] * u
            expected = u_final + rhs(u, krhs[4] * dt)
        np.testing.assert_allclose(np.asarray(got), np.asarray(expected), rtol=4e-16, atol=0.0)


@pytest.mark.parametrize("units_per_step", [0.48, 3.49, 3.88, 4.35, 10.7])
def test_float32_clock_follows_the_integrated_time(units_per_step):
    """t = 2.5 (one unit in the last place 2.4e-7), dt a few units: after n steps the clock must equal
    t_start + n dt to two units (a plain float32 sum was off by 3 to 14 % of the elapsed time at 3.5 to 4.4 units,
    and stalled below half a unit)."""
    t_start = jnp.float32(2.5)
    unit = float(np.spacing(np.float32(2.5)))
    dt = jnp.float32(units_per_step * unit)
    steps = 20000

    def step(t, state, snapshot_index, step_index):
        return dt, state

    t, _, _, iterations = integrate(jnp.zeros(()), step, jnp.float32(1e9), backend=FIXED_STEP, t_start=t_start,
                                    num_steps=steps)
    exact = np.float64(t_start) + steps * np.float64(dt)
    assert int(iterations) == steps
    assert abs(float(t) - exact) <= 2 * unit, f"clock {float(t):.9f}, integrated {exact:.9f}"


def test_float32_adaptive_loop_reaches_its_end_time_with_sub_unit_steps():
    """A step of half a unit in the last place: the plain sum never moved the clock and the loop stopped at once;
    the compensated clock reaches t_end after the integrated time."""
    t_start = jnp.float32(2.5)
    unit = float(np.spacing(np.float32(2.5)))
    dt = jnp.float32(0.5 * unit)
    t_end = jnp.float32(2.5 + 200 * unit)

    def step(t, state, snapshot_index, step_index):
        return dt, state

    t, _, _, iterations = integrate(jnp.zeros(()), step, t_end, backend=ADAPTIVE_WHILE, t_start=t_start)
    assert float(t) >= float(t_end)
    assert abs(int(iterations) - 400) <= 2


def test_untiled_kernel_grids_are_refused():
    assert _tiling_grid((64, 32, 128), (8, 4, 128), "test") == (8, 8, 1)
    with pytest.raises(ValueError):
        _tiling_grid((20, 20, 20), (1, 1, 128), "test")
    with pytest.raises(ValueError):
        _tiling_grid((60, 32, 128), (8, 4, 128), "test")


def test_float32_clock_with_a_differentiated_time_step_and_an_integer_start():
    """The clock carries a tangent when the time step is differentiated: the compensated clock must stay
    differentiable (its stall test is not), and an integer t_start runs a float clock."""
    def end_time(scale):
        def step(t, state, snapshot_index, step_index):
            return scale * jnp.float32(1e-3), state

        t, _, _, _ = integrate(jnp.zeros(()), step, jnp.float32(1e9), backend=FIXED_STEP, t_start=jnp.float32(0.5),
                               num_steps=10)
        return t

    value, derivative = jax.jvp(end_time, (jnp.float32(1.0),), (jnp.float32(1.0),))
    assert abs(float(value) - 0.51) < 1e-6 and abs(float(derivative) - 0.01) < 1e-6
    assert abs(float(jax.grad(end_time)(jnp.float32(1.0))) - 0.01) < 1e-6

    def step(t, state, snapshot_index, step_index):
        return jnp.float32(0.25), state

    t, _, _, iterations = integrate(jnp.zeros(()), step, 2.0, backend=ADAPTIVE_WHILE, t_start=0)
    assert float(t) == 2.0 and int(iterations) == 8
