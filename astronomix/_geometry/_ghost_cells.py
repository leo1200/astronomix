"""
Scatter-free writes into the ghost cells of a padded array.

The boundary fills replace a range of cells along one spatial axis. Written as
``array.at[cells].set(values)``, GSPMD lowers such a scatter on an axis that is
sharded across devices to an all-gather of the whole array along that axis,
once per fill: in a run with ghost cells that is a gather of the full state per
Runge-Kutta stage and sharded axis (a 32^3 finite-difference run over 4 x 2
devices showed ``f32[5,40,20,40]`` gathers of a ``[5,10,20,40]`` shard). An
elementwise select against an index mask needs only the values written, a slab
of one or a few cells, on the shards of the axis. The values are the same as
those of the scatter.
"""

# jax
import jax
import jax.numpy as jnp


def axis_range_mask(shape: tuple, axis: int, start: int, stop: int) -> jax.Array:
    """
    A boolean mask, broadcastable against ``shape``, that is true for the
    indices ``start <= i < stop`` along ``axis``.

    Args:
        shape: The shape of the array the mask is used on.
        axis: The axis of the range.
        start: The first index of the range.
        stop: One past the last index of the range.

    Returns:
        The mask, of extent ``shape[axis]`` along ``axis`` and one elsewhere.
    """
    index = jax.lax.broadcasted_iota(
        jnp.int32, tuple(extent if dim == axis else 1 for dim, extent in enumerate(shape)), axis
    )
    return (index >= start) & (index < stop)


def write_along_axis(array, axis: int, start: int, stop: int, values, rows=None):
    """
    ``array`` with the cells ``start <= i < stop`` along ``axis`` replaced by
    ``values``, as ``array.at[..., start:stop, ...].set(values)`` but without a
    scatter (see the module docstring).

    Args:
        array: The padded array, variables along axis 0.
        axis: The axis along which the cells are replaced (static).
        start: The first replaced index along ``axis`` (static, non-negative).
        stop: One past the last replaced index (static).
        values: The new values: extent one along ``axis`` (broadcast over the
            range, e.g. the edge cell of an open boundary) or ``stop - start``;
            along the other axes the extent of ``array`` or one. They are cast
            to the dtype of ``array``, as a scatter would.
        rows: An optional ``(first, stop)`` range of variables (axis 0) to which
            the write is restricted; the other variables keep their values.

    Returns:
        The array with the replaced cells.
    """
    num_cells = array.shape[axis]
    values = jnp.asarray(values, dtype=array.dtype)
    if values.ndim < array.ndim:
        values = values.reshape(values.shape + (1,) * (array.ndim - values.ndim))
    if values.shape[axis] != 1:
        # A block of several cells: place it at its cells (zeros elsewhere,
        # never selected). Only the block, not the array, crosses the shards.
        padding = [(0, 0)] * array.ndim
        padding[axis] = (start, num_cells - stop)
        values = jnp.pad(values, padding)
    mask = axis_range_mask(array.shape, axis, start, stop)
    if rows is not None:
        mask = mask & axis_range_mask(array.shape, 0, rows[0], rows[1])
    return jnp.where(mask, values, array)
