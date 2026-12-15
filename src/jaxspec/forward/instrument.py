"""Instrument effects. They are nodes added to the chain of an observation, and they
describe how the calibration of the instrument departs from its response.
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from ..graph.node import DiagonalNode, Node
from ..graph.param import Param, param, to_param
from ..graph.space import EnergyGrid, GridCache, energy_grid, extended


class AreaFactor(DiagonalNode):
    """A constant factor applied to the effective area at all energies. It gives the
    normalisation of an instrument relative to another instrument (a cross-normalisation
    constant).

    Parameters:
        name: The name of the node, e.g. ``"MOS1_area"``.
        factor: A distribution (free), a number (fixed) or a `Param` (shared).
    """

    def __init__(self, name: str, factor: Any = None):
        super().__init__(name, to_param(factor, init=1.0))


class AreaTilt(Node):
    r"""A factor $(E / 1\,\mathrm{keV})^{\mathrm{slope}}$ applied to the effective area. The
    factor is computed at the middle of each energy bin. It is a normalisation that changes
    with energy.

    Parameters:
        name: The name of the node, e.g. ``"MOS_tilt"``.
        slope: A distribution (free), a number (fixed) or a `Param` (shared).
    """

    slope: Param = param(0.0)
    linear = True

    def __init__(self, name: str, slope: Any = None):
        self.name, self.space, self.slope = name, None, slope

    def needs(self, space):
        return energy_grid(space, self.name)

    def apply(self, flows: dict, spaces: dict, *, slope) -> dict:
        def tilted(x, grid):
            middle = 0.5 * (grid.e_low + grid.e_high)
            return x * middle ** jnp.expand_dims(slope, -1)

        return {label: tilted(x, spaces[label]) for label, x in flows.items()}


class EnergyShift(Node):
    """A constant shift of the energy scale, applied at all energies. The energy bin
    ``[E_low, E_high]`` receives the flux of ``[E_low + offset, E_high + offset]``.

    The flux is computed up to ``margin`` keV beyond the grid on both sides, because this
    flux can move into the grid. The flux is assumed to be spread evenly across each bin. As
    a result, a feature narrower than a bin, such as an absorption edge, moves by whole
    bins. To move such a feature finely, give the source a finer grid before the instrument,
    with a node that has its own grid.

    The offset must stay within ``margin``: ``|offset| <= margin`` over the whole support of
    its prior. Beyond the margin, the flux that comes from outside the computed grid is
    missing, and a moved bin may cover more bins than planned.

    Each bin sums the flux of the bins that it can cover once it is moved. Their number is
    at most the ratio of the width of the bin to the width of the narrowest bin within
    ``margin`` of it, plus two. The cost is O(n x window). The window is a few bins on a
    smooth grid. It is larger across a jump of bin widths, or with a margin that reaches
    much narrower bins.

    Parameters:
        name: The name of the node, e.g. ``"MOS1_shift"``.
        offset: The shift in keV, a distribution (free), a number (fixed) or a `Param`
            (shared).
        margin: How far beyond the grid the flux is computed, in keV. It must be at least
            the largest shift.
    """

    offset: Param = param(0.0)
    margin: float = eqx.field(static=True, default=0.1, kw_only=True)
    # {grid asked: input grid}: the paths through the node on one grid share the same
    # extended grid (grids are compared by identity), so they are still summed after it.
    grids: Any = eqx.field(static=True)

    linear = True

    def __init__(self, name: str, offset: Any = None, *, margin: float = 0.1):
        self.name, self.space, self.offset, self.margin = name, None, offset, margin
        self.grids = GridCache()

    def needs(self, space):
        if energy_grid(space, self.name) not in self.grids:
            self.grids[space] = extended(space, self.margin)
        return self.grids[space]

    def apply(self, flows: dict, spaces: dict, *, offset) -> dict:
        return {label: _moved(x, spaces[label], offset, self.margin) for label, x in flows.items()}


def _window(grid: EnergyGrid, margin: float) -> int:
    """The number of bins that a bin of ``grid`` can overlap once it is moved by at most
    ``margin`` keV. The number of bins that lie fully inside the moved bin is at most the
    ratio of its width to the width of the narrowest bin within ``margin`` of it. The moved
    bin also overlaps one bin at each of its ends, which adds two. The result is a static
    number, which is the largest value over the grid."""
    widths = grid.e_high - grid.e_low
    lo = np.searchsorted(grid.e_high, grid.e_low - margin, side="right")
    hi = np.searchsorted(grid.e_low, grid.e_high + margin)  # lo <= i < hi
    narrowest = np.array([widths[a:b].min() for a, b in zip(lo, hi)])  # once, on the host
    return int(np.floor((widths / narrowest).max())) + 2


def _moved(flux, grid: EnergyGrid, offset, margin: float):
    """Move ``flux`` (one value per bin of ``grid``, leading axes allowed) by ``-offset``, with
    ``|offset| <= margin``. Each bin receives the flux that lies in it after the move, and
    the flux is assumed to be spread evenly across each bin. No flux comes from beyond the
    grid.

    Each moved bin sums the parts of the bins that it overlaps, which are at most `_window`
    bins. Differences of the cumulative flux would be shorter, but in single precision they
    lose the faint bins in the total (14 % at 15 keV on an EPIC grid).
    """
    n = len(grid)
    edges = jnp.asarray(np.append(grid.e_low, grid.e_high[-1]))
    window = _window(grid, margin)
    offset = jnp.expand_dims(offset, -1)
    at = edges + offset
    shape = jnp.broadcast_shapes(jnp.shape(flux)[:-1], at.shape[:-1])  # a batch of either
    flux = jnp.broadcast_to(flux, (*shape, n))
    at = jnp.broadcast_to(at, (*shape, n + 1))
    index = jnp.clip(jnp.searchsorted(edges, at, side="right") - 1, 0, n - 1)
    # Where each moved edge falls in its bin, from the offset rather than from `at`, which
    # is rounded to the precision of the energy. 0 below the grid and 1 above, by `where`:
    # `clip` would split the gradient in two where an edge falls on an edge (a shift of 0).
    inside = (edges - edges[index] + offset) / (edges[index + 1] - edges[index])
    share = jnp.where(at < edges[0], 0.0, jnp.where(at >= edges[-1], 1.0, inside))
    first, last = index[..., :-1], index[..., 1:]
    low, high = share[..., :-1], share[..., 1:]

    def take(i):
        return jnp.take_along_axis(flux, i, axis=-1)

    between = sum(
        jnp.where(first + k < last, take(jnp.minimum(first + k, n - 1)), 0.0)
        for k in range(1, window - 1)
    )
    return jnp.where(
        first == last,
        (high - low) * take(first),
        (1 - low) * take(first) + between + high * take(last),
    )
