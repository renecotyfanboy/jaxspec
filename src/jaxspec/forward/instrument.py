"""Instrument effects: nodes of the chain of an observation, where its calibration departs
from its response.

An instrument is the tuple of nodes the paths into an observation go through before its
exposure and its grouping, its effects then its response:
``model.add(obs, src, instrument=(shift, tilt, *obs.response))``. The effects correct the
effective area (`AreaFactor`, `AreaTilt`) or the energy scale (`EnergyShift`). They are nodes,
not components: they never enter a spectral model, whose operators act on the emitted
spectrum.
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from ..graph.node import DiagonalNode, Node
from ..graph.param import Param, param, to_param
from ..graph.space import EnergyGrid, GridCache
from ..graph.walk import describe
from ..model.convolution import extended

#: How the drawings show an instrument effect: its graphviz shape and fill, and its
#: mermaid brackets.
STYLE = ("trapezium", "#fde2e4")
BRACKETS = ("[/", "\\]")


class AreaFactor(DiagonalNode):
    """A factor on the effective area, the same at all energies: the normalisation of an
    instrument relative to another (a cross-normalisation constant).

    Parameters:
        name: The name of the node, e.g. ``"MOS1_area"``.
        factor: The factor: a distribution (free), a number (fixed) or a `Param` (shared).
    """

    style = STYLE
    brackets = BRACKETS

    def __init__(self, name: str, factor: Any = None):
        super().__init__(name, to_param(factor, init=1.0))


class AreaTilt(Node):
    r"""A factor $(E / 1\,\mathrm{keV})^{\mathrm{slope}}$ on the effective area, taken at
    the middle of each energy bin: a normalisation that changes with energy.

    Parameters:
        name: The name of the node, e.g. ``"MOS_tilt"``.
        slope: The slope: a distribution (free), a number (fixed) or a `Param` (shared).
    """

    slope: Param = param(0.0)

    linear = True
    style = STYLE
    brackets = BRACKETS

    def __init__(self, name: str, slope: Any = None):
        self.name, self.space, self.slope = name, None, slope

    def needs(self, space):
        if not isinstance(space, EnergyGrid):
            raise TypeError(f"{self.name} works on an energy grid, not on {describe(space)}.")
        return space

    def apply(self, values: dict, spaces: dict, *, slope) -> dict:
        def tilted(x, grid):
            middle = 0.5 * (grid.e_low + grid.e_high)
            return x * middle ** jnp.expand_dims(slope, -1)

        return {label: tilted(x, spaces[label]) for label, x in values.items()}


class EnergyShift(Node):
    """A shift of the energy scale, the same at all energies: the energy bin
    ``[E_low, E_high]`` receives the flux of ``[E_low + offset, E_high + offset]``.

    The flux is computed ``margin`` keV beyond the grid on both sides, from where it can
    move into the grid, and is taken as spread evenly across each bin: a feature narrower
    than a bin, such as an absorption edge, moves by whole bins. To move it finely, give
    the source a finer grid before the instrument, a node with a grid of its own.

    Parameters:
        name: The name of the node, e.g. ``"MOS1_shift"``.
        offset: The shift, in keV: a distribution (free), a number (fixed) or a `Param`.
        margin: How far beyond the grid the flux is computed, in keV, at least the largest
            shift.
    """

    offset: Param = param(0.0)
    margin: float = eqx.field(static=True, default=0.1, kw_only=True)
    grids: Any = eqx.field(static=True)  # {grid asked: input grid}

    linear = True
    style = STYLE
    brackets = BRACKETS

    def __init__(self, name: str, offset: Any = None, *, margin: float = 0.1):
        self.name, self.space, self.offset, self.margin = name, None, offset, margin
        self.grids = GridCache()

    def needs(self, space):
        if not isinstance(space, EnergyGrid):
            raise TypeError(f"{self.name} works on an energy grid, not on {describe(space)}.")
        if space not in self.grids:
            self.grids[space] = extended(space, self.margin)
        return self.grids[space]

    def apply(self, values: dict, spaces: dict, *, offset) -> dict:
        return {label: _moved(x, spaces[label], offset) for label, x in values.items()}


def _moved(flux, grid: EnergyGrid, offset):
    """``flux`` per bin of ``grid`` (leading axes allowed), with each bin receiving what
    lies in it once moved by ``-offset``: the cumulative flux, linear within each bin, read
    at the shifted edges. Nothing comes from beyond the grid."""
    edges = jnp.asarray(np.append(grid.e_low, grid.e_high[-1]))
    below = jnp.cumsum(flux, axis=-1)
    below = jnp.concatenate([jnp.zeros_like(below[..., :1]), below], axis=-1)
    at = edges + jnp.expand_dims(offset, -1)
    shape = jnp.broadcast_shapes(below.shape, at.shape)  # a batch of fluxes or of offsets
    below, at = jnp.broadcast_to(below, shape), jnp.broadcast_to(at, shape)
    index = jnp.clip(jnp.searchsorted(edges, at, side="right") - 1, 0, len(edges) - 2)
    share = jnp.clip((at - edges[index]) / (edges[index + 1] - edges[index]), 0.0, 1.0)
    low = jnp.take_along_axis(below, index, axis=-1)
    high = jnp.take_along_axis(below, index + 1, axis=-1)
    return jnp.diff(low + share * (high - low), axis=-1)
