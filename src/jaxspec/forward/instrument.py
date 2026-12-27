"""Instrument effects. They are nodes added to the chain of an observation, and they
describe how the instrument departs from its response: its calibration (`AreaFactor`,
`AreaTilt`, `EnergyShift`) or the pile-up of its photons (`Pileup`).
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
    r"""A constant shift of the energy scale, applied at all energies. The energy bin
    $[E_\min, E_\max]$ receives the flux of
    $[E_\min + \mathrm{offset}, E_\max + \mathrm{offset}]$.

    The flux is computed up to ``margin`` keV beyond the grid on both sides, because this
    flux can move into the grid. The flux is assumed to be spread evenly across each bin. As
    a result, a feature narrower than a bin, such as an absorption edge, moves by whole
    bins. To move such a feature finely, give the source a finer grid before the instrument,
    with a node that has its own grid.

    The offset must stay within ``margin``: $|\mathrm{offset}| \leq \mathrm{margin}$ over the
    whole support of its prior. Beyond the margin, the flux that comes from outside the computed
    grid is missing, and a moved bin may cover more bins than planned.

    Each bin sums the flux of the bins that it can cover once it is moved. Their number is
    at most the ratio of the width of the bin to the width of the narrowest bin within
    ``margin`` of it, plus two. The cost is $O(n \times \mathrm{window})$. The window is a few
    bins on a smooth grid. It is larger across a jump of bin widths, or with a margin that
    reaches much narrower bins.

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


class Pileup(Node):
    r"""Photon pile-up in a CCD frame
    ([Davis 2001](https://iopscience.iop.org/article/10.1086/323488/pdf)), as the
    [`pileup`](https://heasarc.gsfc.nasa.gov/docs/software/xspec/manual/XSmodelPileup.html)
    model of XSPEC. The photons that reach the same region of the detector within one frame
    are recorded as a single event, which has the sum of their energies. This event is lost
    when its grade is bad.

    The node takes the rate per energy bin, so its place is between the effective area and
    the redistribution matrix: ``instrument=(arf, Pileup(...), rmf)``. It sums everything
    that goes through it, so each observation needs its own node (a lot is one node, and
    each of its observations piles up on its own). The energy grid of the response must be
    uniform. An event piled up above the top of the grid is lost.

    Pile-up is not linear in the flux: a source twice as bright gives less than twice the
    counts. The fluxes of the spectral model are the fluxes without pile-up. The extraction
    region should contain nearly all the point-spread function.

    When the contributions are returned separately, they share the recorded rate of each
    energy bin in proportion to their rates in this bin. In a bin that no contribution
    reaches alone, they share it in proportion to their total rates.

    Parameters:
        name: The name of the node, e.g. ``"ACIS_pileup"``.
        alpha: The grade migration: an event of $p$ piled photons keeps a good grade with
            a probability $\alpha^{p-1}$. A distribution (free), a number (fixed) or a
            `Param` (shared).
        psf_frac: The fraction of the counts of the source that can pile up. A distribution
            (free), a number (fixed) or a `Param` (shared).
        frame_time: The frame time of the CCD, in s (the ``EXPTIME`` keyword).
        frac_expo: The fraction of each frame during which the source is exposed, in
            $(0, 1]$ (the ``FRACEXPO`` keyword).
        num_regions: The number of regions over which the piled counts are spread, 1 for a
            point source.
        g0: The grade correction for single photons.
        npiled: The largest number of photons piled up in one frame. XSPEC sums the events
            of up to ``max_ph - 1`` photons: its ``max_ph`` is ``npiled + 1``.
    """

    alpha: Param = param(0.5)
    psf_frac: Param = param(0.95)
    frame_time: float = eqx.field(static=True, kw_only=True)
    frac_expo: float = eqx.field(static=True, kw_only=True)
    num_regions: float = eqx.field(static=True, kw_only=True)
    g0: float = eqx.field(static=True, kw_only=True)
    npiled: int = eqx.field(static=True, kw_only=True)

    def __init__(
        self,
        name: str,
        alpha: Any = None,
        psf_frac: Any = None,
        *,
        frame_time: float,
        frac_expo: float,
        num_regions: float = 1.0,
        g0: float = 1.0,
        npiled: int = 5,
    ):
        self.name, self.space, self.alpha, self.psf_frac = name, None, alpha, psf_frac
        self.frame_time, self.frac_expo = frame_time, frac_expo
        self.num_regions, self.g0, self.npiled = num_regions, g0, int(np.rint(npiled))

    def needs(self, space):
        return energy_grid(space, self.name)

    def apply(self, flows: dict, spaces: dict, *, alpha, psf_frac) -> dict:
        rate = sum(flows.values())
        recorded = self._recorded(rate, next(iter(spaces.values())), alpha, psf_frac)
        if len(flows) == 1:
            return dict.fromkeys(flows, recorded)
        whole = jnp.sum(rate, -1, keepdims=True)
        tiny = _tiny(rate)

        def share(x):  # of each bin, or of the whole rate where the bin is empty
            in_bin = x / jnp.where(rate > tiny, rate, 1.0)
            overall = jnp.sum(x, -1, keepdims=True) / jnp.where(whole > tiny, whole, 1.0)
            return jnp.where(rate > tiny, in_bin, overall)

        return {label: share(x) * recorded for label, x in flows.items()}

    def _recorded(self, rate, grid: EnergyGrid, alpha, psf_frac):
        """The rate that the detector records in each bin of ``grid``, from the ``rate`` that
        reaches it (the last axis; leading axes are kept)."""
        # The grid is uniform and starts `start` bins above zero, so p photons of the bins
        # i_1..i_p sum to the bin i_1 + ... + i_p + (p - 1) * start. The convolutions are
        # zero-padded: an event piled up above the top of the grid is lost.
        n = len(grid)
        start = int(np.rint(grid.e_low[0] / (grid.e_low[1] - grid.e_low[0])))
        size = self.npiled * n
        alpha, psf_frac = jnp.expand_dims(alpha, -1), jnp.expand_dims(psf_frac, -1)

        exposed = rate * (psf_frac / self.num_regions / self.frac_expo)
        total = jnp.sum(exposed, -1, keepdims=True)
        # An empty spectrum piles up nothing: this keeps its gradients finite.
        fft = jnp.fft.rfft(exposed / jnp.where(total > _tiny(total), total, 1.0), n=size)

        piled, factor, power = exposed, 1.0, total  # one photon per frame
        for p in range(2, self.npiled + 1):
            offset = (p - 1) * start
            if offset >= n:
                break
            power = power * total
            convolved = jnp.clip(jnp.fft.irfft(fft**p, n=size)[..., : n - offset], min=0)
            factor = factor * alpha * self.frame_time / p
            padding = [(0, 0)] * (convolved.ndim - 1) + [(offset, 0)]
            piled = piled + factor * power * jnp.pad(convolved, padding)

        survival = jnp.exp(-self.frame_time * total / self.g0) * self.num_regions * self.frac_expo
        return piled * survival + rate * jnp.clip(1.0 - psf_frac, min=0)


def _tiny(rate) -> float:
    """The rate under which a bin counts as empty. The gradient of a share of a rate goes as
    ``1 / rate**2``, which overflows below this rate and gives NaN."""
    return float(jnp.finfo(rate.dtype).tiny) ** 0.5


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
