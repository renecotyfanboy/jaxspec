"""The spaces on which a graph works: energy grids and detector channels."""

from __future__ import annotations

import weakref

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.fft

from numpy.typing import ArrayLike


def is_contiguous(e_low, e_high) -> bool:
    """Whether the bins are 1-D and each bin starts where the previous one ends. The result is
    always ``False`` for traced bounds, which cannot be compared."""
    if isinstance(e_low, jax.core.Tracer) or isinstance(e_high, jax.core.Tracer):
        return False
    lo, hi = np.asarray(e_low), np.asarray(e_high)
    return bool(
        lo.ndim == 1 and lo.shape == hi.shape and lo.size > 0 and np.array_equal(lo[1:], hi[:-1])
    )


class EnergyBins:
    """The energy bins of one evaluation, and the points at which a model is computed in
    these bins.

    On contiguous bins, a bound shared by two bins is computed only once. The bounds are
    kept exactly as they are given, because APEC needs them as concrete arrays. An instance
    must never be kept across calls: the points that it remembers may be tracers.

    Parameters:
        e_low: Lower bounds of the bins.
        e_high: Upper bounds of the bins.
        contiguous: Whether the bins are contiguous. ``None`` detects it from concrete
            bounds. Pass ``True`` for traced bounds of a grid known to be contiguous.
    """

    def __init__(self, e_low, e_high, contiguous: bool | None = None):
        self.e_low = e_low
        self.e_high = e_high
        self.contiguous = is_contiguous(e_low, e_high) if contiguous is None else contiguous
        self._points = {}

    def grid(self, n_points: int) -> jax.Array:
        return jnp.linspace(self.e_low, self.e_high, n_points, axis=-1)

    def points(self, n_points: int) -> jax.Array:
        """Distinct energies of the ``n_points``-per-bin sub-grids.

        On contiguous bins each upper bound is the next lower bound, which leaves
        ``N (n_points - 1) + 1`` points. Otherwise, the ``(..., N, n_points)`` sub-grids.
        """
        if n_points not in self._points:
            grid = self.grid(n_points)
            if self.contiguous:
                grid = jnp.concatenate([grid[:, :-1].reshape(-1), grid[-1, -1:]])
            self._points[n_points] = grid
        return self._points[n_points]

    def sample(self, fn: Callable, n_points: int) -> jax.Array:
        """Evaluate ``fn`` once per distinct point and arrange the values as one row of
        ``n_points`` per bin, shape ``(..., N, n_points)``.

        Values that do not depend on energy (e.g. a scalar factor) are broadcast first.
        """
        points = self.points(n_points)
        values = jnp.broadcast_to(fn(points), points.shape)
        if not self.contiguous:
            return values
        step = n_points - 1
        upper = values[step::step, None]
        return jnp.concatenate([values[:-1].reshape(-1, step), upper], axis=1)

    def difference(self, fn: Callable) -> jax.Array:
        """Per-bin increments ``fn(e_high) - fn(e_low)``, with one ``fn`` call per bound."""
        if not self.contiguous:
            values = self.sample(fn, 2)
            return values[..., 1] - values[..., 0]
        # Plain slices differentiate ~5 % faster than going through sample.
        points = self.points(2)
        values = jnp.broadcast_to(fn(points), points.shape)
        return values[1:] - values[:-1]


class EnergyGrid:
    """A grid of energy bins, in keV. The bounds of the bins are stored as NumPy arrays.

    Two grids are equal only when they are the same object. The `same_bins` method tells
    whether two grids have the same bins.

    Parameters:
        e_low: Lower bounds of the bins.
        e_high: Upper bounds of the bins.
        name: A name for the grid, used in the drawings.
    """

    def __init__(self, e_low: ArrayLike, e_high: ArrayLike, *, name: str | None = None):
        self.e_low = np.asarray(e_low, dtype=np.float64)
        self.e_high = np.asarray(e_high, dtype=np.float64)
        if self.e_low.ndim != 1 or self.e_low.shape != self.e_high.shape:
            raise ValueError("e_low and e_high must be 1-D arrays of the same length.")
        self.contiguous = is_contiguous(self.e_low, self.e_high)
        self.name = name

    @classmethod
    def from_edges(cls, edges, *, name: str | None = None) -> EnergyGrid:
        """Build a grid of contiguous bins between successive ``edges``. The edges must be
        finite, positive and strictly increasing. They must also remain finite and strictly
        increasing in single precision, unless float64 is enabled."""
        edges = np.asarray(edges)
        if edges.dtype.kind not in "iuf":
            raise ValueError("The edges must be real numbers.")
        edges = edges.astype(np.float64)
        if edges.ndim != 1:
            raise ValueError(f"The edges must be 1-D, got shape {edges.shape}.")
        if edges.size < 2:
            raise ValueError(f"The edges must have at least 2 points, got {edges.size}.")
        if not bool(np.isfinite(edges).all()):
            raise ValueError("The edges must be finite.")
        if not bool((edges[1:] > edges[:-1]).all()):
            raise ValueError("The edges must be strictly increasing.")
        if not bool((edges > 0).all()):
            raise ValueError("The edges must be strictly positive.")
        precision = jax.dtypes.canonicalize_dtype(np.float64)
        with np.errstate(over="ignore"):
            effective = edges.astype(precision)
        if not (np.isfinite(effective).all() and (effective[1:] > effective[:-1]).all()):
            raise ValueError(
                f"The edges must stay finite and strictly increasing in {precision}: "
                "widen the bins, or enable float64 (jax_enable_x64)."
            )
        return cls(edges[:-1], edges[1:], name=name)

    def __len__(self):
        return self.e_low.size

    def __repr__(self):
        name = f"{self.name}, " if self.name else ""
        return f"EnergyGrid({name}{len(self)} bins, {self.e_low[0]:.4g}-{self.e_high[-1]:.4g} keV)"

    def bins(self) -> EnergyBins:
        """The bins of one evaluation. They must never be cached: their points may be tracers."""
        return EnergyBins(self.e_low, self.e_high, contiguous=self.contiguous)

    def same_bins(self, other) -> bool:
        return (
            isinstance(other, EnergyGrid)
            and np.array_equal(other.e_low, self.e_low)
            and np.array_equal(other.e_high, self.e_high)
        )


class LogGrid(EnergyGrid):
    r"""A grid of `n` bins that are uniform in $\ln E$. The edges of the bins are
    $\exp(k \times \mathrm{step})$ keV, starting from $k = \mathrm{first}$. Two grids with the
    same step therefore share their edges."""

    def __init__(self, step: float, first: int, n: int):
        edges = np.exp(step * np.arange(first, first + n + 1))
        super().__init__(edges[:-1], edges[1:], name=f"ln E, {step:.1e}")
        self.step, self.first = step, first


def twin(grids, grid: EnergyGrid) -> EnergyGrid | None:
    """The first of `grids` that has the same bins as `grid`, or None when no grid has them."""
    return next((known for known in grids if known.same_bins(grid)), None)


class GridCache(weakref.WeakKeyDictionary):
    """A cache of the values that a node computed for each grid. The cache forgets a grid
    when this grid is deleted. A copy or a pickle of the cache is empty, and the next
    `resolve` fills it again."""

    def __reduce__(self):
        return type(self), ()


def log_grid(grid: EnergyGrid, low: float, high: float, oversample: int = 1) -> LogGrid:
    r"""The grid, uniform in $\ln E$, on which an operator works. The operator moves photons by
    `low` to `high` in $\ln E$, and its result is needed on `grid`.

    The step of the returned grid is the step of `grid` when `grid` is a `LogGrid`.
    Otherwise, it is the width in $\ln E$ of the narrowest bin of `grid`, divided by
    `oversample`. The returned grid covers `grid` widened by `low` and `high`, plus one bin
    on each side. Its number of bins is chosen so that the FFT is fast.
    """
    if isinstance(grid, LogGrid):
        step = grid.step
    else:
        step = float(np.min(np.log(grid.e_high / grid.e_low))) / oversample
    first = int(np.floor((np.log(grid.e_low[0]) - high) / step)) - 1
    last = int(np.ceil((np.log(grid.e_high[-1]) - low) / step)) + 1
    return LogGrid(step, first, scipy.fft.next_fast_len(last - first, real=True))


def extended(grid: EnergyGrid, margin: float) -> EnergyGrid:
    """Return `grid` extended by `margin` keV on both sides. The bins added on each side are
    as wide as the end bin of `grid` on this side. On the low side, the extension stops at
    1 eV."""
    if not grid.contiguous:
        raise ValueError("Only a contiguous grid can be prolonged.")
    first, last = grid.e_high[0] - grid.e_low[0], grid.e_high[-1] - grid.e_low[-1]
    above = int(np.floor((grid.e_low[0] - 1e-3) / first))  # bins that fit above 1 eV
    n_low = max(0, min(int(np.ceil(margin / first)), above))
    n_high = int(np.ceil(margin / last))
    edges = np.concatenate(
        [
            grid.e_low[0] - first * np.arange(n_low, 0, -1),
            grid.e_low,
            grid.e_high[-1:],
            grid.e_high[-1] + last * np.arange(1, n_high + 1),
        ]
    )
    return EnergyGrid.from_edges(edges, name=f"+{margin:g} keV")


def redistribute(integrated_spectrum, old_e_low, old_e_high, e_low, e_high):
    """Rebin a spectrum from sorted source bins onto target bins, preserving its integral.
    The gaps between the source bins contain no flux."""
    after = jnp.cumsum(integrated_spectrum)
    before = jnp.concatenate([jnp.zeros(1), after[:-1]])
    # The cumulated flux at both bounds of every bin: it stays flat across a gap.
    edges = jnp.stack([old_e_low, old_e_high], axis=-1).ravel()
    cumflux = jnp.stack([before, after], axis=-1).ravel()
    return jnp.interp(e_high, edges, cumflux) - jnp.interp(e_low, edges, cumflux)


@dataclass(frozen=True, eq=False)
class Channels:
    """The channels of a detector, or groups of channels, with their numbers and their energy
    bounds.

    Two sets of channels are equal when they have the same numbers and the same bounds.
    The `kind` attribute (``"channels"`` or ``"groups"``) is only used to name them in
    messages and in drawings.
    """

    number: np.ndarray
    e_min: np.ndarray
    e_max: np.ndarray
    kind: str = field(default="channels", kw_only=True)

    def __len__(self):
        return self.number.size

    def __eq__(self, other):
        return isinstance(other, Channels) and all(
            np.array_equal(getattr(self, f), getattr(other, f))
            for f in ("number", "e_min", "e_max")
        )


def describe(space: Any) -> str:
    """A short description of a space, used in messages and drawings: ``"2067 bins"`` or
    ``"88 groups"`` for instance. The description is empty for None."""
    if isinstance(space, EnergyGrid):
        return f"{len(space)} bins" + (f" ({space.name})" if space.name else "")
    if isinstance(space, Channels):
        return f"{len(space)} {space.kind}"
    return ""


def energy_grid(space: Any, owner: str) -> EnergyGrid:
    """Return ``space`` when it is an energy grid, and raise a TypeError otherwise. An energy
    grid is the only space that ``owner`` works on."""
    if not isinstance(space, EnergyGrid):
        raise TypeError(f"{owner} works on an energy grid, not on {describe(space) or space}.")
    return space
