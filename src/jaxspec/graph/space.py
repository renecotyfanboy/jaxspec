"""The spaces a graph works on: energy grids and detector channels.

A model is integrated over bins ``[e_low, e_high]``. When the bins are contiguous
(``e_high[i] == e_low[i + 1]``), neighbouring bins share a bound, so any function of
energy only needs one evaluation per distinct point instead of one per bin side.
`EnergyBins` builds these distinct points and arranges values back per bin. Any other
grid (gaps, unsorted or overlapping bins, scalar or N-D bounds, traced bounds not
declared contiguous) evaluates each bin on its own points.
"""

from __future__ import annotations

import weakref

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import scipy.fft

from numpy.typing import ArrayLike


def is_contiguous(e_low, e_high) -> bool:
    """Whether the bins are 1-D and share their inner bounds (``e_high[i] == e_low[i + 1]``).

    Traced bounds return ``False``: contiguity is a static property, read from host
    copies before any ``jnp`` operation (indexing a concrete array inside a trace would
    turn it into a tracer).
    """
    if isinstance(e_low, jax.core.Tracer) or isinstance(e_high, jax.core.Tracer):
        return False
    lo, hi = np.asarray(e_low), np.asarray(e_high)
    return bool(
        lo.ndim == 1 and lo.shape == hi.shape and lo.size > 0 and np.array_equal(lo[1:], hi[:-1])
    )


class EnergyBins:
    """Bounds of a set of energy bins, and the distinct points they are evaluated on.

    ``e_low`` and ``e_high`` are kept exactly as given: components that take static
    decisions from the grid (e.g. APEC sizing its line window) need the original
    concrete arrays, not a traced slice of them.

    An instance belongs to a single evaluation: it memoises the points it builds, so it
    must never be cached across calls (the points may be tracers of a finished trace).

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
        ``N (n_points - 1) + 1`` points; otherwise the ``(..., N, n_points)`` sub-grids.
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
    """Energy bins, in keV.

    The bounds are host arrays, so that every decision taken from a grid (where a
    reprojection goes, APEC's line window, the bins of a grid in ln E) reads concrete
    values. A grid is one object: two grids compare by identity, and `same_bins` tells
    whether their bins are the same.

    Parameters:
        e_low: Lower bounds of the bins.
        e_high: Upper bounds of the bins.
        name: A name, for the drawings.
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
        """Contiguous bins between successive ``edges``: real, finite, positive and
        strictly increasing, also at the precision jax computes in (in single precision,
        narrow bins can collapse)."""
        edges = np.asarray(edges)
        if edges.dtype.kind not in "iuf":
            raise ValueError("energy_grid values must be real numbers.")
        edges = edges.astype(np.float64)
        if edges.ndim != 1:
            raise ValueError(f"energy_grid must be 1-D, got shape {edges.shape}.")
        if edges.size < 2:
            raise ValueError(f"energy_grid must have at least 2 points, got {edges.size}.")
        if not bool(np.isfinite(edges).all()):
            raise ValueError("energy_grid values must be finite.")
        if not bool((edges[1:] > edges[:-1]).all()):
            raise ValueError("energy_grid must be strictly increasing.")
        if not bool((edges > 0).all()):
            raise ValueError("energy_grid values must be strictly positive.")
        precision = jax.dtypes.canonicalize_dtype(np.float64)
        with np.errstate(over="ignore"):
            effective = edges.astype(precision)
        if not (np.isfinite(effective).all() and (effective[1:] > effective[:-1]).all()):
            raise ValueError(
                f"energy_grid must stay finite and strictly increasing in {precision}: "
                "widen its bins, or enable float64 (jax_enable_x64)."
            )
        return cls(edges[:-1], edges[1:], name=name)

    def __len__(self):
        return self.e_low.size

    def __repr__(self):
        name = f"{self.name}, " if self.name else ""
        return f"EnergyGrid({name}{len(self)} bins, {self.e_low[0]:.4g}-{self.e_high[-1]:.4g} keV)"

    def bins(self) -> EnergyBins:
        """The bins of one evaluation (never cache it: its points may be tracers)."""
        return EnergyBins(self.e_low, self.e_high, contiguous=self.contiguous)

    def same_bins(self, other) -> bool:
        return (
            isinstance(other, EnergyGrid)
            and np.array_equal(other.e_low, self.e_low)
            and np.array_equal(other.e_high, self.e_high)
        )


class LogGrid(EnergyGrid):
    """Bins uniform in ln E: edges exp(k step) keV, k from `first` to `first + n`. Two grids
    of one step share their edges, so a reprojection from one to the other only picks
    bins."""

    def __init__(self, step: float, first: int, n: int):
        edges = np.exp(step * np.arange(first, first + n + 1))
        super().__init__(edges[:-1], edges[1:], name=f"ln E, {step:.1e}")
        self.step, self.first = step, first


class GridCache(weakref.WeakKeyDictionary):
    """What a node computed for each grid it is given (a prepared component, an input
    grid). It forgets a grid that is gone, and copies or pickles as empty: it is rebuilt
    when the graph is resolved again."""

    def __reduce__(self):
        return type(self), ()


def log_grid(grid: EnergyGrid, low: float, high: float, oversample: int = 1) -> LogGrid:
    """The grid uniform in ln E on which to compute what an operator moving photons by
    `low` to `high` in ln E brings onto `grid`: at the step of `grid` if it is uniform in
    ln E, else at its smallest step in ln E over `oversample`; wider by how far photons
    travel, plus a bin; of a length the FFT likes."""
    if isinstance(grid, LogGrid):
        step = grid.step
    else:
        step = float(np.min(np.log(grid.e_high / grid.e_low))) / oversample
    first = int(np.floor((np.log(grid.e_low[0]) - high) / step)) - 1
    last = int(np.ceil((np.log(grid.e_high[-1]) - low) / step)) + 1
    return LogGrid(step, first, scipy.fft.next_fast_len(last - first, real=True))


def redistribute(integrated_spectrum, old_e_low, old_e_high, e_low, e_high):
    """Integral-preserving rebinning of sorted source bins onto target bins; the gaps
    between source bins hold no flux."""
    after = jnp.cumsum(integrated_spectrum)
    before = jnp.concatenate([jnp.zeros(1), after[:-1]])
    # The cumulated flux at both bounds of every bin: it stays flat across a gap.
    edges = jnp.stack([old_e_low, old_e_high], axis=-1).ravel()
    cumflux = jnp.stack([before, after], axis=-1).ravel()
    return jnp.interp(e_high, edges, cumflux) - jnp.interp(e_low, edges, cumflux)


@dataclass(frozen=True, eq=False)
class Channels:
    """Detector channels (or groups of channels): their numbers and energy bounds.

    Two channel sets are the same space when their numbers and bounds are equal.
    """

    number: np.ndarray
    e_min: np.ndarray
    e_max: np.ndarray

    def __len__(self):
        return self.number.size

    def __eq__(self, other):
        return isinstance(other, Channels) and all(
            np.array_equal(getattr(self, f), getattr(other, f))
            for f in ("number", "e_min", "e_max")
        )
