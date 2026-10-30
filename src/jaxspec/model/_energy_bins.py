"""Energy bins shared by every component of one spectral model evaluation.

A model is integrated over bins ``[e_low, e_high]``. When the bins are contiguous
(``e_high[i] == e_low[i + 1]``), neighbouring bins share a bound, so any function of
energy only needs one evaluation per distinct point instead of one per bin side.
``EnergyBins`` builds these distinct points and arranges values back per bin. Any other
grid (gaps, unsorted or overlapping bins, scalar or N-D bounds, traced bounds not
declared contiguous) evaluates each bin on its own points.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np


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
            bounds. Pass ``True`` for traced bounds of a grid known to be contiguous,
            e.g. an elementwise energy shift of one.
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
