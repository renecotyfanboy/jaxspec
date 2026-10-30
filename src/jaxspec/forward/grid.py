"""Energy grids and detector channels, the two kinds of axis a forward graph works on."""

from __future__ import annotations

from dataclasses import dataclass

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from numpy.typing import ArrayLike

from ..model._energy_bins import EnergyBins, is_contiguous
from ..model.node import MODEL, Node


class EnergyGrid(Node):
    """Energy bins, in keV.

    As a node, it puts its input on its bins: it integrates a spectral model over them,
    or redistributes a flux given on another grid. The bounds stay host arrays, so every
    static decision (contiguity, APEC's line window) is taken from concrete values.

    Parameters:
        e_low: Lower bounds of the bins.
        e_high: Upper bounds of the bins.
    """

    e_low: np.ndarray
    e_high: np.ndarray
    contiguous: bool = eqx.field(static=True)

    def __init__(self, e_low: ArrayLike, e_high: ArrayLike, *, name: str | None = None):
        self.e_low = np.asarray(e_low, dtype=np.float64)
        self.e_high = np.asarray(e_high, dtype=np.float64)
        if self.e_low.ndim != 1 or self.e_low.shape != self.e_high.shape:
            raise ValueError("e_low and e_high must be 1-D arrays of the same length.")
        self.contiguous = is_contiguous(self.e_low, self.e_high)
        self.name = name

    @classmethod
    def from_edges(cls, edges, *, name=None) -> EnergyGrid:
        """Contiguous bins between successive ``edges``."""
        edges = np.asarray(edges, dtype=np.float64)
        if edges.ndim != 1:
            raise ValueError(f"energy_grid must be 1-D, got shape {edges.shape}.")
        if edges.size < 2:
            raise ValueError(f"energy_grid must have at least 2 points, got {edges.size}.")
        if not bool((edges[1:] > edges[:-1]).all()):
            raise ValueError("energy_grid must be strictly increasing.")
        if not bool((edges > 0).all()):
            raise ValueError("energy_grid values must be strictly positive.")
        return cls(edges[:-1], edges[1:], name=name)

    def __len__(self):
        return self.e_low.size

    def bins(self) -> EnergyBins:
        """The bins of one evaluation (never cache it: its points may be tracers)."""
        return EnergyBins(self.e_low, self.e_high, contiguous=self.contiguous)

    def same_bins(self, other) -> bool:
        return (
            isinstance(other, EnergyGrid)
            and np.array_equal(other.e_low, self.e_low)
            and np.array_equal(other.e_high, self.e_high)
        )

    def output_space(self, space):
        if space is MODEL or isinstance(space, EnergyGrid):
            return self
        raise TypeError(f"{self.name or 'EnergyGrid'} takes a spectral model or another grid.")

    def redistribute(self, flux, source: EnergyGrid):
        """Move a per-bin integrated flux from ``source`` bins onto these bins."""
        return redistribute(flux, source.e_low, source.e_high, self.e_low, self.e_high)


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
