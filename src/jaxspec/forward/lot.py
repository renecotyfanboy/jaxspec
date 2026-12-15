"""Lots. A lot holds observations in an array. They are fitted with one model, whose
parameters may take one value per observation. A lot is one output of the graph."""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from numpy.typing import ArrayLike
from numpyro.distributions import Distribution

from ..graph.node import DataNode, DiagonalNode, MatrixNode
from ..graph.param import Param
from ..graph.space import Channels
from .observation import Observation
from .response import ARF, RMF, Response


class Lot(DataNode):
    """Observations stored in an array and fitted together. The array is a list for a time
    series, or a grid for an image.

    A lot is one output of the graph, and the counts of its observations are stacked in its
    shape. The observations share their channels, their grouping and the matrix of their
    response. A lot is built with `Model.lot`.

    ``lot[3, 4]`` is the observation at this place, and ``lot.each(prior)`` is a parameter
    with one value per observation. The likelihood of a lot is a single site,
    ``observed.<name>``, with one plate per axis of the lot and one plate over the groups.
    It is Poisson, or Gaussian when the observations come with errors
    (`Observation.likelihood`). The axes of a lot (``dims``) are named after it: ``<name>``,
    or ``<name>_0``, ``<name>_1``… for a grid. A lot built ``along`` another lot shares its
    axes, as the backgrounds of its observations do. A parameter of one of the two lots then
    reaches both.

    Each observation may have its own effective area, e.g. the slices of a source that
    moves on the detector, or the pixels of an image. The response of such an observation
    is its own ARF with the RMF that all the observations share.

    ```python
    response = load_response("pn.rmf", "pn.arf")  # the matrix, loaded once
    own = Response(ARF(response.grid, area), response.rmf)  # the area of one observation
    ```
    """

    elements: tuple = eqx.field(repr=False)  # the observations, in C order
    shape: tuple = eqx.field(static=True)
    dims: tuple = eqx.field(static=True)
    channels: Channels = eqx.field(static=True, repr=False)
    grouping: MatrixNode = eqx.field(repr=False)
    exposure: DiagonalNode = eqx.field(repr=False)
    # The matrix of its observations, behind their area: one for all, or one each.
    response: Response | None = eqx.field(repr=False)

    def __init__(self, observations, *, name: str, along: Lot | None = None):
        if not isinstance(observations, np.ndarray):
            observations = list(observations)
        array = np.array(observations, dtype=object)
        elements = tuple(array.flat)
        first = elements[0]
        for obs in elements[1:]:
            if obs.grouping.key() != first.grouping.key():
                raise ValueError(
                    f"{obs.name} is not grouped like {first.name}: the observations of a lot "
                    "share their grouping (Observation.from_file(..., grouping=...))."
                )
            if _matrix(obs) is not _matrix(first):
                raise ValueError(
                    f"{obs.name} does not have the RMF of {first.name}: the observations of a "
                    "lot share the matrix of their response (load it once, give it to each), "
                    "whatever their ARF."
                )
        if along is None:
            dims = (name,) if array.ndim == 1 else [f"{name}_{a}" for a in range(array.ndim)]
        elif along.shape != array.shape:
            raise ValueError(
                f"A lot along {along.name} has its shape {along.shape}, not {array.shape}."
            )
        else:
            dims = along.dims
        self.name, self.space = name, first.groups
        self.elements, self.shape, self.dims = elements, array.shape, tuple(dims)
        self.channels, self.grouping = first.channels, first.grouping
        self.response = _response(elements, array.shape, name)
        # An exposure per observation: a number each, or one per channel (AREASCAL).
        exposures = [obs.exposure.factor for obs in elements]
        self.exposure = self._per_element(f"{name}_exposure", exposures, first.channels)

    def __getitem__(self, index):
        return self.observations[index]

    @property
    def observations(self) -> np.ndarray:
        """The observations, in an array of the shape of the lot."""
        return np.array(self.elements, dtype=object).reshape(self.shape)

    def each(self, x: Distribution | ArrayLike) -> Param:
        """Create a parameter with one value per observation of the lot. A distribution makes
        the parameter free, and it is the prior of each value. An array of the shape of the
        lot (or a single value for all the observations) fixes the parameter."""
        if not isinstance(x, Distribution):
            value = np.broadcast_to(np.asarray(x, dtype=float), self.shape).copy()
            return Param(value, fixed=True, dims=self.dims)
        # A free Param still holds a value, read only when the model is evaluated outside
        # inference (`model.forward()` without values); the fitters do not start from it.
        # A lot has no component default to take, so it is NaN: visible, never plausible.
        start = np.full(x.shape(), np.nan)
        return Param(np.broadcast_to(start, self.shape + np.shape(start)).copy(), x, dims=self.dims)

    def counts_scale(self, background: Lot | Observation) -> DiagonalNode:
        """The `Observation.counts_scale` of each observation for its background.
        ``background`` is either a lot of the same shape, where each observation takes the
        background at its own place, or a single observation used for all of them. Such a
        lot is built along this one, so it shares its axes."""
        factors = [obs.counts_scale(bkg).factor for obs, bkg in self._backgrounds(background)]
        return self._per_element(f"{background.name}_to_{self.name}", factors, self.groups)

    def background_scale(self, background: Lot | Observation) -> DiagonalNode:
        """The `Observation.background_scale` of each observation for its background, which is
        given as in `counts_scale`. This node goes after the response."""
        pairs = self._backgrounds(background)
        factors = [obs.background_scale(bkg).factor for obs, bkg in pairs]
        return self._per_element(f"{background.name}_to_{self.name}", factors, self.channels)

    def _backgrounds(self, background) -> list[tuple[Observation, Observation]]:
        """Pair each observation with its background: the same observation for all, or the one
        at its place in a lot."""
        if isinstance(background, Observation):
            return [(obs, background) for obs in self.elements]
        return list(zip(self.elements, background.elements, strict=True))

    def _per_element(self, name: str, factors: list, space: Channels) -> DiagonalNode:
        """Build the node of one factor per observation, in the shape of the lot. When each
        factor is a number, the node has the shape ``(*shape, 1)``, and `fuse` moves it
        before the products. Otherwise, it has the shape ``(*shape, n)`` on ``space``."""
        factors = [np.asarray(factor, dtype=float) for factor in factors]
        if all(factor.ndim == 0 for factor in factors):
            return DiagonalNode(name, np.reshape(factors, (*self.shape, 1)))
        n = len(space)
        factor = np.reshape([np.broadcast_to(f, (n,)) for f in factors], (*self.shape, n))
        return DiagonalNode(name, factor, space=space)

    @property
    def groups(self) -> Channels:
        """The groups of the spectra, which are the space of the lot."""
        return self.space

    @property
    def grouped_counts(self) -> np.ndarray:
        """Observed counts per group, of shape ``(*shape, groups)``."""
        grouped = np.stack([obs.grouped_counts for obs in self.elements])
        return grouped.reshape(*self.shape, -1)

    @property
    def grouped_errors(self) -> np.ndarray | None:
        """The 1σ error per group, of shape ``(*shape, groups)``, or None for a Poisson
        likelihood."""
        if self.elements[0].errors is None:
            return None
        grouped = np.stack([obs.grouped_errors for obs in self.elements])
        return grouped.reshape(*self.shape, -1)

    likelihood = Observation.likelihood  # for the counts of every observation of the lot

    def apply(self, flows: dict, spaces: dict, **params) -> dict:
        # Every contribution in the shape of the lot, also one that does not vary along it.
        return {
            label: jnp.broadcast_to(x, self.shape + jnp.shape(x)[-1:]) for label, x in flows.items()
        }


def _matrix(observation: Observation) -> RMF | None:
    """The matrix of the response of an observation, if it has one."""
    return None if observation.response is None else observation.response.rmf


def _response(elements: tuple, shape: tuple, name: str) -> Response | None:
    """Build the response of a lot: the matrix that its observations share, behind their
    effective area. When the observations do not have the same area, their areas are
    stacked in the shape of the lot, on the energy bins of the first observation. Each area
    then multiplies the flux of its own observation."""
    first = elements[0].response
    areas = [] if first is None else [obs.response.arf for obs in elements]
    if all(area is first.arf for area in areas):
        return first
    stacked = np.reshape([area.area for area in areas], (*shape, len(first.arf.grid)))
    return Response(ARF(first.arf.grid, stacked, name=f"{name}_arf"), first.rmf)
