"""Readers. A reader holds the results of a fit by output of the graph (or by parameter).
The results are read by passing an observation, a lot, an observation of a lot, or a
parameter."""

from __future__ import annotations

import contextlib

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import jax
import numpy as np

from ..model.spectral import BATCH

if TYPE_CHECKING:
    from ._fit_result import FitResult


class Reader:
    """Arrays stored by output of the graph. Their first ``lead`` axes are the chains and the
    draws. ``of`` reads the part of these arrays for an observation, a lot or an observation
    of a lot:

    ```python
    result.predictive.of(pn)            # (chains, draws, groups)
    result.predictive.of(lot)           # (chains, draws, *lot, groups)
    result.predictive.of(lot[3, 4])     # (chains, draws, groups)
    ```

    The reader of the posterior takes a parameter instead: ``result.posterior.of(param)``.
    """

    def __init__(self, arrays: Mapping[str, Any], place: Callable, lead: int = 2):
        self.arrays, self._place, self.lead = dict(arrays), place, lead

    def of(self, target) -> np.ndarray:
        """Read the values for ``target``. ``target`` is the object itself: an observation, a
        lot, an observation of a lot, or a parameter."""
        output, index = self._place(target)
        return np.asarray(self.arrays[output])[(slice(None),) * self.lead + index]

    def total(self) -> np.ndarray:
        """Sum the arrays over all their axes but the first ones (the chains and the draws),
        and over the outputs."""
        return sum(
            np.reshape(value, np.shape(value)[: self.lead] + (-1,)).sum(-1)
            for value in self.arrays.values()
        )


class Expected:
    """The expected counts of each draw, with shape ``(chains, draws, ...)``. They are read
    like the predictive counts, and they are computed for the target only. With
    ``components=True``, they are returned for each contribution. The evaluation is compiled
    once per output of the graph. Within `kept`, the counts of every output are computed at
    once, and then read for each observation. The plots of all the observations use this."""

    def __init__(self, result: FitResult):
        self._result, self._kept = result, None

    @contextlib.contextmanager
    def kept(self):
        """Within this block, the counts of every output are computed once, then read for
        each observation."""
        self._kept = {}
        try:
            yield
        finally:
            self._kept = None

    def of(self, target, components: bool = False):
        """The expected counts of ``target``, which is an observation, a lot, or an observation
        of a lot. With ``components``, the counts are returned as ``{label: counts}``."""
        model = self._result.model
        output, index = model._place(target)
        if self._kept is None:
            parts = self._counts((output,), index)[output]
        else:
            if not self._kept:
                self._kept = self._counts(tuple(model.observations), ())
            lead = (slice(None), slice(None), *index)
            parts = {label: value[lead] for label, value in self._kept[output].items()}
        return parts if components else sum(parts.values())

    def _counts(self, outputs: tuple[str, ...], index: tuple) -> dict:
        """The counts of each contribution into each of ``outputs``, as
        ``{output: {label: counts}}``. In a lot, the counts are taken at ``index``."""
        result, model = self._result, self._result.model
        draws = {k: v.reshape(-1, *v.shape[2:]) for k, v in result.input_parameters.items()}
        # The free values give lax.map its draws; with none free, map over all the values
        # (the fixed ones repeated) so that each draw still has its row.
        free = {name: value for name, value in draws.items() if name in result._free} or draws
        fixed = {name: value for name, value in result._fixed.items() if name not in free}

        def expected_counts(free, fixed, arrays, index):
            def one(draw):
                counts = model.forward(draw | fixed, arrays, components=True)
                return {o: {k: v[index] for k, v in counts[o].items()} for o in outputs}

            return jax.lax.map(one, free, batch_size=BATCH)

        counts = model._jit(expected_counts, key=outputs)(free, fixed, model.arrays, index)
        leading = result._leading
        return {
            o: {label: np.asarray(v).reshape(leading + v.shape[1:]) for label, v in parts.items()}
            for o, parts in counts.items()
        }
