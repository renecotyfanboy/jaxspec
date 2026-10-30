"""Background counts entering an observation directly in its grouped channels."""

from __future__ import annotations

from functools import partial
from typing import Any

import equinox as eqx
import numpy as np

from . import _display
from .node import Node, Param, to_param


class Counts(Node):
    """Expected counts per group of an observation, fitted or fixed.

    Used by the background recipes of [`Model`][jaxspec.forward.model.Model]: free
    latent counts per group (``add_background(obs, bkg, None)``) or the measured
    background as a fixed expectation (``add_background(obs, bkg, "fixed")``).

    Parameters:
        counts: The counts: an array (fixed) or a Param.
        space: The grouped channels they are given on.
    """

    counts: Param = eqx.field(static=True, converter=partial(to_param, init=None))
    space: Any

    def output_space(self, space):
        if space is None:
            return self.space
        raise TypeError(f"{self.name or 'Counts'} is a source: nothing can flow into it.")

    def _treescope_figures(self):
        counts, e_min = self.counts.value, getattr(self.space, "e_min", None)
        if e_min is None or np.shape(counts) != np.shape(e_min):
            return {}
        e_max = self.space.e_max
        return {"counts": lambda: _display.spectrum(counts, e_min, e_max, "counts", "counts")}
