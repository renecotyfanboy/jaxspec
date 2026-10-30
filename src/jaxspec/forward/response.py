"""Instrument responses: the effective area, the redistribution matrix, and the
instrument node that joins them with the effects that alter them."""

from __future__ import annotations

from pathlib import Path

import equinox as eqx
import numpy as np
import scipy.sparse

from ..data.ogip import DataARF, DataRMF
from ..model import _display
from ..model._graph_util import increment_name
from ..model.instrument import InstrumentEffect, redefines
from ..model.node import MODEL, Node
from .grid import Channels, EnergyGrid


class ARF(Node):
    """Effective area on an energy grid: multiplies a flux by the area of each bin.

    Attributes:
        grid: The energy bins of the area.
        area: The effective area, in cm².
    """

    grid: EnergyGrid
    area: np.ndarray = eqx.field(repr=False)

    def output_space(self, space):
        if self.grid.same_bins(space):
            return self.grid
        raise TypeError(f"{self.name or 'ARF'} takes a flux on its own energy grid.")

    def matrix(self):
        return scipy.sparse.diags_array(self.area)

    def plot(self, xscale="log", yscale="log", **kwargs):
        """Plot the effective area against energy."""
        import matplotlib.pyplot as plt

        plt.stairs(self.area, np.append(self.grid.e_low, self.grid.e_high[-1]), **kwargs)
        plt.xscale(xscale)
        plt.yscale(yscale)
        plt.xlabel("Energy [keV]")
        plt.ylabel("Effective area [cm$^2$]")

    def _treescope_figures(self):
        grid = self.grid
        return {
            "area": lambda: _display.spectrum(
                self.area, grid.e_low, grid.e_high, "effective area", "cm²", mean=True
            )
        }


class RMF(Node):
    """Redistribution matrix: turns a rate per energy bin into a rate per channel.

    Attributes:
        grid: The energy bins the matrix reads.
        channels: The detector channels it writes.
        redistribution: The ``(n_channels, n_energies)`` redistribution matrix.
    """

    grid: EnergyGrid
    channels: Channels
    redistribution: scipy.sparse.csr_array = eqx.field(repr=False)

    def output_space(self, space):
        if self.grid.same_bins(space):
            return self.channels
        raise TypeError(f"{self.name or 'RMF'} takes a flux on its own energy grid.")

    def matrix(self):
        return self.redistribution

    def plot(self, cmap=None, vmin=1e-6, vmax=1.0, **kwargs):
        """Plot the redistribution matrix, channel energy against photon energy."""
        import cmasher as cmr
        import matplotlib.pyplot as plt

        from matplotlib import colors

        grid, channels = self.grid, self.channels
        plt.pcolormesh(
            np.append(grid.e_low, grid.e_high[-1]),
            np.append(channels.e_min, channels.e_max[-1]),
            self.redistribution.toarray(),
            cmap=cmr.ember_r if cmap is None else cmap,
            norm=colors.LogNorm(vmin=vmin, vmax=vmax),
            **kwargs,
        )
        plt.xscale("log")
        plt.yscale("log")
        plt.xlabel("Photon energy [keV]")
        plt.ylabel("Channel energy [keV]")

    def _treescope_figures(self):
        grid, channels = self.grid, self.channels
        return {
            "redistribution": lambda: _display.matrix(
                self.redistribution, grid.e_low, grid.e_high, channels.e_min, channels.e_max
            )
        }


class Instrument(Node):
    """A response and the effects that alter it: from a spectral model to the rate per
    channel of a detector.

    As a node, it integrates a spectral model over its energy grid (or resamples a flux
    given on another grid) and applies its effects at their step of the response, in the
    order they are given: the energies the model is evaluated at (on the first grid of
    the path), a factor per energy bin, the effective area, the rate reaching the detector,
    the redistribution and the rate per channel. Everything entering it for one
    observation is summed before the effects on the rate, which may be non-linear.

    ```python
    cal = Instrument(obs.response, ConstantGain(factor=dist.Uniform(0.8, 1.2)), name="MOS1_cal")
    model.add(obs, src, cal)  # parameter MOS1_cal.constantgain_1.factor
    ```

    Effects are named like the components of a spectral model, after their class and in
    order: ``constantgain_1``, ``constantgain_2``... The same effect in two instruments
    shares its parameters; each instrument computes its own effects.

    Parameters:
        response: An instrument, whose response and effects are kept, or the nodes
            ``(grid, arf, rmf)``, ``(grid, rmf)`` without effective area.
        *effects: The effects to add.
        name: The name of the node.

    Attributes:
        grid: The energy bins of the response.
        arf: The effective area, if any.
        rmf: The redistribution matrix.
        effects: The effects, by name.
    """

    grid: EnergyGrid
    arf: ARF | None
    rmf: RMF
    effects: dict[str, InstrumentEffect]

    def __init__(self, response, *effects: InstrumentEffect, name: str | None = None):
        if isinstance(response, Instrument):
            grid, arf, rmf = response.grid, response.arf, response.rmf
            named = dict(response.effects)
        else:
            grid, arf, rmf = (response[0], None, response[1]) if len(response) == 2 else response
            named = {}
        for part in (arf, rmf):
            if part is not None and not part.grid.same_bins(grid):
                raise ValueError(f"The {type(part).__name__} does not share the energy grid.")
        for effect in effects:
            if not isinstance(effect, InstrumentEffect):
                raise TypeError(f"{effect!r} is not an instrument effect.")
            named[increment_name(f"{type(effect).__name__}_1".lower(), set(named))] = effect
        if arf is None and any(redefines(e, "rate") for e in named.values()):
            raise ValueError(
                "An effect on the rate reaching the detector (e.g. Pileup) needs the "
                "effective area: this response has no ARF."
            )
        self.grid, self.arf, self.rmf, self.effects = grid, arf, rmf, named
        self.name = name

    def output_space(self, space):
        if space is MODEL or isinstance(space, EnergyGrid):
            return self.rmf.channels
        raise TypeError(
            f"{self.name or 'Instrument'} takes a spectral model or a flux on an energy grid."
        )

    def owners(self, prefix: str = "") -> list[tuple[str, InstrumentEffect]]:
        """``(prefix + effect name, effect)`` pairs, for a parameter table."""
        return [(f"{prefix}{name}", effect) for name, effect in self.effects.items()]


def load_response(rmf: str | Path, arf: str | Path | None = None) -> Instrument:
    """Load a response from OGIP files as an [`Instrument`][jaxspec.forward.response.Instrument]
    without effect.

    Energy bins starting at zero or read by no channel are dropped from both the ARF and
    the RMF, which share one grid. Without ARF, the RMF keeps its matrix as read (an RSP
    already includes the area), e.g. for a particle background. A file known to include
    the area (``HDUCLAS3 = 'FULL'``, or a matrix in units of area) refuses an ARF, which
    would count the area twice.

    Parameters:
        rmf: Path to the RMF (or RSP) file.
        arf: Path to the ARF file, if any.
    """
    data = DataRMF.from_file(rmf)
    e_low = np.asarray(data.energ_lo, dtype=np.float64)
    e_high = np.asarray(data.energ_hi, dtype=np.float64)
    matrix = data.sparse_matrix
    keep = (e_low > 0) & (matrix.sum(axis=0) > 0)

    grid = EnergyGrid(e_low[keep], e_high[keep])
    channels = Channels(
        number=np.asarray(data.channel, dtype=np.int64),
        e_min=np.asarray(data.e_min, dtype=np.float64),
        e_max=np.asarray(data.e_max, dtype=np.float64),
    )
    response = RMF(grid=grid, channels=channels, redistribution=matrix[:, keep])

    if arf is None:
        return Instrument((grid, response))
    if data.includes_area:
        raise ValueError(
            f"{rmf} already includes the effective area (HDUCLAS3 = 'FULL', or a matrix in "
            "units of area): load it without ARF."
        )

    arf_data = DataARF.from_file(arf)
    if arf_data.energ_lo.shape != e_low.shape or not (
        np.allclose(arf_data.energ_lo, e_low, rtol=1e-6, atol=0)
        and np.allclose(arf_data.energ_hi, e_high, rtol=1e-6, atol=0)
    ):
        raise ValueError(f"The energy bins of the ARF {arf} are not those of the RMF {rmf}.")
    return Instrument((grid, ARF(grid=grid, area=arf_data.specresp[keep]), response))
