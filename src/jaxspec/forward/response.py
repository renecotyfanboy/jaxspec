"""Instrument responses: the effective area and the redistribution matrix, two nodes of
the graph, and the response that holds them in the order a path goes through them."""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from ..data.ogip import DataARF, DataRMF
from ..graph import _display
from ..graph.node import DiagonalNode, MatrixNode
from ..graph.space import Channels, EnergyGrid


class ARF(DiagonalNode):
    """Effective area on an energy grid: multiplies a flux by the area of each bin.

    Parameters:
        grid: The energy bins of the area.
        area: The effective area, in cm².
        name: The name of the node.
    """

    def __init__(self, grid: EnergyGrid, area: np.ndarray, name: str = "arf"):
        super().__init__(name, area, space=grid)

    @property
    def grid(self) -> EnergyGrid:
        return self.space

    @property
    def area(self) -> np.ndarray:
        return self.factor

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
            "factor": lambda: _display.spectrum(
                self.area, grid.e_low, grid.e_high, "effective area", "cm²", mean=True
            )
        }


class RMF(MatrixNode):
    """Redistribution matrix: turns a rate per energy bin into a rate per channel.

    Parameters:
        grid: The energy bins the matrix reads.
        channels: The detector channels it writes.
        redistribution: The ``(n_channels, n_energies)`` redistribution matrix.
        name: The name of the node.
    """

    def __init__(
        self, grid: EnergyGrid, channels: Channels, redistribution: Any, name: str = "rmf"
    ):
        super().__init__(name, redistribution, space=grid, output_space=channels)

    @property
    def grid(self) -> EnergyGrid:
        return self.space

    @property
    def channels(self) -> Channels:
        return self.output_space

    @property
    def redistribution(self):
        """The matrix, scipy sparse."""
        return self.sparse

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
            "matrix": lambda: _display.matrix(
                self.redistribution, grid.e_low, grid.e_high, channels.e_min, channels.e_max
            )
        }


class Response(NamedTuple):
    """The response of an instrument: its effective area, if any, and its redistribution
    matrix, in the order a path goes through them:
    ``model.add_path(src, *response, obs.exposure, obs.grouping, obs)``."""

    arf: ARF | None
    rmf: RMF

    @property
    def grid(self) -> EnergyGrid:
        """The energy bins of the response."""
        return self.rmf.grid

    def _repr_mimebundle_(self, include=None, exclude=None):
        # In a notebook, the area and the matrix are drawn under their fields.
        import treescope

        return {"text/html": treescope.render_to_html(self), "text/plain": repr(self)}


def as_response(response) -> Response:
    """A response, from a `Response` or its nodes ``(arf, rmf)`` or ``(rmf,)``."""
    if isinstance(response, Response):
        return response
    response = tuple(response)
    arf, rmf = (None, *response) if len(response) == 1 else response
    if arf is not None and not arf.grid.same_bins(rmf.grid):
        raise ValueError("The ARF and the RMF do not share their energy grid.")
    return Response(arf, rmf)


def load_response(rmf: str | Path, arf: str | Path | None = None, *, name: str = "") -> Response:
    """Load a response from OGIP files.

    Energy bins starting at zero or read by no channel are dropped from both the ARF and
    the RMF, which share one grid. Without ARF, the RMF keeps its matrix as read (an RSP
    already includes the area), e.g. for a particle background. A file known to include
    the area (``HDUCLAS3 = 'FULL'``, or a matrix in units of area) refuses an ARF, which
    would count the area twice.

    Parameters:
        rmf: Path to the RMF (or RSP) file.
        arf: Path to the ARF file, if any.
        name: The prefix of the names of the nodes, ``<name>_arf`` and ``<name>_rmf``.
    """
    prefix = f"{name}_" if name else ""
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
    redistribution = RMF(grid, channels, matrix[:, keep], name=f"{prefix}rmf")

    if arf is None:
        return Response(None, redistribution)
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
    area = ARF(grid, arf_data.specresp[keep], name=f"{prefix}arf")
    return Response(area, redistribution)
