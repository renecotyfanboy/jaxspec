"""Instrument responses. The effective area and the redistribution matrix are two nodes of
the graph, and a response holds them in the order in which a path goes through them."""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from ..data.ogip import OGIP_ARF, OGIP_RMF
from ..graph import _display
from ..graph.node import DiagonalNode, MatrixNode
from ..graph.param import Parametrised
from ..graph.space import Channels, EnergyGrid


class ARF(DiagonalNode):
    r"""Effective area on an energy grid, which multiplies a flux by the area of each bin.

    Parameters:
        grid: The energy bins of the area.
        area: The effective area, in $\text{cm}^2$. Leading axes hold one area per observation
            of a lot, in the shape of the lot.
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

    @property
    def _areas(self) -> np.ndarray:
        """The areas, one per row: a single row, or one row per observation of a lot."""
        return self.area.reshape(-1, len(self.grid))

    def plot(self, xscale="log", yscale="log", **kwargs):
        """Plot the effective area against energy, with a line per observation for the areas
        of a lot."""
        import matplotlib.pyplot as plt

        for area in self._areas:
            plt.stairs(area, np.append(self.grid.e_low, self.grid.e_high[-1]), **kwargs)
        plt.xscale(xscale)
        plt.yscale(yscale)
        plt.xlabel("Energy [keV]")
        plt.ylabel("Effective area [cm$^2$]")

    def _treescope_figures(self):
        grid, areas = self.grid, self._areas
        what = "effective area" if len(areas) == 1 else f"effective area, mean of {len(areas)}"
        return {
            "factor": lambda: _display.spectrum(
                areas.mean(axis=0), grid.e_low, grid.e_high, what, "cm²", mean=True
            )
        }


class RMF(MatrixNode):
    """Redistribution matrix, which turns a rate per energy bin into a rate per channel.

    Parameters:
        grid: The energy bins that the matrix reads.
        channels: The detector channels that the matrix writes.
        redistribution: The ``(n_channels, n_energies)`` redistribution matrix.
        name: The name of the node.
    """

    def __init__(
        self, grid: EnergyGrid, channels: Channels, redistribution: Any, name: str = "rmf"
    ):
        # Sparse alone: the evaluation multiplies by the products `fuse` forms with it.
        super().__init__(name, redistribution, space=grid, output_space=channels, dense=False)

    @property
    def grid(self) -> EnergyGrid:
        return self.space

    @property
    def channels(self) -> Channels:
        return self.output_space

    @property
    def redistribution(self):
        """The matrix, as a scipy sparse matrix."""
        return self.sparse

    def plot(self, cmap="inferno_r", vmin=1e-6, vmax=1.0, **kwargs):
        """Plot the redistribution matrix, with the channel energy against the photon energy.
        The plot shows the mean of the matrix over blocks of channels and of energy bins,
        with at most 512 blocks on each axis, so that a matrix of any size is drawn
        immediately."""
        import matplotlib.pyplot as plt

        from matplotlib import colors

        grid, channels = self.grid, self.channels
        mean, (e_low, e_high), (c_low, c_high) = _display.blocks(
            self.redistribution, grid.e_low, grid.e_high, channels.e_min, channels.e_max, 512
        )
        plt.pcolormesh(
            np.append(e_low, e_high[-1]),
            np.append(c_low, c_high[-1]),
            mean,
            cmap=cmap,
            norm=colors.LogNorm(vmin=vmin, vmax=vmax),
            **kwargs,
        )
        plt.xscale("log")
        plt.yscale("log")
        plt.xlabel("Photon energy [keV]")
        plt.ylabel("Channel energy [keV]")

    def _treescope_figures(self):
        grid, channels = self.grid, self.channels
        return {  # under the matrix it holds, its sparse one
            "sparse": lambda: _display.matrix(
                self.redistribution, grid.e_low, grid.e_high, channels.e_min, channels.e_max
            )
        }


class Response(NamedTuple):
    """The response of an instrument: its effective area (if any) and its redistribution
    matrix. They are stored in the order in which a path goes through them, as in
    ``model.add_path(src, *response, obs.exposure, obs.grouping, obs)``.

    The area may be defined on finer energy bins than the matrix (`load_responses`). In this
    case, the graph moves the flux onto the bins of the matrix between the two nodes.

    Several responses can share a matrix and have different areas, as the responses of the
    observations of a lot may do, e.g. ``Response(ARF(response.grid, area), response.rmf)``.
    """

    arf: ARF | None
    rmf: RMF

    @property
    def grid(self) -> EnergyGrid:
        """The energy bins on which the response starts. They are the bins of its ARF if it
        has one, and the bins of its RMF otherwise."""
        return self.rmf.grid if self.arf is None else self.arf.grid

    # In a notebook, the area and the matrix are drawn under their fields.
    _repr_mimebundle_ = Parametrised._repr_mimebundle_


def load_response(rmf: str | Path, arf: str | Path | None = None, *, name: str = "") -> Response:
    """Load a response from OGIP files.

    The energy bins that start at zero, or that no channel reads, are dropped from both the
    ARF and the RMF, which share one grid. Without an ARF, the RMF keeps its matrix as it is
    read (an RSP already includes the area), e.g. for a particle background. When the file
    is known to include the area (``HDUCLAS3 = 'FULL'``, or a matrix in units of area), an
    ARF is refused, because the area would be counted twice. Use `load_responses` to read a
    file that holds several matrices.

    Parameters:
        rmf: Path to the RMF (or RSP) file.
        arf: Path to the ARF file, if any.
        name: The prefix of the names of the nodes, ``<name>_arf`` and ``<name>_rmf``.
    """
    return _responses([OGIP_RMF.from_file(rmf)], rmf, arf, name)[0]  # one matrix, or refused


def load_responses(
    rmf: str | Path, arf: str | Path | None = None, *, name: str = ""
) -> tuple[Response, ...]:
    """Load the responses of an RMF file: one response per matrix, all sharing the ARF.

    A file can hold several matrices, each on its own energy bins. For instance, the
    extra-large response of XRISM/Resolve, written by rslmkrmf with
    ``splitrmf=yes splitcomb=yes``, holds the core of the response and the electron-loss
    continuum, which is on bins 32 times wider. A source reaches an observation through each
    matrix, and each matrix needs its own path:

    ```python
    core, elc = load_responses("resolve_X_comb.rmf", "resolve.arf", name="cc")
    obs = Observation.from_file("resolve.pi", response=core, name="cc")
    model.add(obs, src)                                     # through the core
    model.add(obs, src, instrument=elc, label="cc/src/elc")  # and the continuum
    ```

    The ARF has the energy bins of the first matrix. It keeps these bins in front of the
    other matrices, so the graph moves the flux onto the bins of each matrix. As in
    `load_response`, each matrix drops the energy bins that start at zero or that no channel
    reads.

    Parameters:
        rmf: Path to the RMF (or RSP) file.
        arf: Path to the ARF file, if any.
        name: The prefix of the names of the nodes: ``<name>_arf``, then ``<name>_rmf`` for
            one matrix, or ``<name>_rmf_0``, ``<name>_rmf_1``… for several matrices.
    """
    matrices = [OGIP_RMF.from_file(rmf, matrix=i) for i in range(OGIP_RMF.n_matrices(rmf))]
    return _responses(matrices, rmf, arf, name)


def _responses(matrices: list[OGIP_RMF], rmf, arf, name: str) -> tuple[Response, ...]:
    """Build one response per matrix read from the file ``rmf``. All the responses share the
    ARF, which is on the bins of the first matrix."""
    prefix, count, first = f"{name}_" if name else "", len(matrices), matrices[0]
    specresp = None if arf is None else _area_of(arf, matrices, rmf)  # before any matrix
    # The same channels for all: they write those of one EBOUNDS.
    channels = Channels(first.channel, first.e_min, first.e_max)
    responses, area = [], None
    for i, data in enumerate(matrices):
        keep = _kept(data)
        grid = EnergyGrid(data.energ_lo[keep], data.energ_hi[keep])
        if i == 0 and specresp is not None:  # on the bins of the first matrix, for all
            area = ARF(grid, specresp[keep], name=f"{prefix}arf")
        node = f"{prefix}rmf" if count == 1 else f"{prefix}rmf_{i}"
        redistribution = RMF(grid, channels, data.sparse_matrix[:, keep], name=node)
        responses.append(Response(area, redistribution))
    return tuple(responses)


def _kept(data: OGIP_RMF) -> np.ndarray:
    """The energy bins that a matrix keeps: the bins that start above zero and that a channel
    reads."""
    return (data.energ_lo > 0) & (data.sparse_matrix.sum(axis=0) > 0)


def _area_of(arf, matrices: list[OGIP_RMF], rmf) -> np.ndarray:
    """Read the effective area of the ARF file ``arf``, which must be on the energy bins of the
    first of the ``matrices`` of the file ``rmf``. The ARF is refused when a matrix already
    includes the area, or when the ARF has other bins."""
    if any(data.includes_area for data in matrices):
        raise ValueError(
            f"{rmf} already includes the effective area (HDUCLAS3 = 'FULL', or a matrix "
            "in units of area): load it without ARF."
        )
    data, first = OGIP_ARF.from_file(arf), matrices[0]
    if data.energ_lo.shape != first.energ_lo.shape or not (
        np.allclose(data.energ_lo, first.energ_lo, rtol=1e-6, atol=0)
        and np.allclose(data.energ_hi, first.energ_hi, rtol=1e-6, atol=0)
    ):
        of = f"the RMF {rmf}" if len(matrices) == 1 else f"the first matrix of {rmf}"
        raise ValueError(f"The energy bins of the ARF {arf} are not those of {of}.")
    return data.specresp
