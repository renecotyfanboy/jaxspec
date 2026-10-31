"""Observations: the observed counts, an output of the graph."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import equinox as eqx
import numpy as np
import scipy.sparse

from numpy.typing import ArrayLike

from ..data.ogip import DataPHA
from ..data.util import data_path_finder, example_files
from ..graph import _display
from ..graph.node import DataNode, DiagonalNode, MatrixNode
from ..graph.space import Channels
from .response import Response, as_response, load_response


class Observation(DataNode):
    """Observed counts per channel, grouped: an output of the graph, and one Poisson factor
    of the likelihood.

    Only the groups with a good-quality channel, lying entirely inside ``band``, are
    kept; bad channels count neither in the data nor in the model. A path ending at an
    observation goes through its exposure, the exposure time times AREASCAL, and its
    grouping, from its channels to its groups.

    Parameters:
        counts: Counts per channel (rounded to whole numbers).
        channels: The detector channels of the response.
        exposure: Exposure time, in s.
        grouping: ``(n_groups, n_channels)`` matrix, one group per row (identity if
            omitted), or the grouping of another observation.
        quality: Quality flag per channel, 0 for good channels.
        backscal: Area scaling of the extraction region, per channel or scalar.
        areascal: Area scaling of the response, per channel or scalar.
        band: Energy band ``(e_min, e_max)`` in keV the groups must lie within.
        response: The response that ``Model.add`` uses: a `Response`, or its nodes
            ``(arf, rmf)`` or ``(rmf,)``.
        background_file: The background file named in the header, if any
            (``<file>[BKG]`` for the background spectrum stored in the file itself).
        name: The name of the observation, the name of its likelihood factor.
    """

    counts: np.ndarray = eqx.field(repr=False)
    channels: Channels = eqx.field(static=True)
    grouping: MatrixNode = eqx.field(repr=False)
    exposure: DiagonalNode = eqx.field(repr=False)
    exposure_time: float = eqx.field(static=True, repr=False)
    backscal: np.ndarray = eqx.field(repr=False)
    areascal: np.ndarray = eqx.field(repr=False)
    response: Response | None = eqx.field(repr=False)
    background_file: str | None = eqx.field(static=True)

    def __init__(
        self,
        counts: ArrayLike,
        channels: Channels,
        *,
        exposure: float,
        grouping: ArrayLike | scipy.sparse.sparray | MatrixNode | None = None,
        quality: ArrayLike | None = None,
        backscal: ArrayLike = 1.0,
        areascal: ArrayLike = 1.0,
        band: tuple[float, float] | None = None,
        response: Response | tuple | None = None,
        background_file: str | None = None,
        name: str = "obs",
    ):
        n = len(channels)
        self.name, self.channels = name, channels
        self.counts = np.rint(np.asarray(counts, dtype=np.float64)).astype(np.int64)
        if self.counts.shape != (n,):
            raise ValueError(f"{self.counts.size} counts for {n} channels of the response.")
        good = np.ones(n, bool) if quality is None else np.asarray(quality) == 0
        if isinstance(grouping, MatrixNode):
            grouping = grouping.sparse
        grouping = scipy.sparse.eye_array(n, format="csr") if grouping is None else grouping
        matrix, self.space = _groups(grouping, good, channels, band)
        self.grouping = MatrixNode(f"{name}_grouping", matrix, channels, self.space)
        self.exposure_time = float(exposure)
        if not np.isfinite(self.exposure_time) or self.exposure_time <= 0:
            raise ValueError(f"The exposure must be a positive time in seconds, not {exposure}.")
        self.backscal = np.broadcast_to(np.asarray(backscal, dtype=np.float64), (n,))
        self.areascal = np.broadcast_to(np.asarray(areascal, dtype=np.float64), (n,))
        factor = _uniform(self.exposure_time * self.areascal)
        space = None if np.ndim(factor) == 0 else channels
        self.exposure = DiagonalNode(f"{name}_exposure", factor, space=space)
        self.response = None if response is None else as_response(response)
        self.background_file = background_file

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        response: Response | tuple | None = None,
        grouping: ArrayLike | scipy.sparse.sparray | MatrixNode | None = None,
        band: tuple[float, float] | None = None,
        name: str = "obs",
    ) -> Observation:
        """Read a PHA file; the response defaults to the files named in its header.

        Parameters:
            path: The PHA file; ``<file>[BKG]`` reads the background spectrum stored in
                it (``HDUCLAS2 = 'BKG'``), as a Chandra Source Catalog pha3 file does.
            response: A `Response`, or its nodes ``(arf, rmf)`` or ``(rmf,)``, instead of
                the header's files, e.g. the response of the source of a background.
            grouping: A grouping instead of the file's, e.g. the ``grouping`` of another
                observation: observations grouped alike through one response share their
                products in the fused graph.
            band: Energy band ``(e_min, e_max)`` in keV.
            name: The name of the observation.
        """
        pha = DataPHA.from_file(path)
        needed = response is None
        arf, rmf, bkg = data_path_finder(
            path, require_arf=needed, require_rmf=needed, require_bkg=pha.net
        )
        if response is None:
            if rmf is None:
                raise ValueError(
                    f"{path} names no response file (RESPFILE): pass response=..., e.g. the "
                    "response of its source observation."
                )
            response = load_response(rmf, arf, name=name)
        else:
            response = as_response(response)

        counts = pha.counts
        if pha.net:
            # A net spectrum had the background removed; the model predicts the total.
            if bkg is None:
                raise ValueError(
                    f"{path} is a net spectrum (HDUCLAS2 = 'NET') that names no background "
                    "file (BACKFILE): the Poisson likelihood needs its total counts."
                )
            background = DataPHA.from_file(bkg)
            counts = counts + background.counts * _ratio(
                pha, pha.exposure, background, background.exposure
            )

        return cls(
            counts,
            response.rmf.channels,
            exposure=pha.exposure,
            grouping=pha.grouping if grouping is None else grouping,
            quality=pha.quality,
            backscal=pha.backscal,
            areascal=pha.areascal,
            band=band,
            response=response,
            background_file=bkg,
            name=name,
        )

    @classmethod
    def mock(cls, response, exposure, *, band=None, name: str = "obs") -> Observation:
        """An observation with zero counts through ``response`` (a `Response`, or its nodes
        ``(arf, rmf)`` or ``(rmf,)``), e.g. to simulate spectra with ``fakeit``."""
        response = as_response(response)
        channels = response.rmf.channels
        counts = np.zeros(len(channels))
        return cls(counts, channels, exposure=exposure, band=band, response=response, name=name)

    @property
    def groups(self) -> Channels:
        """The kept groups, the space of the observation."""
        return self.space

    @property
    def grouped_counts(self) -> np.ndarray:
        """Observed counts per kept group."""
        return np.asarray(self.grouping.sparse @ self.counts, dtype=np.int64)

    @property
    def in_energies(self) -> np.ndarray:
        """Bounds of the unfolded bins, the energy bins of the response, in keV:
        ``(e_low, e_high)``, of shape ``(2, n_bins)``."""
        if self.response is None:
            raise ValueError(f"{self.name} has no response.")
        return np.stack([self.response.grid.e_low, self.response.grid.e_high])

    @property
    def out_energies(self) -> np.ndarray:
        """Bounds of the folded bins, the kept groups, in keV: ``(e_min, e_max)``, of
        shape ``(2, n_groups)``."""
        return np.stack([self.groups.e_min, self.groups.e_max])

    def background_scale(self, background: Observation) -> DiagonalNode:
        """The node turning the counts of a model of ``background`` in its own region into
        counts here: the ratio of their BACKSCAL, a single number when it is the same in
        every channel. It goes after the response:
        ``model.add(obs, bkg_model, obs.background_scale(bkg))``."""
        if background.channels != self.channels:
            raise ValueError(f"{background.name} and {self.name} have different channels.")
        ratio = _uniform(np.nan_to_num(self.backscal / background.backscal))
        space = None if np.ndim(ratio) == 0 else self.channels
        return DiagonalNode(f"{background.name}_to_{self.name}", ratio, space=space)

    def counts_scale(self, background: Observation) -> DiagonalNode:
        """The node turning expected counts of ``background``, grouped like this
        observation, into expected counts here: the ratio of their exposure × AREASCAL ×
        BACKSCAL, one per group, a single number when it is the same in every group. A
        group gathering channels of different ratios is refused."""
        if background.groups != self.groups:
            raise ValueError(
                f"{background.name} is not grouped like {self.name}: read it with "
                f"grouping={self.name}.grouping."
            )
        ratio = _ratio(self, self.exposure_time, background, background.exposure_time)
        grouping = self.grouping.sparse  # one row per group: its channels
        values, starts = ratio[grouping.indices], grouping.indptr[:-1]
        low, high = np.minimum.reduceat(values, starts), np.maximum.reduceat(values, starts)
        if not np.allclose(low, high, rtol=1e-12, atol=0):
            raise ValueError(
                f"A group of {self.name} gathers channels of different ratios to "
                f"{background.name}."
            )
        ratio = _uniform(low)
        space = None if np.ndim(ratio) == 0 else self.groups
        return DiagonalNode(f"{background.name}_to_{self.name}", ratio, space=space)

    def plot_grouping(self):
        """Show which channels each kept group gathers."""
        import matplotlib.pyplot as plt

        plt.imshow(self.grouping.matrix, aspect="auto", interpolation="none", cmap="Greys")
        plt.xlabel("Channels")
        plt.ylabel("Groups")

    def _treescope_figures(self):
        groups = self.groups
        return {
            "counts": lambda: _display.spectrum(
                self.grouped_counts, groups.e_min, groups.e_max, "counts per group", "counts"
            )
        }


def _uniform(values: np.ndarray):
    """``values``, or their single value when they are all the same."""
    values = np.asarray(values, dtype=np.float64)
    return float(values.flat[0]) if np.all(values == values.flat[0]) else values


def _ratio(source, source_exposure, background, background_exposure) -> np.ndarray:
    return np.nan_to_num(
        (source.backscal * source_exposure * source.areascal)
        / (background.backscal * background_exposure * background.areascal)
    )


def _groups(grouping, good, channels: Channels, band):
    """Keep the good channels of each group, and the groups inside ``band``."""
    grouping = scipy.sparse.csr_array(grouping, dtype=np.float64) @ scipy.sparse.diags_array(
        good.astype(np.float64)
    )
    grouping.eliminate_zeros()
    grouping.sort_indices()

    starts, sizes = grouping.indptr[:-1], np.diff(grouping.indptr)
    filled = sizes > 0
    e_min = np.full(grouping.shape[0], np.nan)
    e_max = np.full(grouping.shape[0], np.nan)
    e_min[filled] = np.minimum.reduceat(channels.e_min[grouping.indices], starts[filled])
    e_max[filled] = np.maximum.reduceat(channels.e_max[grouping.indices], starts[filled])

    low, high = (-np.inf, np.inf) if band is None else band
    keep = filled & (e_min > low) & (e_max < high)
    if not keep.any():
        raise ValueError(
            f"No channel falls inside the requested energy band [{low}, {high}] keV. This "
            f"observation covers [{np.nanmin(e_min):.4g}, {np.nanmax(e_max):.4g}] keV after "
            "grouping and quality filtering."
        )
    groups = Channels(np.arange(keep.sum()), e_min[keep], e_max[keep])
    return grouping[keep], groups


def load_example_observations(
    source: Literal["NGC7793_ULX4_PN", "NGC7793_ULX4_ALL"],
) -> dict[str, Observation]:
    """The example XMM-Newton observations of NGC 7793 ULX-4, between 0.5 and 8 keV.

    Parameters:
        source: ``"NGC7793_ULX4_PN"`` for the PN camera, ``"NGC7793_ULX4_ALL"`` for PN,
            MOS1 and MOS2.
    """
    return {
        camera: Observation.from_file(files["pha"], band=(0.5, 8.0), name=camera)
        for camera, files in example_files(source).items()
    }
