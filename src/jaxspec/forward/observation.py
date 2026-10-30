"""Observations: the observed counts, and the node where the paths of a graph end."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import equinox as eqx
import numpy as np
import scipy.sparse

from numpy.typing import ArrayLike

from ..data.ogip import DataPHA
from ..data.util import data_path_finder, example_files
from ..model import _display
from ..model.instrument import Scale
from ..model.node import Node
from .grid import Channels
from .response import Instrument, load_response


class Observation(Node):
    """Observed counts per channel, and one Poisson factor of the likelihood.

    As a node, it sums what flows into it and groups it: inputs come per raw channel
    (after the exposure) or already grouped (background counts). Only groups with a
    good-quality channel, lying entirely inside ``band``, are kept; bad channels count
    neither in the data nor in the model.

    Parameters:
        counts: Counts per channel (rounded to whole numbers).
        channels: The detector channels of the response.
        exposure: Exposure time, in s.
        grouping: ``(n_groups, n_channels)`` matrix, one group per row (identity if
            omitted).
        quality: Quality flag per channel, 0 for good channels.
        backscal: Area scaling of the extraction region, per channel or scalar.
        areascal: Area scaling of the response, per channel or scalar: it multiplies the
            expected counts of the sources reaching the observation.
        band: Energy band ``(e_min, e_max)`` in keV the groups must lie within.
        response: The [`Instrument`][jaxspec.forward.response.Instrument] that
            ``Model.add`` uses by default, or its nodes ``(grid, arf, rmf)`` (``(grid, rmf)``
            without ARF), which make an instrument named ``<name>_response``.
        background_file: The background file named in the header, if any
            (``<file>[BKG]`` for the background spectrum stored in the file itself).
    """

    counts: np.ndarray
    channels: Channels
    grouping: scipy.sparse.csr_array = eqx.field(repr=False)
    groups: Channels = eqx.field(repr=False)
    exposure: Scale
    exposure_time: float = eqx.field(static=True, repr=False)
    backscal: np.ndarray = eqx.field(repr=False)
    areascal: np.ndarray = eqx.field(repr=False)
    response: Instrument | None = eqx.field(repr=False)
    background_file: str | None = eqx.field(static=True)

    def __init__(
        self,
        counts: ArrayLike,
        channels: Channels,
        *,
        exposure: float,
        grouping: scipy.sparse.sparray | None = None,
        quality: ArrayLike | None = None,
        backscal: ArrayLike = 1.0,
        areascal: ArrayLike = 1.0,
        band: tuple[float, float] | None = None,
        response: Instrument | tuple | None = None,
        background_file: str | None = None,
        name: str | None = None,
    ):
        n = len(channels)
        self.counts = np.rint(np.asarray(counts, dtype=np.float64)).astype(np.int64)
        if self.counts.shape != (n,):
            raise ValueError(f"{self.counts.size} counts for {n} channels of the response.")
        self.channels = channels
        good = np.ones(n, bool) if quality is None else np.asarray(quality) == 0
        grouping = scipy.sparse.eye_array(n, format="csr") if grouping is None else grouping
        self.grouping, self.groups = _groups(grouping, good, channels, band)
        self.exposure_time = float(exposure)
        if not np.isfinite(self.exposure_time) or self.exposure_time <= 0:
            raise ValueError(f"The exposure must be a positive time in seconds, not {exposure}.")
        self.backscal = np.broadcast_to(np.asarray(backscal, dtype=np.float64), (n,))
        self.areascal = np.broadcast_to(np.asarray(areascal, dtype=np.float64), (n,))
        self.exposure = Scale(factor=self.exposure_time, name=name and f"{name}_exposure")
        self.response = response if response is None else _instrument(response, name)
        self.background_file = background_file
        self.name = name

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        response: Instrument | tuple | None = None,
        grouping: scipy.sparse.sparray | None = None,
        band: tuple[float, float] | None = None,
        name: str | None = None,
    ) -> Observation:
        """Read a PHA file; the response defaults to the files named in its header.

        Parameters:
            path: The PHA file; ``<file>[BKG]`` reads the background spectrum stored in
                it (``HDUCLAS2 = 'BKG'``), as a Chandra Source Catalog pha3 file does.
            response: An [`Instrument`][jaxspec.forward.response.Instrument], or its nodes
                ``(grid, arf, rmf)`` or ``(grid, rmf)``, instead of the header's files.
            grouping: A grouping matrix instead of the file's, e.g. the ``grouping`` of
                another observation: spectra grouped alike through one response are folded
                together.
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
            response = Instrument(load_response(rmf, arf), name=name and f"{name}_response")
        else:
            response = _instrument(response, name)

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
    def mock(cls, response, exposure, *, band=None, name=None) -> Observation:
        """An observation with zero counts through ``response`` (an instrument, or its nodes
        ``(grid, arf, rmf)`` or ``(grid, rmf)``), e.g. to simulate spectra with ``fakeit``."""
        response = _instrument(response, name)
        channels = response.rmf.channels
        counts = np.zeros(len(channels))
        return cls(counts, channels, exposure=exposure, band=band, response=response, name=name)

    @property
    def grouped_counts(self) -> np.ndarray:
        """Observed counts per kept group."""
        return np.asarray(self.grouping @ self.counts, dtype=np.int64)

    @property
    def in_energies(self) -> np.ndarray:
        """Bounds of the unfolded bins, the energy bins of the response, in keV:
        ``(e_low, e_high)``, of shape ``(2, n_bins)``."""
        if self.response is None:
            raise ValueError(f"{self.name or 'This observation'} has no response.")
        return np.stack([self.response.grid.e_low, self.response.grid.e_high])

    @property
    def out_energies(self) -> np.ndarray:
        """Bounds of the folded bins, the kept groups, in keV: ``(e_min, e_max)``, of
        shape ``(2, n_groups)``."""
        return np.stack([self.groups.e_min, self.groups.e_max])

    def background_ratio(self, background: Observation) -> np.ndarray:
        """Per-channel factor turning expected counts in ``background`` into counts here."""
        return _ratio(self, self.exposure_time, background, background.exposure_time)

    def output_space(self, space):
        # As the start of a path (a background entering another observation), it gives
        # its expected counts per channel, before grouping.
        if space is None or space == self.channels or space == self.groups:
            return self.channels
        raise TypeError(f"{self.name or 'Observation'} takes counts on its own channels.")

    def matrix(self):
        return self.grouping

    def plot_grouping(self):
        """Show which channels each kept group gathers."""
        import matplotlib.pyplot as plt

        plt.imshow(self.grouping.toarray(), aspect="auto", interpolation="none", cmap="Greys")
        plt.xlabel("Channels")
        plt.ylabel("Groups")

    def _treescope_figures(self):
        groups = self.groups
        return {
            "counts": lambda: _display.spectrum(
                self.grouped_counts, groups.e_min, groups.e_max, "counts per group", "counts"
            )
        }


def _instrument(response, name) -> Instrument:
    if isinstance(response, Instrument):
        return response
    return Instrument(response, name=name and f"{name}_response")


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
