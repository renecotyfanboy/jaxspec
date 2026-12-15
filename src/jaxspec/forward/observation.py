"""The observations, which hold the observed counts and end the paths of the graph."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import equinox as eqx
import numpy as np
import numpyro.distributions as dist
import scipy.sparse

from numpy.typing import ArrayLike
from scipy.special import gammaln, xlogy

from ..data.ogip import OGIP_PHA, _background, _positive_exposure, _tolerate
from ..data.util import data_path_finder, example_files
from ..graph import _display
from ..graph.node import DataNode, DiagonalNode, MatrixNode
from ..graph.space import Channels
from .response import Response, load_response


class Observation(DataNode):
    """The observed counts of a spectrum, per channel, with their grouping.

    An observation is an output of the graph and one factor of the likelihood
    (`likelihood`). This likelihood is Poisson, or Gaussian when the counts come with errors.

    A group is kept when it has a good-quality channel and lies entirely inside ``band``.
    Bad channels are counted neither in the data nor in the model. When the counts come with
    errors, a group whose error is zero holds no measurement, and it is left out too. A path
    that ends at an observation goes through its exposure, which is the exposure time
    multiplied by AREASCAL, and through its grouping, which goes from its channels to its
    groups.

    Parameters:
        counts: Counts per channel. Without errors, they are rounded to whole numbers.
        channels: The detector channels of the response.
        exposure: Exposure time, in s.
        errors: The 1σ error of the counts in each channel. With errors, the likelihood is
            Gaussian, as needed for a spectrum that is not counts, such as a pulsed or a net
            spectrum. The errors of a group add in quadrature. Without errors, the
            likelihood is Poisson.
        grouping: A ``(n_groups, n_channels)`` matrix with one group per row, or the
            grouping of another observation. By default, each channel is its own group.
        quality: Quality flag per channel, 0 for good channels.
        backscal: Area scaling of the extraction region, per channel or scalar.
        areascal: Area scaling of the response, per channel or scalar.
        band: Energy band ``(e_min, e_max)`` in keV. The kept groups lie within this band.
        response: The `Response` used by ``Model.add``.
        background_file: The background file named in the header, if any
            (``<file>[BKG]`` for the background spectrum stored in the file itself).
        name: The name of the observation, which is also the name of its likelihood factor.
    """

    counts: np.ndarray = eqx.field(repr=False)
    errors: np.ndarray | None = eqx.field(repr=False)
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
        errors: ArrayLike | None = None,
        grouping: ArrayLike | scipy.sparse.sparray | MatrixNode | None = None,
        quality: ArrayLike | None = None,
        backscal: ArrayLike = 1.0,
        areascal: ArrayLike = 1.0,
        band: tuple[float, float] | None = None,
        response: Response | None = None,
        background_file: str | None = None,
        name: str = "obs",
    ):
        n = len(channels)
        self.name, self.channels = name, channels
        counts = np.asarray(counts, dtype=np.float64)
        if counts.shape != (n,):
            raise ValueError(f"{counts.size} counts for {n} channels of the response.")
        if errors is None:
            self.counts, self.errors = np.rint(counts).astype(np.int64), None
        else:
            self.counts = counts
            self.errors = np.broadcast_to(np.asarray(errors, dtype=np.float64), (n,))
        good = np.ones(n, bool) if quality is None else np.asarray(quality) == 0
        if isinstance(grouping, MatrixNode):
            grouping = grouping.sparse
        grouping = scipy.sparse.eye_array(n, format="csr") if grouping is None else grouping
        matrix, self.space = _groups(grouping, good, channels, band, self.errors)
        # Sparse alone: the evaluation multiplies by the products `fuse` forms with it.
        self.grouping = MatrixNode(f"{name}_grouping", matrix, channels, self.space, dense=False)
        self.exposure_time = _positive_exposure(exposure)
        self.backscal = np.broadcast_to(np.asarray(backscal, dtype=np.float64), (n,))
        self.areascal = np.broadcast_to(np.asarray(areascal, dtype=np.float64), (n,))
        self.exposure = _factor_node(
            f"{name}_exposure", self.exposure_time * self.areascal, channels
        )
        self.response = response
        self.background_file = background_file

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        response: Response | None = None,
        grouping: ArrayLike | scipy.sparse.sparray | MatrixNode | None = None,
        band: tuple[float, float] | None = None,
        likelihood: Literal["poisson", "gaussian"] = "poisson",
        name: str = "obs",
    ) -> Observation:
        """Read an observation from a PHA file. By default, the response is read from the
        files named in the header of this file.

        Parameters:
            path: The PHA file. ``<file>[BKG]`` reads the background spectrum stored in the
                file, which is the extension with ``HDUCLAS2 = 'BKG'`` of a Chandra Source
                Catalog pha3 file.
            response: A `Response` to use instead of the files named in the header, e.g. the
                response of the source observation for a background, or one of the responses
                of a file that holds several matrices (`load_responses`).
            grouping: A grouping to use instead of the grouping of the file, e.g. the
                ``grouping`` of another observation. Observations that have the same
                grouping and go through the same response share their products in the fused
                graph.
            band: Energy band ``(e_min, e_max)`` in keV.
            likelihood: ``"poisson"`` for counts, or ``"gaussian"`` for a spectrum that is
                not counts, such as a pulsed spectrum. With ``"gaussian"``, the ``STAT_ERR``
                column of the file gives the 1σ error of each channel, and a net spectrum is
                fitted as it is.
            name: The name of the observation.
        """
        if likelihood not in ("poisson", "gaussian"):
            raise ValueError(
                f"Unknown likelihood: {likelihood!r}. Must be 'poisson' or 'gaussian'."
            )
        gaussian, needed = likelihood == "gaussian", response is None
        pha = OGIP_PHA.from_file(path)
        if gaussian and pha.stat_err is None:
            raise ValueError(f"{path} has no STAT_ERR column for a Gaussian likelihood.")
        arf, rmf, bkg = data_path_finder(
            path, require_arf=needed, require_rmf=needed, require_bkg=pha.net and not gaussian
        )
        if response is None:
            if rmf is None:
                raise ValueError(
                    f"{path} names no response file (RESPFILE): pass response=..., e.g. the "
                    "response of its source observation."
                )
            response = load_response(rmf, arf, name=name)

        numbers = response.rmf.channels.number
        pha.check_channels(numbers)
        counts = pha.counts
        if pha.net and not gaussian:
            # A net spectrum had the background removed; the model predicts the total.
            if bkg is None:
                raise ValueError(
                    f"{path} is a net spectrum (HDUCLAS2 = 'NET') that names no background "
                    "file (BACKFILE): the Poisson likelihood needs its total counts."
                )
            read = np.broadcast_to(pha.quality, counts.shape) == 0
            background = _as_background(bkg, numbers, read)
            counts = counts + background.counts * _ratio(
                pha, pha.exposure, background, background.exposure
            )

        return cls(
            counts,
            response.rmf.channels,
            exposure=pha.exposure,
            errors=pha.stat_err if gaussian else None,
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
        """Build an observation with zero counts and the response ``response`` (a `Response`),
        e.g. to simulate spectra with ``fakeit``."""
        channels = response.rmf.channels
        counts = np.zeros(len(channels))
        return cls(counts, channels, exposure=exposure, band=band, response=response, name=name)

    @property
    def groups(self) -> Channels:
        """The groups that are kept, which are the space of the observation."""
        return self.space

    @property
    def elements(self) -> tuple[Observation]:
        """The observations of this output. An observation holds itself only, whereas a lot
        holds several observations."""
        return (self,)

    @property
    def grouped_counts(self) -> np.ndarray:
        """The observed counts in each kept group. They are whole numbers, or floats when the
        observation has errors."""
        counts = self.grouping.sparse @ self.counts
        return counts if self.errors is not None else np.asarray(counts, dtype=np.int64)

    @property
    def grouped_errors(self) -> np.ndarray | None:
        """The 1σ error of each kept group, which is the sum in quadrature of the errors of
        its channels. It is None for a Poisson likelihood."""
        if self.errors is None:
            return None
        return np.sqrt(self.grouping.sparse @ np.square(self.errors))

    def likelihood(self, expected, errors=None) -> dist.Distribution:
        """The distribution of the counts in each group, given the ``expected`` counts. It is
        the factor of the likelihood for this observation. The distribution is Poisson
        without ``errors``, and Gaussian with a standard deviation of ``errors`` otherwise.
        ``errors`` are the `grouped_errors` of the observation, as compiled code receives
        them (`Model.arrays`)."""
        return dist.Poisson(expected) if errors is None else dist.Normal(expected, errors)

    def background(
        self,
        path: str | Path | None = None,
        *,
        name: str | None = None,
    ) -> Observation:
        """Read the background of this observation from the file named in its header.

        The background is returned as a separate observation, with the same response and
        the same groups as this observation. This is the form that `Model.add_background`
        takes.

        As in XSPEC, the background takes the grouping and the quality of its source
        observation. The ``QUALITY`` of the background file is not read. A ``BACKSCAL`` or
        an ``AREASCAL`` of 0 on a channel that the source observation reads is taken as 1,
        with an `OGIPWarning`.

        The files named in the header of the background are not read. The background takes
        the response of its source observation and has no background of its own, so its
        ``RESPFILE``, ``ANCRFILE`` and ``BACKFILE`` are ignored, as in XSPEC. Background
        spectra often lack these keywords. `from_file`, which reads a spectrum for itself,
        warns when they are missing.

        Parameters:
            path: The background file, when the header names none (``background_file``). If
                the file holds a background beside a spectrum (a pha3 file), the background
                it stores is read.
            name: The name of the observation, ``<name>_bkg`` by default.
        """
        path = self.background_file if path is None else path
        if path is None:
            raise ValueError(
                f"{self.name} names no background file (BACKFILE): give the path of one."
            )
        # Its own QUALITY is not read: the grouping holds the channels its source reads.
        read = self.grouping.sparse.sum(axis=0) > 0
        pha = _as_background(_background(path), self.channels.number, read)
        return Observation(
            pha.counts,
            self.channels,
            exposure=pha.exposure,
            grouping=self.grouping,
            backscal=pha.backscal,
            areascal=pha.areascal,
            response=self.response,
            name=f"{self.name}_bkg" if name is None else name,
        )

    def background_scale(self, background: Observation) -> DiagonalNode:
        """The node that scales a model of ``background`` to this observation. It turns the
        counts that the model gives in the region of ``background`` into counts in the
        region of this observation. The factor is the ratio of their BACKSCAL, which is a
        single number when it is the same in every channel. The node goes after the
        response, as in ``model.add(obs, bkg_model, obs.background_scale(bkg))``."""
        ratio = np.nan_to_num(self.backscal / background.backscal, posinf=0.0)
        return _factor_node(f"{background.name}_to_{self.name}", ratio, self.channels)

    def counts_scale(self, background: Observation) -> DiagonalNode:
        """The node that turns the expected counts of ``background`` into expected counts in
        this observation. ``background`` must be grouped like this observation. The factor
        is the ratio of their exposure × AREASCAL × BACKSCAL. It has one value per group, or
        it is a single number when it is the same in every group. A group whose channels
        have different ratios is refused."""
        if background.grouping.key() != self.grouping.key():  # a channel less counts less
            raise ValueError(
                f"{background.name} is not grouped like {self.name}: read it with "
                f"{self.name}.background()."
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
        return _factor_node(f"{background.name}_to_{self.name}", low, self.groups)

    def plot_grouping(self):
        """Show which channels each kept group gathers."""
        import matplotlib.pyplot as plt

        # Drawn from the sparse matrix: a dense one of a calorimeter takes gigabytes.
        plt.spy(self.grouping.sparse, aspect="auto", markersize=1, color="k")
        plt.xlabel("Channels")
        plt.ylabel("Groups")

    def _treescope_figures(self):
        groups = self.groups
        return {
            "counts": lambda: _display.spectrum(
                self.grouped_counts, groups.e_min, groups.e_max, "counts per group", "counts"
            )
        }


def _saturated(observed, errors) -> np.ndarray:
    """The highest log-likelihood that each group can reach, which is obtained when the
    expected counts equal the observed counts. It is the reference of the fit statistic,
    C or χ²."""
    observed = np.asarray(observed, dtype=np.float64)
    if errors is None:
        return xlogy(observed, observed) - observed - gammaln(observed + 1)
    return -np.log(errors) - 0.5 * np.log(2 * np.pi)


def _factor_node(name: str, values: np.ndarray, space: Channels) -> DiagonalNode:
    """Build the node of a factor with one value per channel or group of ``space``. When
    the value is the same everywhere, the node holds a single number, which works on any
    space."""
    values = np.asarray(values, dtype=np.float64)
    if np.all(values == values.flat[0]):
        return DiagonalNode(name, float(values.flat[0]))
    return DiagonalNode(name, values, space=space)


def _ratio(source, source_exposure, background, background_exposure) -> np.ndarray:
    return np.nan_to_num(
        (source.backscal * source_exposure * source.areascal)
        / (background.backscal * background_exposure * background.areascal),
        posinf=0.0,  # a channel the background does not scale: read by no group
    )


def _as_background(path: str, numbers, read: np.ndarray) -> OGIP_PHA:
    """Read the background file ``path`` (as `_background` gives it) for a source spectrum
    that has the channels ``numbers`` and reads the channels ``read``. As in XSPEC, the
    background takes the quality of its source, and a scaling of 0 on a channel that the
    source reads is taken as 1."""
    pha = OGIP_PHA.from_file(path)
    pha.check_channels(numbers)
    for key in ("backscal", "areascal"):
        value = np.broadcast_to(getattr(pha, key), read.shape)
        zero = (value == 0) & read
        if zero.any():
            _tolerate(
                pha.source,
                f"{key.upper()} is 0 on channels its source reads, which scales nothing. It "
                "is taken as 1 there, as XSPEC does.",
            )
            setattr(pha, key, np.where(zero, 1.0, value))
    return pha


def _groups(grouping, good, channels: Channels, band, errors=None):
    """Keep the good channels of each group, and the groups that lie inside ``band``. With
    ``errors``, only the groups whose error is not zero are kept."""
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
    keep = filled & (e_min >= low) & (e_max <= high)
    if errors is not None:  # a group without error holds no measurement
        keep &= grouping @ np.square(errors) > 0
    if not keep.any():
        covered = "no channel"  # a spectrum flagged as a whole
        if filled.any():
            covered = f"[{np.nanmin(e_min):.4g}, {np.nanmax(e_max):.4g}] keV"
        raise ValueError(
            f"No channel falls inside the requested energy band [{low}, {high}] keV. This "
            f"observation covers {covered} after grouping and quality filtering."
        )
    groups = Channels(np.arange(keep.sum()), e_min[keep], e_max[keep], kind="groups")
    return grouping[keep], groups


def load_example_observations(
    source: Literal["NGC7793_ULX4_PN", "NGC7793_ULX4_ALL"],
) -> dict[str, Observation]:
    """Load the example XMM-Newton observations of NGC 7793 ULX-4, between 0.5 and 8 keV.

    Parameters:
        source: ``"NGC7793_ULX4_PN"`` for the PN camera, ``"NGC7793_ULX4_ALL"`` for PN,
            MOS1 and MOS2.
    """
    return {
        camera: Observation.from_file(files["pha"], band=(0.5, 8.0), name=camera)
        for camera, files in example_files(source).items()
    }
