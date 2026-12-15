"""The groups of an observation, as the plots display them.

The groups are placed on an energy, wavelength or frequency axis. They can be merged for
display with ``min_counts`` or ``grouping``, but never across a gap. The counts are
converted to the quantity of ``y_type``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import astropy.units as u
import numpy as np

from ..graph.space import redistribute

if TYPE_CHECKING:
    from ..forward.observation import Observation

YType = Literal["counts", "countrate", "countrate_density", "photon_flux", "photon_flux_density"]

# The quantity of each y_type: its name, and the unit of counts divided by the exposure,
# the area and the bin width it needs.
_Y_TYPES = {
    "counts": ("Counts", u.ct),
    "countrate": ("Count rate", u.ct / u.s),
    "countrate_density": ("Count rate", u.ct / u.s),
    "photon_flux": ("Photon flux", u.ph / u.cm**2 / u.s),
    "photon_flux_density": ("Photon flux", u.ph / u.cm**2 / u.s),
}
_X_LABELS = {"length": "Wavelength", "energy": "Energy", "frequency": "Frequency"}


def _validate_x_unit(x_unit: u.Unit) -> str:
    """Return the axis label of ``x_unit``, which must be a length, an energy or a frequency.

    The physical type is checked explicitly, because the spectral equivalencies also convert
    other types, such as wavenumbers.
    """
    label = next((lbl for pt, lbl in _X_LABELS.items() if x_unit.physical_type == pt), None)
    if label is None:
        raise ValueError(
            f"Unsupported physical type {str(x_unit.physical_type)!r} for x_unit {x_unit}. "
            f"It must be homogeneous to a length, an energy or a frequency."
        )
    return label


def _y_label(y_type: str, x_unit: u.Unit) -> str:
    """The axis label of the quantity of ``y_type``. A density is given per ``x_unit``."""
    name, unit = _Y_TYPES[y_type]
    if y_type == "counts":
        return name
    if y_type.endswith("_density"):
        unit = unit / x_unit
    return f"{name} [{unit:latex_inline}]"


def _starts(counts, breaks, min_counts, grouping):
    """The first group of each displayed bin, or ``None`` when the groups are not merged.

    ``min_counts`` merges adjacent groups until each bin has at least this number of counts.
    At the end of a run, a last bin with fewer counts joins the bin before it. ``grouping``
    merges the groups by this number. A bin never spans one of ``breaks``, which are the
    groups that start a new run (after a gap).
    """
    if min_counts is not None and grouping is not None:
        raise ValueError("min_counts and grouping are mutually exclusive")
    if min_counts is None and grouping is None:
        return None
    runs = np.split(np.arange(len(counts)), breaks)
    if grouping is not None:
        return np.concatenate([run[::grouping] for run in runs])
    starts = []
    for run in runs:
        first, total = len(starts), min_counts
        for i in run:
            if total >= min_counts:
                starts.append(i)
                total = 0
            total += counts[i]
        if total < min_counts and len(starts) > first + 1:
            starts.pop()
    return np.array(starts)


def _group_area(observation: Observation) -> np.ndarray:
    """The effective area averaged over the energies of each group, in cm², without the
    redistribution. When there is no ARF, the area is the sum of each column of the RMF."""
    response = observation.response
    if response is None:
        raise ValueError(
            f"{observation.name or 'This observation'} has no response, so no effective "
            "area: use a y_type in counts."
        )
    grid, groups = response.grid, observation.groups
    if response.arf is not None:
        area = response.arf.area
    else:
        area = np.asarray(response.rmf.redistribution.sum(axis=0)).ravel()
    inside = redistribute(
        area * (grid.e_high - grid.e_low), grid.e_low, grid.e_high, groups.e_min, groups.e_max
    )
    return np.asarray(inside) / (groups.e_max - groups.e_min)


def _group_areascal(observation: Observation) -> np.ndarray:
    """AREASCAL averaged over the channels of each group. The expected counts include the
    exposure × AREASCAL, and so does the rate that XSPEC plots."""
    grouping = observation.grouping.sparse  # one row per group: a 1 per channel
    return (grouping @ observation.areascal) / grouping.sum(axis=1)


@dataclass(frozen=True)
class _Bins:
    """The groups of an observation as they are displayed: merged, and sorted by increasing
    ``x_unit``."""

    #: The number of groups of the observation.
    size: int
    low: np.ndarray
    high: np.ndarray
    #: The displayed quantity is the counts divided by it.
    denominator: np.ndarray
    #: The first group of each displayed bin, when groups are merged.
    starts: np.ndarray | None
    #: The displayed bins in increasing ``x_unit``.
    order: np.ndarray
    x_unit: u.Unit
    x_label: str
    y_label: str

    def counts(self, counts) -> np.ndarray:
        """Counts per group (last axis) summed over each displayed bin."""
        counts = np.asarray(counts, dtype=np.float64)
        if counts.shape[-1:] != (self.size,):
            raise ValueError(
                f"Counts of shape {counts.shape} for the {self.size} groups of the observation."
            )
        if self.starts is not None:
            counts = np.add.reduceat(counts, self.starts, axis=-1)
        return counts[..., self.order]

    def errors(self, errors) -> np.ndarray | None:
        """The errors of the counts in each displayed bin, computed from the errors per group.
        The errors of merged groups are added in quadrature. None gives None (counts with a
        Poisson likelihood)."""
        return None if errors is None else np.sqrt(self.counts(np.square(errors)))

    def gapped(self, values, baseline):
        """Return ``(values, edges, baseline)`` for stairs. A gap between two bins becomes a
        bin of NaN, which is drawn empty. The baseline is kept finite, because a NaN
        baseline spoils the limits of the axis."""
        edges = np.append(self.low, self.high[-1])
        gaps = np.flatnonzero(~np.isclose(self.low[1:], self.high[:-1], rtol=1e-6, atol=0)) + 1
        edges = np.insert(edges, gaps, self.high[gaps - 1])
        values = np.insert(values, gaps, np.nan, axis=-1)
        if baseline is not None:
            baseline = np.insert(baseline, gaps, baseline[gaps - 1], axis=-1)
        return values, edges, baseline


def _display_bins(
    observation: Observation,
    *,
    y_type: YType,
    x_unit: str | u.Unit,
    min_counts: int | None,
    grouping: int | None,
) -> _Bins:
    if y_type not in _Y_TYPES:
        raise ValueError(f"Unknown y_type: {y_type!r}. Must be one of {list(_Y_TYPES)}.")
    x_unit = u.Unit(x_unit)
    x_label = f"{_validate_x_unit(x_unit)} [{x_unit:latex_inline}]"
    y_label = _y_label(y_type, x_unit)
    groups = observation.groups
    bounds = [(e * u.keV).to_value(x_unit, u.spectral()) for e in (groups.e_min, groups.e_max)]
    low, high = np.minimum(*bounds), np.maximum(*bounds)
    width, energy_width = high - low, groups.e_max - groups.e_min
    photons = y_type.startswith("photon")
    area = _group_area(observation) if photons else None
    areascal = _group_areascal(observation)

    # A group that touches neither side of the one before it follows a gap (bad channels);
    # gratings list their groups in decreasing energy.
    touch = np.isclose(low[1:], high[:-1], rtol=1e-6, atol=0)
    touch |= np.isclose(high[1:], low[:-1], rtol=1e-6, atol=0)
    starts = _starts(observation.grouped_counts, np.flatnonzero(~touch) + 1, min_counts, grouping)
    if starts is not None:
        low, high = np.minimum.reduceat(low, starts), np.maximum.reduceat(high, starts)
        width = np.add.reduceat(width, starts)
        weight = np.add.reduceat(energy_width, starts)
        areascal = np.add.reduceat(areascal * energy_width, starts) / weight
        if photons:
            area = np.add.reduceat(area * energy_width, starts) / weight

    order = np.argsort(low, kind="stable")
    low, high, width = low[order], high[order], width[order]

    denominator = np.ones_like(low)
    if y_type != "counts":
        denominator = denominator * observation.exposure_time * areascal[order]
    if photons:
        denominator = denominator * area[order]
    if y_type.endswith("_density"):
        denominator = denominator * width
    return _Bins(len(groups), low, high, denominator, starts, order, x_unit, x_label, y_label)
