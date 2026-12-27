"""Plots of the counts of an observation: the data, the counts of a model, and the residuals.

Each function draws into matplotlib axes (the current axes by default) and returns them,
so that the functions can be combined in any figure.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import astropy.units as u
import matplotlib.pyplot as plt

from numpy.typing import ArrayLike

from ._bins import YType, _display_bins
from ._draw import _RESIDUAL_LABELS, _draw_counts, _draw_model, _draw_residuals, _label

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ..forward.observation import Observation


def plot_counts(
    observation: Observation,
    *,
    ax: Axes | None = None,
    y_type: YType = "countrate_density",
    x_unit: str | u.Unit = "keV",
    step: bool = False,
    min_counts: int | None = None,
    grouping: int | None = None,
    **kwargs: Any,
) -> Axes:
    r"""Plot the observed counts of an observation against energy.

    Each group is drawn as a point that spans its energies. The error bar is the $1\sigma$
    interval of a Poisson mean given the counts of the group, or $\pm$ the errors of the group
    for an observation with errors. With ``step=True``, the groups are drawn as a step line,
    which is clearer for spectra of thousands of channels.

    Parameters:
        observation: The observation.
        ax: The axes to draw into, the current ones by default.
        y_type: The quantity to plot: ``"counts"`` per group, ``"countrate"`` (the counts
            divided by the exposure), ``"countrate_density"`` (also divided by the width of
            the group), or ``"photon_flux"`` and ``"photon_flux_density"``, which are these
            two rates divided by the effective area averaged over the group.
        x_unit: The unit of the x axis, which is an energy, a wavelength or a frequency.
        step: Draw a step line instead of points.
        min_counts: Merge adjacent groups until each bin has at least this number of counts.
        grouping: Merge the groups by this number. Exclusive with ``min_counts``.
        **kwargs: Passed to matplotlib's ``errorbar``, or to ``stairs`` with
            ``step=True``: ``color``, ``label``, ``alpha``...

    Returns:
        The axes.
    """
    ax = plt.gca() if ax is None else ax
    bins = _display_bins(
        observation, y_type=y_type, x_unit=x_unit, min_counts=min_counts, grouping=grouping
    )
    _draw_counts(
        ax, bins, observation.grouped_counts, errors=observation.grouped_errors, step=step,
        **kwargs,
    )  # fmt: skip
    _label(ax, x=bins.x_label, y=bins.y_label)
    return ax


def plot_model(
    observation: Observation,
    counts: ArrayLike,
    *,
    ax: Axes | None = None,
    y_type: YType = "countrate_density",
    x_unit: str | u.Unit = "keV",
    n_sigmas: int = 1,
    min_counts: int | None = None,
    grouping: int | None = None,
    **kwargs: Any,
) -> Axes:
    r"""Plot the counts of a model on the groups of an observation.

    A single spectrum is drawn as a step line. Several draws of spectra, such as the
    posterior predictive counts of the observation (``result.predictive.of(obs)``), are
    drawn as their mean and the bands that contain 1, ..., ``n_sigmas`` $\sigma$ of the draws.
    Every leading axis is read as draws. Give the counts of this observation only, and not
    the counts of its whole lot.

    ```python
    expected = model.forward(values)["PN"]  # expected counts per group
    plot_counts(obs)
    plot_model(obs, expected, label="Model")
    ```

    Parameters:
        observation: The observation. The counts are given for its groups.
        counts: Counts per group, for one spectrum or for several draws (leading axes).
        ax: The axes to draw into, the current ones by default.
        y_type: The quantity to plot, as in
            [`plot_counts`][jaxspec.plot.plot_counts].
        x_unit: The unit of the x axis, which is an energy, a wavelength or a frequency.
        n_sigmas: The number of bands drawn around the draws.
        min_counts: Merge adjacent groups until each bin has at least this number of
            observed counts.
        grouping: Merge the groups by this number. Exclusive with ``min_counts``.
        **kwargs: Passed to matplotlib's ``stairs`` for the line: ``color``, ``label``,
            ``linestyle``...

    Returns:
        The axes.
    """
    ax = plt.gca() if ax is None else ax
    bins = _display_bins(
        observation, y_type=y_type, x_unit=x_unit, min_counts=min_counts, grouping=grouping
    )
    _draw_model(ax, bins, counts, n_sigmas=n_sigmas, **kwargs)
    _label(ax, x=bins.x_label, y=bins.y_label)
    return ax


def plot_residuals(
    observation: Observation,
    counts: ArrayLike,
    *,
    ax: Axes | None = None,
    kind: Literal["sigma", "ratio"] = "sigma",
    x_unit: str | u.Unit = "keV",
    step: bool = False,
    min_counts: int | None = None,
    grouping: int | None = None,
    **kwargs: Any,
) -> Axes:
    r"""Plot the residuals of the observed counts of an observation against a model.

    For a group with $D$ observed counts, the model predicts a mean $\mu$ and a variance
    $\sigma^2$. The plot shows $(D - \mu) / \sigma$ (``kind="sigma"``) or $D / \mu$
    (``kind="ratio"``). For one spectrum of expected counts $M$, $\mu = \sigma^2 = M$. For
    draws, $\mu$ and $\sigma^2$ are the mean and the variance of the draws. Posterior
    predictive counts already contain the Poisson noise. Draws of expected counts, which are
    not whole numbers, do not contain it, so it is added to their variance. Where every
    predicted draw is 0, $\sigma^2$ is the variance of a single 1 among the draws, so that
    the counts observed in this group are still shown. For an observation with errors
    (a Gaussian likelihood), $\mu$ is the mean of the model and $\sigma$ is the error of the
    data, as in XSPEC's ``delchi``. The error bars are the $1\sigma$ interval of the observed
    counts, transformed in the same way.

    Parameters:
        observation: The observation.
        counts: The counts of the model per group: one spectrum of expected counts, or
            several draws of spectra (leading axes).
        ax: The axes to draw into, the current ones by default.
        kind: ``"sigma"`` or ``"ratio"``.
        x_unit: The unit of the x axis, which is an energy, a wavelength or a frequency.
        step: Draw a step line instead of points.
        min_counts: Merge adjacent groups until each bin has at least this number of
            observed counts.
        grouping: Merge the groups by this number. Exclusive with ``min_counts``.
        **kwargs: Passed to matplotlib's ``errorbar``, or to ``stairs`` with ``step=True``.

    Returns:
        The axes.
    """
    ax = plt.gca() if ax is None else ax
    bins = _display_bins(
        observation, y_type="counts", x_unit=x_unit, min_counts=min_counts, grouping=grouping
    )
    _draw_residuals(
        ax, bins, observation.grouped_counts, counts, errors=observation.grouped_errors,
        kind=kind, step=step, **kwargs,
    )  # fmt: skip
    _label(ax, x=bins.x_label, y=_RESIDUAL_LABELS[kind])
    return ax
