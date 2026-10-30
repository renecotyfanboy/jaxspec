"""Plots of the counts of an observation: the data, the counts of a model, the residuals.

Each function draws into a matplotlib axes (the current one by default) and returns it, so
that they combine into any figure.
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
    """Plot the observed counts of an observation against energy.

    Each group is a point spanning its energies, with the 1σ interval of a Poisson mean
    given its counts, or a step with ``step=True``, clearer for spectra of thousands of
    channels.

    Parameters:
        observation: The observation.
        ax: The axes to draw into, the current ones by default.
        y_type: What the counts become: ``"counts"`` per group, ``"countrate"`` (divided by
            the exposure), ``"countrate_density"`` (and by the width of the group), or
            ``"photon_flux"`` and ``"photon_flux_density"``, divided by the effective area
            too, averaged over the group.
        x_unit: The unit of the x axis, an energy, a wavelength or a frequency.
        step: Draw a step line rather than points.
        min_counts: Merge adjacent groups until each has this many counts.
        grouping: Merge groups by this many. Exclusive with ``min_counts``.
        **kwargs: Passed to matplotlib's ``errorbar``, or to ``stairs`` with
            ``step=True``: ``color``, ``label``, ``alpha``...

    Returns:
        The axes.
    """
    ax = plt.gca() if ax is None else ax
    bins = _display_bins(
        observation, y_type=y_type, x_unit=x_unit, min_counts=min_counts, grouping=grouping
    )
    _draw_counts(ax, bins, observation.grouped_counts, step=step, **kwargs)
    _label(ax, x=bins.x_label(), y=bins.y_label())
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
    """Plot counts from a model on the groups of an observation.

    One spectrum is drawn as a step line. Draws of spectra, such as the posterior
    predictive counts ``result.inference_data.posterior_predictive["observed.<name>"]``,
    are drawn as their mean and the bands holding 1, ..., ``n_sigmas`` σ of them.

    ```python
    expected = model.forward(values)["PN"]  # expected counts per group
    plot_counts(obs)
    plot_model(obs, expected, label="Model")
    ```

    Parameters:
        observation: The observation, whose groups the counts are given for.
        counts: Counts per group, one spectrum or draws of them (leading axes).
        ax: The axes to draw into, the current ones by default.
        y_type: What the counts become, as in
            [`plot_counts`][jaxspec.plot.plot_counts].
        x_unit: The unit of the x axis, an energy, a wavelength or a frequency.
        n_sigmas: The number of bands drawn around draws.
        min_counts: Merge adjacent groups until each has this many observed counts.
        grouping: Merge groups by this many. Exclusive with ``min_counts``.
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
    _label(ax, x=bins.x_label(), y=bins.y_label())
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

    A group with $D$ observed counts, for which the model predicts a mean $\mu$ and a
    variance $\sigma^2$, shows $(D - \mu) / \sigma$ (``kind="sigma"``) or $D / \mu$
    (``kind="ratio"``). For one spectrum of expected counts $M$, $\mu = \sigma^2 = M$. For
    draws, $\mu$ and $\sigma^2$ are their mean and variance: posterior predictive counts
    hold the Poisson noise, and draws of expected counts, which are not whole numbers, get
    it added. Where every predicted draw is 0, $\sigma^2$ is that of a single 1 among
    them, so that counts observed there still show. The error bars are the 1σ interval
    of the observed counts, transformed alike.

    Parameters:
        observation: The observation.
        counts: The counts of the model per group, one spectrum of expected counts or
            draws of spectra (leading axes).
        ax: The axes to draw into, the current ones by default.
        kind: ``"sigma"`` or ``"ratio"``.
        x_unit: The unit of the x axis, an energy, a wavelength or a frequency.
        step: Draw a step line rather than points.
        min_counts: Merge adjacent groups until each has this many observed counts.
        grouping: Merge groups by this many. Exclusive with ``min_counts``.
        **kwargs: Passed to matplotlib's ``errorbar``, or to ``stairs`` with ``step=True``.

    Returns:
        The axes.
    """
    ax = plt.gca() if ax is None else ax
    bins = _display_bins(
        observation, y_type="counts", x_unit=x_unit, min_counts=min_counts, grouping=grouping
    )
    _draw_residuals(ax, bins, observation.grouped_counts, counts, kind=kind, step=step, **kwargs)
    _label(ax, x=bins.x_label(), y=_RESIDUAL_LABELS[kind])
    return ax
