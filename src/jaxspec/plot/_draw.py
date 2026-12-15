"""The matplotlib drawing functions of the plots. They define the colours, draw counts and
models on the displayed bins of an observation, draw residuals, and lay out the axes
(labels, ticks, scales, legend, a spectrum above its residuals)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

from astropy.stats import poisson_conf_interval
from matplotlib.axes import Axes
from matplotlib.patches import StepPatch
from matplotlib.ticker import FuncFormatter
from scipy.stats import norm

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from ._bins import _Bins


# --- colours and labels ---------------------------------------------------------------


_LATTE = {
    "sky": "#04a5e5",
    "teal": "#179299",
    "green": "#40a02b",
    "yellow": "#df8e1d",
    "peach": "#fe640b",
    "maroon": "#e64553",
    "red": "#d20f39",
    "pink": "#ea76cb",
    "mauve": "#8839ef",
    "blue": "#1e66f5",
    "sapphire": "#209fb5",
    "overlay2": "#7c7f93",
}

COLOR_CYCLE = [
    _LATTE[color]
    for color in ["sky", "teal", "green", "yellow", "peach", "maroon", "red", "pink", "mauve"][::-1]
]

SPECTRUM_COLOR = _LATTE["blue"]
SPECTRUM_DATA_COLOR = _LATTE["overlay2"]
BACKGROUND_COLOR = _LATTE["sapphire"]

# The opacity of the credible bands, from the widest to the narrowest.
_BAND_ALPHA = (0.15, 0.25)
# How far down the parts of a spectrum take its axes, in decades: each under its own peak,
# and all under the top of the spectrum.
_PART_DECADES, _DECADES = 2, 4

_RESIDUAL_LABELS = {"sigma": r"Residuals [$\sigma$]", "ratio": "Data / model"}
_SCALE_TO_AXES: dict[str, tuple[str, str]] = {
    "linear": ("linear", "linear"),
    "semilogx": ("log", "linear"),
    "semilogy": ("linear", "log"),
    "loglog": ("log", "log"),
}


# --- drawing --------------------------------------------------------------------------


def _poisson_interval(counts) -> tuple[np.ndarray, np.ndarray]:
    """The central 1σ interval of a Poisson mean given observed counts (Garwood, 1936)."""
    return tuple(poisson_conf_interval(counts, interval="frequentist-confidence"))


def _stairs(ax: Axes, bins: _Bins, values, *, autoscale: bool = True, baseline=None, **kwargs):
    """Draw ``values`` per displayed bin as stairs. Without ``autoscale``, the stairs do not
    widen the limits of the axes, and they need a colour."""
    values, edges, baseline = bins.gapped(values, baseline)
    if autoscale:
        return ax.stairs(values, edges, baseline=baseline, **kwargs)
    patch = StepPatch(values, edges, baseline=baseline, **{"fill": False} | kwargs)
    ax.add_artist(patch)
    return patch


def _errorbar(ax: Axes, bins: _Bins, y, lower, upper, **kwargs):
    """Draw points at the geometric centre of the bins. The horizontal bars span the bins, and
    the vertical bars span ``[lower, upper]``."""
    center = np.sqrt(bins.low * bins.high)
    style = {"elinewidth": 0.8}
    if "fmt" not in kwargs:
        style |= {"linestyle": "none", "marker": ".", "markersize": 4}
    return ax.errorbar(
        center,
        y,
        xerr=[center - bins.low, bins.high - center],
        yerr=[y - lower, upper - y],
        **style | kwargs,
    )


def _interval(counts, errors) -> tuple[np.ndarray, np.ndarray]:
    """The 1σ interval of observed counts: the Poisson interval, or ``± errors`` when errors
    are given."""
    return _poisson_interval(counts) if errors is None else (counts - errors, counts + errors)


def _draw_counts(ax: Axes, bins: _Bins, counts, *, errors=None, step: bool, **kwargs):
    counts = bins.counts(counts)
    y = counts / bins.denominator
    if step:
        return _stairs(ax, bins, y, **kwargs)
    lower, upper = _interval(counts, bins.errors(errors))
    return _errorbar(ax, bins, y, lower / bins.denominator, upper / bins.denominator, **kwargs)


def _draw_model(
    ax: Axes,
    bins: _Bins,
    counts,
    *,
    n_sigmas: int,
    autoscale: bool = True,
    label=None,
    center=np.mean,
    **kwargs,
):
    """Draw one spectrum as a line, or several draws as their ``center`` and bands. By default,
    ``center`` is the mean: the mean of predicted counts stays smooth, whereas their median
    would jump between whole numbers. For draws from a wide prior, the median is used
    instead, because the extreme draws do not drive it."""
    y = bins.counts(counts) / bins.denominator
    if y.ndim == 1:
        return _stairs(ax, bins, y, autoscale=autoscale, label=label, **kwargs)

    draws = y.reshape(-1, y.shape[-1])
    line = _stairs(ax, bins, center(draws, axis=0), autoscale=autoscale, **kwargs)
    color = line.get_edgecolor()
    # A single band takes the darker alpha, which the legend shows.
    alphas = np.linspace(*_BAND_ALPHA, n_sigmas) if n_sigmas > 1 else _BAND_ALPHA[1:]
    sigmas = np.arange(n_sigmas, 0, -1)
    lowers, uppers = np.split(
        np.percentile(draws, 100 * norm.cdf(np.r_[-sigmas, sigmas]), axis=0), 2
    )
    for lower, upper, alpha in zip(lowers, uppers, alphas):
        _stairs(
            ax, bins, upper, baseline=lower, fill=True, color=color, alpha=alpha,
            linewidth=0, autoscale=autoscale,
        )  # fmt: skip
    if label is not None:
        # A band drawn around its line, for the legend only.
        ax.fill_between(
            [], [], facecolor=(*color[:3], _BAND_ALPHA[1]), edgecolor=color, label=label,
            linewidth=line.get_linewidth(), linestyle=line.get_linestyle(),
        )  # fmt: skip
    return line


def _widen(ax: Axes, line) -> None:
    """Widen the limits of ``ax`` downwards to show ``line``. ``line`` is a part of the
    spectrum that ``ax`` holds, drawn without autoscale. The limits go down to a hundredth
    of the peak of this part, and no lower than four decades under the top of the spectrum.
    As a result, a faint part is shown. A part that vanishes, such as the wings of a line,
    does not flatten the spectrum. A part that is too faint to be shown leaves the axes as
    they are."""
    values = line.get_data().values
    floor = max(np.nanmax(values) / 10**_PART_DECADES, ax.dataLim.y1 / 10**_DECADES)
    shown = values[values >= floor]
    if floor > 0 and shown.size:
        ax.update_datalim([(ax.dataLim.x0, shown.min())], updatex=False)
        ax.autoscale_view(scalex=False)


def _draw_residuals(
    ax: Axes, bins: _Bins, observed, counts, *, errors=None, kind: str, step: bool, **kwargs
):
    if kind not in _RESIDUAL_LABELS:
        raise ValueError(f"Unknown residuals: {kind!r}. Must be one of {list(_RESIDUAL_LABELS)}.")
    counts = np.asarray(counts, dtype=np.float64)
    observed, model, errors = bins.counts(observed), bins.counts(counts), bins.errors(errors)
    mean = model if model.ndim == 1 else model.reshape(-1, model.shape[-1]).mean(axis=0)
    if errors is not None:  # the errors of the data, as XSPEC's delchi
        variance = np.square(errors)
    elif model.ndim == 1:
        variance = model
    else:
        draws = model.reshape(-1, model.shape[-1])
        # Counts drawn from the model (whole numbers) carry the Poisson noise, down to the
        # variance of one draw of 1 among them where they are all 0; expected counts do not,
        # and get it added.
        variance = draws.var(axis=0)
        whole = np.all(counts == np.round(counts))
        variance = np.maximum(variance, 1 / len(draws)) if whole else variance + mean

    if kind == "sigma":
        shift, scale, reference = mean, np.sqrt(variance), 0.0
    else:
        shift, scale, reference = 0.0, mean, 1.0
    scale = np.where(scale > 0, scale, np.nan)
    residuals = (observed - shift) / scale

    ax.axhline(reference, color="black", linewidth=0.8, zorder=1.5)
    if step:
        return _stairs(ax, bins, residuals, **kwargs)
    lower, upper = _interval(observed, errors)
    return _errorbar(
        ax, bins, residuals, (lower - shift) / scale, (upper - shift) / scale, **kwargs
    )


# --- axes -----------------------------------------------------------------------------


def _label(ax: Axes, *, x: str | None = None, y: str | None = None):
    """Label the axes that have no label yet. A label is shown only if the tick labels are
    shown, which is not the case inside a grid of shared axes."""
    if y is not None and not ax.get_ylabel():
        ax.set_ylabel(y, visible=any(t.get_visible() for t in ax.get_yticklabels()))
    if x is not None and not ax.get_xlabel():
        ax.set_xlabel(x, visible=any(t.get_visible() for t in ax.get_xticklabels()))


def _plain_log_ticks(axis):
    """Label a logarithmic axis with plain numbers, at 1, 2 and 5 times the powers of 10."""

    def label(minor):
        def formatter(x, _):
            if x <= 0:
                return ""
            mantissa = round(x / 10 ** np.floor(np.log10(x)))
            return f"{x:g}" if not minor or mantissa in (2, 5) else ""

        return FuncFormatter(formatter)

    axis.set_major_formatter(label(minor=False))
    axis.set_minor_formatter(label(minor=True))


def _panels(ax) -> tuple[Figure, Axes, Axes | None, bool]:
    """Return ``(figure, spectrum axes, residual axes or None, whether the figure is new)``."""
    if ax is None:
        fig, (top, bottom) = plt.subplots(
            2, 1, sharex=True, figsize=(6.4, 5.6), height_ratios=[3, 1], layout="constrained"
        )
        fig.get_layout_engine().set(h_pad=0, hspace=0)
        return fig, top, bottom, True
    if isinstance(ax, Axes):
        return ax.figure, ax, None, False
    top, bottom = ax
    return top.figure, top, bottom, False


def _scale(axes: list, scale: str, bins) -> None:
    """Set the scales of a spectrum and of the panels under it, and set the limits of the x
    axis to the range of its bins."""
    xscale, yscale = _SCALE_TO_AXES[scale]
    axes[0].set_yscale(yscale)
    for ax in axes:
        ax.set_xscale(xscale)
        if xscale == "log" and bins.x_unit.physical_type != "frequency":
            _plain_log_ticks(ax.xaxis)
        ax.set_xlim(bins.low.min(), bins.high.max())


def _legend(ax: Axes):
    """Draw the legend of ``ax``, with the data first."""
    handles, labels = ax.get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda i: labels[i] != "Observed")
    ax.legend([handles[i] for i in order], [labels[i] for i in order])
