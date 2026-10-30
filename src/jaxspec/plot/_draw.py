"""What the plots draw with matplotlib: their colours, counts and models on the displayed
bins of an observation, residuals, and the layout of the axes (labels, ticks, scales,
legend, a spectrum above its residuals)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.axes import Axes
from matplotlib.patches import StepPatch
from matplotlib.ticker import FuncFormatter
from scipy.stats import gamma, norm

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
    lower = np.where(counts > 0, gamma.ppf(norm.cdf(-1), counts), 0.0)
    return lower, gamma.ppf(norm.cdf(1), counts + 1)


def _stairs(ax: Axes, bins: _Bins, values, *, autoscale: bool = True, baseline=None, **kwargs):
    """``values`` per displayed bin as stairs. Without ``autoscale``, the stairs do not
    widen the limits of the axes (and need a color)."""
    values, edges, baseline = bins.gapped(values, baseline)
    if autoscale:
        return ax.stairs(values, edges, baseline=baseline, **kwargs)
    patch = StepPatch(values, edges, baseline=baseline, **{"fill": False} | kwargs)
    ax.add_artist(patch)
    return patch


def _errorbar(ax: Axes, bins: _Bins, y, lower, upper, **kwargs):
    """Points at the geometric centre of the bins, spanning them, with ``[lower, upper]``."""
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


def _draw_counts(ax: Axes, bins: _Bins, counts, *, step: bool, **kwargs):
    counts = bins.counts(counts)
    y = counts / bins.denominator
    if step:
        return _stairs(ax, bins, y, **kwargs)
    lower, upper = _poisson_interval(counts)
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
    """One spectrum as a line, or draws as their ``center`` and bands. The mean of
    predicted counts stays smooth where their median would jump between whole numbers;
    draws from a wide prior take the median, which their extremes do not drive."""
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


def _is_whole(x) -> bool:
    return bool(np.all(x == np.round(x)))


def _draw_residuals(ax: Axes, bins: _Bins, observed, counts, *, kind: str, step: bool, **kwargs):
    if kind not in ("sigma", "ratio"):
        raise ValueError(f"Unknown kind of residuals: {kind!r}. Must be 'sigma' or 'ratio'.")
    counts = np.asarray(counts, dtype=np.float64)
    observed, model = bins.counts(observed), bins.counts(counts)
    if model.ndim == 1:
        mean, variance = model, model
    else:
        draws = model.reshape(-1, model.shape[-1])
        # Counts drawn from the model (whole numbers) carry the Poisson noise, down to the
        # variance of one draw of 1 among them where they are all 0; expected counts do not,
        # and get it added.
        mean, variance = draws.mean(axis=0), draws.var(axis=0)
        variance = np.maximum(variance, 1 / len(draws)) if _is_whole(counts) else variance + mean

    if kind == "sigma":
        shift, scale, reference = mean, np.sqrt(variance), 0.0
    else:
        shift, scale, reference = 0.0, mean, 1.0
    scale = np.where(scale > 0, scale, np.nan)
    residuals = (observed - shift) / scale

    ax.axhline(reference, color="black", linewidth=0.8, zorder=1.5)
    if step:
        return _stairs(ax, bins, residuals, **kwargs)
    lower, upper = _poisson_interval(observed)
    return _errorbar(
        ax, bins, residuals, (lower - shift) / scale, (upper - shift) / scale, **kwargs
    )


# --- axes -----------------------------------------------------------------------------


def _label(ax: Axes, *, x: str | None = None, y: str | None = None):
    """Label the axes that have no label yet. A label only shows if the tick labels do: not
    inside a grid of shared axes."""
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
    """``(figure, spectrum axes, residual axes or None, whether the figure is new)``."""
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
    """Set the scales of a spectrum and the panels under it, and frame its bins."""
    xscale, yscale = _SCALE_TO_AXES[scale]
    axes[0].set_yscale(yscale)
    for ax in axes:
        ax.set_xscale(xscale)
        if xscale == "log" and bins.x_unit.physical_type != "frequency":
            _plain_log_ticks(ax.xaxis)
        ax.set_xlim(bins.low.min(), bins.high.max())


def _legend(ax: Axes):
    """The legend of ``ax``, the data first."""
    handles, labels = ax.get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda i: labels[i] != "Observed")
    ax.legend([handles[i] for i in order], [labels[i] for i in order])
