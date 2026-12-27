"""The predictive plots. The first plot compares the posterior predictive of a fit with the
data of an observation, and shows the parts of the model that reach this observation.
The second plot shows the prior predictive coverage of a model.

``jaxspec.result`` imports this module, so ``FitResult`` is imported for type checking only.
"""

from __future__ import annotations

import itertools

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal

import astropy.units as u
import jax
import numpy as np

from ..forward.observation import Observation
from ..graph.param import did_you_mean
from ..graph.walk import paths
from ._bins import YType, _display_bins
from ._draw import (
    _RESIDUAL_LABELS,
    _SCALE_TO_AXES,
    BACKGROUND_COLOR,
    COLOR_CYCLE,
    SPECTRUM_COLOR,
    SPECTRUM_DATA_COLOR,
    _draw_counts,
    _draw_model,
    _draw_residuals,
    _label,
    _legend,
    _panels,
    _scale,
    _stairs,
    _widen,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..forward.model import Model
    from ..result import FitResult


# --- what reaches an observation ------------------------------------------------------


def _observations(model: Model) -> list[Observation]:
    """The observations of the model, alone or in a lot. The observations of a lot may share a
    name."""
    return [obs for output in model.observations.values() for obs in output.elements]


def _parts(model: Model, observation: Observation) -> tuple[dict, dict]:
    """List the parts that the curves of ``observation`` (alone or in a lot) can be made of.

    Returns ``(by_name, default_curves)``. ``by_name`` gives the parts of each name that can
    be used to ask for a curve. ``default_curves`` gives one default curve per source of a
    contribution, keyed by its legend label. A part is the label of a contribution, as in
    ``model.forward(components=True)``. A part is asked for by the name of its source. A
    part that comes from a component of a spectral model (``<model>.<component>``) can also
    be asked for by the name of the model.
    """
    by_name: dict[str, list] = {}
    default_curves: dict[str, list] = {}
    output = model.observations[model._place(observation)[0]]  # its lot, if in one
    contributions = paths(model.graph).items()
    reaching = {label: path[0] for label, path in contributions if path[-1] is output}
    models = {source.frame or source.name for source in reaching.values()}
    for label, source in reaching.items():
        model_name = source.frame or source.name  # a component's spectral model
        component = source.name.removeprefix(f"{model_name}.") if source.frame else ""
        for key in dict.fromkeys((model_name, source.name)):
            by_name.setdefault(key, []).append(label)
        if component and len(models) > 1:
            component = f"{component} ({model_name})"
        default_curves.setdefault(component or source.name, []).append(label)
    return by_name, default_curves


def _curves(model: Model, observation, components, background=None) -> tuple[dict, list]:
    """Return the curves of ``observation`` to draw, as ``{legend label: parts}``, and the
    parts of its background. The parts of a curve are summed."""
    by_name, default_curves = _parts(model, observation)

    def parts_of(key):
        if key not in by_name:
            raise _unknown(key, by_name, repr(observation.name))
        return by_name[key]

    backdrop = list(dict.fromkeys(part for key in _labels(background) for part in parts_of(key)))
    if components is True:
        return {k: v for k, v in default_curves.items() if not set(v) <= set(backdrop)}, backdrop
    curves = {}
    for key, label in _labels(components).items():
        parts = curves.setdefault(label, [])
        parts += [part for part in parts_of(key) if part not in parts]
    return curves, backdrop


def _labels(components) -> dict[str, str]:
    """Return ``components`` as ``{name: legend label}``. ``components`` is a name, a list of
    names, or a mapping."""
    if not components:
        return {}
    if isinstance(components, str):
        components = [components]
    return (
        dict(components) if isinstance(components, Mapping) else dict(zip(components, components))
    )


def _unknown(key: str, names, where: str) -> ValueError:
    hint = did_you_mean(key, names)
    return ValueError(f"Nothing called {key!r} reaches {where}.{hint} Available: {sorted(names)}.")


# --- posterior predictive -------------------------------------------------------------


def _observation(result: FitResult, observation) -> Observation:
    """The observation to draw: the given observation (alone or in a lot), or the only
    observation of the model when none is given."""
    if observation is not None:
        return observation
    observations = _observations(result.model)
    if len(observations) != 1:
        raise ValueError(
            f"The model has several observations {[obs.name for obs in observations]}: "
            "pass observation=..."
        )
    return observations[0]


def plot_ppc(
    result: FitResult,
    observation: Observation | None = None,
    *,
    ax: Axes | tuple[Axes, Axes] | None = None,
    components: bool | Sequence[str] | Mapping[str, str] = False,
    background: str | Sequence[str] | None = None,
    residuals: Literal["sigma", "ratio"] = "sigma",
    y_type: YType = "countrate_density",
    x_unit: str | u.Unit = "keV",
    scale: Literal["linear", "semilogx", "semilogy", "loglog"] = "loglog",
    n_sigmas: int = 1,
    step: bool = False,
    min_counts: int | None = None,
    grouping: int | None = None,
) -> Figure:
    r"""Plot the posterior predictive counts of an observation against its data.

    The model curve is the mean of the posterior predictive counts, which are the counts
    that the fitted model predicts with the noise of its likelihood. The bands around it
    contain 1, ..., ``n_sigmas`` $\sigma$ of these counts. The components and the background
    show the posterior of their expected counts, without the noise. The axes go down far enough
    to show each of them down to a hundredth of its peak, but no lower than four decades
    under the top of the model. As a result, a part that vanishes, such as the wings of a
    line, does not flatten the spectrum. The panel under the spectrum shows the residuals of
    the data against the posterior predictive counts (see
    [`plot_residuals`][jaxspec.plot.plot_residuals]).

    ```python
    plot_ppc(result, obs, components={"src.diskbb_1": "Cool disk", "src.diskbb_2": "Hot disk"})
    ```

    Parameters:
        result: The result of a fit.
        observation: The observation, alone or in a lot (``lot[i]``). It is optional when
            the model has only one observation.
        ax: The axes to draw into: a pair ``(spectrum, residuals)``, or single axes for the
            spectrum only. By default, a new figure is created with both panels. When the
            plot is drawn into given axes, the curves are labelled, but you have to draw the
            legend yourself (``ax.legend()``).
        components: The parts of the model to draw separately. ``True`` draws every source
            of a contribution (each additive component of a spectral model). Otherwise, give
            the names of the parts to draw, as a list or as a mapping from the names to
            their legend labels. A name is the name of a source (a spectral model or any
            other source), or ``"<model>.<component>"`` for an additive component of a
            spectral model. The parts that are given the same label are summed.
        background: The names of the sources that make the background. These sources are
            drawn as their sum, and they are left out of ``components=True``.
        residuals: ``"sigma"`` or ``"ratio"`` (data over model).
        y_type: The quantity to plot, as in [`plot_counts`][jaxspec.plot.plot_counts].
        x_unit: The unit of the x axis, which is an energy, a wavelength or a frequency.
        scale: The scales of the axes: ``"linear"``, ``"semilogx"``, ``"semilogy"`` or
            ``"loglog"``.
        n_sigmas: The number of bands.
        step: Draw the data and the residuals as step lines instead of points, which is
            clearer for spectra of thousands of channels.
        min_counts: Merge adjacent groups until each bin has at least this number of
            observed counts.
        grouping: Merge the groups by this number. Exclusive with ``min_counts``.

    Returns:
        The figure.
    """
    obs = _observation(result, observation)
    name = obs.name
    bins = _display_bins(
        obs, y_type=y_type, x_unit=x_unit, min_counts=min_counts, grouping=grouping
    )
    if scale not in _SCALE_TO_AXES:
        raise ValueError(f"Unknown scale: {scale!r}. Must be one of {list(_SCALE_TO_AXES)}.")
    if residuals not in _RESIDUAL_LABELS:
        raise ValueError(
            f"Unknown residuals: {residuals!r}. Must be one of {list(_RESIDUAL_LABELS)}."
        )
    curves, backgrounds = _curves(result.model, obs, components, background)
    expected = result.expected.of(obs, components=True) if curves or backgrounds else {}

    fig, top, bottom, new = _panels(ax)
    predictive = result.predictive.of(obs)
    # Thin lines for the many channels drawn as steps.
    width, model_width = ({"linewidth": 0.6}, {"linewidth": 0.9}) if step else ({}, {})

    _draw_model(
        top, bins, predictive, n_sigmas=n_sigmas, color=SPECTRUM_COLOR, label="Model",
        **model_width,
    )  # fmt: skip
    overlays = [
        (label, parts, color, "-.")
        for (label, parts), color in zip(curves.items(), itertools.cycle(COLOR_CYCLE))
    ]
    if backgrounds:
        overlays.append(("Background", backgrounds, BACKGROUND_COLOR, ":"))
    for label, parts, color, linestyle in overlays:
        counts = sum(expected[part] for part in parts)
        line = _draw_model(
            top, bins, counts, n_sigmas=n_sigmas, autoscale=False, label=label, color=color,
            linestyle=linestyle, **model_width,
        )  # fmt: skip
        _widen(top, line)
    # A step line of many channels goes under the model; points go over it.
    errors = obs.grouped_errors
    _draw_counts(
        top, bins, obs.grouped_counts, errors=errors, step=step, color=SPECTRUM_DATA_COLOR,
        label="Observed", zorder=0.9 if step else 2.1, **width,
    )  # fmt: skip
    _label(top, y=bins.y_label)

    axes = [top]
    if bottom is None:
        _label(top, x=bins.x_label)
    else:
        _draw_residuals(
            bottom, bins, obs.grouped_counts, predictive, errors=errors, kind=residuals,
            step=step, color=SPECTRUM_DATA_COLOR, **width,
        )  # fmt: skip
        _label(bottom, x=bins.x_label, y=_RESIDUAL_LABELS[residuals])
        top.tick_params(labelbottom=False)
        axes.append(bottom)
    _scale(axes, scale, bins)

    if new:
        _legend(top)
        top.set_title(name)
        fig.align_ylabels()
    return fig


def _plot_all(
    result: FitResult, *, components=False, background=None, y_type="countrate_density", **options
) -> list[Figure]:
    """Run ``plot_ppc`` for every observation, including the observations of the lots. Each
    figure draws the components and the background that reach its observation. An error is
    raised only for a name that reaches no observation."""
    observations = _observations(result.model)
    reach = {obs: _parts(result.model, obs)[0] for obs in observations}
    known = set().union(*reach.values())

    def where(names) -> dict:
        """For each observation, the ``names`` that reach it."""
        if names is True or not names:
            return dict.fromkeys(observations, names)
        given = _labels(names)
        for key in given:
            if key not in known:
                raise _unknown(key, known, "any observation")
        return {o: {k: v for k, v in given.items() if k in keys} for o, keys in reach.items()}

    components, background = where(components), where(background)
    photons = y_type.startswith("photon")
    with result.expected.kept():  # every output computed once for all the observations
        return [
            plot_ppc(
                result,
                obs,
                components=components[obs],
                background=background[obs],
                # Without response (a background fitted with the source), no photon flux.
                y_type="countrate_density" if photons and obs.response is None else y_type,
                **options,
            )
            for obs in observations
        ]


# --- prior predictive -----------------------------------------------------------------


def prior_predictive_coverage(
    model: Model,
    key: jax.Array | None = None,
    num_samples: int = 1000,
    min_counts: int | None = None,
    grouping: int | None = None,
) -> list[Figure]:
    """Plot the counts drawn from the prior against the data, for each observation (including
    the observations of the lots).

    The lower panel gives the rank of the data among the draws. A rank near 50 % means that
    the prior covers the data. A rank near 0 or 100 % means that the prior misses the data.

    Parameters:
        model: The forward model, with a prior or a fixed value for every parameter.
        key: The random key of the draws.
        num_samples: The number of draws.
        min_counts: Merge adjacent bins until each bin has at least this number of observed
            counts.
        grouping: Merge this number of consecutive bins. Exclusive with ``min_counts``.

    Returns:
        One figure per observation.
    """
    from numpyro.infer import Predictive

    # The bins first: a wrong min_counts or grouping fails before the draws, the long part.
    observations = _observations(model)
    displayed = [
        _display_bins(
            obs, y_type="countrate_density", x_unit="keV", min_counts=min_counts, grouping=grouping
        )
        for obs in observations
    ]
    key = jax.random.key(0) if key is None else key
    draws = Predictive(model.numpyro_model, num_samples=num_samples)(
        key, model.arrays, observed=False
    )

    figures = []
    for observation, bins in zip(observations, displayed):
        fig, top, bottom, _ = _panels(None)
        output, index = model._place(observation)
        counts = np.asarray(draws[f"observed.{output}"])[(slice(None), *index)]
        _draw_model(
            top, bins, counts, n_sigmas=3, center=np.median, color=SPECTRUM_COLOR,
            label="Prior predictive",
        )  # fmt: skip
        _draw_counts(
            top, bins, observation.grouped_counts, errors=observation.grouped_errors,
            step=False, color=SPECTRUM_DATA_COLOR, label="Observed", zorder=2.1,
        )  # fmt: skip

        observed, predicted = bins.counts(observation.grouped_counts), bins.counts(counts)
        rank = (predicted < observed).mean(axis=0) + 0.5 * (predicted == observed).mean(axis=0)
        _stairs(bottom, bins, 100 * rank, color=SPECTRUM_COLOR)
        bottom.axhline(50, color="black", linestyle="--", linewidth=0.8)
        bottom.set_ylim(0, 100)

        _label(top, y=bins.y_label)
        _label(bottom, x=bins.x_label, y="Rank [%]")
        _scale([top, bottom], "loglog", bins)
        top.set_title(f"Prior predictive coverage of {observation.name}")
        _legend(top)
        fig.align_ylabels()
        figures.append(fig)
    return figures
