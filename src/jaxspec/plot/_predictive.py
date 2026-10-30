"""The predictive plots: the posterior predictive of a fit against the data of an
observation, with the parts of the model that reach it, and the prior predictive coverage
of a model.

``jaxspec.result`` imports this module, so ``FitResult`` is imported for type checking only.
"""

from __future__ import annotations

import difflib
import itertools

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal

import astropy.units as u
import jax
import numpy as np

from ..forward.evaluate import paths_into
from ..forward.observation import Observation
from ..model.abc import _BATCH, SpectralModel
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
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..forward.model import Model
    from ..result import FitResult


# --- what reaches an observation ------------------------------------------------------


def _chains(model: Model, obs: Observation) -> dict[str, list]:
    """The nodes each contribution into ``obs`` comes from, by the label it has in
    ``model.forward(components=True)``: the background observations it goes through, then
    its source, a spectral model or counts."""
    chains = {}
    for label, (source, *_) in paths_into(model.graph, obs):
        if isinstance(source, Observation):
            for sub, chain in _chains(model, source).items():
                chains[f"{label}/{sub}"] = [source, *chain]
        else:
            chains[label] = [source]
    return chains


def _parts(model: Model, name: str) -> tuple[dict, dict, list]:
    """What the curves of ``name`` can be made of.

    Returns ``(names, components, background)``: the names a curve can be asked by, each
    with its parts; the additive components of the spectral models reaching ``name``
    directly, by their default label; and the parts of its backgrounds. A part is
    ``(contribution label, branch)``, the branch ``None`` for counts.
    """
    names: dict[str, list] = {}
    components: dict[str, list] = {}
    background = []
    chains = _chains(model, model.observations[name])
    direct = {model.name(c[0]) for c in chains.values() if isinstance(c[0], SpectralModel)}
    for label, chain in chains.items():
        source = chain[-1]
        spectral = isinstance(source, SpectralModel)
        additives = dict(source._iter_branches()) if spectral else {None: None}
        parts = [(label, branch) for branch in additives]
        for node in chain:
            names.setdefault(model.name(node), []).extend(parts)
        if spectral:
            for part in parts:
                additive = additives[part[1]]
                for key in {f"{model.name(source)}.{additive}", f"{model.name(source)}.{part[1]}"}:
                    names.setdefault(key, []).append(part)
                if isinstance(chain[0], SpectralModel):
                    shown = f"{additive} ({model.name(source)})" if len(direct) > 1 else additive
                    components.setdefault(shown, []).append(part)
        if not isinstance(chain[0], SpectralModel):
            background += parts
    # An observation of a background alone has no background to show apart.
    return names, components, background if direct else []


def _curves(model: Model, name: str, components) -> dict[str, list]:
    """The components of ``name`` to draw, ``{legend label: parts}``, parts summed."""
    if not components:
        return {}
    names, defaults, _ = _parts(model, name)
    if components is True:
        return defaults
    curves = {}
    for key, label in _labels(components).items():
        if key not in names:
            raise _unknown(key, names, repr(name))
        parts = curves.setdefault(label, [])
        parts += [part for part in names[key] if part not in parts]
    return curves


def _labels(components) -> dict[str, str]:
    """``components`` as ``{name: legend label}``: a name, names, or a mapping."""
    if isinstance(components, str):
        components = [components]
    return (
        dict(components) if isinstance(components, Mapping) else dict(zip(components, components))
    )


def _unknown(key: str, names, where: str) -> ValueError:
    close = difflib.get_close_matches(key, names, n=1)
    hint = f" Did you mean {close[0]!r}?" if close else ""
    return ValueError(f"Nothing called {key!r} reaches {where}.{hint} Available: {sorted(names)}.")


def _expected_counts(result: FitResult, name: str) -> dict:
    """The expected counts in ``name`` of each of its contributions, for every posterior
    draw: ``{label: {branch: (draws, groups)}}``, or ``(draws, groups)`` for counts."""
    model = result.model
    free = set(model.parameters.free)  # forward takes the fixed rows and computes the links
    values = {k: v for k, v in result._draws(links=False).items() if k in free}

    # Compiled once per observation; the others are left out of it.
    def expected_counts(values, arrays):
        def one(v):
            return model.forward(v, arrays, components=True)[name]

        return jax.lax.map(one, values, batch_size=_BATCH)

    return jax.tree.map(np.asarray, model._jit(expected_counts, key=name)(values, model.arrays))


def _sum_parts(expected: dict, parts: list) -> np.ndarray:
    return sum(
        expected[label] if branch is None else expected[label][branch] for label, branch in parts
    )


# --- posterior predictive -------------------------------------------------------------


def _observation_name(result: FitResult, observation) -> str:
    names = list(result.observations)
    if isinstance(observation, Observation):
        return result.model.name(observation)
    if observation is None:
        if len(names) != 1:
            raise ValueError(f"The model has several observations {names}: pass observation=...")
        return names[0]
    if observation not in result.observations:
        raise ValueError(f"No observation {observation!r} in the model: use one of {names}.")
    return observation


def plot_ppc(
    result: FitResult,
    observation: str | Observation | None = None,
    *,
    ax: Axes | tuple[Axes, Axes] | None = None,
    components: bool | Sequence[str] | Mapping[str, str] = False,
    background: bool = True,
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

    The model is the mean of the posterior predictive counts, the counts the fitted model
    predicts with their Poisson noise, and the bands that hold 1, ..., ``n_sigmas`` σ of
    them. The components and the background show the posterior of their expected counts,
    without the noise, and do not change the limits of the axes. Under the spectrum, the
    residuals of the data against the posterior predictive counts (see
    [`plot_residuals`][jaxspec.plot.plot_residuals]).

    ```python
    plot_ppc(result, "PN", components={"src.diskbb_1": "Cool disk", "src.diskbb_2": "Hot disk"})
    ```

    Parameters:
        result: The result of a fit.
        observation: The name of the observation, optional when there is only one.
        ax: The axes to draw into: a pair ``(spectrum, residuals)``, or one axes for the
            spectrum alone. By default, a new figure with both. Drawn into given axes,
            the curves are labelled but the legend is left to you (``ax.legend()``).
        components: The parts of the model drawn apart: ``True`` for every additive
            component of the spectral models, or the names of what to draw, as a list or
            as a mapping to their legend labels. A name is that of a source (a spectral
            model or a background), or ``"<model>.<component>"`` for an additive component
            of a spectral model. Parts given the same label are summed.
        background: Draw the backgrounds, summed.
        residuals: ``"sigma"`` or ``"ratio"`` (data over model).
        y_type: What the counts become, as in [`plot_counts`][jaxspec.plot.plot_counts].
            An observation without response (a background fitted with the source) falls
            back to ``"countrate_density"``.
        x_unit: The unit of the x axis, an energy, a wavelength or a frequency.
        scale: The scales of the axes: ``"linear"``, ``"semilogx"``, ``"semilogy"`` or
            ``"loglog"``.
        n_sigmas: The number of bands.
        step: Draw the data and the residuals as step lines rather than points, clearer for
            spectra of thousands of channels.
        min_counts: Merge adjacent groups until each has this many observed counts.
        grouping: Merge groups by this many. Exclusive with ``min_counts``.

    Returns:
        The figure.
    """
    name = _observation_name(result, observation)
    obs = result.observations[name]
    if obs.response is None and y_type.startswith("photon"):
        y_type = "countrate_density"
    bins = _display_bins(
        obs, y_type=y_type, x_unit=x_unit, min_counts=min_counts, grouping=grouping
    )
    if scale not in _SCALE_TO_AXES:
        raise ValueError(f"Unknown scale: {scale!r}. Must be one of {list(_SCALE_TO_AXES)}.")
    if residuals not in _RESIDUAL_LABELS:
        raise ValueError(f"Unknown residuals: {residuals!r}. Must be 'sigma' or 'ratio'.")
    curves = _curves(result.model, name, components)
    backgrounds = _parts(result.model, name)[2] if background else []
    expected = _expected_counts(result, name) if curves or backgrounds else {}

    fig, top, bottom, new = _panels(ax)
    predictive = np.asarray(result.inference_data.posterior_predictive[f"observed.{name}"])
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
        _draw_model(
            top, bins, _sum_parts(expected, parts), n_sigmas=n_sigmas, autoscale=False,
            label=label, color=color, linestyle=linestyle, **model_width,
        )  # fmt: skip
    # A step line of many channels goes under the model; points go over it.
    _draw_counts(
        top, bins, obs.grouped_counts, step=step, color=SPECTRUM_DATA_COLOR, label="Observed",
        zorder=0.9 if step else 2.1, **width,
    )  # fmt: skip
    _label(top, y=bins.y_label())

    axes = [top]
    if bottom is None:
        _label(top, x=bins.x_label())
    else:
        _draw_residuals(
            bottom, bins, obs.grouped_counts, predictive, kind=residuals, step=step,
            color=SPECTRUM_DATA_COLOR, **width,
        )  # fmt: skip
        _label(bottom, x=bins.x_label(), y=_RESIDUAL_LABELS[residuals])
        top.tick_params(labelbottom=False)
        axes.append(bottom)
    _scale(axes, scale, bins)

    if new:
        _legend(top)
        top.set_title(name)
        fig.align_ylabels()
    return fig


def _plot_all(result: FitResult, *, components, **options) -> list[Figure]:
    """``plot_ppc`` of every observation, each drawing the components that reach it: only a
    name that reaches no observation raises."""
    selected = dict.fromkeys(result.observations, components)
    if components is not True and components:
        labels = _labels(components)
        reach = {name: _parts(result.model, name)[0] for name in result.observations}
        known = set().union(*reach.values())
        for key in labels:
            if key not in known:
                raise _unknown(key, known, "any observation")
        selected = {
            n: {k: v for k, v in labels.items() if k in names} for n, names in reach.items()
        }
    return [plot_ppc(result, name, components=selected[name], **options) for name in selected]


# --- prior predictive -----------------------------------------------------------------


def prior_predictive_coverage(
    model: Model,
    key: jax.Array | None = None,
    num_samples: int = 1000,
    min_counts: int | None = None,
    grouping: int | None = None,
) -> list[Figure]:
    """Show, for each observation, the counts drawn from the prior against the data.

    The lower panel gives the rank of the data among the draws: near 50 % the prior
    covers the data, near 0 or 100 % it misses it.

    Parameters:
        model: The forward model, with a prior or a fixed value for every parameter.
        key: The random key of the draws.
        num_samples: The number of draws.
        min_counts: Merge adjacent bins until each has this many observed counts.
        grouping: Merge this many consecutive bins. Exclusive with ``min_counts``.

    Returns:
        One figure per observation.
    """
    from numpyro.infer import Predictive

    displayed = {
        name: _display_bins(
            obs, y_type="countrate_density", x_unit="keV", min_counts=min_counts, grouping=grouping
        )
        for name, obs in model.observations.items()
    }
    key = jax.random.key(0) if key is None else key
    draws = Predictive(model.numpyro_model, num_samples=num_samples)(
        key, model.arrays, observed=False
    )

    figures = []
    for name, observation in model.observations.items():
        fig, top, bottom, _ = _panels(None)
        bins = displayed[name]
        counts = np.asarray(draws[f"observed.{name}"])
        _draw_model(
            top, bins, counts, n_sigmas=3, center=np.median, color=SPECTRUM_COLOR,
            label="Prior predictive",
        )  # fmt: skip
        _draw_counts(
            top, bins, observation.grouped_counts, step=False, color=SPECTRUM_DATA_COLOR,
            label="Observed", zorder=2.1,
        )  # fmt: skip

        observed, predicted = bins.counts(observation.grouped_counts), bins.counts(counts)
        rank = (predicted < observed).mean(axis=0) + 0.5 * (predicted == observed).mean(axis=0)
        _stairs(bottom, bins, 100 * rank, color=SPECTRUM_COLOR)
        bottom.axhline(50, color="black", linestyle="--", linewidth=0.8)
        bottom.set_ylim(0, 100)

        _label(top, y=bins.y_label())
        _label(bottom, x=bins.x_label(), y="Rank [%]")
        _scale([top, bottom], "loglog", bins)
        top.set_title(f"Prior predictive coverage of {name}")
        _legend(top)
        fig.align_ylabels()
        figures.append(fig)
    return figures
