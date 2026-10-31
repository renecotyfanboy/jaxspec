"""The plots of counts, models and residuals (``jaxspec.plot``), on toy observations whose
drawn values are known, and ``plot_ppc`` on the quick fits."""

import arviz as az
import jax
import matplotlib.pyplot as plt
import numpy as np
import numpyro.distributions as dist
import pytest
import scipy.sparse

from matplotlib.container import ErrorbarContainer
from matplotlib.patches import StepPatch

from jaxspec.forward import ARF, RMF, Channels, EnergyGrid, Model, Observation, fakeit
from jaxspec.model.additive import Powerlaw
from jaxspec.plot import plot_counts, plot_model, plot_ppc, plot_residuals
from jaxspec.plot._draw import _poisson_interval
from jaxspec.result import FitResult

EXPOSURE = 1e3
EDGES = np.array([1.0, 2.0, 3.0, 5.0, 8.0])
COUNTS = np.array([10, 0, 40, 7])


def toy(counts=COUNTS, edges=EDGES, quality=None, area=None):
    """Four channels one to one with the energy bins, an ARF of ``area`` (100 cm² by default)."""
    n = len(edges) - 1
    grid = EnergyGrid.from_edges(edges)
    channels = Channels(np.arange(n), edges[:-1], edges[1:])
    area = np.full(n, 100.0) if area is None else area
    response = (
        ARF(grid=grid, area=area),
        RMF(grid=grid, channels=channels, redistribution=scipy.sparse.eye_array(n, format="csr")),
    )
    return Observation(
        counts, channels, exposure=EXPOSURE, quality=quality, response=response, name="toy"
    )


def points(ax) -> ErrorbarContainer:
    (container,) = ax.containers
    return container


def steps(ax) -> list[StepPatch]:
    return [p for p in ax.patches if isinstance(p, StepPatch)]


# --- data ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "y_type, denominator",
    [
        ("counts", np.ones(4)),
        ("countrate", np.full(4, EXPOSURE)),
        ("countrate_density", EXPOSURE * np.diff(EDGES)),
        ("photon_flux", EXPOSURE * np.full(4, 100.0)),
        ("photon_flux_density", EXPOSURE * 100.0 * np.diff(EDGES)),
    ],
)
def test_counts_become_the_quantity_of_y_type(y_type, denominator):
    ax = plot_counts(toy(), y_type=y_type)
    line = points(ax).lines[0]

    np.testing.assert_allclose(line.get_ydata(), COUNTS / denominator)
    np.testing.assert_allclose(line.get_xdata(), np.sqrt(EDGES[:-1] * EDGES[1:]))


def test_error_bars_are_the_poisson_interval():
    ax = plot_counts(toy(), y_type="counts")
    lower, upper = _poisson_interval(COUNTS)
    (bars,) = points(ax).lines[2][1:]  # the y error bars, after the x ones
    segments = np.array(bars.get_segments())

    np.testing.assert_allclose(segments[:, 0, 1], lower)
    np.testing.assert_allclose(segments[:, 1, 1], upper)


def test_poisson_interval():
    lower, upper = _poisson_interval(np.array([0, 1, 10_000]))

    np.testing.assert_allclose(lower[:2], [0.0, 0.17275], atol=1e-5)
    np.testing.assert_allclose(upper[:2], [1.84102, 3.29953], atol=1e-5)
    np.testing.assert_allclose([lower[2], upper[2]], [9900, 10101], atol=0.5)


def test_step_draws_the_bins_as_stairs():
    ax = plot_counts(toy(), step=True, y_type="counts")
    (patch,) = steps(ax)

    np.testing.assert_array_equal(patch.get_data().values, COUNTS)
    np.testing.assert_array_equal(patch.get_data().edges, EDGES)


def test_a_gap_between_groups_is_left_empty():
    """A bad channel between two groups is not bridged by the stairs."""
    ax = plot_counts(toy(quality=np.array([0, 1, 0, 0])), step=True, y_type="counts")
    (patch,) = steps(ax)

    np.testing.assert_array_equal(patch.get_data().edges, [1.0, 2.0, 3.0, 5.0, 8.0])
    np.testing.assert_array_equal(patch.get_data().values, [10, np.nan, 40, 7])


@pytest.mark.parametrize(
    "kwargs, merged",
    [({"min_counts": 20}, [57]), ({"min_counts": 5}, [10, 40, 7]), ({"grouping": 2}, [10, 47])],
)
def test_groups_merged_for_display(kwargs, merged):
    """``min_counts`` merges until the threshold, a short tail joining the bin before."""
    ax = plot_counts(toy(), y_type="counts", **kwargs)

    np.testing.assert_allclose(points(ax).lines[0].get_ydata(), merged)


@pytest.mark.parametrize("decreasing", [False, True])
@pytest.mark.parametrize("kwargs", [{"grouping": 2}, {"min_counts": 45}])
def test_merged_bins_stop_at_a_gap(kwargs, decreasing):
    """Groups merge on each side of a bad channel, never across it: the gap stays empty
    and the density integrates to the counts, whatever the order of the channels."""
    counts, low, high = COUNTS, EDGES[:-1], EDGES[1:]
    if decreasing:  # as gratings list their channels
        counts, low, high = counts[::-1], low[::-1], high[::-1]
    # The second channel listed is bad: pairs of groups from the first one would straddle it.
    quality = np.array([0, 1, 0, 0])
    channels = Channels(np.arange(4), low.copy(), high.copy())
    obs = Observation(counts.copy(), channels, exposure=EXPOSURE, quality=quality)
    (patch,) = steps(plot_counts(obs, step=True, **kwargs))
    values, edges, _ = patch.get_data()

    gap, total = ([3.0, 5.0], 17) if decreasing else ([2.0, 3.0], 57)
    np.testing.assert_array_equal(edges, sorted({1.0, *gap, 8.0}))
    assert np.isnan(values[1])
    np.testing.assert_allclose(np.nansum(values * np.diff(edges)) * EXPOSURE, total)


def test_merged_density_divides_by_the_merged_width():
    ax = plot_counts(toy(), y_type="countrate_density", grouping=2)

    np.testing.assert_allclose(
        points(ax).lines[0].get_ydata(), np.array([10, 47]) / (EXPOSURE * np.array([2.0, 5.0]))
    )


def test_merged_photon_flux_averages_the_area():
    area = np.array([100.0, 200.0, 100.0, 100.0])
    ax = plot_counts(toy(area=area), y_type="photon_flux", grouping=2)

    # The mean area over [1, 3] keV, weighted by width, is 150 cm².
    np.testing.assert_allclose(points(ax).lines[0].get_ydata()[0], 10 / (EXPOSURE * 150.0))


def test_min_counts_and_grouping_are_exclusive():
    with pytest.raises(ValueError, match="mutually exclusive"):
        plot_counts(toy(), min_counts=5, grouping=2)


def test_wavelengths_run_upwards_and_keep_the_counts():
    """On a wavelength axis the bins are reversed, and a density integrates to the counts."""
    ax = plot_counts(toy(), x_unit="angstrom", step=True)
    (patch,) = steps(ax)
    values, edges, _ = patch.get_data()

    assert np.all(np.diff(edges) > 0)
    np.testing.assert_allclose(np.sum(values * np.diff(edges)) * EXPOSURE, COUNTS.sum())
    assert "Wavelength" in ax.get_xlabel()


def test_unknown_y_type_and_x_unit_raise():
    with pytest.raises(ValueError, match="Unknown y_type"):
        plot_counts(toy(), y_type="flux")
    with pytest.raises(ValueError, match="physical type"):
        plot_counts(toy(), x_unit="attoGauss")


def test_photon_flux_needs_a_response():
    obs = Observation(COUNTS, Channels(np.arange(4), EDGES[:-1], EDGES[1:]), exposure=EXPOSURE)

    with pytest.raises(ValueError, match="no response"):
        plot_counts(obs, y_type="photon_flux")
    plot_counts(obs)


# --- model -------------------------------------------------------------------------


def test_one_spectrum_is_a_line():
    expected = np.array([12.0, 1.0, 35.0, 8.0])
    ax = plot_model(toy(), expected, y_type="counts", label="Model")
    (patch,) = steps(ax)

    np.testing.assert_allclose(patch.get_data().values, expected)
    assert patch.get_label() == "Model"


@pytest.mark.parametrize("n_sigmas", [1, 3])
def test_draws_are_a_mean_and_bands(n_sigmas):
    rng = np.random.default_rng(0)
    draws = rng.poisson([12.0, 1.0, 35.0, 8.0], size=(2, 500, 4))
    ax = plot_model(toy(), draws, y_type="counts", n_sigmas=n_sigmas, label="Model")
    line, *bands = steps(ax)

    np.testing.assert_allclose(line.get_data().values, draws.reshape(-1, 4).mean(axis=0))
    assert len(bands) == n_sigmas
    labels = ax.get_legend_handles_labels()[1]
    assert labels == ["Model"]


def test_counts_of_the_wrong_length_raise():
    with pytest.raises(ValueError, match="for the 4 groups"):
        plot_model(toy(), np.ones(5))


# --- residuals -----------------------------------------------------------------------


def residual_values(ax):
    return points(ax).lines[0].get_ydata()


def test_residuals_of_expected_counts():
    expected = np.array([12.0, 1.0, 35.0, 8.0])
    ax = plot_residuals(toy(), expected)

    np.testing.assert_allclose(residual_values(ax), (COUNTS - expected) / np.sqrt(expected))


def test_residuals_of_predicted_counts_take_their_spread():
    """Whole-number draws carry the Poisson noise: their variance is the predictive one."""
    rng = np.random.default_rng(1)
    draws = rng.poisson([12.0, 1.0, 35.0, 8.0], size=(4000, 4))
    ax = plot_residuals(toy(), draws)

    np.testing.assert_allclose(
        residual_values(ax), (COUNTS - draws.mean(axis=0)) / draws.std(axis=0)
    )


def test_residuals_where_every_predicted_draw_is_zero():
    """Counts observed where the draws never reach are drawn, at a lower bound: the variance
    of one draw of 1 among them."""
    rng = np.random.default_rng(0)
    draws = rng.poisson([12.0, 1e-6, 35.0, 8.0], size=(4000, 4))
    assert np.all(draws[:, 1] == 0)
    ax = plot_residuals(toy(counts=np.array([10, 1, 40, 7])), draws)

    np.testing.assert_allclose(residual_values(ax)[1], np.sqrt(len(draws)))


def test_residuals_of_expected_draws_add_the_poisson_variance():
    rng = np.random.default_rng(2)
    draws = rng.normal([12.0, 1.5, 35.0, 8.0], 0.1, size=(4000, 4))
    ax = plot_residuals(toy(), draws)
    mean, variance = draws.mean(axis=0), draws.var(axis=0)

    np.testing.assert_allclose(residual_values(ax), (COUNTS - mean) / np.sqrt(variance + mean))


def test_ratio_residuals():
    expected = np.array([12.0, 1.0, 35.0, 8.0])
    ax = plot_residuals(toy(), expected, kind="ratio")

    np.testing.assert_allclose(residual_values(ax), COUNTS / expected)
    assert ax.get_ylabel() == "Data / model"


def test_unknown_kind_of_residuals_raises():
    with pytest.raises(ValueError, match="kind of residuals"):
        plot_residuals(toy(), np.ones(4), kind="chi")


# --- axes --------------------------------------------------------------------------


def test_labels_of_shared_axes_show_on_the_outer_panels_only():
    fig, axes = plt.subplots(2, 2, sharex=True, sharey="row")
    for ax in axes.flat:
        plot_counts(toy(), ax=ax)

    assert [ax.xaxis.label.get_visible() for ax in axes.flat] == [False, False, True, True]
    assert [ax.yaxis.label.get_visible() for ax in axes.flat] == [True, False, True, False]


def test_labels_already_set_are_kept():
    fig, ax = plt.subplots()
    ax.set_ylabel("Mine")
    plot_counts(toy(), ax=ax)

    assert ax.get_ylabel() == "Mine"
    assert ax.get_xlabel() == r"Energy [$\mathrm{keV}$]"


# --- plot_ppc ------------------------------------------------------------------------


def legend_texts(figure):
    return [text.get_text() for text in figure.axes[0].get_legend().get_texts()]


def test_ppc_figure(quick_result):
    fig = plot_ppc(quick_result)

    assert len(fig.axes) == 2
    assert legend_texts(fig) == ["Observed", "Model"]
    assert fig.axes[0].get_title() == "PN"


def test_ppc_into_given_axes(quick_result):
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True)

    assert plot_ppc(quick_result, ax=(top, bottom), residuals="ratio") is fig
    assert top.get_legend() is None  # left to the caller
    assert bottom.get_ylabel() == "Data / model"
    assert top.get_xlabel() == ""


def test_ppc_into_one_axes_draws_no_residuals(quick_result):
    fig, ax = plt.subplots()
    plot_ppc(quick_result, ax=ax)

    assert fig.axes == [ax]
    assert ax.xaxis.label.get_visible()


def test_ppc_needs_the_observation_among_several(quick_joint_result):
    with pytest.raises(ValueError, match="several observations"):
        plot_ppc(quick_joint_result)
    with pytest.raises(ValueError, match="No observation 'EPIC'"):
        plot_ppc(quick_joint_result, "EPIC")

    obs = quick_joint_result.observations["MOS1"]
    assert plot_ppc(quick_joint_result, obs).axes[0].get_title() == "MOS1"


def test_ppc_components_by_name(quick_result):
    fig = plot_ppc(
        quick_result,
        components={"src.powerlaw_1": "Continuum", "src.blackbodyrad_1": "Continuum"},
    )

    assert legend_texts(fig) == ["Observed", "Model", "Continuum"]


def test_ppc_components_by_list(quick_result):
    fig = plot_ppc(quick_result, components=["src", "src.powerlaw_1"])

    assert legend_texts(fig) == ["Observed", "Model", "src", "src.powerlaw_1"]


def test_ppc_component_summed_as_asked(quick_result):
    """A curve asked twice under one label, or by overlapping names, is counted once."""
    from jaxspec.plot import _predictive

    parts, _ = _predictive._curves(
        quick_result.model, "PN", {"src": "all", "src.powerlaw_1": "all"}
    )

    assert len(parts["all"]) == 2


def test_ppc_unknown_component_names_the_closest(quick_result):
    with pytest.raises(ValueError, match="Did you mean 'src.powerlaw_1'"):
        plot_ppc(quick_result, components=["src.powerlaw1"])


def test_ppc_of_every_observation_draws_the_names_that_reach_it(quick_bkg_result):
    """The source reaches the three cameras, not the background spectrum; a name that
    reaches no observation still raises."""
    from jaxspec.plot import _predictive

    figures = _predictive._plot_all(quick_bkg_result, components={"src.powerlaw_1": "PL"})

    assert [fig.axes[0].get_title() for fig in figures] == list(quick_bkg_result.observations)
    assert ["PL" in legend_texts(fig) for fig in figures] == [True, True, True, False]
    with pytest.raises(ValueError, match="reaches any observation. Did you mean 'src.powerlaw_1'"):
        _predictive._plot_all(quick_bkg_result, components=["src.powerlaw1"])


def test_ppc_overlays_are_compiled_once_per_observation(quick_joint_result, monkeypatch):
    """Each figure of an observation reuses one compiled evaluation of its components."""
    result = FitResult(quick_joint_result.model.copy(), quick_joint_result.inference_data)
    calls = []
    forward = result.model.forward
    monkeypatch.setattr(
        result.model, "forward", lambda *a, **k: calls.append(1) or forward(*a, **k)
    )

    plot_ppc(result, "PN", components=True)
    traced = len(calls)
    plot_ppc(result, "PN", components=True)
    assert traced > 0 and len(calls) == traced
    plot_ppc(result, "MOS1", components=True)
    assert len(calls) == 2 * traced


def test_ppc_overlays_of_an_observation_leave_the_others_out(observations):
    """With one source per observation, the components of one observation cost about a
    third of those of the three."""
    from jaxspec.model.spectral import _BATCH
    from jaxspec.plot import _predictive

    model = Model()
    posterior = {}
    for obs in observations:
        priors = {"alpha": dist.Uniform(0, 5), "norm": dist.LogUniform(1e-5, 1e-2)}
        model.add(obs, Powerlaw(**priors).named(f"src_{obs.name}"))
        posterior |= {f"src_{obs.name}.powerlaw_1.{k}": np.full((1, 8), 1e-3) for k in priors}
    result = FitResult(model, az.from_dict(posterior=posterior))
    values = {k: v.reshape(-1) for k, v in posterior.items()}

    def flops(fn):
        return fn.lower(values, model.arrays).compile().cost_analysis()["flops"]

    def everything(values, arrays):
        def one(v):
            return model.forward(v, arrays, components=True)

        return jax.lax.map(one, values, batch_size=_BATCH)

    _predictive._expected_counts(result, "PN")
    one_observation = next(
        f for key, f in model._compiled.items() if key[:2] == ("expected_counts", "PN")
    )
    assert flops(one_observation) < 0.5 * flops(jax.jit(everything))


def test_ppc_background_is_what_is_named_so(quick_bkg_result):
    """The sources named as the background are drawn summed, and left out of the
    components."""
    assert "Background" not in legend_texts(plot_ppc(quick_bkg_result, "PN"))
    legend = legend_texts(plot_ppc(quick_bkg_result, "PN", components=True, background="bkg"))
    assert "Background" in legend and "powerlaw_1 (bkg)" not in legend
    assert "powerlaw_1 (src)" in legend


def test_ppc_photon_flux_without_response_falls_back(observations):
    pn = observations[0]
    bare = Observation(pn.counts, pn.channels, exposure=pn.exposure_time, name="bare")
    source = Powerlaw(alpha=dist.Uniform(1, 3), norm=dist.LogUniform(1e-5, 1e-3)).named("src")
    model = Model().add(bare, source, instrument=pn.response)  # no response of its own
    draws = model.prior_samples(num_samples=4)
    predictive = fakeit(model, draws)["bare"]
    inference_data = az.from_dict(
        posterior={k: v[None] for k, v in draws.items()},
        posterior_predictive={"observed.bare": predictive[None]},
    )
    fig = plot_ppc(FitResult(model, inference_data), "bare", y_type="photon_flux_density")

    assert fig.axes[0].get_ylabel().startswith("Count rate")


@pytest.mark.parametrize(
    "kwargs, match",
    [({"scale": "log"}, "Unknown scale"), ({"residuals": "chi"}, "Unknown residuals")],
)
def test_ppc_rejects_unknown_options(quick_result, kwargs, match):
    with pytest.raises(ValueError, match=match):
        plot_ppc(quick_result, **kwargs)


def test_parts_follow_the_contributions_of_forward(observations):
    """The labels ``plot_ppc`` selects by are those of ``forward(components=True)``, a
    background model in the source region included."""
    import numpyro.distributions as dist

    from conftest import background_of, source_model

    from jaxspec.forward import Model
    from jaxspec.model import Powerlaw
    from jaxspec.plot._predictive import _parts

    pn = observations[0]
    bkg = background_of(pn)
    particles = Powerlaw(alpha=2.0, norm=dist.LogUniform(1e-8, 1e-3)).named("particles")
    model = Model().add(pn, source_model()).add(bkg, particles)
    model.add(pn, particles, pn.background_scale(bkg))

    names, components = _parts(model, "PN")
    assert set(names) == {
        "src",
        "src.powerlaw_1",
        "src.blackbodyrad_1",
        "particles",
        "particles.powerlaw_1",
    }
    assert set().union(*names.values()) == set(model.forward(components=True)["PN"])
    assert set(components) == {"powerlaw_1 (src)", "blackbodyrad_1 (src)", "powerlaw_1 (particles)"}
    assert names["particles"] == ["PN/particles/powerlaw_1"]
