"""Structural smoke test over the whole public ``FitResult`` surface.

Why this exists: the suites that fit for real (``test_inference.py`` +
``test_results.py``) are slow, and without tiny fits a change could pass
``pytest -m "not slow"`` and still break every fit. These tests run tiny fits once per
session and then assert on the *structure* of everything ``FitResult`` exposes: key
sets, shapes, dimension names, column names. They assert nothing about float values
beyond identities, so they stay stable across samplers and platforms while still failing
loudly on a refactor that drops a variable, renames a site, or changes an array's shape.
"""

import astropy.units as u
import numpy as np
import numpyro.distributions as dist
import pytest

from conftest import _quick_fit, source_model
from helpers import legend_texts

from jaxspec.forward import Model
from jaxspec.model.additive import Powerlaw
from jaxspec.result._readers import Expected

# (chain, draw) of the quick fixtures — see conftest._quick_fit.
CHAIN_DRAW = (1, 20)
OBSERVATIONS = {"PN", "MOS1", "MOS2"}

SOURCE_PARAMS = {
    "src.blackbodyrad_1.kT",
    "src.blackbodyrad_1.norm",
    "src.powerlaw_1.alpha",
    "src.powerlaw_1.norm",
    "src.tbabs_1.nh",
}


def test_parameter_names(quick_joint_result):
    """Only free parameters — no deterministic / observed sites."""
    assert set(quick_joint_result.model.parameter_names) == SOURCE_PARAMS


def test_input_parameters_keys_and_shapes(quick_joint_result):
    """One entry per parameter: no observation axis."""
    params = quick_joint_result.input_parameters

    assert set(params) == SOURCE_PARAMS
    for name, value in params.items():
        assert np.shape(value) == CHAIN_DRAW, name


def test_to_chain_columns(quick_joint_result):
    """Column set is the public contract for corner plots and the LaTeX table."""
    columns = set(quick_joint_result.to_chain("smoke").samples.columns)

    # chainconsumer adds its own weight column.
    assert columns == SOURCE_PARAMS | {"weight"}


def test_statistic_of_each_observation(quick_joint_result):
    """One value per draw for each observation, read by pointing at it; their sum."""
    result = quick_joint_result
    statistic = result.statistic

    assert set(statistic.arrays) == set(OBSERVATIONS)
    assert {statistic.of(obs).shape for obs in result.observations.values()} == {CHAIN_DRAW}
    total = sum(statistic.of(obs) for obs in result.observations.values())
    np.testing.assert_allclose(statistic.total(), total, rtol=1e-12)


def test_the_statistic_of_an_observation_with_errors_is_its_chi2(quick_gaussian_result):
    """χ² for the observation with errors, C for the counts of PN: the total sums them."""
    result = quick_gaussian_result
    obs = result.observations["MOS1_gauss"]
    expected = result.expected.of(obs)
    chi2 = (((obs.grouped_counts - expected) / obs.grouped_errors) ** 2).sum(-1)

    np.testing.assert_allclose(result.statistic.of(obs), chi2, rtol=1e-8)
    total = result.statistic.of(result.observations["PN"]) + chi2
    np.testing.assert_allclose(result.statistic.total(), total, rtol=1e-8)


def test_an_observation_with_errors_predicts_noisy_floats(quick_gaussian_result):
    result = quick_gaussian_result
    obs = result.observations["MOS1_gauss"]
    predictive = result.predictive.of(obs)

    assert predictive.shape == (*CHAIN_DRAW, len(obs.groups))
    assert not np.all(predictive == np.round(predictive))
    np.testing.assert_array_equal(result.observed.of(obs), obs.grouped_counts)


def test_plot_ppc_of_an_observation_with_errors(quick_gaussian_result):
    assert len(quick_gaussian_result.plot_ppc()) == 2


def test_log_likelihood_of_each_group(quick_joint_result):
    """One term per group of each observation, and their sum."""
    result = quick_joint_result
    log_likelihood = result.log_likelihood
    pn = result.observations["PN"]

    assert set(log_likelihood.arrays) == set(OBSERVATIONS)
    assert log_likelihood.of(pn).shape == (*CHAIN_DRAW, len(pn.groups))
    assert np.all(np.isfinite(log_likelihood.total()))


# Chainconsumer summary statistics need more than this smoke fixture's 20 broad-prior
# draws: test_results.py renders on hand-written draws; ``test_to_chain_columns`` covers its
# input.


@pytest.mark.parametrize("scale", ["linear", "semilogx", "semilogy", "loglog"])
def test_plot_ppc_scales(quick_result, scale):
    figures = quick_result.plot_ppc(scale=scale)

    assert len(figures) == 1


@pytest.mark.parametrize(
    "y_type", ["counts", "countrate", "countrate_density", "photon_flux", "photon_flux_density"]
)
def test_plot_ppc_y_types(quick_result, y_type):
    assert len(quick_result.plot_ppc(y_type=y_type)) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"components": True},
        {"background": "src.powerlaw_1"},
        {"residuals": "ratio"},
        {"step": True},
        {"min_counts": 10},
        {"grouping": 10},
        {"n_sigmas": 2},
        {"x_unit": "angstrom"},
        {"x_unit": "Hz"},
        {"x_unit": "nm"},
    ],
    ids=[
        "components", "background", "ratio", "step", "min_counts", "grouping", "n_sigmas",
        "angstrom", "Hz", "nm",
    ],
)  # fmt: skip
def test_plot_ppc_options(quick_result, kwargs):
    """Every documented ``plot_ppc`` option remains wired."""
    assert len(quick_result.plot_ppc(**kwargs)) == 1


def test_plot_ppc_joint_returns_one_figure_per_observation(quick_joint_result):
    assert len(quick_joint_result.plot_ppc()) == len(OBSERVATIONS)


def test_plot_ppc_component_labels_of_a_single_source(quick_result):
    """With one spectral model, a component is labelled by its additive component."""
    (figure,) = quick_result.plot_ppc(components=True)

    assert set(legend_texts(figure)) == {"Observed", "Model", "powerlaw_1", "blackbodyrad_1"}


def record_contributions(monkeypatch) -> list:
    """The observations whose expected counts are evaluated, in call order."""
    calls = []
    original = Expected.of

    def spy(self, target, components=False):
        calls.append(target.name)
        return original(self, target, components=components)

    monkeypatch.setattr(Expected, "of", spy)
    return calls


def test_plot_ppc_draws_the_contributions_once(quick_bkg_result, monkeypatch):
    """Once per figure with overlays, so that its components and background share a pass."""
    calls = record_contributions(monkeypatch)
    quick_bkg_result.plot_ppc(components=True, background="bkg")

    assert sorted(calls) == ["MOS1", "MOS2", "PN", "PN_bkg"]


def test_plot_ppc_draws_only_the_figures_with_an_overlay(quick_bkg_result, monkeypatch):
    """Without components, only the figures the background reaches evaluate the model."""
    calls = record_contributions(monkeypatch)
    quick_bkg_result.plot_ppc(background="bkg")

    assert calls == ["PN", "PN_bkg"]


def test_expected_counts_of_each_path(quick_bkg_result):
    """One entry per contribution into the observation, with leading axes of draws."""
    result = quick_bkg_result
    pn = result.observations["PN"]
    expected = result.expected.of(pn, components=True)

    assert set(expected) == {"PN/src/powerlaw_1", "PN/src/blackbodyrad_1", "PN/bkg/powerlaw_1"}
    assert {value.shape for value in expected.values()} == {(*CHAIN_DRAW, len(pn.groups))}
    np.testing.assert_allclose(result.expected.of(pn), sum(expected.values()), rtol=1e-12)


def test_plot_ppc_without_overlay_draws_no_contribution(quick_result, monkeypatch):
    """No background and no components: nothing beyond the posterior predictive."""
    calls = []
    monkeypatch.setattr(Expected, "of", lambda *args, **kwargs: calls.append(args))
    quick_result.plot_ppc()

    assert not calls


# --- Backgrounds and instrument nodes -----------------------------------------


def test_a_shared_calibration_is_one_chain_column(quick_bkg_result):
    """A node on the paths of two observations has one parameter."""
    columns = set(quick_bkg_result.to_chain("smoke").samples.columns)

    assert "MOS_cal.factor" in columns
    assert quick_bkg_result.input_parameters["MOS_cal.factor"].shape == CHAIN_DRAW


def test_a_background_model_is_fitted_with_the_source(quick_bkg_result):
    columns = set(quick_bkg_result.to_chain("smoke").samples.columns)

    assert {"bkg.powerlaw_1.alpha", "bkg.powerlaw_1.norm"} <= columns


def test_the_background_observation_is_a_likelihood_factor(quick_bkg_result):
    """The background counts are fitted: one factor more than the source observations."""
    assert set(quick_bkg_result.statistic.arrays) == {*OBSERVATIONS, "PN_bkg"}


def test_plot_ppc_draws_each_name_where_it_reaches(quick_bkg_result):
    """The source does not reach the background spectrum: its figure goes without it."""
    figures = quick_bkg_result.plot_ppc(components={"src.powerlaw_1": "Power law"})
    drawn = {
        name: "Power law" in legend_texts(figure)
        for name, figure in zip(quick_bkg_result.observations, figures)
    }

    assert drawn == {"PN": True, "MOS1": True, "MOS2": True, "PN_bkg": False}
    with pytest.raises(ValueError, match="Did you mean 'src.powerlaw_1'"):
        quick_bkg_result.plot_ppc(components=["src.powerlaw1"])


# --- Component-published derived quantities ----------------------------------


def test_published_quantity_reaches_posterior_prior_and_chain(quick_disk_result):
    """A published quantity remains visible across every result surface."""
    site = "derived.src.diskbb_1.norm_xspec"
    inference_data = quick_disk_result.inference_data

    assert site in inference_data.posterior.data_vars
    assert site in inference_data.prior.data_vars
    assert inference_data.posterior[site].dims[:2] == ("chain", "draw")
    assert site in quick_disk_result.to_chain("smoke").samples.columns


# --- Shared parameters ------------------------------------------------------------


def test_a_parameter_shared_across_models_reaches_the_fluxes(observations):
    """The flux of a model follows a parameter it shares with another one."""
    pn, mos1, _ = observations
    src = source_model()
    sky = Powerlaw(alpha=src.powerlaw_1.alpha, norm=dist.LogUniform(1e-5, 1e-2)).named("sky")
    model = Model()
    model.add(pn, src)
    model.add(mos1, sky)
    result = _quick_fit(model)

    params = result.input_parameters
    assert "sky.powerlaw_1.alpha" not in params  # one parameter, named after its first use
    assert len(result.plot_ppc(components=True)) == 2

    flux = result.flux(1.0, 5.0, u.photon / u.cm**2 / u.s, model="sky")
    edges = np.linspace(1.0, 5.0, 4 * 1_000 + 1)  # 1000 bins of 4 sub-bins
    for draw in (0, 7):
        values = {
            "powerlaw_1.alpha": params["src.powerlaw_1.alpha"][0, draw],
            "powerlaw_1.norm": params["sky.powerlaw_1.norm"][0, draw],
        }
        expected = sky.photon_flux(edges[:-1], edges[1:], params=values).sum()
        np.testing.assert_allclose(flux[0, draw], expected, rtol=1e-10)
