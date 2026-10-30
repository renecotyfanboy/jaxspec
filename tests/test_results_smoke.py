"""Structural smoke test over the whole public ``FitResult`` surface.

Why this exists: the suites that fit for real (``test_inference.py`` +
``test_results.py``) are slow, and without tiny fits a change could pass
``pytest -m "not slow"`` and still break every fit. These tests run tiny fits once per
session and then assert on the *structure* of everything ``FitResult`` exposes: key
sets, shapes, dimension names, column names. They assert nothing about float values
beyond identities, so they stay stable across samplers and platforms while still failing
loudly on a refactor that drops a variable, renames a site, or changes an array's shape.
"""

import numpy as np
import pytest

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
    """One entry per parameter, fixed ones (exposures) included: no observation axis."""
    params = quick_joint_result.input_parameters

    assert set(params) == SOURCE_PARAMS | {f"{name}_exposure.factor" for name in OBSERVATIONS}
    for name, value in params.items():
        assert np.shape(value) == CHAIN_DRAW, name


def test_to_chain_columns(quick_joint_result):
    """Column set is the public contract for corner plots and the LaTeX table."""
    columns = set(quick_joint_result.to_chain("smoke").samples.columns)

    # chainconsumer adds its own weight column.
    assert columns == SOURCE_PARAMS | {"weight"}


def test_c_stat_variables(quick_joint_result):
    variables = set(quick_joint_result.c_stat.data_vars)

    assert variables == {f"observed.{name}" for name in OBSERVATIONS} | {"full"}


def test_log_likelihood_variables(quick_joint_result):
    """One term per observation plus the aggregate."""
    log_likelihood = quick_joint_result.log_likelihood

    assert set(log_likelihood.data_vars) == {f"observed.{n}" for n in OBSERVATIONS} | {"full"}
    assert np.all(np.isfinite(log_likelihood["full"].to_numpy()))


def test_converged_is_a_bool(quick_joint_result):
    assert isinstance(quick_joint_result.converged, bool)


@pytest.mark.parametrize("kind", ["photon_flux", "energy_flux"])
def test_flux_shapes(quick_joint_result, kind):
    value = getattr(quick_joint_result, kind)(1.0, 5.0)

    assert np.shape(value) == CHAIN_DRAW


@pytest.mark.parametrize("kind", ["photon_flux", "energy_flux"])
def test_flux_register_adds_a_posterior_variable(quick_result, kind):
    """`register=True` writes a `derived.<model>.*` variable with named dimensions."""
    getattr(quick_result, kind)(2.0, 6.0, register=True)

    name = f"derived.src.{kind}_2_6"
    posterior = quick_result.inference_data.posterior

    assert name in posterior.data_vars
    assert posterior[name].dims[:2] == ("chain", "draw")


def test_luminosity_shape(quick_joint_result):
    value = quick_joint_result.luminosity(1.0, 5.0, redshift=0.01)

    assert np.shape(value) == CHAIN_DRAW


# Chainconsumer summary statistics need more than this smoke fixture's 20 broad-prior
# draws. Slow result tests cover rendering; ``test_to_chain_columns`` covers its input.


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
        {"background": True},
        {"residuals": "ratio"},
        {"step": True},
        {"min_counts": 10},
        {"grouping": 10},
        {"n_sigmas": 2},
        {"x_unit": "angstrom"},
    ],
    ids=[
        "components", "background", "ratio", "step", "min_counts", "grouping", "n_sigmas",
        "x_unit",
    ],
)  # fmt: skip
def test_plot_ppc_options(quick_result, kwargs):
    """Every documented ``plot_ppc`` option remains wired."""
    assert len(quick_result.plot_ppc(**kwargs)) == 1


def test_plot_ppc_joint_returns_one_figure_per_observation(quick_joint_result):
    assert len(quick_joint_result.plot_ppc()) == len(OBSERVATIONS)


def legend_texts(figure):
    return [text.get_text() for text in figure.axes[0].get_legend().get_texts()]


def test_plot_ppc_component_labels_of_a_single_source(quick_result):
    """With one spectral model, a component is labelled by its additive component."""
    (figure,) = quick_result.plot_ppc(components=True)

    assert set(legend_texts(figure)) == {"Observed", "Model", "powerlaw_1", "blackbodyrad_1"}


def test_plot_ppc_component_labels_name_their_source(observations):
    """Two spectral models with the same additive component on one observation."""
    import numpyro.distributions as dist

    from conftest import _quick_fit, source_model

    from jaxspec.forward import Model
    from jaxspec.model.additive import Powerlaw
    from jaxspec.model.multiplicative import Tbabs

    pn = observations[0]
    sky = (
        Tbabs(nh=0.1) * Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-5, 1e-2))
    ).named("sky")
    model = Model()
    model.add(pn, source_model())
    model.add(pn, sky)
    (figure,) = _quick_fit(model).plot_ppc(components=True)

    labels = legend_texts(figure)
    assert len(labels) == len(set(labels))
    assert set(labels) == {
        "Observed",
        "Model",
        "powerlaw_1 (src)",
        "blackbodyrad_1 (src)",
        "powerlaw_1 (sky)",
    }


def record_contributions(monkeypatch) -> list:
    """The observations ``_expected_counts`` is evaluated for, in call order."""
    from jaxspec.plot import _predictive

    calls = []
    original = _predictive._expected_counts

    def spy(result, obs_id):
        calls.append(obs_id)
        return original(result, obs_id)

    monkeypatch.setattr(_predictive, "_expected_counts", spy)
    return calls


def test_plot_ppc_draws_the_contributions_once(quick_bkg_result, monkeypatch):
    """Once per figure with overlays, so that its components and background share a pass.
    The background spectrum has neither: its latent counts are its whole model."""
    calls = record_contributions(monkeypatch)
    quick_bkg_result.plot_ppc(components=True, background=True)

    assert sorted(calls) == ["MOS1", "MOS2", "PN"]


def test_plot_ppc_draws_only_the_figures_with_an_overlay(quick_bkg_result, monkeypatch):
    """Without components, only the figure with a background evaluates the model."""
    calls = record_contributions(monkeypatch)
    quick_bkg_result.plot_ppc(background=True)

    assert calls == ["PN"]


def test_expected_counts_of_each_path(quick_bkg_result):
    """One entry per path into the observation, with a leading axis of draws."""
    from jaxspec.forward.evaluate import paths_into
    from jaxspec.plot import _predictive

    result = quick_bkg_result
    labels = {label for label, _ in paths_into(result.model.graph, result.observations["PN"])}
    expected = _predictive._expected_counts(result, "PN")
    n_groups = len(result.observations["PN"].groups)

    assert set(expected) == labels
    assert expected["PN/PN_background"].shape == (CHAIN_DRAW[1], n_groups)
    assert {v.shape for v in expected["PN/src"].values()} == {(CHAIN_DRAW[1], n_groups)}


def test_plot_ppc_without_overlay_draws_no_contribution(quick_result, monkeypatch):
    """No background and no components: nothing beyond the posterior predictive."""
    from jaxspec.plot import _predictive

    calls = []
    monkeypatch.setattr(_predictive, "_expected_counts", lambda *args: calls.append(args))
    quick_result.plot_ppc(background=True)

    assert not calls


# --- Backgrounds and instrument nodes -----------------------------------------


def test_shared_gain_is_one_chain_column(quick_bkg_result):
    """A gain in two instruments is one parameter, named after the first instrument."""
    columns = set(quick_bkg_result.to_chain("smoke").samples.columns)
    name = "MOS1_cal.constantgain_1.factor"

    assert name in columns and "MOS2_cal.constantgain_1.factor" not in columns
    assert quick_bkg_result.input_parameters[name].shape == CHAIN_DRAW


def test_latent_background_is_sampled_but_not_charted(quick_bkg_result):
    posterior = quick_bkg_result.inference_data.posterior
    n_groups = len(quick_bkg_result.observations["PN"].groups)

    assert posterior["PN_background.counts"].shape == (*CHAIN_DRAW, n_groups)
    assert "PN_background.counts" not in quick_bkg_result.to_chain("smoke").samples.columns


def test_latent_background_is_a_likelihood_factor(quick_bkg_result):
    """The background counts are fitted: one factor more than the source observations."""
    variables = set(quick_bkg_result.c_stat.data_vars)

    assert variables == {f"observed.{n}" for n in (*OBSERVATIONS, "PN_bkg")} | {"full"}


def test_plot_ppc_with_background(quick_bkg_result):
    """One figure per factor, the latent background's included."""
    assert len(quick_bkg_result.plot_ppc(background=True)) == len(OBSERVATIONS) + 1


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


def test_published_quantity_tracks_the_posterior_draws(quick_disk_result):
    """Published values are finite and follow the parameters in each posterior draw."""
    from helpers import disk_band_photon_flux

    from jaxspec.model._additive.disk import STANDARD_RADIAL_EXPONENT

    posterior = quick_disk_result.inference_data.posterior
    published = posterior["derived.src.diskbb_1.norm_xspec"].values
    tin = posterior["src.diskbb_1.Tin"].values
    norm = posterior["src.diskbb_1.norm"].values

    assert np.all(np.isfinite(published))
    band_flux = disk_band_photon_flux(tin, STANDARD_RADIAL_EXPONENT, 0.5, 10.0)
    assert np.allclose(published, norm / np.asarray(band_flux))


def test_published_quantity_is_not_a_free_parameter(quick_disk_result):
    parameter_names = quick_disk_result.model.parameter_names

    assert not any(name.startswith("derived.") for name in parameter_names)


# --- Links ------------------------------------------------------------------------


def half(x):
    return 0.5 * x


def test_a_link_across_models_reaches_the_fluxes(observations):
    """The flux of a model follows the parameters it takes from another one."""
    import numpyro.distributions as dist

    from conftest import _quick_fit, source_model

    from jaxspec.forward import Model
    from jaxspec.model.additive import Powerlaw

    pn, mos1, _ = observations
    sky = Powerlaw(norm=dist.LogUniform(1e-5, 1e-2)).named("sky")
    model = Model()
    model.add(pn, source_model())
    model.add(mos1, sky)
    model.parameters.link("sky.powerlaw_1.alpha", half, "src.powerlaw_1.alpha")
    result = _quick_fit(model)

    params = result.input_parameters
    np.testing.assert_allclose(
        params["sky.powerlaw_1.alpha"], 0.5 * params["src.powerlaw_1.alpha"], rtol=1e-12
    )
    assert "sky.powerlaw_1.alpha" not in result.to_chain("smoke").samples.columns
    assert len(result.plot_ppc(components=True)) == 2  # links are computed, not given

    flux = result.photon_flux(1.0, 5.0, model="sky")
    edges = np.linspace(1.0, 5.0, 1_000)
    for draw in (0, 7):
        expected = sky.photon_flux(
            edges[:-1],
            edges[1:],
            params={k.removeprefix("sky."): params[k][0, draw] for k in params if "sky." in k},
            n_points=5,
        ).sum()
        np.testing.assert_allclose(flux[0, draw], expected, rtol=1e-10)
