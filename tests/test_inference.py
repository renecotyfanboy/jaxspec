"""End-to-end inference smoke tests across the MCMC / NS / VI backends, plus
instrument-calibration, linked-parameter and per-observation-model coverage. Each fit is
deliberately tiny; the shared :func:`assert_result_smoke` helper exercises the common
post-fit API surface (fluxes, c-stat, PPC branches, chain export)."""

import numpy as np
import numpyro.distributions as dist
import pytest

from conftest import background_of, joint_model, source_model, split_model
from helpers import SHORT_MCMC_FIT, assert_result_smoke, mcmc_marker
from numpyro.optim import optax_to_numpyro
from optax import adamw

from jaxspec.fit import MCMCFitter, NSFitter, VIFitter
from jaxspec.forward import Instrument, Model
from jaxspec.model import ConstantGain, ConstantShift, Powerlaw, Tbabs

pytestmark = pytest.mark.slow

CASES = pytest.mark.parametrize(
    "n_obs, priors",
    [(1, "shared"), (1, "split"), (3, "shared"), (3, "split")],
    ids=["1 obs-shared", "1 obs-split", "3 obs-shared", "3 obs-split"],
)


def build(observations, n_obs, priors):
    selected = observations[:n_obs]
    return split_model(selected) if priors == "split" else joint_model(selected)


def with_latent_backgrounds(model, observations):
    for obs in observations:
        if obs in model.graph:
            model.add_background(obs, background_of(obs), None)
    return model


@mcmc_marker
@CASES
def test_run_mcmc(observations, n_obs, priors, sampler):
    """Fit each (observations, priors, sampler) combination through the MCMC backend."""
    model = with_latent_backgrounds(build(observations, n_obs, priors), observations)
    result = MCMCFitter(model).fit(**SHORT_MCMC_FIT, sampler=sampler)
    assert_result_smoke(result, model="src")


@CASES
def test_run_ns(observations, n_obs, priors):
    """Fit through the nested-sampling backend, each background with its own model."""
    model = build(observations, n_obs, priors)
    nxb = (
        Tbabs(nh=dist.Uniform(0, 1))
        * Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-5, 1e-2))
    ).named("nxb")
    for obs in observations[:n_obs]:
        bkg = background_of(obs)
        model.add(bkg, nxb)
        model.add_background(obs, bkg)

    # Aggressive stopping criterion: keep this on par with the MCMC/VI tests.
    result = NSFitter(model).fit(
        num_samples=10, num_live_points=50, termination_kwargs={"max_samples": 200}, verbose=False
    )
    assert_result_smoke(result, model="src")


@CASES
def test_run_vi(observations, n_obs, priors):
    """Fit through the variational-inference backend."""
    model = with_latent_backgrounds(build(observations, n_obs, priors), observations)
    result = VIFitter(model).fit(
        num_steps=100,
        num_samples=10,
        optimizer=optax_to_numpyro(adamw(3e-4)),
        plot_diagnostics=True,
    )
    assert_result_smoke(result, model="src")


@mcmc_marker
def test_instrument_nodes(observations, sampler):
    """A gain and a shift on each MOS; PN is the reference."""
    pn, *mos = observations
    source = source_model()
    model = Model()
    model.add(pn, source)
    for obs in mos:
        shift = ConstantShift(offset=dist.Uniform(-0.1, 0.1))
        gain = ConstantGain(factor=dist.Uniform(0.8, 1.2))
        model.add(obs, source, Instrument(obs.response, gain, shift, name=f"{obs.name}_cal"))

    result = MCMCFitter(model).fit(**SHORT_MCMC_FIT, sampler=sampler)
    chain = assert_result_smoke(result)
    names = {"MOS1_cal.constantgain_1.factor", "MOS2_cal.constantshift_1.offset"}
    assert names <= set(chain.samples.columns)


def half(x):
    return 0.5 * x


@mcmc_marker
def test_linked_parameters(observations, sampler):
    source = (
        Tbabs(nh=0.6)
        * (
            Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-5, 1e-2))
            + Powerlaw(norm=dist.LogUniform(1e-5, 1e-2))
        )
    ).named("src")
    model = joint_model(observations, source)
    model.parameters.link("src.powerlaw_2.alpha", half, "src.powerlaw_1.alpha")

    result = MCMCFitter(model).fit(**SHORT_MCMC_FIT, sampler=sampler)
    columns = set(assert_result_smoke(result).samples.columns)

    # A link is computed from its source: it stays out of the corner plots.
    assert "src.powerlaw_2.alpha" not in columns
    assert "src.powerlaw_1.alpha" in columns


def test_links_between_observation_models(observations):
    """One model per observation, their norms linked to MOS1's."""
    model = split_model(observations)  # sources "src" (PN), "src_MOS1", "src_MOS2"
    mos1 = "src_MOS1.powerlaw_1.norm"
    model.parameters.link("src_MOS2.powerlaw_1.norm", half, mos1)
    model.parameters.link("src.powerlaw_1.norm", lambda x: 0.25 * x, mos1)

    result = MCMCFitter(model).fit(
        num_chains=2, num_warmup=5, num_samples=5, mcmc_kwargs={"progress_bar": False}
    )

    params = result.input_parameters
    np.testing.assert_allclose(params["src_MOS2.powerlaw_1.norm"], 0.5 * params[mos1], rtol=1e-12)
    np.testing.assert_allclose(params["src.powerlaw_1.norm"], 0.25 * params[mos1], rtol=1e-12)
    assert_result_smoke(result, model="src_MOS1")


def test_to_chain_has_one_column_per_observation_model(observations):
    result = MCMCFitter(split_model(observations)).fit(
        num_chains=2, num_warmup=5, num_samples=5, mcmc_kwargs={"progress_bar": False}
    )
    columns = set(result.to_chain("test").samples.columns)

    assert {"src.powerlaw_1.norm", "src_MOS1.powerlaw_1.norm", "src_MOS2.powerlaw_1.norm"} <= (
        columns
    )


def test_convergence(get_individual_mcmc_results, get_joint_mcmc_result, get_failed_mcmc_results):
    for result in get_individual_mcmc_results + get_joint_mcmc_result:
        assert result.converged

    for result in get_failed_mcmc_results:
        assert not result.converged


def test_sparse_operators(observations):
    for obs in observations:
        model = joint_model([obs])
        model.sparse = True
        MCMCFitter(model).fit(**SHORT_MCMC_FIT)


def test_nodes_on_some_observations_only(observations):
    """A shift on one observation and a gain on another: each parameter belongs to its
    own path, and the post-fit surface keeps working."""
    pn, mos1, mos2 = observations
    source = (
        Tbabs(nh=dist.Uniform(0, 1))
        * Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-5, 1e-2))
    ).named("src")
    model = Model()
    model.add(pn, source)
    shift = ConstantShift(offset=dist.Uniform(-0.3, 0.3))
    model.add(mos1, source, Instrument(mos1.response, shift, name="shift"))
    gain = ConstantGain(factor=dist.Uniform(0.5, 1.5))
    model.add(mos2, source, Instrument(mos2.response, gain, name="gain"))

    result = MCMCFitter(model).fit(
        num_chains=1, num_warmup=30, num_samples=30, mcmc_kwargs={"progress_bar": False}
    )

    assert result.input_parameters["shift.constantshift_1.offset"].shape == (1, 30)
    assert result.input_parameters["gain.constantgain_1.factor"].shape == (1, 30)
    assert result.photon_flux(1.0, 8.0).shape == (1, 30)
    assert len(result.plot_ppc()) == 3
