"""End-to-end inference smoke tests across the MCMC / NS / VI backends, plus
instrument-calibration, linked-parameter and per-observation-model coverage. Each fit is
deliberately tiny; the shared :func:`assert_result_smoke` helper exercises the common
post-fit API surface (fluxes, c-stat, PPC branches, chain export)."""

import numpy as np
import numpyro.distributions as dist
import pytest

from conftest import CASES, background_of, build
from helpers import SHORT_MCMC_FIT, assert_result_smoke, mcmc_marker
from numpyro.optim import optax_to_numpyro
from optax import adamw

from jaxspec.fit import MCMCFitter, NSFitter, VIFitter
from jaxspec.forward import Model
from jaxspec.graph import DiagonalNode, Param
from jaxspec.model import Powerlaw, Tbabs

pytestmark = pytest.mark.slow


def with_backgrounds(model, observations):
    """Each observation of ``model`` with a background model, fitted in its own region."""
    for obs in observations:
        if obs in model.graph:
            bkg = background_of(obs)
            nxb = Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-7, 1e-3))
            nxb = nxb.named(f"nxb_{obs.name}")
            model.add(bkg, nxb)
            model.add(obs, nxb, obs.background_scale(bkg))
    return model


@mcmc_marker
@CASES
def test_run_mcmc(observations, n_obs, priors, sampler):
    """Fit each (observations, priors, sampler) combination through the MCMC backend."""
    model = with_backgrounds(build(observations, n_obs, priors), observations)
    result = MCMCFitter(model).fit(**SHORT_MCMC_FIT, sampler=sampler)
    assert_result_smoke(result, model="src")


@CASES
def test_run_ns(observations, n_obs, priors):
    """Fit through the nested-sampling backend, one background model for every region."""
    model = build(observations, n_obs, priors)
    nxb = (
        Tbabs(nh=dist.Uniform(0, 1))
        * Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-5, 1e-2))
    ).named("nxb")
    for obs in observations[:n_obs]:
        bkg = background_of(obs)
        model.add(bkg, nxb)
        model.add(obs, nxb, obs.background_scale(bkg))

    # Aggressive stopping criterion: keep this on par with the MCMC/VI tests.
    result = NSFitter(model).fit(
        num_samples=10, num_live_points=50, termination_kwargs={"max_samples": 200}, verbose=False
    )
    assert_result_smoke(result, model="src")


@CASES
def test_run_vi(observations, n_obs, priors):
    """Fit through the variational-inference backend."""
    model = with_backgrounds(build(observations, n_obs, priors), observations)
    result = VIFitter(model).fit(
        num_steps=100,
        num_samples=10,
        optimizer=optax_to_numpyro(adamw(3e-4)),
        plot_diagnostics=True,
    )
    assert_result_smoke(result, model="src")


def test_convergence(get_individual_mcmc_results, get_joint_mcmc_result, get_failed_mcmc_results):
    for result in get_individual_mcmc_results + get_joint_mcmc_result:
        assert result.converged

    for result in get_failed_mcmc_results:
        assert not result.converged


def test_nodes_on_some_observations_only(observations):
    """A free constant on one observation and a factor per channel on another: each
    parameter belongs to its own path, and the post-fit surface keeps working."""
    pn, mos1, mos2 = observations
    source = (
        Tbabs(nh=dist.Uniform(0, 1))
        * Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-5, 1e-2))
    ).named("src")
    model = Model()
    model.add(pn, source)
    model.add(mos1, source, DiagonalNode("cross", Param(1.0, prior=dist.Uniform(0.5, 1.5))))
    edge = Param(np.ones(len(mos2.channels)), prior=dist.Uniform(0.9, 1.1))
    model.add(mos2, source, DiagonalNode("edge", edge, space=mos2.channels))

    result = MCMCFitter(model).fit(
        num_chains=1, num_warmup=30, num_samples=30, mcmc_kwargs={"progress_bar": False}
    )

    assert result.input_parameters["cross.factor"].shape == (1, 30)
    assert result.input_parameters["edge.factor"].shape == (1, 30, len(mos2.channels))
    assert result.flux(1.0, 8.0).shape == (1, 30)
    assert len(result.plot_ppc()) == 3
