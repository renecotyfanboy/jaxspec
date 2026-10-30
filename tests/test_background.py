"""The three background recipes: fitted with the source, and what they add to it."""

import numpy as np
import numpyro.distributions as dist
import pytest

from conftest import background_of, joint_model

from jaxspec.fit import MCMCFitter
from jaxspec.model import Blackbodyrad, Powerlaw


def nxb_model():
    return (
        Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-7, 1e-3))
        + Blackbodyrad(kT=dist.Uniform(0, 5), norm=dist.LogUniform(1e-5, 1e-1))
    ).named("nxb")


def with_background(obs, mode):
    model = joint_model([obs])
    bkg = background_of(obs)
    if mode == "own":
        model.add(bkg, nxb_model())
    model.add_background(obs, bkg, mode)
    return model, bkg


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["fixed", None, "own"], ids=["fixed", "latent", "own"])
def test_background_recipes(observations, mode):
    model, _ = with_background(observations[0], mode)
    result = MCMCFitter(model).fit(
        num_chains=4, num_warmup=1000, num_samples=1000, mcmc_kwargs={"progress_bar": False}
    )
    figures = result.plot_ppc(components=True, background=True)
    assert len(figures) == len(result.observations)


def test_own_background_enters_the_source_once(observations):
    """The background model reaches the source through the background, scaled per
    channel by the ratio of exposures and areas: once, never through its own path."""
    obs = observations[0]
    model, bkg = with_background(obs, "own")
    alone = joint_model([obs]).forward()[obs.name]

    grid, arf, rmf = bkg.response.grid, bkg.response.arf, bkg.response.rmf
    nxb = next(n for n in model.graph if model.name(n) == "nxb")
    flux = np.asarray(nxb.photon_flux(grid.e_low, grid.e_high))
    per_channel = rmf.matrix() @ (arf.area * flux) * bkg.exposure_time
    expected = alone + obs.grouping @ (obs.background_ratio(bkg) * per_channel)

    np.testing.assert_allclose(model.forward()[obs.name], expected, rtol=1e-9)


def test_fixed_background_adds_the_measured_counts(observations):
    obs = observations[0]
    model, bkg = with_background(obs, "fixed")
    alone = joint_model([obs]).forward()[obs.name]

    grouped_ratio = (obs.grouping @ obs.background_ratio(bkg)) / obs.grouping.sum(axis=1)
    expected = alone + grouped_ratio * (obs.grouping @ bkg.counts)
    np.testing.assert_allclose(model.forward()[obs.name], expected, rtol=1e-9)
