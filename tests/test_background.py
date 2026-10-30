"""Backgrounds as contributions: a background model in its own region, and the same model
in the source region, scaled by the ratio of their BACKSCAL."""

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


def with_background(obs):
    model, bkg, nxb = joint_model([obs]), background_of(obs), nxb_model()
    model.add(bkg, nxb)
    model.add(obs, nxb, obs.background_scale(bkg))
    return model, bkg, nxb


@pytest.mark.slow
def test_a_background_model_is_fitted_with_the_source(observations):
    model, _, _ = with_background(observations[0])
    result = MCMCFitter(model).fit(
        num_chains=4, num_warmup=1000, num_samples=1000, mcmc_kwargs={"progress_bar": False}
    )
    figures = result.plot_ppc(components=True, background=True)
    assert len(figures) == len(result.observations)


def test_a_background_model_enters_each_region_once(observations):
    obs = observations[0]
    model, bkg, nxb = with_background(obs)
    alone = joint_model([obs]).forward()[obs.name]

    arf, rmf = obs.response
    flux = np.asarray(nxb.photon_flux(arf.grid.e_low, arf.grid.e_high))
    per_channel = rmf.redistribution @ (arf.area * flux)
    in_source = obs.exposure_time * obs.areascal * obs.backscal / bkg.backscal * per_channel
    in_background = bkg.exposure_time * bkg.areascal * per_channel
    counts = model.forward()

    np.testing.assert_allclose(counts[obs.name], alone + obs.grouping.sparse @ in_source, rtol=1e-9)
    np.testing.assert_allclose(counts[bkg.name], bkg.grouping.sparse @ in_background, rtol=1e-9)


def test_the_scale_of_a_background_is_the_ratio_of_backscal(observations):
    obs = observations[0]
    bkg = background_of(obs)
    scale = obs.background_scale(bkg)

    assert scale.scalar and scale.name == f"{bkg.name}_to_{obs.name}"
    np.testing.assert_allclose(scale.factor, obs.backscal[0] / bkg.backscal[0], rtol=1e-15)
