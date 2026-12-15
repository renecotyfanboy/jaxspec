"""Backgrounds as contributions: a background model in its own region, and the same model
in the source region, scaled by the ratio of their BACKSCAL; or counts per group, fixed or
free, facing the background spectrum and scaled to the source region."""

import equinox as eqx
import numpy as np
import numpyro.distributions as dist
import pytest

from conftest import background_of, joint_model

from jaxspec.graph.walk import paths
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


def test_the_scale_of_a_background_is_the_ratio_of_backscal(observations):
    obs = observations[0]
    bkg = background_of(obs)
    scale = obs.background_scale(bkg)

    assert scale.scalar and scale.name == f"{bkg.name}_to_{obs.name}"
    np.testing.assert_allclose(scale.factor, obs.backscal[0] / bkg.backscal[0], rtol=1e-15)


def region_ratio(obs, bkg):
    """Exposure x AREASCAL x BACKSCAL of ``obs`` over that of ``bkg``, uniform here."""
    ratio = (obs.exposure_time * obs.areascal * obs.backscal) / (
        bkg.exposure_time * bkg.areascal * bkg.backscal
    )
    assert np.all(ratio == ratio[0])
    return ratio[0]


def test_a_fixed_background_is_the_measured_counts_in_the_source_region(observations):
    obs = observations[0]
    bkg = background_of(obs, grouping=obs.grouping)
    model = joint_model([obs]).add_background(obs, bkg)
    alone = joint_model([obs]).forward()[obs.name]

    assert list(model.observations) == [obs.name]
    assert model.parameter_names == joint_model([obs]).parameter_names
    expected = alone + region_ratio(obs, bkg) * bkg.grouped_counts
    np.testing.assert_allclose(model.forward()[obs.name], expected, rtol=1e-12)


def test_a_latent_background_faces_its_counts_and_enters_the_source(observations):
    obs = observations[0]
    bkg = background_of(obs, grouping=obs.grouping)
    model = joint_model([obs]).add_background(obs, bkg, dist.Exponential(0.1))
    name = f"{bkg.name}_counts.values"
    latent = np.linspace(1.0, 2.0, len(obs.groups))
    alone = joint_model([obs]).forward()[obs.name]
    counts = model.forward({name: latent})

    assert list(model.observations) == [obs.name, bkg.name]
    assert model.parameters[name].shape == (len(obs.groups),)
    np.testing.assert_allclose(counts[bkg.name], latent, rtol=1e-12)
    np.testing.assert_allclose(
        counts[obs.name], alone + region_ratio(obs, bkg) * latent, rtol=1e-12
    )


def test_a_background_model_goes_through_both_responses(observations):
    obs = observations[0]
    by_hand, bkg, nxb = with_background(obs)
    helper = joint_model([obs]).add_background(obs, bkg, nxb)

    assert list(paths(helper.graph)) == list(paths(by_hand.graph))
    for name, counts in helper.forward().items():
        np.testing.assert_allclose(counts, by_hand.forward()[name], rtol=1e-12)


def test_counts_need_the_grouping_of_the_source(observations):
    obs = observations[0]
    with pytest.raises(ValueError, match="not grouped like"):
        joint_model([obs]).add_background(obs, background_of(obs))


def test_add_background_adds_every_path_or_none(observations):
    """A failure at the second path leaves nothing of the first."""
    obs = observations[0]
    nxb = nxb_model()
    model = joint_model([obs]).add(obs, nxb)  # the path the helper would add second
    before = list(paths(model.graph))

    with pytest.raises(ValueError, match="already in the model"):
        model.add_background(obs, background_of(obs), nxb)
    assert list(paths(model.graph)) == before


def test_a_group_of_mixed_ratios_is_refused(observations):
    obs = observations[0]
    bkg = background_of(obs, grouping=obs.grouping)
    grouping = obs.grouping.sparse
    row = np.flatnonzero(np.diff(grouping.indptr) > 1)[0]  # a group of several channels
    backscal = np.array(bkg.backscal)
    backscal[grouping.indices[grouping.indptr[row]]] *= 2  # one of its channels only

    with pytest.raises(ValueError, match="different ratios"):
        obs.counts_scale(eqx.tree_at(lambda o: o.backscal, bkg, backscal))
