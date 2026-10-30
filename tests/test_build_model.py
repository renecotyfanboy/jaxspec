"""Construction of forward models, the shapes and densities of their sites, prior draws
and prior-predictive checks."""

import jax
import numpy as np
import numpyro.distributions as dist
import pytest

from conftest import joint_model, split_model
from helpers import sparsify_marker

from jaxspec.forward import Model, Observation, fakeit
from jaxspec.model import Powerlaw
from jaxspec.model.background import Counts
from jaxspec.model.node import Param
from jaxspec.plot import prior_predictive_coverage


def build(case, observations, sparse):
    n_obs, priors = case
    selected = observations[:n_obs]
    model = split_model(selected) if priors == "split" else joint_model(selected)
    model.sparse = sparse
    return model


CASES = pytest.mark.parametrize(
    "case",
    [(1, "shared"), (1, "split"), (3, "shared"), (3, "split")],
    ids=lambda c: f"{c[0]} obs-{c[1]}",
)


@sparsify_marker
@CASES
def test_build_model(observations, case, sparse):
    model = build(case, observations, sparse)
    n_obs, priors = case

    assert len(model.parameter_names) == 5 + (n_obs - 1 if priors == "split" else 0)
    draws = model.prior_samples(num_samples=4)
    values = {name: draws[name][0] for name in model.parameter_names}
    assert np.isfinite(model.log_posterior_prob(values))
    assert set(model.forward(values)) == {obs.name for obs in observations[:n_obs]}


@sparsify_marker
@CASES
def test_mock_obs(observations, case, sparse):
    model = build(case, observations, sparse)
    spectra = fakeit(model, model.prior_samples(num_samples=8))

    for obs in observations[: case[0]]:
        assert spectra[obs.name].shape == (8, len(obs.groups))


def test_build_model_from_bare_component(observations):
    """A single component is wrapped in a spectral model, named by the fallback rule."""
    model = Model()
    model.add(
        observations[0],
        Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-5, 1e-2)),
    )

    assert model.parameter_names == ["model_1.powerlaw_1.alpha", "model_1.powerlaw_1.norm"]
    assert set(model.prior_samples(num_samples=1)) == set(model.parameter_names)


def counts_model(obs, counts):
    """A power law and free counts ``counts`` (a prior or a Param) entering ``obs``."""
    model = Model()
    model.add(obs, Powerlaw(alpha=dist.Uniform(0, 5), norm=1e-4).named("src"))
    model.add_path(Counts(counts, obs.groups, name="bkg"), obs)
    return model


def test_an_event_prior_samples_one_value_of_its_shape(observations):
    """A multivariate prior on a vector is one site of the vector's shape, whose density is
    that of the same independent prior."""
    obs = observations[0]
    n = len(obs.groups)
    mvn = counts_model(
        obs, Param(np.full(n, 10.0), dist.MultivariateNormal(np.full(n, 10.0), np.eye(n)))
    )
    normal = counts_model(obs, dist.Normal(np.full(n, 10.0), 1.0))
    values = {"src.powerlaw_1.alpha": 2.0, "bkg.counts": np.linspace(5.0, 15.0, n)}

    assert mvn.prior_samples(num_samples=2)["bkg.counts"].shape == (2, n)
    np.testing.assert_allclose(
        mvn.log_posterior_prob(values), normal.log_posterior_prob(values), rtol=1e-12
    )


def test_a_free_vector_without_initial_value_has_the_shape_of_its_prior(observations):
    obs = observations[0]
    n = len(obs.groups)
    model = counts_model(obs, dist.Gamma(np.full(n, 3.0), 1.0))
    draws = model.prior_samples(num_samples=3)
    values = {name: draws[name] for name in model.parameter_names}  # "bkg.counts" first

    one = model.array_to_dict(model.dict_to_array({k: v[0] for k, v in values.items()}))
    assert {k: v.shape for k, v in one.items()} == {"bkg.counts": (n,), "src.powerlaw_1.alpha": ()}
    assert fakeit(model, values)[obs.name].shape == (3, n)


def test_an_impossible_point_has_minus_infinite_densities(observations):
    """Infinite counts where some are observed: a NaN likelihood, which both routes turn
    into -inf."""
    obs = observations[0]
    model = counts_model(obs, dist.Gamma(np.full(len(obs.groups), 3.0), 1.0))
    values = {"src.powerlaw_1.alpha": 2.0, "bkg.counts": np.full(len(obs.groups), np.inf)}

    assert model.log_likelihood(values) == -np.inf
    assert model.log_likelihood(values, per_obs=True)[obs.name] == -np.inf
    assert model.log_posterior_prob(values) == -np.inf


def test_prior_samples_with_ragged_backgrounds(observations):
    model = joint_model(observations)
    for obs in observations:
        bkg = Observation.from_file(
            obs.background_file, response=obs.response, name=f"{obs.name}_bkg"
        )
        model.add_background(obs, bkg, None)
    draws = model.prior_samples(num_samples=1)

    for obs in observations:
        assert draws[f"{obs.name}_background.counts"].shape == (1, len(obs.groups))


@pytest.mark.slow
def test_prior_predictive_coverage(observations):
    prior_predictive_coverage(joint_model(observations))


@pytest.mark.parametrize(
    "kwargs", [{"min_counts": 100}, {"grouping": 4}], ids=["min-counts", "grouping"]
)
def test_prior_predictive_coverage_rebinning(observations, kwargs):
    (figure,) = prior_predictive_coverage(
        joint_model(observations[:1]), key=jax.random.key(1), num_samples=4, **kwargs
    )

    # The rank panel has one step per displayed bin.
    observed = observations[0].grouped_counts
    (rank,) = figure.axes[1].patches
    assert len(rank.get_data().values) < len(observed)


def test_prior_predictive_coverage_rejects_both_rebinnings(observations):
    with pytest.raises(ValueError, match="mutually exclusive"):
        prior_predictive_coverage(joint_model(observations[:1]), min_counts=5, grouping=2)
