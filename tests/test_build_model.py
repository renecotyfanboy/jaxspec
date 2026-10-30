"""Construction of forward models, the shapes and densities of their sites, prior draws
and prior-predictive checks."""

import jax
import numpy as np
import numpyro.distributions as dist
import pytest

from conftest import joint_model, split_model

from jaxspec.forward import ARF, RMF, Model, Observation, Response, fakeit
from jaxspec.graph import Channels, DiagonalNode, EnergyGrid, Param
from jaxspec.model import Powerlaw


def build(case, observations):
    n_obs, priors = case
    selected = observations[:n_obs]
    return split_model(selected) if priors == "split" else joint_model(selected)


CASES = pytest.mark.parametrize(
    "case",
    [(1, "shared"), (1, "split"), (3, "shared"), (3, "split")],
    ids=lambda c: f"{c[0]} obs-{c[1]}",
)


@CASES
def test_build_model(observations, case):
    model = build(case, observations)
    n_obs, priors = case

    assert len(model.parameter_names) == 5 + (n_obs - 1 if priors == "split" else 0)
    draws = model.prior_samples(num_samples=4)
    values = {name: draws[name][0] for name in model.parameter_names}
    assert np.isfinite(model.log_posterior_prob(values))
    assert set(model.forward(values)) == {obs.name for obs in observations[:n_obs]}


@CASES
def test_mock_obs(observations, case):
    model = build(case, observations)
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


N = 20  # channels of the toy response


def toy():
    """An observation of N channels through a toy response."""
    grid = EnergyGrid.from_edges(np.geomspace(0.5, 10.0, 51))
    channels = Channels(np.arange(N), grid.e_low[:: 50 // N][:N], grid.e_high[:: 50 // N][:N])
    matrix = np.random.default_rng(0).random((N, 50))
    response = Response(ARF(grid, np.full(50, 100.0)), RMF(grid, channels, matrix))
    counts = np.random.default_rng(1).poisson(10.0, N)
    return Observation(counts, channels, exposure=1e3, response=response, name="toy")


def tilted(obs, factor):
    """A power law through ``obs``, with a factor per channel, ``factor`` (a Param)."""
    tilt = DiagonalNode("tilt", factor, space=obs.channels)
    return Model().add(obs, Powerlaw(alpha=dist.Uniform(0, 5), norm=1e-4).named("src"), tilt)


def test_an_event_prior_samples_one_value_of_its_shape():
    """A multivariate prior on a vector is one site of the vector's shape, whose density is
    that of the same independent prior."""
    obs = toy()
    mvn = tilted(obs, Param(np.ones(N), dist.MultivariateNormal(np.ones(N), np.eye(N))))
    normal = tilted(obs, Param(np.ones(N), dist.Normal(np.ones(N), 1.0)))
    values = {"src.powerlaw_1.alpha": 2.0, "tilt.factor": np.linspace(0.5, 1.5, N)}

    assert mvn.prior_samples(num_samples=2)["tilt.factor"].shape == (2, N)
    np.testing.assert_allclose(
        mvn.log_posterior_prob(values), normal.log_posterior_prob(values), rtol=1e-12
    )


def test_a_free_vector_without_initial_value_has_the_shape_of_its_prior():
    obs = toy()
    model = tilted(obs, Param(None, dist.Gamma(np.full(N, 3.0), 1.0)))
    draws = model.prior_samples(num_samples=3)
    values = {name: draws[name] for name in model.parameter_names}

    one = model.array_to_dict(model.dict_to_array({k: v[0] for k, v in values.items()}))
    assert {k: v.shape for k, v in one.items()} == {"src.powerlaw_1.alpha": (), "tilt.factor": (N,)}
    assert fakeit(model, values)[obs.name].shape == (3, N)


def test_an_impossible_point_has_minus_infinite_densities():
    """Infinite counts where some are observed: a NaN likelihood, which both routes turn
    into -inf."""
    obs = toy()
    model = tilted(obs, Param(np.ones(N), dist.Gamma(np.full(N, 3.0), 1.0)))
    values = {"src.powerlaw_1.alpha": 2.0, "tilt.factor": np.full(N, np.inf)}

    assert model.log_likelihood(values) == -np.inf
    assert model.log_likelihood(values, per_obs=True)[obs.name] == -np.inf
    assert model.log_posterior_prob(values) == -np.inf


@pytest.mark.slow
def test_prior_predictive_coverage(observations):
    from jaxspec.plot import prior_predictive_coverage

    prior_predictive_coverage(joint_model(observations))


@pytest.mark.parametrize(
    "kwargs", [{"min_counts": 100}, {"grouping": 4}], ids=["min-counts", "grouping"]
)
def test_prior_predictive_coverage_rebinning(observations, kwargs):
    from jaxspec.plot import prior_predictive_coverage

    (figure,) = prior_predictive_coverage(
        joint_model(observations[:1]), key=jax.random.key(1), num_samples=4, **kwargs
    )

    # The rank panel has one step per displayed bin.
    observed = observations[0].grouped_counts
    (rank,) = figure.axes[1].patches
    assert len(rank.get_data().values) < len(observed)


def test_prior_predictive_coverage_rejects_both_rebinnings(observations):
    from jaxspec.plot import prior_predictive_coverage

    with pytest.raises(ValueError, match="mutually exclusive"):
        prior_predictive_coverage(joint_model(observations[:1]), min_counts=5, grouping=2)
