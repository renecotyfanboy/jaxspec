"""The inference interface of a forward model: densities and flat parameter vectors, as
used by the fitters and by external samplers."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from conftest import joint_model, source_model

from jaxspec.forward import Model
from jaxspec.graph import DiagonalNode, Param, to_param
from jaxspec.model.additive import Powerlaw

VALUES = {
    "src.powerlaw_1.alpha": 1.7,
    "src.powerlaw_1.norm": 3e-4,
    "src.blackbodyrad_1.kT": 0.7,
    "src.blackbodyrad_1.norm": 10.0,
    "src.tbabs_1.nh": 0.2,
}


@pytest.fixture(scope="module")
def model(observations):
    return joint_model(observations)


def test_log_likelihood_is_the_sum_over_observations(model):
    per_obs = model.log_likelihood(VALUES, per_obs=True)

    assert set(per_obs) == {"PN", "MOS1", "MOS2"}
    np.testing.assert_allclose(sum(per_obs.values()), model.log_likelihood(VALUES), rtol=1e-12)


def test_log_likelihood_is_the_poisson_log_density(model):
    rates = model.forward(VALUES)
    data = model.arrays["data"]
    expected = sum(jax.scipy.stats.poisson.logpmf(data[name], rates[name]).sum() for name in rates)
    np.testing.assert_allclose(model.log_likelihood(VALUES), expected, rtol=1e-12)


def test_log_posterior_adds_the_log_prior(model):
    log_prior = sum(model.parameters[name].prior.log_prob(value) for name, value in VALUES.items())
    np.testing.assert_allclose(
        model.log_posterior_prob(VALUES), model.log_likelihood(VALUES) + log_prior, rtol=1e-12
    )


def test_out_of_support_is_minus_infinity(model):
    assert model.log_posterior_prob(VALUES | {"src.tbabs_1.nh": -1.0}) == -jnp.inf


def test_densities_check_their_names(model):
    missing = {k: v for k, v in VALUES.items() if k != "src.powerlaw_1.norm"}
    for density in (model.log_likelihood, model.log_posterior_prob):
        with pytest.raises(KeyError, match="Did you mean 'src.tbabs_1.nh'"):
            density(missing | {"src.tbabs_1.NH": 0.2})
        with pytest.raises(ValueError, match=r"No value for \['src.powerlaw_1.norm'\]"):
            density(missing)


def test_parameter_names_are_the_sorted_free_parameters(model):
    assert model.parameter_names == sorted(VALUES)


def test_flat_vector_round_trip(model):
    theta = model.dict_to_array(VALUES)
    values = model.array_to_dict(theta)

    assert theta.shape == (len(VALUES),)
    assert set(values) == set(VALUES)
    np.testing.assert_array_equal(model.dict_to_array(values), theta)


def test_densities_jit_and_vmap_over_flat_vectors(model):
    arrays = model.arrays

    @jax.jit
    def log_posterior(theta, arrays):
        return model.log_posterior_prob(model.array_to_dict(theta), arrays)

    theta = model.dict_to_array(VALUES)
    batch = jnp.stack([theta, theta * jnp.asarray([1.0, 1.1, 1.0, 0.9, 1.0])])
    batched = jax.vmap(log_posterior, in_axes=(0, None))(batch, arrays)

    assert batched.shape == (2,)
    np.testing.assert_allclose(batched[0], model.log_posterior_prob(VALUES), rtol=1e-12)


def test_an_unset_parameter_is_named(observations):
    model = Model()
    model.add(observations[0], (source_model() + Powerlaw()).named("src"))

    with pytest.raises(ValueError, match=r"src\.powerlaw_2\.alpha.*src\.powerlaw_2\.norm"):
        model.log_likelihood(VALUES)


def test_a_vector_prior_is_one_vector_coordinate(observations):
    """A factor per channel, from a vector prior, is sampled and packed with its shape."""
    import numpyro.distributions as dist

    pn = observations[0]
    n = len(pn.channels)
    k = DiagonalNode("k", to_param(dist.Uniform(np.full(n, 0.5), 1.5), 1.0), space=pn.channels)
    model = Model().add(pn, source_model(), k)

    assert np.shape(model.parameters["k.factor"].value) == (n,)
    theta = model.dict_to_array(VALUES | {"k.factor": np.ones(n)})
    assert theta.shape == (len(VALUES) + n,)
    assert model.array_to_dict(theta)["k.factor"].shape == (n,)
    assert np.isfinite(model.log_posterior_prob(model.array_to_dict(theta)))


def test_a_vector_prior_set_on_the_model_gives_a_vector_value(observations):
    import numpyro.distributions as dist

    pn = observations[0]
    n = len(pn.channels)
    model = Model().add(pn, source_model(), DiagonalNode("k", Param(1.0), space=pn.channels))
    model.set_parameters({"k.factor": dist.Uniform(np.full(n, 0.5), 1.5)})

    assert np.shape(model.parameters["k.factor"].value) == (n,)
    theta = model.dict_to_array(VALUES | {"k.factor": np.ones(n)})
    assert np.isfinite(model.log_posterior_prob(model.array_to_dict(theta)))
