"""The inference interface of a forward model: densities and flat parameter vectors, as
used by the fitters and by external samplers."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import pytest

from conftest import joint_model, source_model, split_model

from jaxspec.forward import Model, Observation
from jaxspec.model.additive import Powerlaw

VALUES = {
    "src.powerlaw_1.alpha": 1.7,
    "src.powerlaw_1.norm": 3e-4,
    "src.blackbodyrad_1.kT": 0.7,
    "src.blackbodyrad_1.norm": 10.0,
    "src.tbabs_1.nh": 0.2,
}


def half(x):
    return 0.5 * x


@pytest.fixture(scope="module")
def model(observations):
    return joint_model(observations)


@pytest.fixture(scope="module")
def pn_background(observations):
    pn = observations[0]
    return Observation.from_file(pn.background_file, response=pn.response, name="PN_bkg")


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
        with pytest.raises(ValueError, match="'PN_exposure.factor' is fixed"):
            density(VALUES | {"PN_exposure.factor": 1.0})


def test_densities_accept_aliases(observations):
    model = split_model(observations[:2])
    values = VALUES | {"src_MOS1.powerlaw_1.norm": 2e-4}
    aliased = {k.replace("src.tbabs", "src_MOS1.tbabs"): v for k, v in values.items()}

    assert model.log_likelihood(aliased) == model.log_likelihood(values)
    assert model.log_posterior_prob(aliased) == model.log_posterior_prob(values)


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


def test_a_link_is_not_a_coordinate(observations):
    """A linked parameter is computed, not sampled: it is no sampler coordinate."""
    model = joint_model(observations[:1])
    model.parameters.link("src.blackbodyrad_1.norm", half, "src.powerlaw_1.norm")

    assert "src.blackbodyrad_1.norm" not in model.parameter_names
    assert model.dict_to_array(VALUES).shape == (len(VALUES) - 1,)

    free = {k: v for k, v in VALUES.items() if k != "src.blackbodyrad_1.norm"}
    trace = numpyro.handlers.trace(
        numpyro.handlers.substitute(model.numpyro_model, data=free)
    ).get_trace()
    assert trace["src.blackbodyrad_1.norm"]["type"] == "deterministic"
    np.testing.assert_allclose(trace["src.blackbodyrad_1.norm"]["value"], 0.5 * 3e-4)


def test_vector_parameters_round_trip(observations, pn_background):
    """A latent background is one vector coordinate, packed flat and unpacked in shape."""
    pn = observations[0]
    model = joint_model([pn])
    model.add_background(pn, pn_background, None)
    n_groups = len(pn.groups)
    values = VALUES | {"PN_background.counts": np.arange(1.0, n_groups + 1)}

    theta = model.dict_to_array(values)
    assert theta.shape == (len(VALUES) + n_groups,)
    np.testing.assert_array_equal(
        model.array_to_dict(theta)["PN_background.counts"], values["PN_background.counts"]
    )
    assert set(model.log_likelihood(values, per_obs=True)) == {"PN", "PN_bkg"}
    assert np.isfinite(model.log_posterior_prob(values))


def test_a_fixed_background_creates_no_site(observations, pn_background):
    pn = observations[0]
    model = joint_model([pn])
    model.add_background(pn, pn_background, "fixed")

    trace = numpyro.handlers.trace(
        numpyro.handlers.substitute(model.numpyro_model, data=VALUES)
    ).get_trace()
    assert not any("background" in site for site in trace)
    assert model.parameter_names == sorted(VALUES)


def test_an_unset_parameter_is_named(observations):
    model = Model()
    model.add(observations[0], (source_model() + Powerlaw()).named("src"))

    with pytest.raises(ValueError, match=r"src\.powerlaw_2\.alpha.*src\.powerlaw_2\.norm"):
        model.log_likelihood(VALUES)


def test_a_vector_prior_is_one_vector_coordinate(observations):
    """A factor per channel, from a vector prior, is sampled and packed with its shape."""
    import numpyro.distributions as dist

    from jaxspec.model import Scale

    pn = observations[0]
    n = len(pn.channels)
    model = Model()
    k = Scale(factor=dist.Uniform(np.full(n, 0.5), 1.5), name="k")
    model.add_path(source_model(), pn.response, k, pn.exposure, pn)

    assert np.shape(model.parameters["k.factor"].value) == (n,)
    theta = model.dict_to_array(VALUES | {"k.factor": np.ones(n)})
    assert theta.shape == (len(VALUES) + n,)
    assert model.array_to_dict(theta)["k.factor"].shape == (n,)
    assert np.isfinite(model.log_posterior_prob(model.array_to_dict(theta)))


def test_a_vector_prior_set_in_the_table_gives_a_vector_row(observations):
    import numpyro.distributions as dist

    from jaxspec.model import Scale

    pn = observations[0]
    n = len(pn.channels)
    model = Model()
    model.add_path(source_model(), pn.response, Scale(factor=1.0, name="k"), pn.exposure, pn)
    model.parameters.set_priors({"k.factor": dist.Uniform(np.full(n, 0.5), 1.5)})

    assert np.shape(model.parameters["k.factor"].value) == (n,)
    theta = model.dict_to_array(VALUES | {"k.factor": np.ones(n)})
    assert np.isfinite(model.log_posterior_prob(model.array_to_dict(theta)))


def test_a_link_need_not_be_traceable_to_evaluate(observations):
    """forward computes links on the host: a numpy link works outside a compiled fit."""
    model = joint_model(observations[:1])
    model.parameters.link("src.blackbodyrad_1.kT", lambda a: np.sqrt(a), "src.powerlaw_1.alpha")

    free = {k: v for k, v in VALUES.items() if k != "src.blackbodyrad_1.kT"}
    assert np.all(np.isfinite(model.forward(free)["PN"]))
