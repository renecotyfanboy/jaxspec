"""Simulated spectra: batched parameters, noise, sharding."""

import chex
import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest

from jaxspec.forward import Model, Observation, fakeit, load_example_observations
from jaxspec.model.additive import Blackbodyrad, Diskbb, Powerlaw
from jaxspec.model.multiplicative import Tbabs


def draws(shape):
    rng = np.random.default_rng(42)
    return {
        "src.tbabs_1.nh": rng.uniform(0.1, 0.4, size=shape),
        "src.powerlaw_1.alpha": rng.uniform(1, 3, size=shape),
        "src.powerlaw_1.norm": rng.exponential(10 ** (-0.5), size=shape),
        "src.blackbodyrad_1.kT": rng.uniform(0.1, 3.0, size=shape),
        "src.blackbodyrad_1.norm": rng.exponential(10 ** (-3), size=shape),
    }


@pytest.fixture(scope="module")
def observations():
    return load_example_observations("NGC7793_ULX4_ALL")


def make_model(observations, names=("PN",)):
    src = (Tbabs() * (Powerlaw() + Blackbodyrad())).named("src")
    model = Model()
    for name in names:
        model.add(observations[name], src)
    return model


def test_fakeits_apply_stat(observations):
    model = make_model(observations)
    expected = fakeit(model, draws((8, 8, 8)), apply_stat=False)["PN"]
    assert expected.shape == (8, 8, 8, observations["PN"].groups.number.size)
    chex.assert_type(expected, float)
    chex.assert_type(fakeit(model, draws((8, 8, 8)))["PN"], int)


def test_fakeits_parallel(observations):
    from jax.sharding import NamedSharding, PartitionSpec

    sharding = NamedSharding(jax.make_mesh((4,), ("batch",)), PartitionSpec("batch"))
    values = jax.device_put(draws(16), sharding)
    model = make_model(observations)

    chex.assert_type(fakeit(model, values, apply_stat=False)["PN"], float)
    chex.assert_type(fakeit(model, values)["PN"], int)


def test_mock_observation(observations):
    for obs in observations.values():
        mock = Observation.mock(obs.response, exposure=1e5, name="mock")
        model = Model()
        model.add(mock, (Tbabs() * Powerlaw()).named("src"))
        spectra = fakeit(model, {"src.powerlaw_1.alpha": jnp.full(3, 1.7)})["mock"]
        assert spectra.shape == (3, len(mock.channels))


def test_partial_values_use_initial_values(observations):
    """Missing parameters take their initial value."""
    model = make_model(observations)
    complete = draws(4)
    partial = {k: v for k, v in complete.items() if k != "src.blackbodyrad_1.norm"}
    partial_rates = fakeit(model, partial, apply_stat=False)["PN"]
    complete["src.blackbodyrad_1.norm"] = np.full(4, 1.0)  # the initial value
    np.testing.assert_allclose(
        np.asarray(partial_rates), np.asarray(fakeit(model, complete, apply_stat=False)["PN"])
    )


def test_a_fixed_parameter_takes_the_value_given(observations):
    model = Model()
    model.add(observations["PN"], (Tbabs(nh=0.1) * Powerlaw(alpha=2.0, norm=1e-3)).named("src"))
    once = fakeit(model, {}, apply_stat=False)["PN"]
    given = fakeit(model, {"src.tbabs_1.nh": np.array([0.1, 0.5])}, apply_stat=False)["PN"]

    # In a batch, the product runs another kernel: the same counts, to the rounding.
    np.testing.assert_allclose(given[0], once, rtol=1e-12)
    assert not np.allclose(given[1], once)


def test_fixed_parameters_alone_keep_their_batch_axes(observations):
    model = Model()
    model.add(observations["PN"], (Tbabs(nh=0.1) * Powerlaw(alpha=2.0, norm=1e-3)).named("src"))
    once = fakeit(model, {}, apply_stat=False)["PN"]

    expected = fakeit(model, {"src.powerlaw_1.alpha": np.full((5, 2), 2.0)}, apply_stat=False)
    assert expected["PN"].shape == (5, 2, *once.shape)
    np.testing.assert_allclose(expected["PN"][3, 1], once, rtol=1e-12)


def test_prior_samples_simulate_with_derived_quantities(observations):
    """Derived quantities are outputs among the draws, not values to set."""
    src = (
        Tbabs(nh=dist.Uniform(0.1, 0.4))
        * (
            Powerlaw(alpha=dist.Uniform(1, 3), norm=1e-3)
            + Diskbb(Tin=dist.Uniform(0.5, 2.0), norm=1e-4)
        )
    ).named("src")
    model = Model()
    model.add(observations["PN"], src)
    samples = model.prior_samples(num_samples=4)

    assert "derived.src.diskbb_1.norm_xspec" in samples
    expected = fakeit(model, samples, apply_stat=False)["PN"]
    free = {name: samples[name] for name in model.parameter_names}
    np.testing.assert_array_equal(expected, fakeit(model, free, apply_stat=False)["PN"])
    assert expected.shape == (4, observations["PN"].groups.number.size)


def test_no_values_simulate_at_the_values_of_the_parameters(observations):
    model = make_model(observations)

    np.testing.assert_array_equal(fakeit(model, {}, apply_stat=False)["PN"], model.forward()["PN"])


def test_unknown_parameter_raises(observations):
    with pytest.raises(KeyError, match="Did you mean"):
        fakeit(make_model(observations), {"src.powerlaw_1.alpah": np.ones(2)})


def test_fakeit_noise_is_independent_across_observations(observations):
    """Each observation draws its own noise, even two observations of the same data."""
    obs = observations["PN"]
    first = Observation.mock(obs.response, exposure=5e4, name="first")
    second = Observation.mock(obs.response, exposure=5e4, name="second")
    model = Model()
    src = (Tbabs() * Powerlaw()).named("src")
    model.add(first, src)
    model.add(second, src)
    values = {"src.tbabs_1.nh": 0.2, "src.powerlaw_1.alpha": 1.7, "src.powerlaw_1.norm": 1e-2}

    expected = np.asarray(fakeit(model, values, apply_stat=False)["first"])
    noisy = fakeit(model, values, rng_key=0)
    a, b = np.asarray(noisy["first"]), np.asarray(noisy["second"])

    assert not np.array_equal(a, b)
    scale = np.sqrt(np.maximum(expected, 1e-9))
    assert abs(np.corrcoef((a - expected) / scale, (b - expected) / scale)[0, 1]) < 0.2
