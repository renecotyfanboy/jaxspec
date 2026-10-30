"""What a Model keeps between evaluations: its evaluated graph and its compiled functions,
rebuilt when a path is added or a parameter set, built outside any trace, and left out of
copies and pickles."""

import copy
import pickle

import jax
import numpy as np
import numpyro.distributions as dist
import pytest

from jaxspec.forward import Model, load_example_observations
from jaxspec.model.additive import Blackbodyrad
from jaxspec.model.multiplicative import Tbabs

VALUES = {"src.tbabs_1.nh": 0.5, "src.blackbodyrad_1.kT": 0.3, "src.blackbodyrad_1.norm": 1.0}


@pytest.fixture(scope="module")
def observations():
    return load_example_observations("NGC7793_ULX4_ALL")


def make_model(obs):
    src = Tbabs(nh=dist.Uniform(0, 1)) * Blackbodyrad(
        kT=dist.Uniform(0.1, 3.0), norm=dist.LogUniform(1e-2, 1e2)
    )
    return Model().add(obs, src.named("src"))


def test_setting_a_parameter_recompiles_what_depends_on_it(observations):
    model = make_model(observations["PN"])
    before = model.log_posterior_prob(VALUES)
    model.set_parameters({"src.tbabs_1.nh": dist.Uniform(0, 2)})  # a prior twice as wide

    np.testing.assert_allclose(model.log_posterior_prob(VALUES), before - np.log(2), rtol=1e-12)
    model.set_parameters({"src.tbabs_1.nh": 0.5})  # fixed: no longer a free parameter
    assert "src.tbabs_1.nh" not in model.parameter_names


def test_adding_a_path_rebuilds_the_evaluated_graph(observations):
    model = make_model(observations["PN"])
    assert set(model.forward(VALUES)) == {"PN"}

    model.add(observations["MOS1"], model.spectral_models["src"])
    assert set(model.forward(VALUES)) == {"PN", "MOS1"}
    assert set(model.arrays["data"]) == {"PN", "MOS1"}


def test_a_first_evaluation_inside_jit_caches_no_tracer(observations):
    model = make_model(observations["PN"])
    total = jax.jit(lambda values: model.forward(values)["PN"].sum())(VALUES)
    np.testing.assert_allclose(model.forward(VALUES)["PN"].sum(), total, rtol=1e-12)

    model = make_model(observations["PN"])
    theta = model.dict_to_array(VALUES)
    log_prob = jax.jit(lambda theta: model.log_posterior_prob(model.array_to_dict(theta)))(theta)
    np.testing.assert_allclose(model.log_posterior_prob(VALUES), log_prob, rtol=1e-12)


@pytest.mark.parametrize(
    "clone",
    [copy.deepcopy, lambda model: pickle.loads(pickle.dumps(model))],
    ids=["deepcopy", "pickle"],
)
def test_a_clone_of_an_evaluated_model_evaluates(observations, clone):
    model = make_model(observations["PN"])
    expected = model.forward(VALUES)["PN"]
    model.log_likelihood(VALUES)  # something compiled

    np.testing.assert_array_equal(clone(model).forward(VALUES)["PN"], expected)
