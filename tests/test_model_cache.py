"""What a Model keeps between evaluations: its evaluated graph and its compiled functions,
rebuilt when a path is added or a parameter set, built outside any trace, and left out of
copies and pickles."""

import copy
import pickle

import jax
import numpy as np
import numpyro.distributions as dist
import pytest

from jaxspec.forward import Model
from jaxspec.model.additive import Blackbodyrad
from jaxspec.model.multiplicative import Tbabs

VALUES = {"src.tbabs_1.nh": 0.5, "src.blackbodyrad_1.kT": 0.3, "src.blackbodyrad_1.norm": 1.0}


def make_model(obs):
    src = Tbabs(nh=dist.Uniform(0, 1)) * Blackbodyrad(
        kT=dist.Uniform(0.1, 3.0), norm=dist.LogUniform(1e-2, 1e2)
    )
    return Model().add(obs, src.named("src"))


def test_setting_a_parameter_recompiles_what_depends_on_it(observations_by_name):
    model = make_model(observations_by_name["PN"])
    before = model.log_posterior_prob(VALUES)
    model.set_parameters({"src.tbabs_1.nh": dist.Uniform(0, 2)})  # a prior twice as wide

    np.testing.assert_allclose(model.log_posterior_prob(VALUES), before - np.log(2), rtol=1e-12)
    model.set_parameters({"src.tbabs_1.nh": 0.5})  # fixed: no longer a free parameter
    assert "src.tbabs_1.nh" not in model.parameter_names


def test_adding_a_path_rebuilds_the_evaluated_graph(observations_by_name):
    model = make_model(observations_by_name["PN"])
    assert set(model.forward(VALUES)) == {"PN"}

    model.add(observations_by_name["MOS1"], model.spectral_models["src"])
    assert set(model.forward(VALUES)) == {"PN", "MOS1"}
    assert set(model.arrays["data"]) == {"PN", "MOS1"}


def test_a_first_evaluation_inside_jit_caches_no_tracer(observations_by_name):
    model = make_model(observations_by_name["PN"])
    total = jax.jit(lambda values: model.forward(values)["PN"].sum())(VALUES)
    np.testing.assert_allclose(model.forward(VALUES)["PN"].sum(), total, rtol=1e-12)

    model = make_model(observations_by_name["PN"])
    theta = model.dict_to_array(VALUES)
    log_prob = jax.jit(lambda theta: model.log_posterior_prob(model.array_to_dict(theta)))(theta)
    np.testing.assert_allclose(model.log_posterior_prob(VALUES), log_prob, rtol=1e-12)


@pytest.mark.parametrize(
    "clone",
    [copy.deepcopy, lambda model: pickle.loads(pickle.dumps(model))],
    ids=["deepcopy", "pickle"],
)
def test_a_clone_of_an_evaluated_model_evaluates(observations_by_name, clone):
    model = make_model(observations_by_name["PN"])
    expected = model.forward(VALUES)["PN"]
    model.log_likelihood(VALUES)  # something compiled

    np.testing.assert_array_equal(clone(model).forward(VALUES)["PN"], expected)


def test_the_bands_of_a_spectral_model_share_the_arrays_of_its_components():
    """Each band of a flux has its compiled run, but the tables of the components are sent
    once for all of them."""
    model = (Tbabs(nh=0.1) * Blackbodyrad(kT=1.0, norm=1.0)).named("m")
    model.integrated_flux(0.5, 2.0)
    model.integrated_flux(2.0, 10.0)
    first, second = (band[1] for band in model._bands.values())

    def sent(arrays):
        return {id(x) for node in arrays for x in node}

    assert sent(first) and sent(first) == sent(second)
