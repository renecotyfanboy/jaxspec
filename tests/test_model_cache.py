"""The compiled evaluation a Model keeps: rebuilt when its settings change, built outside
any trace, and left out of copies and pickles."""

import copy
import pickle

import jax
import numpy as np
import numpyro.distributions as dist
import pytest

from jax.experimental.sparse import BCOO

from jaxspec.forward import Model, load_example_observations
from jaxspec.model.additive import Blackbodyrad
from jaxspec.model.multiplicative import Tbabs

VALUES = {"src.tbabs_1.nh": 0.5, "src.blackbodyrad_1.kT": 0.3, "src.blackbodyrad_1.norm": 1.0}


@pytest.fixture(scope="module")
def pn():
    return load_example_observations("NGC7793_ULX4_ALL")["PN"]


def make_model(pn, **settings):
    src = Tbabs(nh=dist.Uniform(0, 1)) * Blackbodyrad(
        kT=dist.Uniform(0.1, 3.0), norm=dist.LogUniform(1e-2, 1e2)
    )
    model = Model(**settings)
    model.add(pn, src.named("src"))
    return model


def test_settings_changed_after_an_evaluation_apply(pn):
    model = make_model(pn)
    coarse = model.forward(VALUES)["PN"]
    model.n_points, model.sparse = 20, True
    fine = make_model(pn, n_points=20)

    assert not np.allclose(model.forward(VALUES)["PN"], coarse, rtol=1e-4)
    np.testing.assert_allclose(model.forward(VALUES)["PN"], fine.forward(VALUES)["PN"], rtol=1e-12)
    np.testing.assert_allclose(model.log_likelihood(VALUES), fine.log_likelihood(VALUES))
    leaves = jax.tree.leaves(model.arrays, is_leaf=lambda x: isinstance(x, BCOO))
    assert any(isinstance(leaf, BCOO) for leaf in leaves)


def test_a_first_evaluation_inside_jit_caches_no_tracer(pn):
    model = make_model(pn)
    total = jax.jit(lambda values: model.forward(values)["PN"].sum())(VALUES)
    np.testing.assert_allclose(model.forward(VALUES)["PN"].sum(), total, rtol=1e-12)

    model = make_model(pn)
    theta = model.dict_to_array(VALUES)
    log_prob = jax.jit(lambda theta: model.log_posterior_prob(model.array_to_dict(theta)))(theta)
    np.testing.assert_allclose(model.log_posterior_prob(VALUES), log_prob, rtol=1e-12)


@pytest.mark.parametrize(
    "clone",
    [copy.deepcopy, lambda model: pickle.loads(pickle.dumps(model))],
    ids=["deepcopy", "pickle"],
)
def test_a_clone_of_an_evaluated_model_evaluates(pn, clone):
    model = make_model(pn)
    expected = model.forward(VALUES)["PN"]

    np.testing.assert_array_equal(clone(model).forward(VALUES)["PN"], expected)
