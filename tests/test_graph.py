"""Building a forward model: its paths and their labels, names, and parameters."""

import networkx as nx
import numpy as np
import numpyro.distributions as dist
import pytest

from jaxspec.forward import Model, Observation, Response, load_example_observations
from jaxspec.graph.param import Param
from jaxspec.graph.walk import labels, path_of
from jaxspec.model.additive import Blackbodyrad, Powerlaw
from jaxspec.model.multiplicative import Tbabs


@pytest.fixture(scope="module")
def observations():
    return load_example_observations("NGC7793_ULX4_ALL")


def source(name="src"):
    absorption = Tbabs(nh=dist.Uniform(0, 1))
    continuum = Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-5, 1e-2))
    return (absorption * continuum).named(name)


def names(model, label):
    return [node.name for node in path_of(model.graph, label)]


def test_a_path_goes_through_the_response_exposure_and_grouping(observations):
    pn = observations["PN"]
    model = Model().add(pn, source())

    assert labels(model.graph) == ["PN/src/powerlaw_1"]
    assert names(model, "PN/src/powerlaw_1") == [
        "src.powerlaw_1",
        "src.tbabs_1",
        "PN_arf",
        "PN_rmf",
        "PN_exposure",
        "PN_grouping",
        "PN",
    ]
    by_hand = Model().add_path(source(), *pn.response, pn.exposure, pn.grouping, pn)
    assert labels(by_hand.graph) == labels(model.graph)


def test_each_additive_component_is_a_contribution(observations):
    src = (Tbabs() * (Powerlaw() + Blackbodyrad())).named("src")
    model = Model().add(observations["PN"], src).add(observations["MOS1"], src)

    # Listed node by node: the contributions of the first component first.
    assert labels(model.graph) == [
        "PN/src/powerlaw_1",
        "MOS1/src/powerlaw_1",
        "PN/src/blackbodyrad_1",
        "MOS1/src/blackbodyrad_1",
    ]
    # One node per use of a component, whatever the number of observations.
    assert (
        path_of(model.graph, "PN/src/powerlaw_1")[1]
        is path_of(model.graph, "MOS1/src/powerlaw_1")[1]
    )


def test_duplicate_paths_and_cycles_are_refused(observations):
    pn, src = observations["PN"], source()
    model = Model().add(pn, src)

    with pytest.raises(ValueError, match="already in the model"):
        model.add(pn, src)
    arf, rmf = pn.response
    with pytest.raises(ValueError, match="cycle"):
        model.add_path(Powerlaw(), arf, rmf, arf, pn, label="loop")


def test_a_refused_path_leaves_the_model_as_it_was(observations):
    pn = observations["PN"]
    model = Model().add(pn, source())
    before = (set(model.graph), set(model.graph.edges(keys=True)), dict(model.parameters))
    arf, rmf = pn.response

    with pytest.raises(ValueError, match="cycle"):
        model.add_path(Powerlaw(name="new"), arf, rmf, arf, pn, label="loop")
    assert (set(model.graph), set(model.graph.edges(keys=True)), dict(model.parameters)) == before


def test_unnamed_models_get_a_name_and_names_are_unique(observations):
    pn, mos1 = observations["PN"], observations["MOS1"]
    component, unnamed = Powerlaw(), Tbabs() * Blackbodyrad()
    model = Model().add(pn, component).add(mos1, component).add(pn, unnamed)

    assert labels(model.graph) == [
        "PN/model_1/powerlaw_1",
        "MOS1/model_1/powerlaw_1",
        "PN/model_2/blackbodyrad_1",
    ]
    model.add(mos1, source())
    with pytest.raises(ValueError, match="Two different models are named 'src'"):
        model.add(pn, source())


@pytest.mark.parametrize("order", ["src first", "sky first"])
def test_a_shared_parameter_is_one_node_named_after_the_first_path_added(observations, order):
    alpha = Param(2.0, prior=dist.Uniform(0, 5))
    src = Powerlaw(alpha=alpha, norm=1e-3).named("src")
    sky = Powerlaw(alpha=alpha, norm=1e-4).named("sky")
    first, second = (src, sky) if order == "src first" else (sky, src)
    model = Model().add(observations["PN"], first).add(observations["MOS1"], second)

    named = f"{first.name}.powerlaw_1.alpha"
    assert named in model.parameters and model.parameters[named] is alpha
    assert f"{second.name}.powerlaw_1.alpha" not in model.parameters


def test_set_parameters_by_name_and_by_pattern(observations):
    model = Model().add(observations["PN"], (Tbabs() * (Powerlaw() + Blackbodyrad())).named("src"))
    model.set_parameters({"src.tbabs_1.nh": 0.1, "*.norm": dist.LogUniform(1e-6, 1.0)})
    parameters = model.parameters

    assert parameters["src.tbabs_1.nh"].fixed and parameters["src.tbabs_1.nh"].value == 0.1
    assert all(
        isinstance(parameters[f"src.{c}.norm"].prior, dist.LogUniform)
        for c in ("powerlaw_1", "blackbodyrad_1")
    )
    with pytest.raises(KeyError, match="Did you mean 'src.tbabs_1.nh'"):
        model.set_parameters({"src.tbabs.nh": 0.2})
    with pytest.raises(KeyError, match="no parameter"):
        model.set_parameters({"*.temperature": 1.0})


def test_a_copy_has_its_own_paths_and_the_same_parameters(observations):
    src = source()
    model = Model().add(observations["PN"], src)
    twin = model.copy().add(observations["MOS1"], src)

    assert labels(model.graph) == ["PN/src/powerlaw_1"]
    assert len(labels(twin.graph)) == 2
    twin.set_parameters({"src.tbabs_1.nh": 0.3})
    assert model.parameters["src.tbabs_1.nh"].value == 0.3  # one Param, set in both


def test_a_response_without_arf(observations):
    pn = observations["PN"]
    rmf_only = Observation(
        pn.counts, pn.channels, exposure=1.0, response=Response(None, pn.response.rmf), name="raw"
    )
    model = Model().add(rmf_only, source())

    assert "PN_arf" not in names(model, "raw/src/powerlaw_1")
    assert np.all(np.isfinite(model.forward()["raw"]))


def test_spaces_that_do_not_match_are_named(observations):
    model = Model().add(observations["MOS1"], source(), instrument=observations["PN"].response)

    with pytest.raises(TypeError, match="PN_rmf gives .* channels, MOS1_exposure takes"):
        model.forward()


def test_the_graph_is_a_dag_drawn_with_its_plan(observations):
    model = Model().add(observations["PN"], source())

    assert nx.is_directed_acyclic_graph(model.graph)
    assert model.plan() == "PN/src/powerlaw_1: src.powerlaw_1 on 2067 bins"
    assert all(node.name in model.to_mermaid() for node in model.graph)
