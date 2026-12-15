"""Building a forward model: its paths and their labels, names, and parameters."""

import numpyro.distributions as dist
import pytest

from jaxspec.forward import Model
from jaxspec.graph.param import Param
from jaxspec.graph.walk import paths
from jaxspec.model.additive import Blackbodyrad, Powerlaw
from jaxspec.model.multiplicative import Tbabs


def source(name="src"):
    absorption = Tbabs(nh=dist.Uniform(0, 1))
    continuum = Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-5, 1e-2))
    return (absorption * continuum).named(name)


def names(model, label):
    return [node.name for node in paths(model.graph)[label]]


def test_a_path_goes_through_the_response_exposure_and_grouping(observations_by_name):
    pn = observations_by_name["PN"]
    model = Model().add(pn, source())

    assert list(paths(model.graph)) == ["PN/src/powerlaw_1"]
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
    assert list(paths(by_hand.graph)) == list(paths(model.graph))


def test_each_additive_component_is_a_contribution(observations_by_name):
    src = (Tbabs() * (Powerlaw() + Blackbodyrad())).named("src")
    model = Model().add(observations_by_name["PN"], src).add(observations_by_name["MOS1"], src)

    # Listed node by node: the contributions of the first component first.
    assert list(paths(model.graph)) == [
        "PN/src/powerlaw_1",
        "MOS1/src/powerlaw_1",
        "PN/src/blackbodyrad_1",
        "MOS1/src/blackbodyrad_1",
    ]
    # One node per use of a component, whatever the number of observations.
    assert (
        paths(model.graph)["PN/src/powerlaw_1"][1] is paths(model.graph)["MOS1/src/powerlaw_1"][1]
    )


def test_a_refused_path_leaves_the_model_as_it_was(observations_by_name):
    pn = observations_by_name["PN"]
    model = Model().add(pn, source())
    before = (set(model.graph), set(model.graph.edges(keys=True)), dict(model.parameters))
    arf, rmf = pn.response

    with pytest.raises(ValueError, match="cycle"):
        model.add_path(Powerlaw(name="new"), arf, rmf, arf, pn, label="loop")
    assert (set(model.graph), set(model.graph.edges(keys=True)), dict(model.parameters)) == before


def test_unnamed_models_get_a_name_and_names_are_unique(observations_by_name):
    pn, mos1 = observations_by_name["PN"], observations_by_name["MOS1"]
    component, unnamed = Powerlaw(), Tbabs() * Blackbodyrad()
    model = Model().add(pn, component).add(mos1, component).add(pn, unnamed)

    assert list(paths(model.graph)) == [
        "PN/model_1/powerlaw_1",
        "MOS1/model_1/powerlaw_1",
        "PN/model_2/blackbodyrad_1",
    ]
    model.add(mos1, source())
    with pytest.raises(ValueError, match="Two different models are named 'src'"):
        model.add(pn, source())


@pytest.mark.parametrize("order", ["src first", "sky first"])
def test_a_shared_parameter_is_one_node_named_after_the_first_path_added(
    observations_by_name, order
):
    alpha = Param(2.0, prior=dist.Uniform(0, 5))
    src = Powerlaw(alpha=alpha, norm=1e-3).named("src")
    sky = Powerlaw(alpha=alpha, norm=1e-4).named("sky")
    first, second = (src, sky) if order == "src first" else (sky, src)
    model = Model().add(observations_by_name["PN"], first).add(observations_by_name["MOS1"], second)

    named = f"{first.name}.powerlaw_1.alpha"
    assert named in model.parameters and model.parameters[named] is alpha
    assert f"{second.name}.powerlaw_1.alpha" not in model.parameters


def test_set_parameters_by_name_and_by_pattern(observations_by_name):
    model = Model().add(
        observations_by_name["PN"], (Tbabs() * (Powerlaw() + Blackbodyrad())).named("src")
    )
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


def test_a_copy_has_its_own_paths_and_the_same_parameters(observations_by_name):
    src = source()
    model = Model().add(observations_by_name["PN"], src)
    twin = model.copy().add(observations_by_name["MOS1"], src)

    assert list(paths(model.graph)) == ["PN/src/powerlaw_1"]
    assert len(paths(twin.graph)) == 2
    twin.set_parameters({"src.tbabs_1.nh": 0.3})
    assert model.parameters["src.tbabs_1.nh"].value == 0.3  # one Param, set in both
