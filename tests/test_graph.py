"""Building a forward graph: path checks, names, background recipes, parameters."""

import jax
import networkx as nx
import numpy as np
import numpyro.distributions as dist
import pytest

from jaxspec.forward import Instrument, Model, Observation, load_example_observations
from jaxspec.model.abc import SpectralModel
from jaxspec.model.additive import Powerlaw
from jaxspec.model.background import Counts
from jaxspec.model.instrument import ConstantGain, Scale
from jaxspec.model.multiplicative import Tbabs
from jaxspec.model.node import Param


@pytest.fixture(scope="module")
def observations():
    return load_example_observations("NGC7793_ULX4_ALL")


@pytest.fixture(scope="module")
def backgrounds(observations):
    return {
        name: Observation.from_file(obs.background_file, response=obs.response, name=f"{name}_bkg")
        for name, obs in observations.items()
    }


def test_add_is_add_path_through_the_header_response(observations):
    obs = observations["PN"]
    src = (Tbabs() * Powerlaw()).named("src")
    shortcut, explicit = Model(), Model()
    shortcut.add(obs, src)
    explicit.add_path(src, obs.response, obs.exposure, obs)

    assert list(shortcut.graph.edges(keys=True)) == list(explicit.graph.edges(keys=True))


def test_a_response_without_arf_is_its_grid_and_rmf(observations):
    """``(grid, rmf)`` makes an instrument without ARF, the same as the raw nodes."""
    grid, rmf = observations["PN"].response.grid, observations["PN"].response.rmf
    obs = Observation.mock((grid, rmf), 1e4, name="noarf")
    src = Powerlaw().named("src")
    shortcut, raw = Model(), Model()
    shortcut.add(obs, src)
    raw.add_path(src, grid, None, rmf, obs.exposure, obs)  # None nodes are skipped

    assert obs.response.arf is None and obs.response.name == "noarf_response"
    np.testing.assert_array_equal(raw.forward()["noarf"], shortcut.forward()["noarf"])


def test_a_node_that_cannot_take_its_input_is_named(observations):
    obs = observations["PN"]
    grid, arf, rmf = obs.response.grid, obs.response.arf, obs.response.rmf
    model = Model()

    with pytest.raises(TypeError, match="RMF"):
        model.add_path(Powerlaw(), rmf, obs.exposure, obs)  # no grid: a model is not a flux
    with pytest.raises(TypeError, match="Observation 'MOS1'"):
        model.add_path(Powerlaw(), grid, arf, rmf, obs.exposure, observations["MOS1"])
    with pytest.raises(TypeError, match="observation it ends at"):
        model.add_path(Powerlaw(), grid, arf)
    with pytest.raises(TypeError, match=r"ConstantGain is an instrument effect.*Instrument\("):
        model.add_path(Powerlaw(), ConstantGain(), obs.response, obs.exposure, obs)


def test_duplicate_paths_and_cycles_are_refused(observations, backgrounds):
    obs, bkg = observations["PN"], backgrounds["PN"]
    model = Model()
    src = Powerlaw().named("src")
    model.add(obs, src)
    with pytest.raises(ValueError, match="already exists"):
        model.add(obs, src)

    model.add(bkg, src, label="bkg")
    model.add_path(bkg, Scale(factor=1.0), obs)
    with pytest.raises(ValueError, match="cycle"):
        model.add_path(obs, Scale(factor=1.0), bkg)


def test_a_refused_path_leaves_the_model_as_it_was(observations, backgrounds):
    """No node, edge or parameter of a refused path stays, whichever check refuses it."""
    obs, bkg, mos = observations["PN"], backgrounds["PN"], observations["MOS1"]
    src = Powerlaw(alpha=dist.Uniform(0, 5)).named("src")
    model = Model()
    model.add(obs, src)
    model.add(bkg, Powerlaw(alpha=dist.Uniform(0, 5)).named("nxb"))
    model.add_path(bkg, Scale(factor=obs.background_ratio(bkg)), obs)

    def state():
        return list(model.graph.nodes), list(model.graph.edges(keys=True)), model.parameters.names

    before = state()
    gain = ConstantGain(factor=dist.Uniform(0.8, 1.2))
    refused = {
        "already exists": lambda: model.add(obs, src, Instrument(obs.response, gain, name="cal")),
        "cycle": lambda: model.add_path(obs, Scale(factor=dist.Uniform(0, 1)), bkg),
        "unique": lambda: model.add(
            mos,
            Powerlaw(alpha=dist.Uniform(0, 5)).named("sky"),
            Instrument(mos.response, name="src"),
        ),
        # The latent counts are added, then their measured counts are refused a taken name.
        "'PN_bkg'": lambda: model.add_background(obs, bkg, None),
    }
    for match, add in refused.items():
        with pytest.raises(ValueError, match=match):
            add()
        assert state() == before

    model.add(mos, src)
    assert model.parameters.free == ["src.powerlaw_1.alpha", "nxb.powerlaw_1.alpha"]


def test_a_bare_component_is_wrapped_once_per_model(observations):
    """Added again to an observation, it is refused like a named model; added to several,
    it is one source."""
    powerlaw = Powerlaw(alpha=dist.Uniform(0, 5))
    model = Model()
    model.add(observations["PN"], powerlaw)
    with pytest.raises(ValueError, match="'PN/model_1' already exists"):
        model.add(observations["PN"], powerlaw)
    model.add(observations["MOS1"], powerlaw)

    (wrapper,) = [node for node in model.graph if isinstance(node, SpectralModel)]
    assert model.name(wrapper) == "model_1" and model.graph.out_degree(wrapper) == 2


def test_fallback_and_explicit_names(observations):
    model = Model()
    model.add(Observation.mock(Instrument(observations["PN"].response), 1e4), Tbabs() * Powerlaw())

    names = {model.name(node) for node in model.graph}
    assert {"model_1", "obs_1", "instrument_1"} <= names
    assert model.parameters.names[:3] == [
        "model_1.tbabs_1.nh",
        "model_1.powerlaw_1.alpha",
        "model_1.powerlaw_1.norm",
    ]
    with pytest.raises(ValueError, match="unique"):
        model.add(Observation.mock(observations["PN"].response, 1e4), Powerlaw().named("model_1"))


@pytest.mark.parametrize("order", ["src first", "sky first"])
def test_a_shared_parameter_is_one_row_named_after_the_first_path_added(observations, order):
    src = (Tbabs() * Powerlaw()).named("src")
    sky = (Tbabs(nh=src.tbabs_1.nh) * Powerlaw()).named("sky")
    model = Model()
    pairs = [(observations["PN"], src), (observations["MOS1"], sky)]
    for obs, source in pairs if order == "src first" else pairs[::-1]:
        model.add(obs, source)

    first, other = ("src", "sky") if order == "src first" else ("sky", "src")
    assert f"{other}.tbabs_1.nh" not in model.parameters.names
    assert model.parameters.aliases[f"{other}.tbabs_1.nh"] == f"{first}.tbabs_1.nh"


def test_edits_survive_adding_paths(observations):
    src = Powerlaw().named("src")
    model = Model()
    model.add(observations["PN"], src)
    model.parameters.set_priors({"src.powerlaw_1.alpha": dist.Uniform(0, 5)})
    model.add(observations["MOS1"], src)

    assert model.parameters.free == ["src.powerlaw_1.alpha"]


def test_an_add_never_renames_a_row(observations):
    src = (Tbabs() * Powerlaw()).named("src")
    sky = (Tbabs(nh=src.tbabs_1.nh) * Powerlaw()).named("sky")
    model = Model()
    model.add(observations["MOS1"], sky)
    model.parameters.set_priors({"sky.tbabs_1.nh": dist.Uniform(0, 1)})
    model.add(observations["PN"], src)  # src, built first, holds the same Param

    assert model.parameters.free == ["sky.tbabs_1.nh"]
    prior = model.parameters["sky.tbabs_1.nh"].prior
    assert isinstance(prior, dist.Uniform) and (prior.low, prior.high) == (0, 1)


def test_a_shared_effect_is_named_after_the_first_instrument_added(observations):
    obs = observations["PN"]
    gain = ConstantGain(factor=dist.Uniform(0.8, 1.2))
    model = Model()
    model.add(obs, Powerlaw().named("src"), Instrument(obs.response, gain, name="z_cal"))
    model.parameters.fix("z_cal.constantgain_1.factor", value=1.0)
    model.add(obs, Powerlaw().named("sky"), Instrument(obs.response, gain, name="a_cal"))

    assert model.parameters.aliases["a_cal.constantgain_1.factor"] == "z_cal.constantgain_1.factor"
    assert model.parameters["z_cal.constantgain_1.factor"].fixed


def test_a_held_table_stays_the_table_of_the_model(observations):
    src = (Tbabs(nh=dist.Uniform(0, 1)) * Powerlaw()).named("src")
    model = Model()
    model.add(observations["PN"], src)
    table = model.parameters
    model.forward()
    model.add(observations["MOS1"], src)
    table.fix("src.tbabs_1.nh", value=0.5)

    assert table is model.parameters
    assert model.parameters["src.tbabs_1.nh"].fixed
    assert set(model.forward()) == {"PN", "MOS1"}


def test_a_copy_has_its_own_table(observations):
    src = (Tbabs(nh=dist.Uniform(0, 1)) * Powerlaw()).named("src")
    model = Model()
    model.add(observations["PN"], src)
    model.parameters.set_priors({"src.powerlaw_1.alpha": dist.Uniform(0, 5)})
    copy = model.copy()
    copy.parameters.fix("src.tbabs_1.nh")
    model.add(observations["MOS1"], src)

    assert copy.parameters.free == ["src.powerlaw_1.alpha"]
    assert model.parameters.free == ["src.tbabs_1.nh", "src.powerlaw_1.alpha"]
    assert "MOS1_exposure.factor" not in copy.parameters.names


def test_counts_keep_their_param_out_of_the_leaves(observations):
    counts = Counts(np.ones(len(observations["PN"].groups)), observations["PN"].groups)

    assert not any(isinstance(leaf, Param) for leaf in jax.tree.leaves(counts))


def test_own_background_is_its_paths_plus_a_scaled_edge(observations, backgrounds):
    obs, bkg = observations["PN"], backgrounds["PN"]
    model = Model()
    model.add(bkg, Powerlaw().named("nxb"))
    model.add_background(obs, bkg)

    ratio = next(n for n in model.graph if model.name(n) == "PN_background_ratio")
    assert list(model.graph.out_edges(bkg)) == [(bkg, ratio)]
    np.testing.assert_array_equal(ratio.factor.value, obs.background_ratio(bkg))
    assert set(model.observations) == {"PN", "PN_bkg"}


def test_latent_background(observations, backgrounds):
    obs, bkg = observations["PN"], backgrounds["PN"]
    model = Model()
    model.add(obs, Powerlaw().named("src"))
    model.add_background(obs, bkg, None)

    latent = next(n for n in model.graph if isinstance(n, Counts))
    assert latent.counts.value.shape == (len(obs.groups),)
    assert model.parameters.free == ["PN_background.counts"]
    assert set(model.observations) == {"PN", "PN_bkg"}
    measured = obs.grouping @ bkg.counts
    np.testing.assert_array_equal(model.observations["PN_bkg"].grouped_counts, measured)
    # A weak prior of mean counts + 1: the measured counts constrain them once, as PN_bkg.
    prior = model.parameters["PN_background.counts"].prior
    np.testing.assert_allclose(prior.mean, measured + 1.0)
    np.testing.assert_allclose(prior.variance, prior.mean**2)


def test_fixed_background_adds_no_parameter_to_fit(observations, backgrounds):
    obs, bkg = observations["PN"], backgrounds["PN"]
    model = Model()
    model.add(obs, Powerlaw().named("src"))
    model.add_background(obs, bkg, "fixed")

    assert "PN_background.counts" in model.parameters.fixed
    assert set(model.observations) == {"PN"}


def test_own_background_needs_its_paths(observations, backgrounds):
    model = Model()
    model.add_background(observations["PN"], backgrounds["PN"])
    with pytest.raises(ValueError, match="no path of its own"):
        model.forward()


@pytest.mark.parametrize("mode", ["own", "fixed", None])
def test_background_nodes_are_named_after_an_unnamed_observation(observations, mode):
    """The recipe names its nodes after the name the observation receives, before its
    background, whose own paths may come later."""
    model = Model()
    for i, camera in enumerate(["PN", "MOS1"], start=1):
        response = observations[camera].response
        obs, bkg = Observation.mock(response, 1e4), Observation.mock(response, 1e4)
        model.add_background(obs, bkg, mode)
        if mode == "own":
            model.add(bkg, Powerlaw())

        assert model.name(obs) == f"obs_{2 * i - 1 if mode == 'own' else i}"
        names = {model.name(node) for node in model.graph}
        assert f"{model.name(obs)}_background_ratio" in names


def test_graph_is_a_dag_of_the_nodes(observations):
    model = Model()
    src = (Tbabs() * Powerlaw()).named("src")
    for obs in observations.values():
        model.add(obs, src)

    assert nx.is_directed_acyclic_graph(model.graph)
    assert model.graph.out_degree(src) == 3
    mermaid = model.to_mermaid()
    assert 'subgraph n0 ["src"]' in mermaid and mermaid.count("n0_1 --> ") == 3
