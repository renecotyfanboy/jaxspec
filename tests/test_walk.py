"""The graph layer on toy nodes: building, resolving the grids, walking, fusing, compiling."""

import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np
import numpyro.distributions as dist
import pytest
import scipy.sparse

from helpers import no_captured_constants, products

from jaxspec.graph import (
    Channels,
    DataNode,
    DiagonalNode,
    EnergyGrid,
    MatrixNode,
    Node,
    Param,
    Reprojection,
    Values,
    arrays,
    connect,
    evaluate,
    fuse,
    param,
    parameter_nodes,
    paths,
    plan,
    resolve,
)
from jaxspec.graph.draw import to_mermaid


class Flat(Node):
    """A toy source: ``level`` photons per keV, integrated on the grid of each contribution."""

    level: Param = param(1.0)

    source = True

    def apply(self, flows, spaces, *, level):
        return {label: level * (spaces[label].e_high - spaces[label].e_low) for label in flows}


FINE = EnergyGrid.from_edges(np.linspace(1.0, 10.0, 91), name="fine")
COARSE = EnergyGrid.from_edges(np.linspace(1.0, 10.0, 10), name="coarse")
CHANNELS = Channels(np.arange(5), np.linspace(1, 9, 5), np.linspace(2, 10, 5))
GROUPS = Channels(np.arange(3), np.array([1.0, 4, 7]), np.array([4.0, 7, 10]))
RNG = np.random.default_rng(0)


def instrument(name):
    """An effective area, a redistribution and a grouping, as an observation has them."""
    return [
        DiagonalNode(f"{name}_arf", np.linspace(1.0, 2.0, 9), space=COARSE),
        MatrixNode(f"{name}_rmf", RNG.random((5, 9)), space=COARSE, output_space=CHANNELS),
        DiagonalNode(f"{name}_exposure", 1000.0),
        MatrixNode(f"{name}_grouping", np.kron(np.eye(3), [1, 1])[:, :5], CHANNELS, GROUPS),
    ]


def test_a_source_takes_the_grid_of_the_node_after_it():
    graph = nx.MultiDiGraph()
    connect(graph, [Flat(name="src"), *instrument("A"), DataNode("A", GROUPS)], "A/src")

    assert plan(graph) == "A/src: src on 9 bins (coarse)"
    assert not any(isinstance(node, Reprojection) for node in resolve(graph))


def test_a_reprojection_goes_only_between_two_grids():
    graph, nodes = nx.MultiDiGraph(), instrument("A")
    on_fine = Node(name="fine", space=FINE)  # a node with a grid of its own
    connect(graph, [Flat(name="src"), on_fine, *nodes, DataNode("A", GROUPS)], "A/src")

    assert plan(graph) == (
        "A/src: src on 90 bins (fine), reprojected onto 9 bins (coarse) for A_arf"
    )
    flux = evaluate(graph, {"src.level": 2.0})["A"]
    alone = nx.MultiDiGraph()
    connect(alone, [Flat(name="src", level=2.0), *nodes, DataNode("A", GROUPS)], "A")
    # A flat spectrum moves onto the coarse bins exactly.
    np.testing.assert_allclose(flux, evaluate(alone)["A"], rtol=1e-12)


def test_spaces_that_cannot_be_converted_are_refused():
    graph = nx.MultiDiGraph()
    other = Channels(np.arange(4), np.ones(4), np.ones(4))
    *nodes, _ = instrument("A")
    grouping = MatrixNode("grouping", np.ones((3, 4)), space=other, output_space=GROUPS)
    connect(graph, [Flat(name="src"), *nodes, grouping, DataNode("A", GROUPS)], "A/src")

    # The exposure, a single number, takes the channels of the grouping after it.
    with pytest.raises(TypeError, match="A_rmf gives 5 channels, A_exposure takes 4"):
        resolve(graph)


def test_outputs_have_their_own_names():
    graph = nx.MultiDiGraph()
    connect(graph, [Flat(name="src"), DataNode("A", COARSE)], "a")
    connect(graph, [Flat(name="other"), DataNode("A", COARSE)], "b")
    with pytest.raises(ValueError, match="Two outputs are named 'A'"):
        resolve(graph)


def test_a_path_starts_at_a_source_and_ends_at_an_output():
    graph = nx.MultiDiGraph()
    connect(graph, [DiagonalNode("a", 2.0), DataNode("A", COARSE)], "a")
    with pytest.raises(ValueError, match="does not start at a source"):
        resolve(graph)

    graph = nx.MultiDiGraph()
    connect(graph, [Flat(name="src"), DiagonalNode("a", 2.0)], "a")
    with pytest.raises(ValueError, match="does not end at an output"):
        resolve(graph)


def two_sources():
    """Two sources through the same instrument into one observation."""
    graph, nodes, counts = nx.MultiDiGraph(), instrument("A"), DataNode("A", GROUPS)
    for name, level in (("src", 1.0), ("bkg", 0.1)):
        connect(graph, [Flat(name=name, level=level), *nodes, counts], name)
    return graph


def test_each_contribution_has_its_entry():
    graph = two_sources()
    parts = evaluate(graph, components=True)["A"]

    assert list(parts) == list(paths(graph)) == ["src", "bkg"]
    np.testing.assert_allclose(parts["src"], 10 * parts["bkg"], rtol=1e-12)
    np.testing.assert_allclose(parts["src"] + parts["bkg"], evaluate(graph)["A"], rtol=1e-12)


def test_a_matrix_multiplies_its_contributions_at_once():
    graph = two_sources()
    # One (n, 2) product per matrix, whatever the number of contributions.
    assert products(lambda: evaluate(graph, components=True)) == [(5, 2), (3, 2)]


class Square(Node):
    """A toy node that is not linear."""

    def apply(self, flows, spaces, **params):
        return {label: x**2 for label, x in flows.items()}


def test_contributions_going_on_together_are_summed():
    graph = two_sources()
    # From the area on, both go through the same linear nodes: their sum reaches the
    # matrices.
    assert products(lambda: evaluate(graph)) == [(5, 1), (3, 1)]

    graph, (area, *rest), counts = nx.MultiDiGraph(), instrument("A"), DataNode("A", GROUPS)
    square = Square(name="square")
    for name, level in (("src", 1.0), ("bkg", 0.1)):
        connect(graph, [Flat(name=name, level=level), area, square, *rest, counts], name)
    parts = evaluate(graph, components=True)["A"]
    # A node that is not linear receives each contribution: they are summed after it.
    np.testing.assert_allclose(evaluate(graph)["A"], parts["src"] + parts["bkg"], rtol=1e-12)
    assert products(lambda: evaluate(graph)) == [(5, 1), (3, 1)]


def test_the_fused_graph_computes_the_same():
    graph = two_sources()
    fused = fuse(graph)

    np.testing.assert_allclose(evaluate(fused)["A"], evaluate(graph)["A"], rtol=1e-12)
    # The fixed run is one product, shared by both contributions; the exposure, a single
    # number, comes before it.
    assert [node.name for node in paths(fused)["src"]] == [
        "src",
        "A_exposure",
        "A_arf·A_rmf·A_grouping",
        "A",
    ]
    assert paths(fused)["src"][2] is paths(fused)["bkg"][2]
    assert products(lambda: evaluate(fused, components=True)) == [(3, 2)]


def test_runs_of_the_same_content_share_their_node():
    graph = nx.MultiDiGraph()
    area = DiagonalNode("arf", np.linspace(1.0, 2.0, 9), space=COARSE)
    rmf = MatrixNode("rmf", RNG.random((5, 9)), space=COARSE, output_space=CHANNELS)
    grouping = np.kron(np.eye(3), [1, 1])[:, :5]
    for name in ("A", "B"):  # two observations, grouped alike
        mine = MatrixNode(f"{name}_grouping", grouping, CHANNELS, GROUPS)
        connect(graph, [Flat(name=f"src_{name}"), area, rmf, mine, DataNode(name, GROUPS)], name)
    fused = fuse(graph)

    assert paths(fused)["A"][1] is paths(fused)["B"][1]
    expected = evaluate(graph)
    for name, counts in evaluate(fused).items():
        np.testing.assert_allclose(counts, expected[name], rtol=1e-12)


def test_the_content_of_a_matrix_is_what_jax_computes_with():
    grouping = np.kron(np.eye(3), [1, 1])[:, :5]
    rows, columns = np.nonzero(grouping)  # int64, as a grouping read from a file
    sparse = scipy.sparse.csr_array((grouping[rows, columns], (rows, columns)), grouping.shape)
    read, made = MatrixNode("read", sparse), MatrixNode("made", grouping)
    assert (read.sparse.indices.dtype, made.sparse.indices.dtype) == (np.int64, np.int32)

    assert read.key() == made.key()
    rmf = RNG.random((5, 9))
    nearby = rmf * (1 + 1e-12)  # the same in single precision, not in double
    with jax.enable_x64(False):
        assert MatrixNode("a", rmf).key() == MatrixNode("b", nearby).key()
    with jax.enable_x64(True):
        assert MatrixNode("a", rmf).key() != MatrixNode("b", nearby).key()


def test_areas_in_front_of_one_redistribution_share_its_product():
    # Two sky regions seen by one array, each through its own effective area: the rest of
    # the runs, a redistribution of the same content and the grouping, is one product.
    graph, counts = nx.MultiDiGraph(), DataNode("A", GROUPS)
    _, rmf, exposure, grouping = instrument("A")
    copy = MatrixNode("A_rmf_copy", rmf.matrix, space=COARSE, output_space=CHANNELS)
    for name, level, redistribution in (("near", 1.0, rmf), ("far", 0.1, copy)):
        area = DiagonalNode(f"{name}_arf", RNG.uniform(0.1, 2.0, 9), space=COARSE)
        path = [Flat(name=name, level=level), area, redistribution, exposure, grouping, counts]
        connect(graph, path, name)
    fused = fuse(graph)

    np.testing.assert_allclose(evaluate(fused)["A"], evaluate(graph)["A"], rtol=1e-12)
    assert [node.name for node in paths(fused)["far"]] == [
        "far",
        "far_arf",
        "A_exposure",
        "A_rmf·A_grouping",
        "A",
    ]
    assert paths(fused)["near"][3] is paths(fused)["far"][3]
    # Summed after their areas, the two contributions go through one matrix-vector product.
    assert products(lambda: evaluate(fused)) == [(3, 1)]


def test_a_reprojection_onto_wider_bins_stays_before_the_matrix_that_reads_them():
    # A matrix on coarse bins behind areas on fine ones, as the electron-loss continuum of
    # Resolve: its product with the reprojection would read the fine bins, ten times more.
    graph, counts = nx.MultiDiGraph(), DataNode("A", GROUPS)
    _, _, exposure, grouping = instrument("A")
    continuum = MatrixNode("A_elc", RNG.random((5, 9)), space=COARSE, output_space=CHANNELS)
    for name, level in (("near", 1.0), ("far", 0.1)):
        area = DiagonalNode(f"{name}_arf", RNG.uniform(0.1, 2.0, 90), space=FINE)
        path = [Flat(name=name, level=level), area, continuum, exposure, grouping, counts]
        connect(graph, path, name)
    fused = fuse(graph)

    np.testing.assert_allclose(evaluate(fused)["A"], evaluate(graph)["A"], rtol=1e-12)
    assert [node.name for node in paths(fused)["far"]] == [
        "far",
        "far_arf",
        "reprojection",
        "A_exposure",
        "A_elc·A_grouping",
        "A",
    ]
    # Summed after their areas, both are reprojected at once, then multiplied once.
    assert products(lambda: evaluate(fused)) == [(3, 1)]


def test_a_number_does_not_cross_a_node_that_another_path_shares():
    # Two sources into one observation, one of them through a node that is not linear
    # between the area and the redistribution, as a pile-up. The exposure, moved before the
    # area, would be before it on one path and after it on the other: a cycle.
    graph, counts = nx.MultiDiGraph(), DataNode("A", GROUPS)
    area, rmf, exposure, grouping = instrument("A")
    piled = [Flat(name="src"), area, Square(name="square"), rmf, exposure, grouping, counts]
    connect(graph, piled, "src")
    connect(graph, [Flat(name="bkg", level=0.1), area, rmf, exposure, grouping, counts], "bkg")
    fused = fuse(graph)

    assert [node.name for node in paths(fused)["bkg"]] == [
        "bkg",
        "A_arf",
        "A_exposure",
        "A_rmf·A_grouping",
        "A",
    ]
    assert paths(fused)["src"][3:] == paths(fused)["bkg"][2:]
    np.testing.assert_allclose(evaluate(fused)["A"], evaluate(graph)["A"], rtol=1e-12)


def test_a_reprojection_onto_narrower_bins_joins_the_product():
    # From coarse bins onto fine ones, the product reads the coarse bins: fewer.
    graph = nx.MultiDiGraph()
    area = DiagonalNode("arf", RNG.uniform(0.1, 2.0, 90), space=FINE)
    rmf = MatrixNode("rmf", RNG.random((5, 90)), space=FINE, output_space=CHANNELS)
    grouping = MatrixNode("grouping", np.kron(np.eye(3), [1, 1])[:, :5], CHANNELS, GROUPS)
    on_coarse = Node(name="coarse", space=COARSE)
    connect(graph, [Flat(name="src"), on_coarse, area, rmf, grouping, DataNode("A", GROUPS)], "A")
    fused = fuse(graph)

    assert [node.name for node in paths(fused)["A"]] == [
        "src",
        "coarse",
        "reprojection·arf·rmf·grouping",
        "A",
    ]
    np.testing.assert_allclose(evaluate(fused)["A"], evaluate(graph)["A"], rtol=1e-12)


def test_a_run_of_one_node_stays_that_node():
    graph = nx.MultiDiGraph()
    tilt = DiagonalNode("tilt", Param(np.ones(9), prior=dist.Uniform(0, 2)), space=COARSE)
    on_fine = Node(name="fine", space=FINE)
    connect(graph, [Flat(name="src"), on_fine, tilt, *instrument("A"), DataNode("A", GROUPS)], "A")
    fused = fuse(graph)

    # The reprojection back from the fine grid is alone before a free factor.
    names = [node.name for node in paths(fused)["A"]]
    assert names[:4] == ["src", "fine", "reprojection", "tilt"]
    assert isinstance(paths(fused)["A"][2], Reprojection)
    np.testing.assert_allclose(evaluate(fused)["A"], evaluate(graph)["A"], rtol=1e-12)


def test_compiled_code_receives_the_arrays():
    graph = nx.MultiDiGraph()
    big = MatrixNode("rmf", RNG.random((300, 9)), space=COARSE, output_space=None)
    connect(graph, [Flat(name="src"), big, DataNode("A", None)], "A")
    fused = fuse(graph)
    with no_captured_constants(10_000):
        run = jax.jit(lambda values, given: evaluate(fused, values, given)["A"])
        counts = run({"src.level": 3.0}, arrays(fused))
        with pytest.raises(UserWarning, match="A large amount of constants"):
            jax.jit(lambda values: evaluate(fused, values)["A"]).lower({"src.level": 3.0})
    np.testing.assert_allclose(counts, evaluate(fused, {"src.level": 3.0})["A"], rtol=1e-12)


def test_the_gradient_follows_the_contributions():
    graph = fuse(two_sources())
    given = arrays(graph)

    def total(values):
        return jnp.sum(evaluate(graph, values, given)["A"])

    values = {"src.level": 1.0, "bkg.level": 0.1}
    gradient = jax.grad(total)(values)
    for name in values:
        step = dict(values, **{name: values[name] + 1e-6})
        numerical = (total(step) - total(values)) / 1e-6
        np.testing.assert_allclose(gradient[name], numerical, rtol=1e-6)


def test_a_parameter_is_one_node_named_after_the_first_it_feeds():
    shared = Param(1.0, prior=dist.Uniform(0, 2))
    graph = nx.MultiDiGraph()
    connect(graph, [Flat(name="src"), DiagonalNode("a", shared), DataNode("A", COARSE)], "A")
    connect(graph, [Flat(name="other"), DiagonalNode("b", shared), DataNode("B", COARSE)], "B")

    assert list(parameter_nodes(graph)) == ["src.level", "a.factor", "other.level"]
    assert parameter_nodes(graph)["a.factor"].param is shared
    counts = evaluate(graph, {"a.factor": 2.0})
    np.testing.assert_allclose(counts["B"], 2.0 * np.diff(COARSE.e_low[:2]).item(), rtol=1e-12)

    with pytest.raises(ValueError, match="'src.level'"):
        connect(graph, [Flat(name="src"), DataNode("C", COARSE)], "C")


def test_a_source_of_values_gives_its_parameter():
    graph = nx.MultiDiGraph()
    counts = Values("counts", Param(np.ones(3), prior=dist.Exponential(1.0)), space=GROUPS)
    connect(graph, [counts, DiagonalNode("ratio", 0.5), DataNode("A", GROUPS)], "A")

    assert list(parameter_nodes(graph)) == ["counts.values"]
    given = evaluate(graph, {"counts.values": np.arange(3.0)})["A"]
    np.testing.assert_allclose(given, 0.5 * np.arange(3.0), rtol=1e-12)


def test_drawings_name_every_node():
    graph = two_sources()
    mermaid = to_mermaid(graph)
    assert all(node.name in mermaid for node in graph)


def test_drawings_escape_the_names():
    """A quote would end the label of mermaid, an angle bracket open a tag."""
    graph = nx.MultiDiGraph()
    connect(graph, [Flat(name="src"), *instrument("A"), DataNode('PN "A" <b>', GROUPS)], "a")
    assert "PN &quot;A&quot; &lt;b&gt;<br/>" in to_mermaid(graph)


def test_the_sources_outside_spectral_models_take_the_colour_of_the_frames():
    graph = two_sources()  # src and bkg, in no spectral model
    coloured = [line for line in to_mermaid(graph).splitlines() if line.endswith(" source")]
    assert len(coloured) == 1 and len(coloured[0].split()[1].split(",")) == 2
