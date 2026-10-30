"""Params and nodes: identity semantics, naming by discovery and treescope display."""

import warnings

import equinox as eqx
import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np
import numpyro.distributions as dist
import pytest
import treescope

from jaxspec.model.node import Link, Node, Param, name_params, param, param_set, to_param


def make_toy():
    class Toy(Node):
        a: Param = param(1.0)
        b: Param = param(2.0)
        table: jax.Array = eqx.field(default_factory=lambda: jnp.ones(3))

    return Toy


def test_defaults_are_distinct_objects():
    Toy = make_toy()
    assert Toy().a is not Toy().a


def test_construction_values():
    Toy = make_toy()
    prior = dist.Uniform(0.0, 5.0)
    toy = Toy(a=prior, b=3.0)

    assert toy.a.prior is prior and toy.a.value == 1.0
    assert toy.b.fixed and toy.b.value == 3.0
    assert Toy().a.prior is None and not Toy().a.fixed


@pytest.mark.parametrize(
    "prior, shape",
    [
        (dist.Uniform(jnp.zeros(3), 2.0), (3,)),
        (dist.Normal(jnp.zeros((2, 3)), 1.0).to_event(1), (2, 3)),
    ],
    ids=["batch", "batch-and-event"],
)
def test_a_vector_prior_gives_a_value_of_its_shape(prior, shape):
    """The initial value has the shape of the samples, so shapes read from values hold."""
    Toy = make_toy()
    value = Toy(a=prior).a.value

    assert isinstance(value, np.ndarray) and value.shape == shape
    assert value.dtype == float and value.flags.writeable
    np.testing.assert_array_equal(value, np.ones(shape))


def test_a_scalar_prior_or_no_initial_value_is_kept_as_is():
    Toy = make_toy()

    assert isinstance(Toy(a=dist.Uniform(0.0, 5.0)).a.value, float)
    assert to_param(dist.Gamma(np.ones(3), 1.0), None).value is None


def test_passing_a_param_shares_it():
    Toy = make_toy()
    first = Toy()
    second = Toy(a=first.a)

    assert second.a is first.a
    assert second.b is not first.b


def test_nodes_and_params_are_immutable():
    Toy = make_toy()
    toy = Toy()

    with pytest.raises(AttributeError):
        toy.a = Param(2.0)
    with pytest.raises(AttributeError):
        toy.a.prior = dist.Normal()


def test_equal_nodes_stay_distinct_graph_nodes():
    Toy = make_toy()
    graph = nx.MultiDiGraph()
    graph.add_nodes_from([Toy(), Toy()])

    assert len(graph) == 2


def test_identity_survives_jit_and_tree_map():
    Toy = make_toy()
    toy = Toy()

    assert len(jax.tree.leaves(toy)) == 1  # the table only: Params are not leaves
    assert jax.tree.map(lambda x: x, toy).a is toy.a

    @jax.jit
    def same(node):
        return node.a is toy.a

    assert same(toy)


def test_log_uniform_prior_raises_no_static_warning():
    Toy = make_toy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Toy(a=dist.LogUniform(1e-6, 1.0))


def test_params_lists_declared_fields_and_param_sets():
    class Table(Node):
        norm: Param = param(1.0)
        extra: tuple = param_set()

    extra = (("logxi", Param(10.0)), ("gamma", Param(2.0)))
    table = Table(extra=extra)

    assert list(table.params()) == ["norm", "logxi", "gamma"]


@pytest.mark.parametrize("order", ["creator first", "creator last"])
def test_shared_param_is_named_after_the_first_owner(order):
    Toy = make_toy()
    src = Toy()
    sky = Toy(a=src.a)
    owners = [("src", src), ("sky", sky)]
    if order == "creator last":
        owners.reverse()

    names = name_params(owners)

    assert names[src.a] == [f"{prefix}.a" for prefix, _ in owners]
    assert names[sky.b] == ["sky.b"]


def test_one_node_under_two_prefixes_is_named_after_the_first_found():
    toy = make_toy()()

    assert name_params([("z", toy), ("a", toy)])[toy.a] == ["z.a", "a.a"]


def test_link_holds_its_function_and_sources():
    Toy = make_toy()
    toy = Toy()
    link = Link(np.negative, toy.a)

    assert link.sources == (toy.a,) and link.fn is np.negative
    assert Toy(a=link).a is link


def test_treescope_marks_shared_params():
    Toy = make_toy()
    src = Toy(a=dist.Uniform(0.0, 5.0))
    text = treescope.render_to_text([src, Toy(a=src.a)])

    assert "Param(1.0, Uniform(low=0.0, high=5.0))" in text
    assert "Repeated" in text
    assert "table" in text
