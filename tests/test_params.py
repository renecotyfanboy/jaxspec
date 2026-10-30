"""Params and what holds them: construction, sharing, setting in place, treescope display."""

import warnings

import equinox as eqx
import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np
import numpyro.distributions as dist
import pytest
import treescope

from jaxspec.graph.param import Param, Parametrised, param, param_set, to_param


def make_toy():
    class Toy(Parametrised):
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
    # Neither free nor fixed: at its default value, which inference refuses.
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


def test_set_frees_or_fixes_a_param_everywhere_it_is_used():
    Toy = make_toy()
    first = Toy()
    second = Toy(a=first.a)

    first.set_parameters({"a": dist.Uniform(0.0, 5.0)})
    assert isinstance(second.a.prior, dist.Uniform) and not second.a.fixed
    second.set_parameters({"a": 2.5, "b": np.arange(3.0)})
    assert first.a.value == 2.5 and first.a.prior is None and first.a.fixed
    np.testing.assert_array_equal(second.b.value, np.arange(3.0))
    # A prior of another shape takes a starting value of its shape.
    first.a.set(dist.Uniform(jnp.zeros(2), 1.0))
    np.testing.assert_array_equal(first.a.value, [2.5, 2.5])


def test_a_param_is_shared_when_built_not_when_set():
    toy = make_toy()()
    with pytest.raises(TypeError, match="when they are built"):
        toy.set_parameters({"a": Param(3.0)})
    with pytest.raises(KeyError, match="Did you mean 'a'"):
        toy.set_parameters({"aa": 3.0})


def test_every_change_counts_as_an_edit():
    toy, edits = make_toy()(), Param.edits
    toy.set_parameters({"a": 1.5, "b": dist.Normal()})

    assert Param.edits == edits + 2


def test_fields_are_immutable():
    toy = make_toy()()
    with pytest.raises(AttributeError):
        toy.a = Param(2.0)


def test_equal_objects_stay_distinct_graph_nodes():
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


def test_parameters_lists_declared_fields_and_param_sets():
    class Table(Parametrised):
        norm: Param = param(1.0)
        extra: tuple = param_set()

    extra = (("logxi", Param(10.0)), ("gamma", Param(2.0)))
    table = Table(extra=extra)

    assert list(table.parameters()) == ["norm", "logxi", "gamma"]


def test_treescope_marks_shared_params():
    Toy = make_toy()
    src = Toy(a=dist.Uniform(0.0, 5.0))
    text = treescope.render_to_text([src, Toy(a=src.a)])

    assert "Param(1.0, Uniform(low=0.0, high=5.0))" in text
    assert "Repeated" in text
    assert "table" in text
