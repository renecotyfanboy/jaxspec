"""The parameter table: names, aliases, edits, and the values handed to an evaluation."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest

from jaxspec.model.background import Counts
from jaxspec.model.node import Link, Node, Param, param
from jaxspec.model.parameters import Parameters


def make_table():
    class Toy(Node):
        a: Param = param(1.0)
        b: Param = param(2.0)

    src = Toy(a=dist.Uniform(0.0, 5.0))
    sky = Toy(a=src.a, b=3.0)
    return Parameters([("src", src), ("sky", sky)]), src, sky


def test_rows_and_aliases():
    table, src, sky = make_table()

    assert table.names == ["src.a", "src.b", "sky.b"]
    assert table.aliases["sky.a"] == "src.a"
    assert table["sky.a"] is src.a
    assert table.free == ["src.a"] and table.fixed == ["sky.b"] and table.unset == ["src.b"]


def test_unknown_names_raise_with_a_suggestion():
    table, *_ = make_table()

    with pytest.raises(KeyError, match="Did you mean 'src.a'"):
        table.values({"src.aa": 1.0})
    assert "src.a" in table.values({"src.aa": 1.0}, strict=False)


def test_partial_values_fill_initial_and_fixed_values():
    table, *_ = make_table()
    values = table.values({"sky.a": 4.0})

    assert values == {"src.a": 4.0, "src.b": 2.0, "sky.b": 3.0}
    assert all(isinstance(v, jax.Array) for v in values.values())


def test_two_names_for_one_parameter_raise():
    table, *_ = make_table()

    with pytest.raises(ValueError, match="both set"):
        table.values({"src.a": 1.0, "sky.a": 2.0})


def test_set_priors_with_globs_last_entry_wins():
    table, *_ = make_table()
    uniform, normal = dist.Uniform(0.0, 1.0), dist.Normal(0.0, 1.0)
    table.set_priors({"*.b": uniform, "sky.b": normal})

    assert table["src.b"].prior is uniform and table["sky.b"].prior is normal
    with pytest.raises(KeyError):
        table.set_priors({"nope": uniform})
    table.set_priors({"nope": uniform}, strict=False)


def test_set_priors_takes_only_distributions():
    table, *_ = make_table()

    with pytest.raises(TypeError, match="fix"):
        table.set_priors({"src.b": dist.Normal(0.0, 1.0), "sky.b": 1.0})
    assert table["src.b"].prior is None and table["sky.b"].value == 3.0


def test_fix_and_check_inference():
    table, *_ = make_table()

    with pytest.raises(ValueError, match=r"src\.b"):
        table.check_inference()
    table.fix("src.b")
    table.check_inference()
    assert table["src.b"].fixed and table["src.b"].value == 2.0


def test_link_is_computed_and_cannot_be_given():
    table, *_ = make_table()
    table.link("src.b", lambda a: 2 * a, "src.a")

    assert table.linked == ["src.b"]
    assert table.values({"src.a": 1.5})["src.b"] == 3.0
    with pytest.raises(ValueError, match="linked"):
        table.values({"src.b": 1.0})


def test_constant_rows_are_fixed_or_linked_to_fixed_rows_only():
    table, *_ = make_table()  # src.a free, src.b unset, sky.b fixed
    table.link("src.b", lambda b: 2 * b, "sky.b")

    assert table.constant == ["src.b", "sky.b"]
    table.link("src.b", lambda a, b: a * b, "src.a", "sky.b")
    assert table.constant == ["sky.b"]


def test_construction_links_resolve_in_dependency_order():
    class Toy(Node):
        a: Param = param(1.0)
        b: Param = param(2.0)
        c: Param = param(3.0)

    first = Toy()
    toy = Toy(a=first.a, c=Link(jnp.negative, first.b), b=Link(lambda a: a + 1, first.a))
    table = Parameters([("first", first), ("toy", toy)])

    values = table.values({"first.a": 5.0, "first.b": 7.0})
    assert values["toy.b"] == 6.0 and values["toy.c"] == -7.0


def test_link_cycles_raise():
    table, *_ = make_table()
    table.link("src.a", lambda b: b, "src.b")
    table.link("src.b", lambda a: a, "src.a")

    with pytest.raises(ValueError, match="cycle"):
        table.values()


def test_share_links_every_match_to_the_first():
    table, *_ = make_table()
    table.share("src.b", "sky.b")

    assert table.linked == ["sky.b"]
    assert table.values({"src.b": 9.0})["sky.b"] == 9.0


@pytest.mark.parametrize(
    "tie",
    [
        lambda table: table.link("sky.b", lambda a: 2 * a, "src.a"),
        lambda table: table.share("src.b", "sky.b"),
    ],
    ids=["link", "share"],
)
@pytest.mark.parametrize(
    "edit, expected",
    [
        (lambda table: table.fix("sky.b"), 3.0),
        (lambda table: table.fix("sky.b", value=5.0), 5.0),
        (lambda table: table.set_priors({"sky.b": dist.Normal(0.0, 1.0)}), 3.0),
    ],
    ids=["fix", "fix-value", "set_priors"],
)
def test_fixing_or_freeing_a_linked_row_unlinks_it(tie, edit, expected):
    table, *_ = make_table()
    tie(table)
    edit(table)

    assert table.linked == [] and table["sky.b"].value == expected
    assert table.values({"src.a": 1.0, "src.b": 9.0})["sky.b"] == expected


def test_vector_values_and_by_param():
    class Rates(Node):
        counts: Param = param(np.ones(4))

    rates = Rates()
    table = Parameters([("bkg", rates)])
    values = table.values({"bkg.counts": np.arange(4.0)})

    assert values["bkg.counts"].shape == (4,)
    assert table.by_param(values)[rates.counts] is values["bkg.counts"]


def test_links_resolve_inside_jit():
    table, *_ = make_table()
    table.link("src.b", lambda a: 2 * a, "src.a")

    @jax.jit
    def resolved(a):
        return table.resolve_links({"src.a": a, "sky.b": 0.0})["src.b"]

    assert resolved(2.0) == 4.0


def make_table_linked_at_construction():
    class Toy(Node):
        a: Param = param(1.0)
        b: Param = param(2.0)

    src = Toy()
    sky = Toy(b=Link(lambda a: 2 * a, src.a))
    return Parameters([("src", src), ("sky", sky)])


def test_a_row_linked_at_construction_needs_a_value_to_be_unlinked():
    """A Link given to a node has no value of its own to start from."""
    table = make_table_linked_at_construction()

    with pytest.raises(ValueError, match="'sky.b' has no value of its own"):
        table.fix("sky.b")

    # A prior needs no value: the row is free, and a value is only asked for when missing.
    table.set_priors({"sky.b": dist.Normal(0, 1)})
    assert table["sky.b"].value is None and "sky.b" in table.free
    with pytest.raises(ValueError, match="'sky.b' has no value of its own"):
        table.values()
    assert table.values({"sky.b": 3.0})["sky.b"] == 3.0

    table.fix("sky.b", value=4.0)
    table.set_priors({"sky.b": dist.Normal(0, 1)})
    assert table["sky.b"].value == 4.0 and table.values()["sky.b"] == 4.0


@pytest.mark.parametrize(
    "edit",
    [
        lambda table: table.set_priors({"src.b": dist.Normal(0, 1), "nope": dist.Normal(0, 1)}),
        lambda table: table.fix("src.b", "sky.b"),
    ],
    ids=["set_priors", "fix"],
)
def test_a_failed_edit_changes_no_row(edit):
    """An edit that raises on one row leaves the rows before it untouched."""
    table = make_table_linked_at_construction()
    rows = {name: table[name] for name in table.names}

    with pytest.raises((KeyError, ValueError)):
        edit(table)
    assert {name: table[name] for name in table.names} == rows


def test_a_free_row_without_a_value_takes_a_new_prior():
    """Latent counts built from a distribution have no initial value, and need none."""
    table = Parameters([("bkg", Counts(dist.Gamma(np.ones(3), 1.0), None))])
    gamma = dist.Gamma(2.0 * np.ones(3), 1.0)
    table.set_priors({"bkg.counts": gamma})

    assert table["bkg.counts"].prior is gamma and table["bkg.counts"].value is None
