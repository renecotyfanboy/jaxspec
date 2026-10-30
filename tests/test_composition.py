"""How components combine into a spectral model: the branches, the names, and the fluxes
of a model on its own."""

import warnings

import jax
import numpy as np
import pytest

from jaxspec.forward import Model
from jaxspec.model._energy_bins import EnergyBins
from jaxspec.model.abc import MultiplicativeComponent, SpectralModel, integrate
from jaxspec.model.additive import Blackbodyrad, Powerlaw
from jaxspec.model.multiplicative import MultiplicativeConstant, Phabs, Tbabs
from jaxspec.model.parameters import Parameters

EDGES = np.geomspace(0.5, 10.0, 11)
E_LOW, E_HIGH = EDGES[:-1], EDGES[1:]


def values_of(model):
    """The value of every Param of ``model``, as ``SpectralModel.flux`` takes them."""
    table = Parameters(model.owners())
    return table.by_param(table.values())


class Written:
    """A value that records the operations it goes through."""

    def __init__(self, text):
        self.text = text

    def __add__(self, other):
        return Written(f"({self.text} + {other.text})")

    def __mul__(self, other):
        return Written(f"({self.text} * {other.text})")


class Unreachable(MultiplicativeComponent):
    def factor(self, energy):
        raise AssertionError("evaluated")


@pytest.mark.parametrize(
    "compose",
    [
        pytest.param(lambda c, p: c * c * p, id="c*c*p"),
        pytest.param(lambda c, p: c * (c * p), id="c*(c*p)"),
        pytest.param(lambda c, p: (c * p) * c, id="(c*p)*c"),
    ],
)
def test_the_same_factor_twice_applies_twice(compose):
    c, p = MultiplicativeConstant(norm=3.0), Powerlaw()
    model = compose(c, p)
    twice = MultiplicativeConstant(norm=3.0) * c * p

    assert model.branches == ["multiplicativeconstant_1*multiplicativeconstant_1*powerlaw_1"]
    np.testing.assert_allclose(
        model.photon_flux(E_LOW, E_HIGH), twice.photon_flux(E_LOW, E_HIGH), rtol=1e-12
    )


@pytest.mark.parametrize(
    "compose",
    [
        pytest.param(lambda t, ph, c, p: t + p, id="t+p"),
        pytest.param(lambda t, ph, c, p: p + t, id="p+t"),
        pytest.param(lambda t, ph, c, p: (c + c) * p, id="(c+c)*p"),
        pytest.param(lambda t, ph, c, p: (c + t) * p, id="(c+t)*p"),
        pytest.param(lambda t, ph, c, p: t * (ph + p), id="t*(ph+p)"),
    ],
)
def test_adding_a_multiplicative_component_raises(compose):
    with pytest.raises(ValueError, match="use `\\*`"):
        compose(Tbabs(), Phabs(), MultiplicativeConstant(), Powerlaw())


def test_a_component_keeps_the_name_it_is_given(observations):
    src = (Powerlaw(name="hard") + Blackbodyrad(name="soft") + Powerlaw(name="hard")).named("src")
    model = Model()
    model.add(observations[0], Powerlaw(name="hard"))

    assert list(src.components) == ["hard", "soft", "hard_2"]
    assert src.branches == ["hard", "soft", "hard_2"]
    assert '("Powerlaw (hard)")' in src.to_mermaid()
    assert "model_1.hard.alpha" in model.parameters.names


def test_a_dotted_component_name_raises():
    with pytest.raises(ValueError, match="dot-free"):
        Powerlaw(name="a.b") + Powerlaw()


def test_integrated_flux_passes_its_tables_as_arguments():
    model = (Tbabs(nh=0.1) * Powerlaw()).named("src")
    draws = {"powerlaw_1.alpha": np.array([[1.5, 1.7], [1.9, 2.1]]), "powerlaw_1.norm": 1e-3}
    edges = np.linspace(0.5, 10.0, 100)

    previous = jax.config.jax_captured_constants_warn_bytes
    jax.config.update("jax_captured_constants_warn_bytes", 50_000)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="A large amount of constants")
            flux = model.integrated_flux(0.5, 10.0, params=draws, n_grid=100)
    finally:
        jax.config.update("jax_captured_constants_warn_bytes", previous)

    expected = [
        [
            model.photon_flux(
                edges[:-1],
                edges[1:],
                params={"powerlaw_1.alpha": a, "powerlaw_1.norm": 1e-3},
                n_points=5,
            ).sum()
            for a in row
        ]
        for row in draws["powerlaw_1.alpha"]
    ]
    np.testing.assert_allclose(flux, expected, rtol=1e-12)


def test_integrated_flux_is_compiled_once(monkeypatch):
    model = (Tbabs(nh=0.1) * Powerlaw()).named("src")
    calls = []
    flux = SpectralModel.flux
    monkeypatch.setattr(SpectralModel, "flux", lambda *a, **k: calls.append(1) or flux(*a, **k))
    draws = {"powerlaw_1.alpha": np.linspace(1.5, 2.5, 4)}

    first = model.integrated_flux(0.5, 2.0, params=draws)
    traced = len(calls)
    second = model.integrated_flux(0.5, 2.0, params=draws)

    assert traced == 1 and len(calls) == traced
    np.testing.assert_array_equal(first, second)


def test_a_model_on_its_own_takes_values_for_its_fixed_parameters(observations):
    absorbed = (Tbabs(nh=0.1) * Powerlaw()).named("src")
    reference = Tbabs(nh=0.3) * Powerlaw()
    model = Model()
    model.add(observations[0], absorbed)

    np.testing.assert_allclose(
        absorbed.photon_flux(E_LOW, E_HIGH, params={"tbabs_1.nh": 0.3}),
        reference.photon_flux(E_LOW, E_HIGH),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        absorbed.integrated_flux(0.5, 10.0, params={"tbabs_1.nh": np.array([0.1, 0.3])}),
        [
            (Tbabs(nh=0.1) * Powerlaw()).integrated_flux(0.5, 10.0),
            reference.integrated_flux(0.5, 10.0),
        ],
        rtol=1e-12,
    )
    with pytest.raises(ValueError, match="'src.tbabs_1.nh' is fixed"):
        model.forward({"src.tbabs_1.nh": 0.3})


@pytest.mark.parametrize(
    "compose, written",
    [
        pytest.param(lambda t, c, p, b: t * (p + b), "(t * (p + b))", id="t*(p+b)"),
        pytest.param(lambda t, c, p, b: t * p + t * b, "((t * p) + (t * b))", id="t*p+t*b"),
        pytest.param(lambda t, c, p, b: (p + b) * t, "((p + b) * t)", id="(p+b)*t"),
        pytest.param(
            lambda t, c, p, b: t * c * (p + b + p), "((t * c) * ((p + b) + p))", id="t*c*(p+b+p)"
        ),
        pytest.param(lambda t, c, p, b: c * c * p, "((c * c) * p)", id="c*c*p"),
    ],
)
def test_the_flux_is_computed_as_the_model_is_written(compose, written):
    """One operation per ``+`` and ``*`` of the model, on the values of its operands."""
    short = {"tbabs_1": "t", "multiplicativeconstant_1": "c", "powerlaw_1": "p"}
    model = compose(Tbabs(), MultiplicativeConstant(), Powerlaw(), Blackbodyrad())
    evaluated = {name: Written(short.get(name, "b")) for name in model.components}

    assert model._node_values(evaluated)["out"].text == written


def test_the_flux_follows_the_graph_of_the_model():
    """Bit for bit the product of the sum, which the sum of the products is not."""
    model = Tbabs(nh=0.3) * (Powerlaw() + Blackbodyrad())
    bins, values = EnergyBins(E_LOW, E_HIGH), values_of(model)
    evaluated = model._component_values(bins, values, energy=False, n_points=2)
    t, p, b = (evaluated[name] for name in ("tbabs_1", "powerlaw_1", "blackbodyrad_1"))

    flux = model.flux(bins, values)

    np.testing.assert_array_equal(flux, t * (p + b))
    assert not np.array_equal(flux, t * p + t * b)


def test_a_factor_on_a_sum_gives_the_branches_of_the_distributed_model():
    t, p, b = Tbabs(nh=0.3), Powerlaw(), Blackbodyrad()
    factored, distributed = t * (p + b), t * p + t * b

    flux = factored.photon_flux(E_LOW, E_HIGH)
    branches = factored.photon_flux(E_LOW, E_HIGH, split_branches=True)
    expected = distributed.photon_flux(E_LOW, E_HIGH, split_branches=True)

    assert list(branches) == list(expected) == factored.branches
    np.testing.assert_allclose(flux, distributed.photon_flux(E_LOW, E_HIGH), rtol=1e-12)
    np.testing.assert_allclose(sum(branches.values()), flux, rtol=1e-12)
    for name, branch in expected.items():
        np.testing.assert_allclose(branches[name], branch, rtol=1e-12)


@pytest.mark.parametrize(
    "compose, without_it",
    [
        pytest.param(lambda t, c, p, b: t * (p + b), lambda c, p, b: p + b, id="t*(p+b)"),
        pytest.param(lambda t, c, p, b: t * p + t * b, lambda c, p, b: p + b, id="t*p+t*b"),
        pytest.param(
            lambda t, c, p, b: c * t * (p + b), lambda c, p, b: c * (p + b), id="c*t*(p+b)"
        ),
        pytest.param(
            lambda t, c, p, b: t * t * p + c * b, lambda c, p, b: p + c * b, id="t*t*p+c*b"
        ),
    ],
)
def test_a_factor_left_out_is_worth_one(compose, without_it):
    """However the model is written, and with the other factors kept."""
    c, p, b = MultiplicativeConstant(norm=2.0), Powerlaw(), Blackbodyrad()
    model = compose(Tbabs(nh=0.3), c, p, b)
    bins, values = EnergyBins(E_LOW, E_HIGH), values_of(model)

    flux = model.flux(bins, values, without=("tbabs_1",))
    branches = model.flux(bins, values, without=("tbabs_1",), branches=True)

    np.testing.assert_allclose(flux, without_it(c, p, b).photon_flux(E_LOW, E_HIGH), rtol=1e-12)
    assert list(branches) == model.branches
    np.testing.assert_allclose(sum(branches.values()), flux, rtol=1e-12)


def test_a_factor_left_out_is_not_evaluated():
    p = Powerlaw()
    model = Unreachable() * p
    bins = EnergyBins(E_LOW, E_HIGH)

    flux = model.flux(bins, values_of(model), without=("unreachable_1",))

    np.testing.assert_array_equal(flux, p.photon_flux(E_LOW, E_HIGH))
    with pytest.raises(AssertionError, match="evaluated"):
        model.flux(bins, values_of(model))


@pytest.mark.parametrize("name", ["powerlaw_1", "phabs_1"])
def test_only_a_factor_of_the_model_can_be_left_out(name):
    model = Tbabs() * Powerlaw()
    with pytest.raises(ValueError, match=r"\['tbabs_1'\], can be left out"):
        model.flux(EnergyBins(E_LOW, E_HIGH), values_of(model), without=(name,))


def test_integrate_leaves_factors_out():
    model = Tbabs(nh=0.3) * Powerlaw()
    draws = {param: np.full(3, value) for param, value in values_of(model).items()}
    options = dict(energy=True, n_points=3, n_grid=50)

    flux = integrate(model, 0.5, 10.0, draws, without=("tbabs_1",), **options)

    unabsorbed = Powerlaw().named("p").integrated_flux(0.5, 10.0, **options)
    np.testing.assert_allclose(flux, np.full(3, unabsorbed), rtol=1e-12)
    assert np.all(integrate(model, 0.5, 10.0, draws, **options) < flux)
