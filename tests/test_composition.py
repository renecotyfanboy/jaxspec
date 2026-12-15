"""How components combine into a spectral model: its paths, the nodes they go through,
the names, and the fluxes of a model on its own."""

import copy
import pickle

import numpy as np
import pytest

from helpers import no_captured_constants

from jaxspec.graph.space import EnergyBins
from jaxspec.model import spectral
from jaxspec.model.additive import Blackbodyrad, Gauss, Powerlaw
from jaxspec.model.multiplicative import MultiplicativeConstant, Phabs, Tbabs
from jaxspec.model.operators import Gsmooth, Vbroad
from jaxspec.model.spectral import SpectralModel

EDGES = np.geomspace(0.5, 10.0, 11)
E_LOW, E_HIGH = EDGES[:-1], EDGES[1:]


def names(model):
    """The nodes of each path of ``model``, by their name."""
    return {branch: [node.name for node in path] for branch, path in model.paths.items()}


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
    model = compose(c, p).named("m")
    path = model.paths["powerlaw_1"]

    assert names(model) == {"powerlaw_1": ["m.powerlaw_1", *2 * ["m.multiplicativeconstant_1"]]}
    assert path[1] is not path[2]  # one node per use
    # Two other constants of the same value: a factor is averaged over each bin.
    other = MultiplicativeConstant(norm=3.0) * MultiplicativeConstant(norm=3.0) * p
    np.testing.assert_allclose(
        model.photon_flux(E_LOW, E_HIGH), other.photon_flux(E_LOW, E_HIGH), rtol=1e-12
    )


def test_a_factor_on_a_sum_is_one_node_for_both_paths():
    t, a, b = Tbabs(nh=0.2), Powerlaw(), Blackbodyrad()
    once = (t * (a + b)).named("m")
    twice = (t * a + t * b).named("m")

    assert once.paths["powerlaw_1"][-1] is once.paths["blackbodyrad_1"][-1]
    assert twice.paths["powerlaw_1"][-1] is not twice.paths["blackbodyrad_1"][-1]
    assert names(once) == names(twice)
    np.testing.assert_allclose(
        once.photon_flux(E_LOW, E_HIGH), twice.photon_flux(E_LOW, E_HIGH), rtol=1e-12
    )


def test_a_component_added_twice_gives_two_paths():
    p = Powerlaw()
    model = (p + p).named("m")

    assert names(model) == {"powerlaw_1": ["m.powerlaw_1"], "powerlaw_1#2": ["m.powerlaw_1"]}
    np.testing.assert_allclose(
        model.photon_flux(E_LOW, E_HIGH), 2 * p.photon_flux(E_LOW, E_HIGH), rtol=1e-12
    )


def test_in_a_product_what_is_written_on_the_right_applies_first():
    smooth, absorb, line = Gsmooth(margin=0.5), Tbabs(), Gauss()

    assert names((absorb * smooth @ line).named("m"))["gauss_1"] == [
        "m.gauss_1",
        "m.gsmooth_1",
        "m.tbabs_1",
    ]
    # Python reads (smooth @ absorb) * line: the same paths as smooth @ (absorb * line).
    for model in (smooth @ absorb * line, smooth @ (absorb * line)):
        assert names(model.named("m"))["gauss_1"] == ["m.gauss_1", "m.tbabs_1", "m.gsmooth_1"]
    # A factor written on the right commutes, and is applied after.
    assert names((line * absorb).named("m"))["gauss_1"] == ["m.gauss_1", "m.tbabs_1"]


@pytest.mark.parametrize("apply", [lambda m, op: m * op, lambda m, op: m @ op], ids=["*", "@"])
def test_an_operator_on_the_right_is_refused(apply):
    with pytest.raises(ValueError, match="applies to what is written on its right"):
        apply(Powerlaw(), Gsmooth(margin=0.5))


@pytest.mark.parametrize(
    "compose, message",
    [
        pytest.param(lambda: Gsmooth(margin=0.5) * Gauss(), "Gsmooth is an operator", id="op*m"),
        pytest.param(
            lambda: Tbabs() * Gsmooth(margin=0.5) * Gauss(), "Gsmooth is an operator", id="f*op*m"
        ),
        pytest.param(lambda: Gsmooth(margin=0.5) * Tbabs(), "Gsmooth is an operator", id="op*f"),
        pytest.param(lambda: Tbabs() @ Gauss(), "Tbabs is a multiplicative", id="f@m"),
        pytest.param(
            lambda: Gsmooth(margin=0.5) @ Tbabs() @ Gauss(),
            "Tbabs is a multiplicative",
            id="op@f@m",
        ),
    ],
)
def test_an_operator_applies_with_matmul_and_a_factor_with_mul(compose, message):
    with pytest.raises(ValueError, match=message):
        compose()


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


def test_multiplying_two_additive_models_raises():
    with pytest.raises(ValueError, match="Cannot multiply two additive models"):
        Powerlaw() * Blackbodyrad()


def test_components_are_named_in_the_order_written():
    first, second = Tbabs(), Tbabs()
    model = first * second * (Powerlaw(name="hard") + Gauss()) + Powerlaw(name="hard")

    assert list(model.components) == ["tbabs_1", "tbabs_2", "hard", "gauss_1", "hard_2"]
    assert model.tbabs_1 is first and model.tbabs_2 is second
    with pytest.raises(ValueError, match="dot-free"):
        _ = (Powerlaw(name="a.b") + Gauss()).components
    with pytest.raises(ValueError, match="dot-free"):
        Powerlaw().named("src.x")
    with pytest.raises(ValueError, match="without '#'"):  # it numbers the paths of a component
        _ = (Powerlaw(name="a#2") + Powerlaw(name="a") + Powerlaw(name="a")).components


def test_a_model_is_named_before_its_paths_are_made():
    with pytest.raises(ValueError, match="Name the model"):
        _ = (Tbabs() * Powerlaw()).paths
    with pytest.raises(ValueError, match="no path"):
        _ = (Tbabs() * Phabs()).named("m").paths


def test_a_model_on_its_own_takes_values_by_their_name_in_it():
    absorbed = (Tbabs(nh=0.1) * Powerlaw()).named("src")  # nh is fixed
    reference = (Tbabs(nh=0.3) * Powerlaw()).named("src")

    np.testing.assert_allclose(
        absorbed.photon_flux(E_LOW, E_HIGH, params={"tbabs_1.nh": 0.3}),
        reference.photon_flux(E_LOW, E_HIGH),
        rtol=1e-12,
    )
    with pytest.raises(KeyError, match="Did you mean 'tbabs_1.nh'"):
        absorbed.photon_flux(E_LOW, E_HIGH, params={"tbabs.nh": 0.3})


def test_the_flux_of_each_branch():
    t, p, b = Tbabs(nh=0.2), Powerlaw(), Blackbodyrad()
    model = (t * (p + b)).named("src")
    branches = model.photon_flux(E_LOW, E_HIGH, components=True)
    factor = t._factor(EnergyBins(E_LOW, E_HIGH), {"nh": 0.2})

    assert list(branches) == ["powerlaw_1", "blackbodyrad_1"]
    np.testing.assert_allclose(branches["powerlaw_1"], factor * p.photon_flux(E_LOW, E_HIGH))
    np.testing.assert_allclose(sum(branches.values()), model.photon_flux(E_LOW, E_HIGH))


def test_integrated_flux_passes_its_tables_as_arguments():
    model = (Tbabs(nh=0.1) * Powerlaw()).named("src")
    draws = {"powerlaw_1.alpha": np.array([[1.5, 1.7], [1.9, 2.1]]), "powerlaw_1.norm": 1e-3}
    edges = np.linspace(0.5, 10.0, 100 * 4 + 1)  # 100 bins of 4 sub-bins

    with no_captured_constants(50_000):
        flux = model.integrated_flux(0.5, 10.0, params=draws, n_grid=100)

    expected = [
        [
            model.photon_flux(
                edges[:-1], edges[1:], params={"powerlaw_1.alpha": a, "powerlaw_1.norm": 1e-3}
            ).sum()
            for a in row
        ]
        for row in draws["powerlaw_1.alpha"]
    ]
    np.testing.assert_allclose(flux, expected, rtol=1e-12)


def test_integrated_flux_is_compiled_once(monkeypatch):
    model = (Tbabs(nh=0.1) * Powerlaw()).named("src")
    calls = []
    evaluate = spectral.evaluate
    monkeypatch.setattr(spectral, "evaluate", lambda *a, **k: calls.append(1) or evaluate(*a, **k))
    draws = {"powerlaw_1.alpha": np.linspace(1.5, 2.5, 4)}

    first = model.integrated_flux(0.5, 2.0, params=draws)
    traced = len(calls)
    second = model.integrated_flux(0.5, 2.0, params=draws)

    assert traced == 1 and len(calls) == traced
    np.testing.assert_array_equal(first, second)


def test_integrated_flux_follows_set_parameters(monkeypatch):
    """The fixed values are arguments of the compiled band, never its constants: a new
    value is used without compiling again."""
    model = Powerlaw(alpha=2.0, norm=1.0).named("m")
    calls = []
    evaluate = spectral.evaluate
    monkeypatch.setattr(spectral, "evaluate", lambda *a, **k: calls.append(1) or evaluate(*a, **k))
    model.integrated_flux(1.0, 10.0)
    model.powerlaw_1.set_parameters({"alpha": 3.0})

    flux = model.integrated_flux(1.0, 10.0)

    assert len(calls) == 1
    np.testing.assert_allclose(flux, 0.495, rtol=1e-3)
    np.testing.assert_allclose(flux, model.photon_flux(1.0, 10.0), rtol=1e-3)


def test_a_model_pickles_without_its_compiled_bands():
    model = Powerlaw(alpha=2.0, norm=1.0).named("m")
    flux = model.integrated_flux(1.0, 10.0)
    twin = pickle.loads(pickle.dumps(model))

    np.testing.assert_allclose(twin.integrated_flux(1.0, 10.0), flux, rtol=1e-12)


def test_the_energy_flux_weights_each_sub_bin_by_its_middle():
    model = Powerlaw(alpha=2.0, norm=1e-3).named("src")
    # E N(E) = norm / E: the energy flux is norm ln(e_max / e_min) keV per cm² and second.
    flux = model.integrated_flux(0.5, 10.0, energy=True)

    np.testing.assert_allclose(flux, 1e-3 * np.log(20.0), rtol=1e-6)
    assert model.integrated_flux(0.5, 10.0).shape == ()


def test_a_model_without_name_is_evaluated_alone():
    model = Tbabs(nh=0.1) * Powerlaw()

    assert model._with_name.name == "model" and model._with_name is model._with_name
    np.testing.assert_allclose(
        model.photon_flux(E_LOW, E_HIGH), model.named("x").photon_flux(E_LOW, E_HIGH), rtol=1e-15
    )
    assert isinstance(model, SpectralModel)


def test_a_model_evaluated_once_still_pickles_and_copies():
    model = (Tbabs(nh=0.1) * (Powerlaw() + Vbroad(sigma=100.0) @ Gauss())).named("src")
    flux = model.photon_flux(E_LOW, E_HIGH)  # its nodes now hold what they prepared

    for twin in (pickle.loads(pickle.dumps(model)), copy.deepcopy(model)):
        np.testing.assert_allclose(twin.photon_flux(E_LOW, E_HIGH), flux, rtol=1e-15)


def test_a_model_of_factors_applies_twice():
    """f * (f * x) uses the components of f twice, as t * t * x does."""
    absorption, source = Tbabs(nh=0.3), Powerlaw(alpha=1.5, norm=1.0)
    factors = SpectralModel.from_component(absorption)
    low, high = np.linspace(0.5, 2.0, 16)[:-1], np.linspace(0.5, 2.0, 16)[1:]

    np.testing.assert_allclose(
        (factors * (factors * source)).photon_flux(low, high),
        (absorption * absorption * source).photon_flux(low, high),
        rtol=1e-12,
    )
