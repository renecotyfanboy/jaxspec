"""Values with leading axes, one value per element of a lot: the nodes of the graph and the
component nodes evaluate them as a loop over the elements would."""

import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np
import numpyro.distributions as dist
import pytest

from helpers import no_captured_constants, products, through

from jaxspec.graph import (
    Channels,
    DataNode,
    DiagonalNode,
    EnergyGrid,
    MatrixNode,
    Param,
    Reprojection,
    Values,
    arrays,
    connect,
    evaluate,
    fuse,
    paths,
)
from jaxspec.model import Gauss, Gsmooth, Powerlaw, SpectralModel, Tbabs
from jaxspec.model.spectral import integrate

GRID = EnergyGrid.from_edges(np.geomspace(0.5, 10.0, 61))
FINE = EnergyGrid.from_edges(np.linspace(1.0, 10.0, 91))
COARSE = EnergyGrid.from_edges(np.linspace(1.0, 10.0, 10))
CHANNELS = Channels(np.arange(5), np.linspace(1, 9, 5), np.linspace(2, 10, 5))
GROUPS = Channels(np.arange(3), np.array([1.0, 4, 7]), np.array([4.0, 7, 10]))
RNG = np.random.default_rng(0)


def lot(values):
    """A parameter of a lot of ``len(values)`` elements."""
    return Param(np.asarray(values, dtype=float), dims=("lot",))


# --- component nodes -----------------------------------------------------------------------

ALPHAS = [1.2, 1.7, 2.3]
CASES = {
    "a source of the lot": (lambda x: SpectralModel.from_component(Powerlaw(alpha=x)), ALPHAS),
    "a factor after it": (lambda x: Tbabs(nh=0.3) * Powerlaw(alpha=x), ALPHAS),
    "a factor of the lot": (lambda x: Tbabs(nh=x) * Powerlaw(alpha=1.7), [0.1, 0.5, 1.0]),
    "convolved": (lambda x: Gsmooth(margin=0.5, sigma=0.2) @ Powerlaw(alpha=x), ALPHAS),
    "a convolution of the lot": (
        lambda x: Gsmooth(margin=0.5, sigma=x) @ Gauss(El=3.0, sigma=0.05),
        [0.05, 0.2, 0.5],
    ),
    "with a shared branch": (
        lambda x: Tbabs(nh=0.3) * (Powerlaw(alpha=x) + Powerlaw(alpha=2.0, norm=0.1)),
        ALPHAS,
    ),
    "convolved with a shared branch": (
        lambda x: Gsmooth(margin=0.5, sigma=0.2) @ (Powerlaw(alpha=x) + Gauss(El=3.0, sigma=0.05)),
        ALPHAS,
    ),
}


@pytest.mark.parametrize("case", CASES)
def test_components_go_element_by_element(case):
    make, values = CASES[case]
    flux = make(lot(values)).photon_flux(GRID.e_low, GRID.e_high)
    expected = np.stack([make(value).photon_flux(GRID.e_low, GRID.e_high) for value in values])

    assert flux.shape == (3, len(GRID))
    np.testing.assert_allclose(flux, expected, rtol=1e-12)


def test_integrate_keeps_one_flux_per_element():
    alpha = lot(ALPHAS)
    model = (Tbabs(nh=0.3) * Powerlaw(alpha=alpha)).named("m")
    draws = np.asarray(ALPHAS) + np.array([[0.0], [0.1]])  # 2 draws of 3 elements
    flux = integrate(model, 1.0, 10.0, {alpha: draws}, energy=True)

    assert flux.shape == (2, 3)
    for (d, i), value in np.ndenumerate(draws):
        single = (Tbabs(nh=0.3) * Powerlaw(alpha=value)).named("m")
        np.testing.assert_allclose(flux[d, i], integrate(single, 1.0, 10.0, {}, energy=True))
    # The draws are the axes before the shape of the lot.
    given = model.integrated_flux(1.0, 10.0, params={"powerlaw_1.alpha": draws}, energy=True)
    np.testing.assert_allclose(given, flux, rtol=1e-12)


def test_the_gradient_reaches_each_element():
    model = (Tbabs(nh=0.3) * Powerlaw(alpha=lot(ALPHAS))).named("m")
    weights = np.arange(1.0, 4.0)[:, None]  # the elements weigh differently

    def total(alpha):
        flux = model.photon_flux(GRID.e_low, GRID.e_high, params={"powerlaw_1.alpha": alpha})
        return jnp.sum(weights * flux)

    alpha = jnp.asarray(ALPHAS)
    gradient = jax.grad(total)(alpha)
    for i in range(3):
        step = alpha.at[i].add(1e-6)
        np.testing.assert_allclose(gradient[i], (total(step) - total(alpha)) / 1e-6, rtol=1e-5)


# --- nodes of the graph --------------------------------------------------------------------


def test_setting_a_parameter_of_a_lot_keeps_its_shape():
    param = lot(np.zeros(3))
    param.set(2.0)
    assert param.fixed and np.shape(param.value) == (3,)
    param.set(dist.Uniform(0, 1))
    assert param.prior is not None and np.shape(param.value) == (3,)


def test_a_factor_of_the_lot_scales_each_spectrum():
    factor = lot([0.5, 1.0, 2.0])
    node = DiagonalNode("area", factor)
    spectra = RNG.random((3, 9))

    assert node.scalar and node.operator() is None
    np.testing.assert_allclose(
        through(node, spectra, factor=factor.value), factor.value[:, None] * spectra
    )


def observed_by(exposure):
    """A source of the lot through an area, a redistribution, ``exposure`` and a grouping."""
    graph, rows = nx.MultiDiGraph(), RNG.random((3, 9))
    nodes = [
        Values("src", lot(rows), COARSE),
        DiagonalNode("arf", np.linspace(1.0, 2.0, 9), space=COARSE),
        MatrixNode("rmf", RNG.random((5, 9)), space=COARSE, output_space=CHANNELS),
        DiagonalNode("exposure", exposure, space=CHANNELS if np.shape(exposure)[-1] > 1 else None),
        MatrixNode("grouping", np.kron(np.eye(3), [1, 1])[:, :5], CHANNELS, GROUPS),
    ]
    connect(graph, [*nodes, DataNode("lot", GROUPS)], "lot/src")
    area, rmf, grouping = nodes[1].factor, nodes[2].matrix, nodes[4].matrix
    expected = np.stack(
        [grouping @ (np.ravel(e) * (rmf @ (area * row))) for row, e in zip(rows, exposure)]
    )
    return graph, expected


def test_an_exposure_per_element_goes_before_the_single_product():
    graph, expected = observed_by(np.array([[1000.0], [2000.0], [500.0]]))
    fused = fuse(graph)

    assert [node.name for node in paths(fused)["lot/src"]] == [
        "src",
        "exposure",
        "arf·rmf·grouping",
        "lot",
    ]
    np.testing.assert_allclose(evaluate(fused)["lot"], expected, rtol=1e-12)
    np.testing.assert_allclose(evaluate(graph)["lot"], expected, rtol=1e-12)


def test_a_factor_per_element_and_channel_stays_a_node():
    graph, expected = observed_by(RNG.random((3, 5)) * 1000)
    fused = fuse(graph)

    assert [node.name for node in paths(fused)["lot/src"]] == [
        "src",
        "arf·rmf",
        "exposure",
        "grouping",
        "lot",
    ]
    np.testing.assert_allclose(evaluate(fused)["lot"], expected, rtol=1e-12)


def test_a_matrix_multiplies_rows_and_a_lone_spectrum_at_once():
    matrix = MatrixNode("rmf", RNG.random((5, 9)), space=COARSE, output_space=CHANNELS)
    values = {"lot": RNG.random((3, 9)), "alone": RNG.random(9)}
    result = matrix.apply(values, {})

    np.testing.assert_allclose(result["lot"], values["lot"] @ matrix.matrix.T, rtol=1e-12)
    np.testing.assert_allclose(result["alone"], matrix.matrix @ values["alone"], rtol=1e-12)
    assert products(lambda: matrix.apply(values, {})) == [(5, 4)]


def test_a_reprojection_keeps_the_rows():
    move = Reprojection(FINE, COARSE)
    rows = RNG.random((3, len(FINE)))

    np.testing.assert_allclose(
        through(move, rows), np.stack([through(move, row) for row in rows]), rtol=1e-12
    )


def test_compiled_code_receives_the_arrays_of_a_lot():
    graph = nx.MultiDiGraph()
    big = MatrixNode("rmf", RNG.random((300, 9)), space=COARSE, output_space=None)
    connect(graph, [Values("src", lot(RNG.random((3, 9))), COARSE), big, DataNode("A", None)], "A")
    fused, rows = fuse(graph), {"src.values": RNG.random((3, 9))}
    with no_captured_constants(10_000):
        run = jax.jit(lambda values, given: evaluate(fused, values, given)["A"])
        counts = run(rows, arrays(fused))
    assert counts.shape == (3, 300)
    np.testing.assert_allclose(counts, rows["src.values"] @ big.matrix.T, rtol=1e-12)
