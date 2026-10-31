"""The forward model through a real response: backgrounds as contributions, grids, the
fusion, compiled code, gradients, and the operators through PN."""

import warnings

import jax
import numpy as np
import numpyro.distributions as dist
import pytest

from jaxspec.forward import Model, Observation, load_example_observations
from jaxspec.graph.node import Node, Reprojection
from jaxspec.graph.space import EnergyGrid, log_grid
from jaxspec.graph.walk import evaluate, resolve
from jaxspec.model.additive import APEC, Gauss, Powerlaw
from jaxspec.model.convolution import Gsmooth, Vbroad, Zashift
from jaxspec.model.multiplicative import Tbabs


@pytest.fixture(scope="module")
def pn():
    return load_example_observations("NGC7793_ULX4_PN")["PN"]


@pytest.fixture(scope="module")
def pn_bkg(pn):
    return Observation.from_file(
        pn.background_file,
        response=pn.response,
        grouping=pn.grouping,
        band=(0.5, 8.0),
        name="PN_bkg",
    )


def source():
    absorption = Tbabs(nh=dist.Uniform(0, 1))
    continuum = Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-5, 1e-2))
    return (absorption * continuum).named("src")


def background():
    return Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-6, 1e-2)).named("bkg")


VALUES = {
    "src.tbabs_1.nh": 0.2,
    "src.powerlaw_1.alpha": 1.8,
    "src.powerlaw_1.norm": 1e-4,
    "bkg.powerlaw_1.alpha": 0.5,
    "bkg.powerlaw_1.norm": 1e-5,
}


@pytest.fixture(scope="module")
def with_background(pn, pn_bkg):
    model, bkg = Model(), background()
    model.add(pn, source())
    model.add(pn_bkg, bkg)  # the background in its own region
    model.add(pn, bkg, pn.background_scale(pn_bkg))  # and in the source's
    return model


def folded(observation, flux, scale=1.0):
    """G (t R (A flux)) by hand: the counts of a flux through the response of an
    observation."""
    arf, rmf = observation.response
    rate = rmf.redistribution @ (arf.area * np.asarray(flux))
    return observation.grouping.sparse @ (scale * observation.exposure_time * rate)


def test_a_background_is_two_contributions_of_its_model(pn, pn_bkg, with_background):
    grid = pn.response.grid
    src = source().photon_flux(
        grid.e_low,
        grid.e_high,
        params={"tbabs_1.nh": 0.2, "powerlaw_1.alpha": 1.8, "powerlaw_1.norm": 1e-4},
    )
    bkg = background().photon_flux(
        grid.e_low, grid.e_high, params={"powerlaw_1.alpha": 0.5, "powerlaw_1.norm": 1e-5}
    )
    ratio = pn.backscal[0] / pn_bkg.backscal[0]
    counts = with_background.forward(VALUES)

    np.testing.assert_allclose(counts["PN"], folded(pn, src) + folded(pn, bkg, ratio), rtol=1e-12)
    np.testing.assert_allclose(counts["PN_bkg"], folded(pn_bkg, bkg), rtol=1e-12)


def products(fn, *args):
    """The output shapes of the matrix products of ``fn``."""
    jaxpr = jax.make_jaxpr(fn)(*args)
    return [eqn.outvars[0].aval.shape for eqn in jaxpr.eqns if eqn.primitive.name == "dot_general"]


def test_a_source_and_its_background_share_one_product(pn, with_background):
    # The same response and grouping, single numbers for the exposures and the ratio: the
    # three contributions go through one fused matrix, at once. The two of PN are summed
    # before it.
    def shapes(components):
        return products(lambda v: with_background.forward(v, components=components), VALUES)

    assert shapes(True) == [(len(pn.groups), 3)]
    assert shapes(False) == [(len(pn.groups), 2)]


def test_each_contribution_has_its_entry(with_background):
    parts = with_background.forward(VALUES, components=True)
    totals = with_background.forward(VALUES)

    assert list(parts["PN"]) == ["PN/src/powerlaw_1", "PN/bkg/powerlaw_1"]
    assert list(parts["PN_bkg"]) == ["PN_bkg/bkg/powerlaw_1"]
    np.testing.assert_allclose(np.maximum(sum(parts["PN"].values()), 1e-6), totals["PN"])


def test_the_fused_graph_computes_the_same(with_background):
    values = with_background._values(VALUES)
    unfused = evaluate(resolve(with_background.graph), values)
    fused = with_background.forward(VALUES)

    for name, counts in fused.items():
        np.testing.assert_allclose(counts, np.maximum(unfused[name], 1e-6), rtol=1e-12)


def test_a_model_on_a_finer_grid_is_reprojected_onto_the_response(pn):
    grid = pn.response.grid
    fine = EnergyGrid.from_edges(np.geomspace(grid.e_low[0], grid.e_high[-1], 4001), name="fine")
    fine_node = Node(name="fine", space=fine)
    model = Model().add_path(source(), fine_node, *pn.response, pn.exposure, pn.grouping, pn)
    values = {k: v for k, v in VALUES.items() if k.startswith("src")}

    assert model.plan() == (
        "PN/src/powerlaw_1: src.powerlaw_1 on 4000 bins (fine), "
        "reprojected onto 2067 bins for PN_arf"
    )
    flux = source().photon_flux(
        fine.e_low,
        fine.e_high,
        params={"tbabs_1.nh": 0.2, "powerlaw_1.alpha": 1.8, "powerlaw_1.norm": 1e-4},
    )
    moved = Reprojection(fine, grid).operator() @ np.asarray(flux)
    np.testing.assert_allclose(model.forward(values)["PN"], folded(pn, moved), rtol=1e-12)


def test_compiled_code_receives_the_arrays(with_background):
    previous = jax.config.jax_captured_constants_warn_bytes
    jax.config.update("jax_captured_constants_warn_bytes", 1_000_000)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="A large amount of constants")
            run = jax.jit(with_background.forward)
            counts = run(VALUES, with_background.arrays)
            with pytest.raises(UserWarning, match="A large amount of constants"):
                jax.jit(lambda v: with_background.forward(v)).lower(VALUES)
    finally:
        jax.config.update("jax_captured_constants_warn_bytes", previous)
    for name, expected in with_background.forward(VALUES).items():
        np.testing.assert_allclose(counts[name], expected, rtol=1e-12)


def test_the_gradient_is_that_of_finite_differences(with_background):
    with_background.set_parameters({"src.tbabs_1.nh": dist.Uniform(0, 1)})

    def loglike(values):
        return with_background.log_likelihood(values)

    gradient = jax.grad(loglike)(VALUES)
    for name, value in VALUES.items():
        step = 1e-6 * value
        up, down = dict(VALUES, **{name: value + step}), dict(VALUES, **{name: value - step})
        numerical = (loglike(up) - loglike(down)) / (2 * step)
        np.testing.assert_allclose(gradient[name], numerical, rtol=1e-5)


def through(pn, model, values):
    return Model().add(pn, model.named("src")).forward(values)["PN"]


def relative(value, expected):
    """The largest relative difference, on the groups with at least a millionth of the
    largest number of counts."""
    kept = expected > 1e-6 * np.max(expected)
    return float(np.max(np.abs(np.asarray(value) / np.asarray(expected) - 1)[kept]))


def test_a_velocity_on_apec_through_pn_is_bapec(pn):
    values = {"src.apec_1.kT": 5.0, "src.apec_1.norm": 1e-2}
    broadened = through(pn, Vbroad(sigma=300.0) * APEC(), values)
    bapec = through(pn, APEC(broadening=True, velocity=300.0), values)

    assert relative(broadened, bapec) < 3e-4


def test_a_redshift_on_apec_through_pn_is_apec_at_that_redshift(pn):
    # A shift by a whole number of bins of the grid in ln E keeps the lines narrower than a
    # bin; APEC divides its flux by 1 + z, zashift keeps the photons.
    step = log_grid(pn.response.grid, *Zashift().reach(), oversample=4).step
    z = float(np.expm1(117 * step))
    values = {"src.apec_1.kT": 5.0, "src.apec_1.norm": 1e-2}
    shifted = through(pn, Zashift(z=z, oversample=4) * APEC(), values)
    redshifted = through(pn, APEC(redshift=z), values)

    assert relative(shifted, (1 + z) * np.asarray(redshifted)) < 1e-4


def test_a_smoothed_line_through_pn_is_a_wider_line(pn):
    grid = pn.response.grid
    values = {"src.gauss_1.norm": 2e-5}
    smoothed = through(pn, Gsmooth(sigma=0.15) * Gauss(El=6.4, sigma=0.05), values)
    # The flux of a bin is spread from its middle: the width of the bins adds.
    width = np.diff(grid.e_low)[np.searchsorted(grid.e_low, 6.4)]
    wider = through(pn, Gauss(El=6.4, sigma=np.sqrt(0.05**2 + 0.15**2 + width**2 / 12)), values)

    assert relative(smoothed, wider) < 1e-5  # 5e-4 without the width of the bins
