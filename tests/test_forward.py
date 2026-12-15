"""The forward model through a real response: backgrounds as contributions, grids, the
fusion, compiled code, gradients, and the operators through PN."""

import pickle

import jax
import numpy as np
import numpyro.distributions as dist
import pytest

from conftest import background_of
from helpers import no_captured_constants, products

from jaxspec.data import example_files
from jaxspec.forward import (
    ARF,
    Model,
    Observation,
    Response,
    load_example_observations,
    load_response,
)
from jaxspec.graph.fuse import fused_node
from jaxspec.graph.node import MatrixNode, Node, Reprojection
from jaxspec.graph.space import EnergyGrid, log_grid
from jaxspec.model.additive import APEC, Gauss, Powerlaw
from jaxspec.model.multiplicative import Tbabs
from jaxspec.model.operators import Vbroad, Zashift


@pytest.fixture(scope="module")
def pn():
    return load_example_observations("NGC7793_ULX4_PN")["PN"]


@pytest.fixture(scope="module")
def pn_bkg(pn):
    return background_of(pn, grouping=pn.grouping)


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
SRC_VALUES = {name: value for name, value in VALUES.items() if name.startswith("src")}


def source_flux(grid):
    """The photon flux of the source at ``VALUES``, in the bins of ``grid``."""
    params = {name.removeprefix("src."): value for name, value in SRC_VALUES.items()}
    return source().photon_flux(grid.e_low, grid.e_high, params=params)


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
    src = source_flux(grid)
    bkg = background().photon_flux(
        grid.e_low, grid.e_high, params={"powerlaw_1.alpha": 0.5, "powerlaw_1.norm": 1e-5}
    )
    ratio = pn.backscal[0] / pn_bkg.backscal[0]
    counts = with_background.forward(VALUES)

    np.testing.assert_allclose(counts["PN"], folded(pn, src) + folded(pn, bkg, ratio), rtol=1e-12)
    np.testing.assert_allclose(counts["PN_bkg"], folded(pn_bkg, bkg), rtol=1e-12)


def test_a_source_and_its_background_share_one_product(pn, with_background):
    # The same response and grouping, single numbers for the exposures and the ratio: the
    # three contributions go through one fused matrix, at once. The two of PN are summed
    # before it.
    def shapes(components):
        return products(lambda v: with_background.forward(v, components=components), VALUES)

    assert shapes(True) == [(len(pn.groups), 3)]
    assert shapes(False) == [(len(pn.groups), 2)]


def test_two_areas_in_front_of_one_matrix_share_one_product(pn):
    # Two sky regions seen by one camera, each through its own ARF (spatial-spectral
    # mixing): the RMF and the grouping are one product, after the ARFs.
    far_area = ARF(pn.response.grid, 0.2 * pn.response.arf.area, name="far_to_PN")
    model = Model()
    model.add(pn, source())
    model.add(pn, background(), instrument=Response(far_area, pn.response.rmf))

    assert products(lambda v: model.forward(v), VALUES) == [(len(pn.groups), 1)]
    grid, (_, rmf) = pn.response.grid, pn.response
    bkg = background().photon_flux(
        grid.e_low, grid.e_high, params={"powerlaw_1.alpha": 0.5, "powerlaw_1.norm": 1e-5}
    )
    far = pn.grouping.sparse @ (pn.exposure_time * (rmf.redistribution @ (far_area.area * bkg)))
    expected = folded(pn, source_flux(grid)) + far
    np.testing.assert_allclose(model.forward(VALUES)["PN"], expected, rtol=1e-12)


def test_only_the_matrices_the_evaluation_reads_are_dense(pn):
    """The RMF and the grouping keep their sparse matrix alone, `fuse` makes the dense
    product it evaluates: a pickled observation holds no dense copy."""
    rmf, grouping = pn.response.rmf, pn.grouping
    dense = [node for node in Model().add(pn, source()).evaluated if isinstance(node, MatrixNode)]

    assert rmf.matrix is None and grouping.matrix is None
    assert dense and all(node.matrix is not None for node in dense)
    assert fused_node([rmf]).matrix is not None  # a matrix alone in its run
    dense_rmf = 8 * rmf.sparse.shape[0] * rmf.sparse.shape[1]  # bytes, in float64
    assert len(pickle.dumps(pn)) < dense_rmf / 4


def test_a_source_reaches_an_observation_through_two_matrices(pn):
    # A response split in two matrices, as the extra-large one of Resolve: one path through
    # each, the second labelled apart. Their counts add up.
    arf, rmf = pn.response
    tenth = 0.1 * rmf.redistribution.astype(np.float64)
    other = type(rmf)(rmf.grid, rmf.channels, tenth, name="PN_other")
    model, src = Model(), source()
    model.add(pn, src)
    model.add(pn, src, instrument=(arf, other), label="PN/src/other")

    assert list(model.forward(SRC_VALUES, components=True)["PN"]) == [
        "PN/src/powerlaw_1",
        "PN/src/other/powerlaw_1",
    ]
    np.testing.assert_allclose(
        model.forward(SRC_VALUES)["PN"], 1.1 * folded(pn, source_flux(arf.grid)), rtol=1e-12
    )
    with pytest.raises(ValueError, match="already in the model"):
        model.add(pn, src, instrument=(arf, other))


def test_a_source_is_computed_once_on_grids_of_the_same_bins(pn, monkeypatch):
    # Two responses on two grids of the same bins, as those of two observations: the flux
    # of the source is computed once for both.
    arf, rmf = pn.response
    grid = EnergyGrid(rmf.grid.e_low.copy(), rmf.grid.e_high.copy())
    twin = Response(
        ARF(grid, arf.area, name="PN_arf_twin"),
        type(rmf)(grid, rmf.channels, rmf.redistribution, name="PN_rmf_twin"),
    )
    model, src = Model(), source()
    model.add(pn, src)
    model.add(pn, src, instrument=twin, label="PN/src/twin")
    calls = []
    flux = Powerlaw._photon_flux
    monkeypatch.setattr(Powerlaw, "_photon_flux", lambda *a, **k: calls.append(1) or flux(*a, **k))
    parts = model.forward(SRC_VALUES, components=True)["PN"]

    assert len(calls) == 1
    np.testing.assert_allclose(parts["PN/src/twin/powerlaw_1"], parts["PN/src/powerlaw_1"])


def test_a_model_on_a_finer_grid_is_reprojected_onto_the_response(pn):
    grid = pn.response.grid
    fine = EnergyGrid.from_edges(np.geomspace(grid.e_low[0], grid.e_high[-1], 4001), name="fine")
    fine_node = Node(name="fine", space=fine)
    model = Model().add_path(source(), fine_node, *pn.response, pn.exposure, pn.grouping, pn)

    assert model.plan() == (
        "PN/src/powerlaw_1: src.powerlaw_1 on 4000 bins (fine), "
        "reprojected onto 2067 bins for PN_arf"
    )
    moved = Reprojection(fine, grid).operator() @ np.asarray(source_flux(fine))
    np.testing.assert_allclose(model.forward(SRC_VALUES)["PN"], folded(pn, moved), rtol=1e-12)


def test_a_response_read_without_arf(pn):
    """As for a particle background: the matrix alone, for a spectrum read or made up."""
    files = example_files("NGC7793_ULX4_PN")["PN"]
    response = load_response(files["rmf"])
    read = Observation.from_file(files["pha"], response=response, band=(0.5, 8.0), name="read")
    mock = Observation.mock(response, 1e4, band=(0.5, 8.0), name="mock")

    assert response.arf is None and read.response.grid is mock.response.grid is response.grid
    np.testing.assert_array_equal(read.grouped_counts, pn.grouped_counts)
    model = Model()
    for obs in (read, mock):
        model.add(obs, Powerlaw().named(f"src_{obs.name}"))
    counts = model.forward()
    for obs in (read, mock):
        assert counts[obs.name].shape == obs.grouped_counts.shape
        assert np.all(np.isfinite(counts[obs.name])) and np.all(counts[obs.name] > 0)


def test_compiled_code_receives_the_arrays(with_background):
    with no_captured_constants():
        run = jax.jit(with_background.forward)
        counts = run(VALUES, with_background.arrays)
        with pytest.raises(UserWarning, match="A large amount of constants"):
            jax.jit(lambda v: with_background.forward(v)).lower(VALUES)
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
    broadened = through(pn, Vbroad(sigma=300.0) @ APEC(), values)
    bapec = through(pn, APEC(broadening=True, velocity=300.0), values)

    assert relative(broadened, bapec) < 3e-4


def test_a_redshift_on_apec_through_pn_is_apec_at_that_redshift(pn):
    # A shift by a whole number of bins of the grid in ln E keeps the lines narrower than a
    # bin; APEC divides its flux by 1 + z, as zashift.
    step = log_grid(pn.response.grid, *Zashift().reach(), oversample=4).step
    z = float(np.expm1(117 * step))
    values = {"src.apec_1.kT": 5.0, "src.apec_1.norm": 1e-2}
    shifted = through(pn, Zashift(z=z, oversample=4) @ APEC(), values)
    redshifted = through(pn, APEC(redshift=z), values)

    assert relative(shifted, redshifted) < 1e-4


def test_a_free_redshift_through_pn_is_compiled_and_is_the_fixed_one(pn):
    def line(**redshifts):
        absorbed = Tbabs(nh=0.5, redshift=redshifts["tbabs"])
        return absorbed * Gauss(lambdal=2.0, velocity=3000.0, redshift=redshifts["gauss"])

    free = Model().add(pn, line(tbabs=dist.Uniform(0, 1), gauss=dist.Uniform(0, 1)).named("src"))
    values = {"src.tbabs_1.redshift": 0.3, "src.gauss_1.redshift": 0.1}

    with no_captured_constants():
        counts = jax.jit(free.forward)(values, free.arrays)["PN"]

    np.testing.assert_allclose(counts, through(pn, line(tbabs=0.3, gauss=0.1), {}), rtol=1e-10)
