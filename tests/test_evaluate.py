"""Evaluating a forward graph: fused operators, shared evaluations, jit arguments."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest

from helpers import assert_no_captured_constants

from jaxspec.forward import (
    ARF,
    EnergyGrid,
    Instrument,
    Model,
    Observation,
    load_example_observations,
)
from jaxspec.model.abc import AdditiveComponent
from jaxspec.model.additive import APEC, Blackbodyrad, Powerlaw
from jaxspec.model.instrument import ConstantShift, InstrumentEffect, Scale
from jaxspec.model.multiplicative import MultiplicativeConstant, Tbabs
from jaxspec.model.node import Link, Param, param


@pytest.fixture(scope="module")
def observations():
    return load_example_observations("NGC7793_ULX4_ALL")


def recording_component(seen):
    """An additive toy recording the bounds it is integrated on."""

    class Toy(AdditiveComponent):
        norm: Param = param(1.0)

        def cumulative_continuum(self, energy, *, norm):
            seen.append(energy)
            return norm * jnp.log(energy)

    return Toy()


def transfer(obs):
    grid, arf, rmf = obs.response.grid, obs.response.arf, obs.response.rmf
    matrix = obs.matrix() @ (rmf.matrix().astype(float) @ arf.matrix() * obs.exposure_time)
    return grid, matrix.toarray()


def jaxpr(model):
    """The jaxpr of an evaluation."""
    return jax.make_jaxpr(lambda a, s: model._compile()[2](a, s))(
        model.arrays, model.parameters.values()
    )


def products(model) -> int:
    """The number of matrix products of an evaluation."""
    return sum(e.primitive.name == "dot_general" for e in jaxpr(model).eqns)


def test_one_product_per_line(observations):
    model = Model()
    src = (Tbabs() * Powerlaw()).named("src")
    for obs in observations.values():
        model.add(obs, src)

    assert products(model) == 3


def test_a_model_on_a_shared_grid_is_evaluated_once(observations):
    seen = []
    source = recording_component(seen).named("src")
    obs = observations["PN"]
    model = Model()
    model.add(Observation.mock(obs.response, 1e4, name="a"), source)
    model.add(Observation.mock(obs.response, 1e4, name="b"), source)

    model.forward()
    assert len(seen) == 1


def test_the_same_component_twice_counts_twice(observations):
    obs = observations["PN"]
    p = Powerlaw()
    single, double = Model(), Model()
    single.add(obs, p.named("src"))
    double.add(obs, (p + p).named("src"))

    np.testing.assert_allclose(
        np.asarray(double.forward()["PN"]), 2 * np.asarray(single.forward()["PN"]), rtol=1e-12
    )


def test_expected_counts_are_floored(observations):
    model = Model()
    model.add(observations["PN"], Powerlaw().named("src"))

    np.testing.assert_array_equal(model.forward({"src.powerlaw_1.norm": 0.0})["PN"], 1e-6)


def test_shift_on_the_native_grid_is_the_exact_shifted_integral(observations):
    obs = observations["PN"]
    src = (Tbabs() * Powerlaw()).named("src")
    model = Model()
    model.add(obs, src, Instrument(obs.response, ConstantShift(offset=0.03)))
    grid, matrix = transfer(obs)

    shifted = src.photon_flux(np.clip(grid.e_low + 0.03, 1e-6, None), grid.e_high + 0.03)
    np.testing.assert_allclose(
        np.asarray(model.forward()["PN"]),
        np.clip(matrix @ np.asarray(shifted), 1e-6, None),
        rtol=1e-12,
    )


def test_a_fitted_shift_keeps_shared_bounds(observations):
    """An elementwise shift keeps contiguous bins contiguous, even when traced."""
    seen = []
    obs = observations["PN"]
    model = Model()
    cal = Instrument(obs.response, ConstantShift(), name="cal")
    model.add(obs, recording_component(seen).named("src"), cal)

    model.forward({"cal.constantshift_1.offset": 0.05})
    assert seen[-1].shape == (len(obs.response.grid) + 1,)


def test_components_receive_the_concrete_grid(observations):
    """Unshifted bounds reach a component untouched, e.g. for APEC's line window."""
    seen = []

    class Toy(AdditiveComponent):
        norm: Param = param(1.0)

        def integrated_continuum(self, e_low, e_high, *, norm):
            seen.append(e_low)
            return norm * (e_high - e_low)

    obs = observations["PN"]
    model = Model()
    model.add(obs, Toy().named("src"))
    model.forward()

    assert seen[-1] is obs.response.grid.e_low


def test_fixed_scales_are_fused_and_free_scales_multiply(observations):
    obs = observations["PN"]
    src = Powerlaw().named("src")
    fixed, free = Model(), Model()
    fixed.add(obs, src, (Scale(factor=2.0, name="k"), obs.response))
    free.add(obs, src, (Scale(factor=dist.Uniform(0.0, 5.0), name="k"), obs.response))

    np.testing.assert_allclose(
        np.asarray(fixed.forward()["PN"]),
        np.asarray(free.forward({"k.factor": 2.0})["PN"]),
        rtol=1e-12,
    )


def test_a_fixed_row_is_given_only_at_its_value(observations):
    """A value given for a fixed row must be its own: the exposure is fused into the
    response, and every fixed row is fixed alike."""
    obs = observations["PN"]
    model = Model()
    model.add(obs, (Tbabs(nh=0.1) * Powerlaw()).named("src"))
    exposure = model.parameters["PN_exposure.factor"].value

    for name, value in (("PN_exposure.factor", 2 * exposure), ("src.tbabs_1.nh", 0.5)):
        with pytest.raises(ValueError, match=rf"'{name}' is fixed"):
            model.forward({name: value})
    with pytest.raises(ValueError, match="is fixed"):
        jax.jit(lambda nh: model.forward({"src.tbabs_1.nh": nh}))(0.1)
    np.testing.assert_array_equal(
        np.asarray(model.forward({"PN_exposure.factor": exposure, "src.tbabs_1.nh": 0.1})["PN"]),
        np.asarray(model.forward()["PN"]),
    )


def test_a_factor_before_the_grid_must_be_a_scalar(observations):
    obs = observations["PN"]
    n = len(obs.response.grid)
    for factor in (np.ones(n), Param(np.ones(n), prior=dist.Uniform(0.0, 2.0))):
        with pytest.raises(TypeError, match=r"'k'.*before the energy grid must be a scalar"):
            Model().add(
                obs, Powerlaw().named("src"), (Scale(factor=factor, name="k"), obs.response)
            )


@pytest.mark.parametrize("axis", ["energy", "channel"])
def test_a_free_array_factor_scales_its_own_axis(observations, axis):
    """Per energy bin (between ARF and RMF) or per channel (after the RMF), in place."""
    obs = observations["PN"]
    grid, arf, rmf = obs.response.grid, obs.response.arf, obs.response.rmf
    n = len(grid) if axis == "energy" else len(rmf.channels)
    k = Scale(factor=Param(np.ones(n), prior=dist.Uniform(0.0, 2.0)), name="k")
    src = (Tbabs() * (Powerlaw() + Blackbodyrad())).named("src")
    model = Model()
    path = (arf, k, rmf) if axis == "energy" else (arf, rmf, k)
    model.add_path(src, grid, *path, obs.exposure, obs)

    factor = np.linspace(-0.2, 1.8, n)  # negative values are clipped at 0
    kept = np.clip(factor, 0.0, None)
    redistribution = rmf.matrix().astype(float)

    def reference(flux):
        rate = arf.area * np.asarray(flux)
        if axis == "energy":
            rate = redistribution @ (kept * rate)
        else:
            rate = kept * (redistribution @ rate)
        return np.clip(obs.matrix() @ rate * obs.exposure_time, 1e-6, None)

    np.testing.assert_allclose(
        np.asarray(model.forward({"k.factor": factor})["PN"]),
        reference(src.photon_flux(grid.e_low, grid.e_high)),
        rtol=1e-12,
    )
    parts = model.forward({"k.factor": factor}, components=True)["PN"]["PN/src"]
    branches = src.photon_flux(grid.e_low, grid.e_high, split_branches=True)
    assert set(parts) == set(branches)
    for branch, flux in branches.items():
        np.testing.assert_allclose(np.asarray(parts[branch]), reference(flux), rtol=1e-12)
    assert_no_captured_constants(model)


def test_a_linked_array_factor_scales_its_own_axis(observations):
    """The shape of a factor is that of its value in the table, here computed by a Link."""
    obs = observations["PN"]
    grid, arf, rmf = obs.response.grid, obs.response.arf, obs.response.rmf
    curve = np.linspace(0.2, 1.8, len(grid))
    s = Scale(factor=Param(1.0, prior=dist.Uniform(0.5, 2.0)), name="s")
    k = Scale(factor=Link(lambda x: jnp.asarray(curve) ** x, s.factor), name="k")
    src = Powerlaw().named("src")
    model = Model()
    model.add_path(src, grid, arf, k, rmf, s, obs.exposure, obs)

    flux = np.asarray(src.photon_flux(grid.e_low, grid.e_high))
    rate = rmf.matrix().astype(float) @ (curve**2 * arf.area * flux)
    np.testing.assert_allclose(
        np.asarray(model.forward({"s.factor": 2.0})["PN"]),
        np.clip(obs.matrix() @ rate * obs.exposure_time * 2.0, 1e-6, None),
        rtol=1e-12,
    )


def test_a_factor_before_the_grid_is_checked_on_its_table_value(observations):
    """add_path sees the value of the node; a Link, or a fixed row, can make it an array."""
    obs = observations["PN"]
    n = len(obs.response.grid)
    src = Powerlaw().named("src")
    linked, fixed = Model(), Model()
    k = Scale(factor=Link(lambda a: a * jnp.ones(n), src.powerlaw_1.alpha), name="k")
    linked.add(obs, src, (k, obs.response))
    fixed.add(obs, src, (Scale(name="k"), obs.response))
    fixed.parameters.fix("k.factor", value=np.ones(n))
    for model in (linked, fixed):
        with pytest.raises(TypeError, match="before the energy grid must be a scalar; k has"):
            model.forward()


@pytest.mark.parametrize("place", ["before the grid", "after the grid"])
def test_a_one_element_factor_is_a_scalar(observations, place):
    """It multiplies the result like a number, and keeps one product per contribution."""
    obs = observations["PN"]
    grid, arf, rmf = obs.response.grid, obs.response.arf, obs.response.rmf
    src = Powerlaw().named("src")

    def expected_counts(factor, values=None):
        k = Scale(factor=factor, name="k")
        model = Model()
        path = (k, grid, arf) if place == "before the grid" else (grid, arf, k)
        model.add_path(src, *path, rmf, obs.exposure, obs)
        assert products(model) == 1
        return np.asarray(model.forward(values)["PN"])

    reference = expected_counts(2.0)
    free = Param(np.ones(1), prior=dist.Uniform(0.0, 3.0))
    for counts in (
        expected_counts(np.array([2.0])),
        expected_counts(free, {"k.factor": np.array([2.0])}),
    ):
        np.testing.assert_allclose(counts, reference, rtol=1e-12)


def test_only_scalar_factors_stand_between_two_grids(observations):
    """A flux is resampled onto the next grid before the factors apply: only a scalar
    commutes with the resampling."""
    obs = observations["PN"]
    grid, arf, rmf = obs.response.grid, obs.response.arf, obs.response.rmf
    n = len(grid)
    fine = EnergyGrid.from_edges(np.geomspace(0.05, 20.0, n + 1), name="fine")
    target = EnergyGrid(grid.e_low, grid.e_high, name="target")
    src = Powerlaw().named("src")

    def model_of(*middle, after=()):
        model = Model()
        model.add_path(src, *middle, target, *after, rmf, obs.exposure, obs)
        return model

    for middle in (
        (fine, Scale(factor=np.linspace(0.5, 1.5, n))),
        (fine, Scale(factor=Param(np.ones(n), prior=dist.Uniform(0.0, 2.0)))),
        (grid, arf),
    ):
        with pytest.raises(
            TypeError, match=r"'PN/src', target follows an array.*only scalar factors"
        ):
            model_of(*middle).forward()

    reference = model_of(fine, after=(Scale(factor=2.0),)).forward()["PN"]
    for factor in (2.0, np.array([2.0])):
        np.testing.assert_allclose(
            np.asarray(model_of(fine, Scale(factor=factor)).forward()["PN"]),
            np.asarray(reference),
            rtol=1e-12,
        )


def test_components_split_by_line_and_branch(observations):
    obs = observations["PN"]
    model = Model()
    model.add(obs, (Tbabs() * (Powerlaw() + Powerlaw())).named("src"))

    parts = model.forward(components=True)["PN"]["PN/src"]
    assert set(parts) == {"tbabs_1*powerlaw_1", "tbabs_1*powerlaw_2"}


def test_apec_tables_are_shared_arguments(observations):
    model = Model()
    src = APEC(energy_band=(0.3, 12.0)).named("src")
    for obs in observations.values():
        model.add(obs, src)

    tables = [
        prepared.components["apec_1"].tables["cont_F"]
        for prepared in model.arrays["models"].values()
    ]
    assert len(tables) == 3 and all(t is tables[0] for t in tables)


def test_no_array_is_captured_as_a_constant(observations):
    model = Model()
    src = (Tbabs() * APEC(energy_band=(0.3, 12.0))).named("src")
    for obs in observations.values():
        model.add(obs, src)
    assert_no_captured_constants(model)


def pulses(response, n: int, band=(0.5, 8.0)):
    """``n`` spectral models, each seen through ``response`` by its own observation, all
    grouped alike: one common absorption, a photon index per observation."""
    tbabs = Tbabs(nh=0.3)
    return [
        (
            Observation.mock(response, 1e3 * (i + 1), band=band, name=f"pulse_{i}"),
            (tbabs * Powerlaw(alpha=1.5 + 0.2 * i, norm=1e-3)).named(f"src_{i}"),
        )
        for i in range(n)
    ]


def expected_counts(obs, src):
    """The counts of ``src`` in ``obs``, from the node matrices."""
    grid, matrix = transfer(obs)
    return np.maximum(matrix @ np.asarray(src.photon_flux(grid.e_low, grid.e_high)), 1e-6)


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
def test_observations_grouped_alike_are_folded_in_one_product(observations, sparse):
    model = Model(sparse=sparse)
    for obs, src in pulses(observations["PN"].response, 3):
        model.add(obs, src)

    assert len(model.arrays["operators"]) == 1
    assert sparse or products(model) == 1
    counts = model.forward()
    assert list(counts) == list(model.observations)
    for obs, src in pulses(observations["PN"].response, 3):
        np.testing.assert_allclose(counts[obs.name], expected_counts(obs, src), rtol=1e-10)
    assert_no_captured_constants(model)


def test_observations_grouped_differently_keep_their_products(observations):
    response = observations["PN"].response
    model = Model()
    model.add(Observation.mock(response, 1e3, band=(0.5, 8.0), name="a"), Powerlaw().named("x"))
    model.add(Observation.mock(response, 1e3, band=(1.0, 8.0), name="b"), Powerlaw().named("y"))

    assert products(model) == 2


def test_spectra_read_with_one_grouping_share_their_product(observations):
    pn = observations["PN"]
    regrouped = Observation.from_file(
        pn.background_file, response=pn.response, grouping=pn.grouping, name="regrouped"
    )
    model = Model()
    model.add(pn, Powerlaw().named("x"))
    model.add(regrouped, Powerlaw(alpha=2.0).named("y"))

    np.testing.assert_array_equal(regrouped.out_energies, pn.out_energies)
    assert products(model) == 1


def test_models_of_the_same_structure_are_evaluated_together(observations):
    seen = []
    toy = recording_component(seen)
    response = observations["PN"].response
    pairs = [
        (Observation.mock(response, 1e3, band=(0.5, 8.0), name=f"p{i}"), type(toy)(norm=i + 1.0))
        for i in range(3)
    ]
    model = Model()
    for obs, component in pairs:
        model.add(obs, component.named(f"s_{obs.name}"))

    counts = model.forward()
    assert len(seen) == 1
    for obs, component in pairs:
        np.testing.assert_allclose(
            counts[obs.name], expected_counts(obs, component.named("alone")), rtol=1e-10
        )


@pytest.mark.parametrize("abundance_table", ["angr", "aspl"])
def test_apec_models_of_one_abundance_table_are_evaluated_together(
    observations, monkeypatch, abundance_table
):
    traced = []
    integrate = APEC.integrated_continuum

    def recording(self, e_low, e_high, **values):
        traced.append(e_low)
        return integrate(self, e_low, e_high, **values)

    monkeypatch.setattr(APEC, "integrated_continuum", recording)
    model = Model()
    for i in range(3):
        obs = Observation.mock(observations["PN"].response, 1e3, band=(0.5, 8.0), name=f"p{i}")
        apec = APEC(energy_band=(0.3, 12.0), abundance_table=abundance_table, kT=1.0 + 0.1 * i)
        model.add(obs, apec.named(f"s{i}"))
    model.forward()

    assert len(traced) == 1


def test_grouped_alike_contributions_split_by_branch(observations):
    model = Model()
    for obs, src in pulses(observations["PN"].response, 2):
        model.add(obs, src)

    total, parts = model.forward(), model.forward(components=True)
    for name in model.observations:
        (branches,) = parts[name].values()
        assert set(branches) == {"tbabs_1*powerlaw_1"}
        np.testing.assert_allclose(sum(branches.values()), total[name], rtol=1e-12)


def test_lines_into_one_observation_are_summed_before_the_product(observations):
    # A source and a background seen through the same response: one matrix-vector product.
    obs = observations["PN"]
    src, bkg = Powerlaw().named("src"), Blackbodyrad(kT=0.3).named("bkg")
    model = Model()
    model.add(obs, src)
    model.add(obs, bkg, (Scale(factor=dist.Uniform(0, 5), name="level"), obs.response))

    (product,) = [e for e in jaxpr(model).eqns if e.primitive.name == "dot_general"]
    assert product.outvars[0].aval.shape == (len(obs.groups),)
    grid, matrix = transfer(obs)
    flux = src.photon_flux(grid.e_low, grid.e_high) + 2.0 * bkg.photon_flux(grid.e_low, grid.e_high)
    np.testing.assert_allclose(
        model.forward({"level.factor": 2.0})["PN"],
        np.maximum(matrix @ np.asarray(flux), 1e-6),
        rtol=1e-10,
    )
    parts = model.forward({"level.factor": 2.0}, components=True)["PN"]
    assert set(parts) == {"PN/src", "PN/bkg"}


def test_models_tying_their_parameters_differently_are_evaluated_apart(observations):
    """One index in both slots of ``a``, in the first slot only of ``b``."""
    response = observations["PN"].response
    p, q = Param(1.5), Param(2.5)
    a = (Powerlaw(alpha=p, norm=1e-3) + Powerlaw(alpha=p, norm=2e-3)).named("a")
    b = (Powerlaw(alpha=p, norm=1e-3) + Powerlaw(alpha=q, norm=2e-3)).named("b")
    pairs = [
        (Observation.mock(response, 1e3, band=(0.5, 8.0), name=f"o_{src.name}"), src)
        for src in (a, b)
    ]
    for order in (pairs, pairs[::-1]):
        model = Model()
        for obs, src in order:
            model.add(obs, src)
        counts = model.forward()
        for obs, src in pairs:
            np.testing.assert_allclose(counts[obs.name], expected_counts(obs, src), rtol=1e-10)


def test_models_written_differently_are_evaluated_apart(observations):
    """The same components and branches, but ``c * (x + y)`` against ``c * x + c * y``:
    each is computed as it is written, so they are not one vectorised call."""
    response = observations["PN"].response
    seen = []
    toy = type(recording_component(seen))

    def factored(c, x, y):
        return c * (x + y)

    def distributed(c, x, y):
        return c * x + c * y

    for second, evaluations in [(factored, 2), (distributed, 4)]:
        seen.clear()
        pairs = [
            (
                Observation.mock(response, 1e3, band=(0.5, 8.0), name=f"o_{i}"),
                compose(MultiplicativeConstant(norm=2.0), toy(norm=i + 1.0), toy(norm=3.0)),
            )
            for i, compose in enumerate((factored, second))
        ]
        model = Model()
        for i, (obs, src) in enumerate(pairs):
            model.add(obs, src.named(f"s_{i}"))

        counts = model.forward()
        assert len(seen) == evaluations
        for obs, src in pairs:
            np.testing.assert_allclose(counts[obs.name], expected_counts(obs, src), rtol=1e-10)


def _differing_by_operands():
    x, y = Powerlaw(alpha=1.0, norm=1.0), Powerlaw(alpha=2.0, norm=5.0)
    return x * MultiplicativeConstant(norm=3.0) + y, x + MultiplicativeConstant(norm=3.0) * y


def _differing_by_names():
    def build(last):
        factors = {"a": MultiplicativeConstant(norm=2.0), "b": MultiplicativeConstant(norm=7.0)}
        return (
            factors["a"] * Powerlaw(alpha=1.0, norm=1.0)
            + factors["b"] * Powerlaw(alpha=2.0, norm=5.0)
            + factors[last] * Powerlaw(alpha=1.5, norm=3.0)
        )

    return build("a"), build("b")


@pytest.mark.parametrize(
    "build", [_differing_by_operands, _differing_by_names], ids=["operands", "names"]
)
def test_models_differing_by_what_a_node_combines_are_evaluated_apart(observations, build):
    """The same components and the same kinds of nodes, in the same order: only the
    operands of a node (``x * c + y`` against ``x + c * y``) or the component it holds
    (``a * z`` against ``b * z``) tell the two models apart."""
    response = observations["PN"].response
    pairs = [
        (Observation.mock(response, 1e3, band=(0.5, 8.0), name=f"o_{i}"), src)
        for i, src in enumerate(build())
    ]
    model = Model()
    for i, (obs, src) in enumerate(pairs):
        model.add(obs, src.named(f"s_{i}"))

    counts = model.forward()
    for obs, src in pairs:
        np.testing.assert_allclose(counts[obs.name], expected_counts(obs, src), rtol=1e-10)


class Square(InstrumentEffect):
    """A non-linear effect on the rate."""

    k: Param = param(1.0)

    def rate(self, rate, e_low, e_high, *, k):
        return k * rate**2


class Spread(InstrumentEffect):
    """Records the mean rate in every energy bin, reached or not."""

    def rate(self, rate, e_low, e_high):
        return jnp.full_like(rate, jnp.mean(rate))


def test_an_own_background_through_the_instrument_of_its_source(observations):
    """Its paths are summed at the effect on the rate with those of the background, as
    through an instrument of its own holding the same effect."""
    pn = observations["PN"]
    square = Square(k=2.0)

    def forward(separate: bool):
        det = Instrument(pn.response, square, name="det")
        bkg = Observation.from_file(
            pn.background_file,
            response=Instrument(det, name="bkg_det") if separate else det,
            name="PN_bkg",
        )
        model = Model()
        model.add(pn, Powerlaw(alpha=2.0, norm=1e-3).named("src"), det)
        model.add(bkg, Powerlaw(alpha=0.5, norm=1e-5).named("bmod"))
        model.add_background(pn, bkg, "own")
        return model.forward()

    shared, separate = forward(False), forward(True)
    for name in ("PN", "PN_bkg"):
        np.testing.assert_allclose(shared[name], separate[name], rtol=1e-12)


def test_components_share_counts_recorded_where_no_rate_came_in(observations):
    """What an effect on the rate records in energy bins no source reaches goes to the
    sources in proportion to their whole rates: the components sum to the total."""
    pn = observations["PN"]
    grid, arf, rmf = pn.response.grid, pn.response.arf, pn.response.rmf
    cut = ARF(grid=grid, area=np.where(grid.e_low < 6.0, arf.area, 0.0))
    det = Instrument((grid, cut, rmf), Spread(), name="det")
    model = Model()
    model.add(pn, Powerlaw(alpha=2.0, norm=1e-3).named("a"), det)
    model.add(pn, Blackbodyrad(kT=0.5, norm=1.0).named("b"), det)

    parts = model.forward(components=True)["PN"]
    np.testing.assert_allclose(sum(jax.tree.leaves(parts)), model.forward()["PN"], rtol=1e-12)


def test_a_background_without_paths_of_its_own_is_refused(observations):
    pn = observations["PN"]
    bkg = Observation.from_file(pn.background_file, response=pn.response, name="PN_bkg")
    model = Model()
    model.add(pn, Powerlaw().named("src"))
    model.add_path(bkg, Scale(factor=pn.background_ratio(bkg)), pn)

    with pytest.raises(ValueError, match="'PN_bkg' enters 'PN' but has no path of its own"):
        model.forward()


@pytest.mark.parametrize("mode", ["fixed", None])
def test_counts_on_the_groups_are_not_regrouped(observations, mode):
    """Counts already on the groups of their observation meet no identity grouping: the
    latent counts in their measured spectrum, or any counts in an ungrouped spectrum."""
    pn = observations["PN"]
    bkg = Observation.from_file(pn.background_file, response=pn.response, name="PN_bkg")
    obs = Observation(bkg.counts, pn.response.rmf.channels, exposure=1e4, name="sim")
    assert obs.groups == obs.channels
    model = Model()
    model.add(obs, Powerlaw(alpha=1.7, norm=1e-4).named("src"), pn.response)
    model.add_background(obs, bkg, mode)

    n = len(pn.response.grid)
    assert all(np.ndim(op) < 2 or op.shape[1] == n for op in model.arrays["operators"].values())
    measured = np.asarray(bkg.counts, dtype=np.float64)
    alone = Model()
    alone.add(obs, Powerlaw(alpha=1.7, norm=1e-4).named("src"), pn.response)
    expected = np.asarray(alone.forward()["sim"]) + obs.background_ratio(bkg) * measured
    counts = model.forward({"sim_background.counts": measured})
    np.testing.assert_allclose(counts["sim"], expected, rtol=1e-12)
    if mode is None:
        np.testing.assert_allclose(counts["PN_bkg"], measured, rtol=1e-12)


def test_a_line_from_another_grid_shares_the_product_of_the_response(observations):
    """A flux resampled onto the grid of the response then goes through the same nodes as
    one computed there: both are summed before one product."""
    obs = observations["PN"]
    fine = EnergyGrid.from_edges(np.geomspace(0.05, 20.0, 3001), name="fine")
    src, bkg = Powerlaw().named("src"), Blackbodyrad(kT=0.3).named("bkg")
    model, alone = Model(), Model()
    model.add(obs, src)
    model.add(obs, bkg, (fine, obs.response))
    alone.add(obs, bkg, (fine, obs.response))

    assert products(model) == 1
    grid, matrix = transfer(obs)
    expected = matrix @ np.asarray(src.photon_flux(grid.e_low, grid.e_high))
    expected = expected + np.asarray(alone.forward()["PN"])
    np.testing.assert_allclose(model.forward()["PN"], expected, rtol=1e-10)
