"""Lots: observations fitted with one model whose parameters may take one value per
observation, as one output of the graph. They give what the observations give when written
one by one."""

import pickle
import warnings

import numpy as np
import numpyro.distributions as dist
import pytest
import scipy.sparse

from conftest import _quick_fit
from numpyro.infer.util import log_density

from jaxspec.data import example_files
from jaxspec.forward import ARF, RMF, Model, Observation, Response, load_response
from jaxspec.graph import DiagonalNode, MatrixNode, Param, Values, paths
from jaxspec.model import Powerlaw, Tbabs, Tbpcf
from jaxspec.plot import plot_ppc, prior_predictive_coverage
from jaxspec.result._readers import Expected

N = 6
F, NORM = np.linspace(0.2, 0.7, N), np.linspace(0.02, 0.07, N)
SHARED = {"tbabs_1.nh": 1.5, "tbpcf_1.nh": 3.4, "powerlaw_1.alpha": 1.2}


@pytest.fixture(scope="module")
def pulses():
    """Six pulses of 4U 1538-52, through one response and grouped alike."""
    files = example_files("4U1538_52_PULSES")
    first = files["pulse_00"]
    response = load_response(first["rmf"], first["arf"], name="EPIC-pn")
    grouping = Observation.from_file(first["pha"], response=response).grouping
    return [
        Observation.from_file(
            paths["pha"], response=response, grouping=grouping, band=(0.5, 10.0), name=name
        )
        for name, paths in list(files.items())[:N]
    ]


@pytest.fixture(params=["one area", "an area each"])
def six(request):
    """The six pulses and their backgrounds, behind the area of their response or each
    behind an area of its own (`tilted`): what holds for a lot holds for both."""
    if request.param == "one area":
        return request.getfixturevalue("pulses"), request.getfixturevalue("backgrounds")
    return request.getfixturevalue("tilted"), request.getfixturevalue("tilted_backgrounds")


def lot_model(observations, name="pulses"):
    """The pulses as a lot: a covering fraction and a norm per pulse, the rest shared."""
    model = Model()
    lot = model.lot(observations, name=name)
    covering = Tbpcf(nh=Param(2.0, dist.LogUniform(0.1, 50)), f=lot.each(dist.Uniform(0, 1)))
    norm = lot.each(dist.LogUniform(1e-3, 1))
    powerlaw = Powerlaw(alpha=Param(1.2, dist.Uniform(0, 3)), norm=norm)
    model.add(lot, (Tbabs(nh=dist.Uniform(0, 3)) * covering * powerlaw).named("src"))
    return model, lot


def one_by_one(observations):
    """The same, one model per pulse."""
    absorption = Tbabs(nh=dist.Uniform(0, 3))
    column, index = Param(2.0, dist.LogUniform(0.1, 50)), Param(1.2, dist.Uniform(0, 3))
    model = Model()
    for i, obs in enumerate(observations):
        covering = Tbpcf(nh=column, f=dist.Uniform(0, 1))
        powerlaw = Powerlaw(alpha=index, norm=dist.LogUniform(1e-3, 1))
        model.add(obs, (absorption * covering * powerlaw).named(f"src_{i}"))
    return model


def lot_point(f=F, norm=NORM):
    point = {f"src.{name}": value for name, value in SHARED.items()}
    return point | {"src.tbpcf_1.f": f, "src.powerlaw_1.norm": norm}


def separate_point(n=N):
    point = {f"src_0.{name}": value for name, value in SHARED.items()}
    for i in range(n):
        point |= {f"src_{i}.tbpcf_1.f": F[i], f"src_{i}.powerlaw_1.norm": NORM[i]}
    return point


def density(model, point):
    return float(log_density(model.numpyro_model, (model.arrays,), {}, point)[0])


OTHER = {"other.tbabs_1.nh": 0.7, "other.powerlaw_1.alpha": 1.8, "other.powerlaw_1.norm": 0.04}


def other():
    absorbed = Tbabs(nh=dist.Uniform(0, 3)) * Powerlaw(
        alpha=dist.Uniform(0, 3), norm=dist.LogUniform(1e-3, 1)
    )
    return absorbed.named("other")


def test_a_lot_gives_what_its_observations_give_one_by_one(six):
    pulses, _ = six
    model, lot = lot_model(pulses)
    separate = one_by_one(pulses)
    counts, expected = model.forward(lot_point())["pulses"], separate.forward(separate_point())

    assert counts.shape == (N, len(lot.groups))
    for i, obs in enumerate(pulses):
        np.testing.assert_allclose(counts[i], expected[obs.name], rtol=1e-12)
    np.testing.assert_allclose(
        density(model, lot_point()), density(separate, separate_point()), rtol=1e-12
    )


def test_the_graph_does_not_grow_with_the_lot(six):
    pulses, _ = six
    assert len(lot_model(pulses[:2])[0].evaluated) == len(lot_model(pulses)[0].evaluated)


def test_a_grid_is_the_lot_rearranged(six):
    pulses, _ = six
    line, _ = lot_model(pulses)
    model, grid = lot_model(np.array(pulses, dtype=object).reshape(2, 3), name="grid")
    point = lot_point(F.reshape(2, 3), NORM.reshape(2, 3))
    counts = model.forward(point)["grid"]

    assert grid.dims == ("grid_0", "grid_1")
    assert counts.shape == (2, 3, len(grid.groups))
    np.testing.assert_allclose(
        counts, np.reshape(line.forward(lot_point())["pulses"], counts.shape), rtol=1e-12
    )
    np.testing.assert_allclose(density(model, point), density(line, lot_point()), rtol=1e-12)


def test_an_observation_of_a_lot_is_the_observation_itself(pulses):
    _, lot = lot_model(pulses)
    grid = Model().lot(np.array(pulses, dtype=object).reshape(2, 3), name="grid")

    assert lot[2] is pulses[2] and lot[-1] is pulses[-1] and lot.observations.shape == (N,)
    assert grid[1, 2] is pulses[5] and list(grid[1]) == pulses[3:]
    with pytest.raises(IndexError):
        lot[N]


def test_each_gives_a_parameter_of_the_lot(pulses):
    _, lot = lot_model(pulses[:3])
    free, fixed = lot.each(dist.Uniform(0, 1)), lot.each(2.0)

    assert free.dims == ("pulses",) and np.shape(free.value) == (3,) and free.prior is not None
    assert fixed.fixed and np.shape(fixed.value) == (3,)


def test_a_lot_and_a_lone_observation_share_their_response(six):
    pulses, _ = six
    lone = pulses[-1]
    model, _ = lot_model(pulses[:3])
    model.add(lone, other())
    separate = one_by_one(pulses[:3])
    separate.add(lone, other())

    np.testing.assert_allclose(
        density(model, lot_point(F[:3], NORM[:3]) | OTHER),
        density(separate, separate_point(3) | OTHER),
        rtol=1e-12,
    )
    products = [
        [node for node in paths(model.evaluated)[label] if isinstance(node, MatrixNode)]
        for label in ("pulses/src/powerlaw_1", f"{lone.name}/other/powerlaw_1")
    ]
    assert len(products[0]) == 1 and products[0] == products[1]


def test_what_does_not_vary_along_the_lot_is_spread_over_it(pulses):
    model, lot = lot_model(pulses[:3])
    model.add_path(Values("flat", np.ones(len(lot.groups)), lot.groups), lot)
    parts = model.forward(lot_point(F[:3], NORM[:3]), components=True)["pulses"]

    assert {np.shape(part) for part in parts.values()} == {(3, len(lot.groups))}


def test_a_lot_shares_one_grouping_and_one_matrix(pulses):
    files = example_files("4U1538_52_PULSES")
    pha, first = files["pulse_01"]["pha"], files["pulse_00"]
    narrow = Observation.from_file(
        pha, response=pulses[0].response, grouping=pulses[0].grouping, band=(1.0, 8.0)
    )
    with pytest.raises(ValueError, match="not grouped like"):
        Model().lot([pulses[0], narrow], name="lot")
    response = load_response(first["rmf"], first["arf"])
    elsewhere = Observation.from_file(
        pha, response=response, grouping=pulses[0].grouping, band=(0.5, 10.0)
    )
    with pytest.raises(ValueError, match="does not have the RMF"):
        Model().lot([pulses[0], elsewhere], name="lot")


def test_a_model_with_a_lot_pickles(pulses):
    model, _ = lot_model(pulses[:3])
    again = pickle.loads(pickle.dumps(model))
    point = lot_point(F[:3], NORM[:3])

    np.testing.assert_allclose(
        again.forward(point)["pulses"], model.forward(point)["pulses"], rtol=1e-12
    )


def test_a_fit_keeps_the_shape_of_the_lot(fitted):
    result, lot, lone, messages = fitted
    data = result.inference_data

    assert not [message for message in messages if "plate" in message]
    assert data.posterior["src.powerlaw_1.norm"].dims == ("chain", "draw", "pulses")
    assert data.posterior["src.powerlaw_1.norm"].shape == (1, 20, 3)
    likelihood = data.log_likelihood["observed.pulses"]
    assert likelihood.dims == ("chain", "draw", "pulses", "pulses_groups")
    groups = len(lot.groups)
    assert data.log_likelihood["full"].shape == (1, 20, 3 * groups + len(lone.groups))
    np.testing.assert_array_equal(data.observed_data["observed.pulses"], lot.grouped_counts)


def test_an_observation_is_found_in_its_lot(pulses):
    model, lot = lot_model(pulses[:3])
    model.add(pulses[4], other())

    assert model._place(lot) == ("pulses", ())
    assert model._place(pulses[1]) == ("pulses", (1,))
    assert model._place(pulses[4]) == (pulses[4].name, ())
    with pytest.raises(KeyError, match="not in the model"):
        model._place(pulses[5])


# --- reading a fit ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fitted(pulses):
    """A short fit of a lot of three pulses and a pulse alone, with another model, and the
    warnings it gave."""
    model, lot = lot_model(pulses[:3])
    lone = pulses[-1]
    model.add(lone, other())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _quick_fit(model)
    return result, lot, lone, [str(w.message) for w in caught]


def test_a_result_is_read_by_pointing_at_the_observation(fitted):
    result, lot, lone, _ = fitted
    groups = len(lot.groups)
    predictive = result.predictive

    assert predictive.of(lot).shape == (1, 20, 3, groups)
    assert predictive.of(lot[1]).shape == (1, 20, groups)
    np.testing.assert_array_equal(predictive.of(lot[1]), predictive.of(lot)[:, :, 1])
    assert predictive.of(lone).shape == (1, 20, len(lone.groups))
    np.testing.assert_array_equal(result.observed.of(lot[2]), lot[2].grouped_counts)


def test_the_posterior_is_read_by_parameter(fitted):
    result, lot, _, _ = fitted
    src = result.model.spectral_models["src"]
    norm = src.components["powerlaw_1"].parameters()["norm"]
    alpha = src.components["powerlaw_1"].parameters()["alpha"]

    assert result.posterior.of(norm).shape == (1, 20, 3)
    np.testing.assert_array_equal(
        result.posterior.of(norm), result.inference_data.posterior["src.powerlaw_1.norm"]
    )
    assert result.posterior.of(alpha).shape == (1, 20)
    with pytest.raises(KeyError):
        result.posterior.of(Param(1.0))


def test_the_fit_statistic_of_an_observation_of_a_lot(fitted):
    result, lot, lone, _ = fitted
    likelihood = result.inference_data.log_likelihood["observed.pulses"].values[:, :, 1]
    counts = lot[1].grouped_counts
    constant = (counts * (1 - np.log(np.where(counts > 0, counts, 1)))).sum()
    constant += sum(np.log(np.arange(1, n + 1)).sum() for n in counts)

    np.testing.assert_allclose(
        result.statistic.of(lot[1]), -2 * (likelihood.sum(-1) + constant), rtol=1e-10
    )
    assert result.statistic.of(lot).shape == (1, 20, 3)
    np.testing.assert_allclose(
        result.statistic.total(),
        result.statistic.of(lot).sum(-1) + result.statistic.of(lone),
        rtol=1e-12,
    )


def test_the_expected_counts_of_an_observation_of_a_lot(fitted):
    result, lot, _, _ = fitted
    parts = result.expected.of(lot[2], components=True)

    assert {value.shape for value in parts.values()} == {(1, 20, len(lot.groups))}
    np.testing.assert_allclose(
        result.expected.of(lot[2]), result.expected.of(lot)[:, :, 2], rtol=1e-12
    )


def test_the_plots_of_a_lot_compute_its_expected_counts_once(fitted, monkeypatch):
    result, lot, _, _ = fitted
    alone = result.expected.of(lot[2], components=True)
    calls, counts = [], Expected._counts
    monkeypatch.setattr(Expected, "_counts", lambda self, *a: calls.append(a) or counts(self, *a))
    with result.expected.kept():  # as `result.plot_ppc()` draws every observation
        parts = [result.expected.of(obs, components=True) for obs in lot.elements]

    assert len(calls) == 1
    for label, value in alone.items():
        np.testing.assert_allclose(parts[2][label], value, rtol=1e-12)


def test_the_fluxes_of_a_lot_have_one_value_per_observation(fitted):
    result, _, _, _ = fitted
    flux = result.flux(0.5, 10.0, model="src", register=True)

    assert flux.shape == (1, 20, 3)
    registered = result.inference_data.posterior["derived.src.energy_flux_0.5_10"]
    assert registered.dims == ("chain", "draw", "pulses")
    assert result.luminosity(0.5, 10.0, redshift=0.01, model="src").shape == (1, 20, 3)


def test_the_summaries_keep_the_shared_parameters(fitted):
    result, _, _, _ = fitted
    columns = set(result.to_chain("lot").samples.columns)

    assert isinstance(result.converged, bool)
    assert "src.powerlaw_1.alpha" in columns and "src.powerlaw_1.norm" not in columns


def test_the_observations_of_a_lot_are_drawn_one_by_one(fitted):
    result, lot, lone, _ = fitted
    figure = plot_ppc(result, lot[1], components=True)
    assert figure.axes[0].get_title() == lot[1].name
    titles = [figure.axes[0].get_title() for figure in result.plot_ppc()]
    assert titles == [obs.name for obs in lot.elements] + [lone.name]
    assert len(prior_predictive_coverage(result.model, num_samples=10)) == 4


# --- backgrounds ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def backgrounds(pulses):
    """The backgrounds of the six pulses, read like them."""
    files = example_files("4U1538_52_PULSES")
    first = pulses[0]
    return [
        Observation.from_file(
            paths["bkg"],
            response=first.response,
            grouping=first.grouping,
            band=(0.5, 10.0),
            name=f"{name}_bkg",
        )
        for name, paths in list(files.items())[:N]
    ]


BKG_NORM = np.linspace(1e-4, 6e-4, N)


def lot_with_backgrounds(observations, backgrounds, how, along=True):
    """The lot of `lot_model`, the background of each pulse measured (``"measured"``), free
    (``"free"``) or a model whose norm is shared (``"model"``) or one per pulse (``"each"``),
    in a lot along it (or apart)."""
    model, lot = lot_model(observations)
    bkg = model.lot(backgrounds, name="pulses_bkg", along=lot if along else None)
    alpha, norm = Param(1.0, dist.Uniform(0, 3)), dist.LogUniform(1e-6, 1e-2)
    source = {
        "measured": None,
        "free": dist.Exponential(0.1),
        "model": Powerlaw(alpha=alpha, norm=norm).named("bkg"),
        "each": Powerlaw(alpha=alpha, norm=lot.each(norm)).named("bkg"),
    }[how]
    model.add_background(lot, bkg, source)
    return model, lot, bkg


def one_by_one_with_backgrounds(observations, backgrounds, how):
    """The same, one model per pulse, each with its background."""
    model = one_by_one(observations)
    alpha = Param(1.0, dist.Uniform(0, 3))
    shared = Powerlaw(alpha=alpha, norm=dist.LogUniform(1e-6, 1e-2)).named("bkg")
    for i, (obs, bkg) in enumerate(zip(observations, backgrounds)):
        if how == "each":
            source = Powerlaw(alpha=alpha, norm=dist.LogUniform(1e-6, 1e-2)).named(f"bkg_{i}")
        else:
            source = {"measured": None, "free": dist.Exponential(0.1), "model": shared}[how]
        model.add_background(obs, bkg, source)
    return model


def background_points(how, backgrounds):
    """The values of the backgrounds: in the lot, and in the pulses one by one."""
    if how == "measured":
        return {}, {}
    if how == "free":
        counts = np.stack([bkg.grouped_counts for bkg in backgrounds]) + 0.5
        separate = {f"{bkg.name}_counts.values": c for bkg, c in zip(backgrounds, counts)}
        return {"pulses_bkg_counts.values": counts}, separate
    if how == "model":
        point = {"bkg.powerlaw_1.alpha": 1.0, "bkg.powerlaw_1.norm": 3e-4}
        return point, point
    separate = {f"bkg_{i}.powerlaw_1.norm": norm for i, norm in enumerate(BKG_NORM)}
    point = {"bkg.powerlaw_1.alpha": 1.0, "bkg.powerlaw_1.norm": BKG_NORM}
    return point, separate | {"bkg_0.powerlaw_1.alpha": 1.0}


@pytest.mark.parametrize("how", ["measured", "free", "model", "each"])
def test_the_backgrounds_of_a_lot_give_what_they_give_one_by_one(six, how):
    pulses, backgrounds = six
    model, lot, bkg = lot_with_backgrounds(pulses, backgrounds, how)
    separate = one_by_one_with_backgrounds(pulses, backgrounds, how)
    point, separate_values = background_points(how, backgrounds)

    assert set(model.parameter_names) <= set(lot_point() | point)
    np.testing.assert_allclose(
        density(model, lot_point() | point),
        density(separate, separate_point() | separate_values),
        rtol=1e-12,
    )


def test_the_backgrounds_share_the_products_of_their_lot(pulses, backgrounds):
    sizes = [
        len(lot_with_backgrounds(pulses[:n], backgrounds[:n], "each")[0].evaluated) for n in (2, N)
    ]
    model, _, _ = lot_with_backgrounds(pulses, backgrounds, "each")
    labels = ("pulses/src/powerlaw_1", "pulses/bkg/powerlaw_1", "pulses_bkg/bkg/powerlaw_1")
    products = {
        node
        for label in labels
        for node in paths(model.evaluated)[label]
        if isinstance(node, MatrixNode)
    }

    assert sizes[0] == sizes[1] and len(products) == 1


def test_one_background_for_every_observation_of_a_lot(pulses, backgrounds):
    whole = backgrounds[0]
    point = {"bkg.powerlaw_1.alpha": 1.0, "bkg.powerlaw_1.norm": 3e-4}
    source = Powerlaw(alpha=dist.Uniform(0, 3), norm=dist.LogUniform(1e-6, 1e-2)).named("bkg")
    model, lot = lot_model(pulses)
    model.add_background(lot, whole, source)
    separate = one_by_one(pulses).add(whole, source)
    for obs in pulses:
        separate.add(obs, source, obs.background_scale(whole))

    np.testing.assert_allclose(
        density(model, lot_point() | point),
        density(separate, separate_point() | point),
        rtol=1e-12,
    )
    measured, lot = lot_model(pulses)
    measured.add_background(lot, whole)
    repeated, again = lot_model(pulses)
    repeated.add_background(again, repeated.lot([whole] * N, name="whole", along=again))
    np.testing.assert_allclose(
        density(measured, lot_point()), density(repeated, lot_point()), rtol=1e-12
    )
    free, lot = lot_model(pulses)
    free.add_background(lot, whole, dist.Exponential(0.1))
    counts = free.parameters[f"{whole.name}_counts.values"]
    assert counts.shape == (len(lot.groups),) and counts.dims == ()


@pytest.mark.parametrize("how", ["free", "each"])
def test_backgrounds_apart_from_their_lot_are_paired_by_place(pulses, backgrounds, how):
    """Built along the lot, the backgrounds share its axes; apart, they have their own, and
    give the same."""
    point = lot_point() | background_points(how, backgrounds)[0]
    along, apart = (lot_with_backgrounds(pulses, backgrounds, how, a)[0] for a in (True, False))
    np.testing.assert_allclose(density(along, point), density(apart, point), rtol=1e-12)


def test_a_lot_along_another_has_its_shape(pulses, backgrounds):
    _, lot = lot_model(pulses[:3])
    with pytest.raises(ValueError, match="has its shape"):
        Model().lot(backgrounds[:2], name="bkg", along=lot)


@pytest.fixture(scope="module")
def fitted_with_backgrounds(pulses, backgrounds):
    """A short fit of three pulses, each with a background whose norm is its own."""
    model, lot, bkg = lot_with_backgrounds(pulses[:3], backgrounds[:3], "each")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _quick_fit(model)
    return result, lot, bkg, [str(w.message) for w in caught]


def test_a_fit_reads_the_backgrounds_of_a_lot(fitted_with_backgrounds, backgrounds):
    result, lot, bkg, messages = fitted_with_backgrounds
    data, groups = result.inference_data, len(lot.groups)

    assert not [message for message in messages if "plate" in message]
    likelihood = data.log_likelihood["observed.pulses_bkg"]
    assert likelihood.dims == ("chain", "draw", "pulses", "pulses_bkg_groups")
    assert data.posterior["bkg.powerlaw_1.norm"].dims == ("chain", "draw", "pulses")
    assert result.predictive.of(bkg).shape == (1, 20, 3, groups)
    np.testing.assert_array_equal(
        result.predictive.of(backgrounds[1]), result.predictive.of(bkg)[:, :, 1]
    )
    parts = result.expected.of(lot[1], components=True)
    assert set(parts) == {"pulses/src/powerlaw_1", "pulses/bkg/powerlaw_1"}
    assert plot_ppc(result, lot[1], background="bkg").axes[0].get_title() == lot[1].name
    assert plot_ppc(result, bkg[1]).axes[0].get_title() == backgrounds[1].name


# --- an effective area per observation -----------------------------------------------------


@pytest.fixture(scope="module")
def tilted(pulses):
    """The six pulses again, each behind an effective area of its own, in front of the matrix
    they share: the area of their response, lower and lower towards high energies from one
    pulse to the next."""
    files = example_files("4U1538_52_PULSES")
    response, grouping = pulses[0].response, pulses[0].grouping
    grid = response.grid
    rise = (grid.e_low - grid.e_low[0]) / (grid.e_high[-1] - grid.e_low[0])

    def own(i):
        area = response.arf.area * (1 - 0.1 * i * rise)
        return Response(ARF(grid, area, name=f"arf_{i}"), response.rmf)

    return [
        Observation.from_file(
            paths["pha"], response=own(i), grouping=grouping, band=(0.5, 10.0), name=name
        )
        for i, (name, paths) in enumerate(list(files.items())[:N])
    ]


@pytest.fixture(scope="module")
def tilted_backgrounds(tilted):
    """Their backgrounds, each through the response of its pulse."""
    files = example_files("4U1538_52_PULSES")
    return [
        Observation.from_file(
            paths["bkg"],
            response=obs.response,
            grouping=obs.grouping,
            band=(0.5, 10.0),
            name=f"{name}_bkg",
        )
        for obs, (name, paths) in zip(tilted, files.items())
    ]


def test_each_observation_of_a_lot_may_have_its_area(pulses, tilted):
    model, lot = lot_model(tilted)
    counts = model.forward(lot_point())["pulses"]
    shared = pulses[0].response

    assert lot.response.rmf is shared.rmf and lot.response.arf.name == "pulses_arf"
    assert lot.response.arf.area.shape == (N, len(shared.grid))
    np.testing.assert_array_equal(lot.response.arf.area[2], tilted[2].response.arf.area)
    # The first area is that of the response; the last one is lower everywhere above.
    through_one = lot_model(pulses)[0].forward(lot_point())["pulses"]
    np.testing.assert_allclose(counts[0], through_one[0], rtol=1e-12)
    assert np.all(counts[-1] < through_one[-1])


def test_the_areas_of_a_lot_go_before_its_single_product(tilted):
    model, _ = lot_model(tilted)
    nodes = paths(model.evaluated)["pulses/src/powerlaw_1"]
    names = [node.name for node in nodes]
    (product,) = (node for node in nodes if isinstance(node, MatrixNode))

    assert names.index("pulses_arf") < names.index(product.name)


def test_the_areas_of_a_grid_have_its_shape(tilted):
    _, grid = lot_model(np.array(tilted, dtype=object).reshape(2, 3), name="grid")

    assert grid.response.arf.area.shape == (2, 3, len(tilted[0].response.grid))


def test_the_backgrounds_of_a_lot_go_through_the_areas_of_theirs(tilted, tilted_backgrounds):
    _, lot, bkg = lot_with_backgrounds(tilted, tilted_backgrounds, "each")

    assert bkg.response.arf.area.shape == lot.response.arf.area.shape


# --- a matrix per observation ---------------------------------------------------------------


def test_a_matrix_per_observation_is_a_mix_of_a_few(pulses):
    """A matrix that changes from one observation to the next as a weighted mean of a few,
    as the matrices computed along a slew: the source reaches the lot through each of them,
    with the share of that matrix in each observation. Each observation gets what it would
    through its own mixed matrix."""
    n, first = 3, pulses[0].response
    grid, channels, matrix = first.grid, first.rmf.channels, first.rmf.redistribution
    # A second response: the gain drifted by four channels, the area fell by a tenth.
    drifted = scipy.sparse.vstack([scipy.sparse.csr_array((4, matrix.shape[1])), matrix[:-4]])
    second = Response(
        ARF(grid, 0.9 * first.arf.area, name="arf_2"), RMF(grid, channels, drifted, name="rmf_2")
    )
    responses, shares = [first, second], np.array([[1.0, 0.0], [0.6, 0.4], [0.1, 0.9]])

    model = Model()
    lot = model.lot(pulses[:n], name="pulses")
    source = Powerlaw(alpha=1.2, norm=lot.each(NORM[:n])).named("src")
    for k, response in enumerate(responses):
        share = DiagonalNode(f"share_{k}", shares[:, [k]])  # a number per observation
        model.add(lot, source, share, instrument=response, label=f"pulses/src/{k}")
    counts = model.forward()["pulses"]

    whole = [r.rmf.redistribution @ scipy.sparse.diags_array(r.arf.area) for r in responses]
    files = list(example_files("4U1538_52_PULSES").items())[:n]
    for i, (name, found) in enumerate(files):
        mixed = RMF(grid, channels, shares[i, 0] * whole[0] + shares[i, 1] * whole[1])
        obs = Observation.from_file(
            found["pha"],
            response=Response(None, mixed),
            grouping=pulses[0].grouping,
            band=(0.5, 10.0),
            name=name,
        )
        alone = Model().add(obs, Powerlaw(alpha=1.2, norm=NORM[i]).named("alone"))
        np.testing.assert_allclose(counts[i], alone.forward()[name], rtol=1e-12)
