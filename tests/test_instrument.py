"""Instrument effects: nodes of the chain of an observation, correcting its effective area
(`AreaFactor`, `AreaTilt`) or its energy scale (`EnergyShift`), or piling up its photons
(`Pileup`)."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest

from conftest import source_model
from helpers import no_captured_constants

from jaxspec.forward import (
    ARF,
    RMF,
    AreaFactor,
    AreaTilt,
    EnergyShift,
    Model,
    Observation,
    Pileup,
    Response,
    fakeit,
)
from jaxspec.forward.instrument import _moved, _window
from jaxspec.graph import Channels, EnergyGrid, Node, Reprojection
from jaxspec.graph.param import Param, param
from jaxspec.model import Powerlaw
from jaxspec.model.abc import AdditiveComponent

SOURCE = {
    "src.tbabs_1.nh": 0.15,
    "src.powerlaw_1.alpha": 1.8,
    "src.powerlaw_1.norm": 3e-4,
    "src.blackbodyrad_1.kT": 0.7,
    "src.blackbodyrad_1.norm": 10.0,
}


def counts(obs, *effects, values=None):
    """The expected counts of ``obs``, with ``effects`` before its response."""
    model = Model().add(obs, source_model(), instrument=(*effects, *obs.response))
    return np.asarray(model.forward(dict(SOURCE, **(values or {})))[obs.name])


def finer(grid, k):
    """``grid`` with each bin cut into ``k`` equal parts."""
    edges = np.append(grid.e_low, grid.e_high[-1])
    parts = edges[:-1, None] + np.diff(edges)[:, None] * np.arange(k) / k
    return EnergyGrid.from_edges(np.append(parts.ravel(), edges[-1]))


def test_an_area_factor_multiplies_the_counts(observations):
    obs = observations[1]
    area = AreaFactor("MOS1_area", dist.Uniform(0.8, 1.2))

    assert Model().add(obs, Powerlaw(), instrument=(area, *obs.response)).parameters.keys() >= {
        "MOS1_area.factor"
    }
    np.testing.assert_allclose(
        counts(obs, area, values={"MOS1_area.factor": 1.1}), 1.1 * counts(obs), rtol=1e-12
    )


def test_a_tilt_multiplies_each_bin_by_its_energy_to_the_slope(observations):
    obs = observations[1]
    arf, rmf = obs.response
    middle = 0.5 * (arf.grid.e_low + arf.grid.e_high)
    model = source_model()
    params = {k.removeprefix("src."): v for k, v in SOURCE.items()}
    flux = np.asarray(model.photon_flux(arf.grid.e_low, arf.grid.e_high, params=params))
    rate = rmf.redistribution @ (arf.area * middle**0.1 * flux)
    expected = obs.grouping.sparse @ (obs.exposure_time * obs.areascal * rate)

    tilted = counts(obs, AreaTilt("MOS_tilt", 0.1))
    np.testing.assert_allclose(tilted, expected, rtol=1e-12)


def test_a_tilt_shared_by_two_cameras_is_one_parameter(observations):
    tilt = AreaTilt("MOS_tilt", dist.Uniform(-0.2, 0.2))
    model, src = Model(), source_model()
    for obs in observations[1:]:
        model.add(obs, src, instrument=(tilt, *obs.response))

    assert [name for name in model.parameters if "tilt" in name] == ["MOS_tilt.slope"]


def test_a_shift_of_nothing_changes_nothing(observations):
    obs = observations[1]
    np.testing.assert_allclose(counts(obs, EnergyShift("MOS1_shift", 0.0)), counts(obs), rtol=1e-12)


def test_a_shift_by_whole_bins_moves_the_flux_bins_away():
    grid = EnergyGrid.from_edges(np.linspace(1.0, 2.0, 101))
    flux = np.random.default_rng(0).random(100)
    moved = np.asarray(_moved(flux, grid, 3 * 0.01, margin=0.03))  # three bins

    # Bin i receives what was three bins above; nothing comes from beyond the grid.
    np.testing.assert_allclose(moved[:-3], flux[3:], rtol=1e-10)
    np.testing.assert_allclose(moved[-3:], 0.0, atol=1e-12)


#: Bins of 1 eV, then of 15 eV, as on the EPIC pn grid, with a steep spectrum. The edges
#: are single precision numbers, as in OGIP files: in single precision, the grid is the same.
JUMP = EnergyGrid.from_edges(
    np.r_[np.arange(1.0, 1.4, 0.001), np.arange(1.4, 15.0, 0.015)].astype(np.float32)
)
JUMP_FLUX = (JUMP.e_high - JUMP.e_low) * (0.5 * (JUMP.e_low + JUMP.e_high)) ** -2.0


@pytest.mark.parametrize("offset", [0.0, 0.0371, -0.0523, 0.4])
def test_a_shift_gives_each_bin_the_flux_of_the_shifted_bin(offset):
    # Across the jump, a moved wide bin covers fifteen narrow ones.
    shifted = EnergyGrid(JUMP.e_low + offset, JUMP.e_high + offset)
    expected = Reprojection(JUMP, shifted).operator() @ JUMP_FLUX
    np.testing.assert_allclose(
        _moved(JUMP_FLUX, JUMP, offset, margin=0.4), expected, rtol=1e-12, atol=0
    )


def test_a_shift_adds_up_only_the_bins_it_can_reach_on_a_log_grid():
    # From 0.1 to 20 keV in ln E, the widths span a factor 200, but within 0.1 keV of a bin
    # they change little: a few bins per moved bin, not 200.
    grid = EnergyGrid.from_edges(np.geomspace(0.1, 20.0, 2001))
    flux = (grid.e_high - grid.e_low) * (0.5 * (grid.e_low + grid.e_high)) ** -1.7
    assert _window(grid, 0.1) < 10
    for offset in (0.0, 0.0871, -0.1):
        shifted = EnergyGrid(grid.e_low + offset, grid.e_high + offset)
        expected = Reprojection(grid, shifted).operator() @ flux
        np.testing.assert_allclose(_moved(flux, grid, offset, margin=0.1), expected, rtol=1e-11)


def test_a_shift_of_nothing_has_the_gradient_of_a_small_shift():
    weights = np.linspace(1.0, 2.0, len(JUMP))

    def total(offset):
        return (weights * _moved(JUMP_FLUX, JUMP, offset, margin=0.1)).sum()

    # Every edge falls on an edge: the gradient is that of the shifts above, not half of it.
    right = (total(1e-8) - total(0.0)) / 1e-8
    np.testing.assert_allclose(jax.grad(total)(0.0), right, rtol=1e-6)


@pytest.mark.parametrize("offset", [0.0, 0.0123, -0.0371])
def test_a_shift_in_single_precision_keeps_the_faint_bins(offset):
    expected = np.asarray(_moved(JUMP_FLUX, JUMP, offset, margin=0.1))
    with jax.enable_x64(False):
        moved = _moved(
            jax.numpy.asarray(JUMP_FLUX, "float32"), JUMP, np.float32(offset), margin=0.1
        )
    assert moved.dtype == np.float32
    np.testing.assert_allclose(moved[expected > 0], expected[expected > 0], rtol=1e-5)


def test_a_fine_grid_moves_sharp_features_finely(observations):
    """With the source on a grid ten times finer than the response, a shift by a fraction
    of a bin gives the model integrated on the shifted bins, absorption edges included."""
    obs, offset = observations[1], -0.0123
    arf, rmf = obs.response
    fine = Node(name="fine", space=finer(arf.grid, 10))
    shifted = counts(obs, EnergyShift("MOS1_shift", offset), fine)

    exact_grid = finer(arf.grid, 200)
    params = {k.removeprefix("src."): v for k, v in SOURCE.items()}
    flux = source_model().photon_flux(
        exact_grid.e_low + offset, exact_grid.e_high + offset, params=params
    )
    flux = np.asarray(flux).reshape(len(arf.grid), 200).sum(axis=1)
    rate = rmf.redistribution @ (arf.area * flux)
    exact = obs.grouping.sparse @ (obs.exposure_time * obs.areascal * rate)
    np.testing.assert_allclose(shifted, exact, rtol=2e-3)


def test_the_shift_has_a_gradient(observations):
    obs = observations[1]
    model = Model().add(
        obs, source_model(), instrument=(EnergyShift("MOS1_shift", 0.0), *obs.response)
    )
    weights = np.linspace(1.0, 2.0, len(obs.groups))

    def total(offset):
        values = dict(SOURCE, **{"MOS1_shift.offset": offset})
        return (weights * model.forward(values, model.arrays)[obs.name]).sum()

    # Linear between the offsets where a shifted edge crosses an edge of the grid, such as
    # whole bins: away from them.
    numerical = (total(0.012301) - total(0.012299)) / 2e-6
    np.testing.assert_allclose(jax.grad(total)(0.0123), numerical, rtol=1e-5)


def test_shifts_of_a_batch_keep_its_axis(observations):
    obs = observations[1]
    model = Model().add(
        obs, source_model(), instrument=(EnergyShift("MOS1_shift", 0.0), *obs.response)
    )
    values = dict(SOURCE, **{"MOS1_shift.offset": np.array([0.0, 0.02])})
    batch = fakeit(model, values, apply_stat=False)[obs.name]

    assert batch.shape == (2, len(obs.groups))
    np.testing.assert_allclose(batch[0], counts(obs), rtol=1e-12)
    assert not np.allclose(batch[1], batch[0])


def test_effects_and_components_do_not_mix(observations):
    obs = observations[1]
    with pytest.raises(TypeError, match="not a node of the graph"):
        Model().add(obs, source_model(), instrument=(Powerlaw(), *obs.response))


# --- Pile-up ---------------------------------------------------------------------------

#: A uniform grid (pile-up needs one), 0.5-10.5 keV in bins of 0.1 keV.
GRID = EnergyGrid.from_edges(np.linspace(0.5, 10.5, 101))
MIDDLE = 0.5 * (GRID.e_low + GRID.e_high)
AREA = 400.0 * np.exp(-(np.log(MIDDLE / 1.5) ** 2) / 0.8) + 50.0
#: A power law, normalised to 0.2 counts/s through the area.
FLUX = (GRID.e_low**-0.7 - GRID.e_high**-0.7) / 0.7
FLUX = FLUX * 0.2 / np.sum(AREA * FLUX)

CASES = {
    "strong": dict(alpha=0.5, psf_frac=0.95, frame_time=3.2, frac_expo=1.0, num_regions=1.0,
                   g0=1.0, npiled=5, scale=1.0),
    "constants": dict(alpha=0.3, psf_frac=0.9, frame_time=1.6, frac_expo=0.8, num_regions=2.0,
                      g0=0.9, npiled=3, scale=1.0),
    "faint": dict(alpha=0.5, psf_frac=0.95, frame_time=3.2, frac_expo=1.0, num_regions=1.0,
                  g0=1.0, npiled=5, scale=1e-4),
    "confined": dict(alpha=0.5, psf_frac=0.95, frame_time=3.2, frac_expo=1.0, num_regions=1.0,
                     g0=1.0, npiled=5, scale=2.0, cutoff=2.0),
}  # fmt: skip
STRONG = {"det_pileup.alpha": 0.5, "det_pileup.psf_frac": 0.95}


class Tabulated(AdditiveComponent):
    """A fixed spectrum per bin of the response, times ``norm``."""

    _flux: np.ndarray
    norm: Param = param(1.0)

    def integrated_continuum(self, e_low, e_high, *, norm):
        return norm * self._flux


def detector():
    """An observation of 80 channels, grouped by two, through a response on `GRID`."""
    edges = np.linspace(0.5, 10.5, 81)
    channels = Channels(np.arange(80), edges[:-1], edges[1:])
    centre = 0.5 * (edges[:-1] + edges[1:])
    matrix = np.exp(-0.5 * ((centre[:, None] - MIDDLE) / (0.08 * np.sqrt(MIDDLE))) ** 2)
    response = Response(ARF(GRID, AREA), RMF(GRID, channels, matrix / matrix.sum(axis=0)))
    grouping = np.kron(np.eye(40), np.ones((1, 2)))
    return Observation(
        np.zeros(80), channels, exposure=1e4, grouping=grouping, response=response, name="obs"
    )


def pileup_of(c, name="det_pileup"):
    constants = {k: c[k] for k in ("frame_time", "frac_expo", "num_regions", "g0", "npiled")}
    return Pileup(name, **constants)


def piled(obs, *sources, pileup=None, **kwargs):
    """The expected counts of ``obs`` for ``sources`` piled up after its effective area."""
    pileup = pileup_of(CASES["strong"]) if pileup is None else pileup
    model = Model()
    for source in sources:
        model.add(obs, source, instrument=(obs.response.arf, pileup, obs.response.rmf))
    return model.forward(STRONG, **kwargs)["obs"]


def davis(rate, c):
    """Davis (2001) pile-up by direct convolutions: ``p`` photons of the bins ``i_1, ..., i_p``
    are recorded in the bin starting at ``e_low[i_1] + ... + e_low[i_p]``, and lost when it
    is above the grid."""
    n = rate.size
    start = round(GRID.e_low[0] / (GRID.e_low[1] - GRID.e_low[0]))
    exposed = rate * c["psf_frac"] / c["num_regions"] / c["frac_expo"]
    total = exposed.sum()
    recorded, sums = exposed.copy(), exposed / total
    for p in range(2, int(c["npiled"]) + 1):
        sums = np.convolve(sums, exposed / total)  # by sum of the indices
        offset = (p - 1) * start
        term = np.zeros(n)
        term[offset:] = sums[: max(n - offset, 0)]
        recorded += (c["alpha"] * c["frame_time"]) ** (p - 1) / math.factorial(p) * total**p * term
    survival = np.exp(-c["frame_time"] * total / c["g0"]) * c["num_regions"] * c["frac_expo"]
    return recorded * survival + rate * max(1 - c["psf_frac"], 0)


@pytest.mark.parametrize("case", CASES)
def test_pileup_matches_davis_2001(case):
    c, obs = CASES[case], detector()
    flux = FLUX * (GRID.e_high <= c.get("cutoff", np.inf))
    arf, rmf = obs.response
    model = Model().add(
        obs, Tabulated(flux, norm=c["scale"]).named("src"), instrument=(arf, pileup_of(c), rmf)
    )
    values = {"det_pileup.alpha": c["alpha"], "det_pileup.psf_frac": c["psf_frac"]}
    with no_captured_constants():
        got = model.forward(values)["obs"]

    rate = rmf.redistribution @ davis(c["scale"] * AREA * flux, c)
    expected = np.clip(obs.grouping.sparse @ rate * obs.exposure_time, 1e-6, None)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-14 * expected.max())


def test_pileup_loses_what_piles_up_above_the_grid():
    """Two photons of a line at 6 keV sum to 12 keV, above the grid."""
    rate = np.zeros(len(GRID))
    rate[55] = 0.3  # [6.0, 6.1] keV

    recorded = np.asarray(
        Pileup("p", frame_time=3.2, frac_expo=1.0)._recorded(rate, GRID, 0.5, 0.95)
    )

    assert recorded[55] > 0
    np.testing.assert_allclose(np.delete(recorded, 55), 0.0, atol=1e-15)


def test_pileup_does_not_depend_on_where_the_grid_starts():
    """A single-precision grid of 5 eV bins starting at 0.03 keV (an EPIC-MOS response
    without its empty bins) records the same piled-up events as the same grid from its
    first bin above 0."""
    edges = (np.arange(1, 801) * 0.005).astype(np.float32).astype(np.float64)
    rate = np.where((edges[:-1] >= edges[5]) & (edges[:-1] < 0.6), 1e-3, 0.0)  # none past 3 keV
    pileup = Pileup("p", frame_time=2.6, frac_expo=1.0)

    whole = pileup._recorded(rate, EnergyGrid.from_edges(edges), 0.5, 0.95)
    cut = pileup._recorded(rate[5:], EnergyGrid.from_edges(edges[5:]), 0.5, 0.95)

    np.testing.assert_allclose(np.asarray(cut), np.asarray(whole)[5:], rtol=1e-12, atol=1e-18)


def test_pileup_sums_the_sources_of_its_detector():
    """Two halves of a spectrum through one node pile up as the whole. Through a node each,
    each half piles up alone, and more counts are recorded."""
    obs = detector()
    halves = [Tabulated(FLUX, norm=0.5).named(n) for n in ("a", "b")]
    whole = piled(obs, Tabulated(FLUX).named("src"))

    np.testing.assert_allclose(piled(obs, *halves), whole, rtol=1e-12)
    parts = piled(obs, *halves, components=True)
    assert len(parts) == 2
    np.testing.assert_allclose(sum(parts.values()), whole, rtol=1e-12)

    arf, rmf = obs.response
    apart = Model()
    for half, name in zip(halves, ("det_pileup", "other_pileup")):
        apart.add(obs, half, instrument=(arf, pileup_of(CASES["strong"], name), rmf))
    assert apart.forward(STRONG)["obs"].sum() > 1.1 * whole.sum()


def test_piled_components_share_the_bins_no_one_reaches():
    """A line at 3 keV and a line at 4 keV pile up at 6, 7 and 8 keV, where neither has a
    rate: these events are shared in proportion to the whole rates."""
    pileup = Pileup("p", frame_time=3.2, frac_expo=1.0)
    lines = {"a": np.zeros(len(GRID)), "b": np.zeros(len(GRID))}
    lines["a"][25], lines["b"][35] = 0.3, 0.1

    parts = pileup.apply(lines, dict.fromkeys(lines, GRID), alpha=0.5, psf_frac=0.95)
    whole = pileup._recorded(lines["a"] + lines["b"], GRID, 0.5, 0.95)

    assert whole[65] > 0 and parts["b"][25] == 0
    np.testing.assert_allclose(parts["a"] + parts["b"], whole, rtol=1e-12)
    np.testing.assert_allclose(parts["a"][65], 0.75 * whole[65], rtol=1e-12)


def test_piled_components_have_a_gradient_where_a_bin_is_nearly_empty():
    """An absorbed bin has a rate that is not zero, but whose square underflows. The shares
    of the components in such a bin keep the gradient finite: it is that of the whole."""
    pileup = Pileup("p", frame_time=3.2, frac_expo=1.0)
    rate = jnp.asarray(AREA * FLUX).at[:5].set(1e-200)

    def recorded(scale, shares):
        flows = {str(share): scale * share * rate for share in shares}
        spaces = dict.fromkeys(flows, GRID)
        return sum(pileup.apply(flows, spaces, alpha=0.5, psf_frac=0.95).values()).sum()

    whole, parts = jax.grad(recorded)(1.0, (1.0,)), jax.grad(recorded)(1.0, (0.3, 0.7))
    np.testing.assert_allclose(parts, whole, rtol=1e-12)


def test_pileup_vanishes_at_low_rates_and_removes_counts_at_high_rates():
    obs = detector()

    def counts_of(norm):
        source = Tabulated(FLUX, norm=norm).named("src")
        return piled(obs, source), Model().add(obs, source).forward({})["obs"]

    np.testing.assert_allclose(*counts_of(1e-4), rtol=1e-3)
    recorded, incident = counts_of(1.0)
    assert recorded.sum() < 0.7 * incident.sum()


def test_each_spectrum_of_a_batch_piles_up_alone():
    """Leading axes are kept, those of a lot: one value of each parameter per spectrum."""
    pileup = Pileup("p", frame_time=3.2, frac_expo=1.0)
    rates = np.stack([AREA * FLUX, 3 * AREA * FLUX])
    alpha, psf_frac = np.array([0.5, 0.3]), np.array([0.95, 0.9])

    batch = pileup._recorded(rates, GRID, alpha, psf_frac)

    for i in range(2):
        alone = pileup._recorded(rates[i], GRID, alpha[i], psf_frac[i])
        np.testing.assert_allclose(batch[i], alone, rtol=1e-12)


def test_pileup_on_a_real_response(observations):
    obs = observations[0]
    pileup = Pileup(
        "PN_pileup", dist.Uniform(0, 1), dist.Uniform(0.85, 1), frame_time=0.07, frac_expo=1.0
    )
    model = Model().add(
        obs, source_model(), instrument=(obs.response.arf, pileup, obs.response.rmf)
    )
    assert model.parameters.keys() >= {"PN_pileup.alpha", "PN_pileup.psf_frac"}

    values = dict(SOURCE, **{"PN_pileup.alpha": 0.5, "PN_pileup.psf_frac": 0.95})
    expected = model.forward(values)[obs.name]
    assert np.all(np.isfinite(expected)) and np.all(expected > 0)


def test_pileup_needs_its_frame_time_and_exposed_fraction():
    with pytest.raises(TypeError, match="frame_time"):
        Pileup("p", frac_expo=1.0)
    with pytest.raises(TypeError, match="frac_expo"):
        Pileup("p", frame_time=3.2)
    assert Pileup("p", frame_time=3.2, frac_expo=1.0, npiled=3.0).npiled == 3


def test_pileup_of_an_empty_spectrum_is_finite():
    pileup = Pileup("p", frame_time=3.2, frac_expo=1.0)
    rate = jnp.asarray(AREA * FLUX)

    def recorded(scale):
        return pileup._recorded(scale * rate, GRID, 0.5, 0.95).sum()

    assert recorded(0.0) == 0.0
    # Without a rate, or with a rate whose square underflows, nothing piles up.
    for scale in (0.0, 1e-200):
        np.testing.assert_allclose(jax.grad(recorded)(scale), rate.sum(), rtol=1e-12)
