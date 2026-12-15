"""Instrument effects: each step of a response, sums before the rate, pile-up."""

import math

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
import scipy.sparse

from helpers import no_captured_constants

from jaxspec.forward import ARF, RMF, Instrument, Model, Observation
from jaxspec.graph import Channels, EnergyGrid
from jaxspec.model.abc import AdditiveComponent
from jaxspec.model.additive import Blackbodyrad, Powerlaw
from jaxspec.model.instrument import (
    ConstantGain,
    ConstantShift,
    InstrumentEffect,
    Pileup,
    Scale,
)
from jaxspec.model.node import Param, param

#: The uniform response, spectrum and 0.4 counts of ``tests/_deferred/golden/capture_pileup.py``.
GOLDEN = np.load(Path(__file__).parent / "golden" / "pileup.npz")
E_LOW, E_HIGH, AREA = GOLDEN["e_low"], GOLDEN["e_high"], GOLDEN["area"]
MATRIX = GOLDEN["redistribution"]


def synthetic(*effects, name="det", obs="obs"):
    """The response of the pile-up capture, as an instrument, and an observation on it."""
    grid = EnergyGrid(E_LOW, E_HIGH)
    edges = GOLDEN["channels"]
    channels = Channels(np.arange(edges.size - 1), edges[:-1], edges[1:])
    arf = ARF(grid=grid, area=AREA)
    rmf = RMF(grid=grid, channels=channels, redistribution=scipy.sparse.csr_array(MATRIX))
    observation = Observation(
        np.zeros(len(channels)),
        channels,
        exposure=float(GOLDEN["exposure"]),
        grouping=scipy.sparse.csr_array(GOLDEN["grouping"]),
        name=obs,
    )
    return Instrument((grid, arf, rmf), *effects, name=name), observation


def counts(obs, channel_rate):
    """Expected counts per group from a rate per channel."""
    return np.clip(obs.grouping @ np.asarray(channel_rate) * obs.exposure_time, 1e-6, None)


class Square(InstrumentEffect):
    """A non-linear effect on the rate."""

    k: Param = param(1.0)

    def rate(self, rate, e_low, e_high, *, k):
        return k * rate**2


class Tilt(InstrumentEffect):
    """An effective area tilted as a power of the energy."""

    dgamma: Param = param(0.0)

    def gain(self, energy, *, dgamma):
        return energy**-dgamma


class Blur(InstrumentEffect):
    """Moves a fraction ``w`` of each channel into the next one."""

    w: Param = param(0.0)

    def redistribution(self, matrix, *, w):
        return (1 - w) * matrix + w * jnp.roll(matrix, 1, axis=0)


class PerChannel(InstrumentEffect):
    """A factor per channel."""

    factor: Param = param(1.0)

    def channels(self, rate, *, factor):
        return factor * rate


class Table(InstrumentEffect):
    """A gain read from a large table, an array of the effect."""

    _table: np.ndarray

    def gain(self, energy):
        return jnp.mean(self._table, axis=0)


class Tabulated(AdditiveComponent):
    """A fixed spectrum per bin of the response, times ``norm``."""

    _flux: np.ndarray
    norm: Param = param(1.0)

    def integrated_continuum(self, e_low, e_high, *, norm):
        return norm * self._flux


# --- The instrument node -------------------------------------------------------------


def test_effects_are_named_after_their_class_in_order():
    base, _ = synthetic(ConstantGain())
    more = Instrument(base, ConstantGain(), ConstantShift(), name="more")

    assert list(base.effects) == ["constantgain_1"]
    assert list(more.effects) == ["constantgain_1", "constantgain_2", "constantshift_1"]
    assert more.grid is base.grid and more.arf is base.arf and more.rmf is base.rmf


def test_an_effect_in_two_instruments_shares_its_parameters():
    """One parameter, named after the first instrument; each computes its own effect."""
    gain = ConstantGain(factor=dist.Uniform(0.5, 1.5))
    src = Powerlaw(alpha=1.5, norm=1e-2).named("src")
    model = Model()
    for name in ("a", "b"):
        instrument, obs = synthetic(gain, name=f"{name}_cal", obs=name)
        model.add(obs, src, instrument)

    assert model.parameters.free == ["a_cal.constantgain_1.factor"]
    assert model.parameters.aliases["b_cal.constantgain_1.factor"] == "a_cal.constantgain_1.factor"
    unit = model.forward({"a_cal.constantgain_1.factor": 1.0})
    scaled = model.forward({"b_cal.constantgain_1.factor": 1.2})
    for name in ("a", "b"):
        np.testing.assert_allclose(scaled[name], 1.2 * unit[name], rtol=1e-12)


def test_gains_apply_on_the_grid_in_order():
    """Each gain multiplies the flux per energy bin, at the middle of the bins."""
    instrument, obs = synthetic(ConstantGain(factor=1.5), Tilt(dgamma=0.3))
    src = Powerlaw(alpha=1.5, norm=1e-2).named("src")
    model = Model()
    model.add(obs, src, instrument)

    middle = 0.5 * (E_LOW + E_HIGH)
    flux = np.asarray(src.photon_flux(E_LOW, E_HIGH))
    expected = counts(obs, MATRIX @ (AREA * 1.5 * middle**-0.3 * flux))
    np.testing.assert_allclose(model.forward()["obs"], expected, rtol=1e-12)


def test_a_negative_gain_is_clipped_at_zero():
    instrument, obs = synthetic(ConstantGain(factor=-1.0))
    model = Model()
    model.add(obs, Powerlaw(alpha=1.5, norm=1e-2).named("src"), instrument)

    np.testing.assert_array_equal(model.forward()["obs"], 1e-6)


def test_effects_on_the_redistribution_and_the_channels():
    factor = np.linspace(0.5, 1.5, MATRIX.shape[0])
    instrument, obs = synthetic(Blur(w=0.3), PerChannel(factor=factor))
    src = Powerlaw(alpha=1.5, norm=1e-2).named("src")
    model = Model()
    model.add(obs, src, instrument)

    blurred = 0.7 * MATRIX + 0.3 * np.roll(MATRIX, 1, axis=0)
    flux = np.asarray(src.photon_flux(E_LOW, E_HIGH))
    expected = counts(obs, factor * (blurred @ (AREA * flux)))
    np.testing.assert_allclose(model.forward()["obs"], expected, rtol=1e-12)


def test_the_arrays_of_an_effect_are_arguments():
    instrument, obs = synthetic(Table(np.ones((2000, E_LOW.size))))
    model = Model()
    model.add(obs, Powerlaw(alpha=1.5, norm=1e-2).named("src"), instrument)

    with no_captured_constants():
        model.forward()
    reference = Model()
    reference.add(obs, Powerlaw(alpha=1.5, norm=1e-2).named("src"), synthetic()[0])
    np.testing.assert_allclose(model.forward()["obs"], reference.forward()["obs"], rtol=1e-12)


# --- Effects on the rate -------------------------------------------------------------


def test_sources_entering_an_instrument_are_summed_before_the_rate():
    square = Square(k=2.0)
    instrument, obs = synthetic(ConstantGain(factor=1.5), square)
    first = Powerlaw(alpha=1.5, norm=1e-2).named("first")
    second = Blackbodyrad(kT=0.8, norm=1.0).named("second")
    model = Model()
    model.add(obs, first, instrument)
    model.add(obs, second, instrument)

    rate = 1.5 * AREA * sum(np.asarray(s.photon_flux(E_LOW, E_HIGH)) for s in (first, second))
    expected = counts(obs, MATRIX @ (2.0 * rate**2))
    np.testing.assert_allclose(model.forward()["obs"], expected, rtol=1e-12)


def test_branches_share_what_the_rate_records():
    """Per branch, the share of each energy bin in proportion to its rate."""
    instrument, obs = synthetic(Square(k=2.0))
    first = Powerlaw(alpha=1.5, norm=1e-2).named("first")
    second = (Powerlaw(alpha=2.5, norm=1e-2) + Blackbodyrad(kT=0.8, norm=1.0)).named("second")
    model = Model()
    model.add(obs, first, instrument)
    model.add(obs, second, instrument)

    parts = model.forward(components=True)["obs"]
    assert set(parts) == {"obs/first", "obs/second"}
    assert set(parts["obs/second"]) == {"powerlaw_1", "blackbodyrad_1"}
    total = sum(leaf for leaf in jax.tree.leaves(parts))
    np.testing.assert_allclose(total, model.forward()["obs"], rtol=1e-12)

    rates = {
        "first": AREA * np.asarray(first.photon_flux(E_LOW, E_HIGH)),
        "second": AREA * np.asarray(second.photon_flux(E_LOW, E_HIGH)),
    }
    recorded = 2.0 * (rates["first"] + rates["second"]) ** 2
    share = recorded * rates["first"] / (rates["first"] + rates["second"])
    np.testing.assert_allclose(
        parts["obs/first"]["powerlaw_1"], counts(obs, MATRIX @ share), rtol=1e-12
    )


def test_a_scale_before_the_instrument_applies_before_the_rate():
    """A factor on the path of one source enters the non-linear step; after it, it scales
    what the detector records."""
    src = Powerlaw(alpha=1.5, norm=1e-2).named("src")
    brighter = Powerlaw(alpha=1.5, norm=2e-2).named("src")
    k = Scale(factor=Param(1.0, prior=dist.Uniform(0.0, 3.0)), name="k")

    def forward(source, *before, after=(), values=None):
        instrument, obs = synthetic(Square(k=2.0))
        model = Model()
        model.add_path(source, *before, instrument, *after, obs.exposure, obs)
        return np.asarray(model.forward(values)["obs"])

    np.testing.assert_allclose(
        forward(src, k, values={"k.factor": 2.0}), forward(brighter), rtol=1e-12
    )
    np.testing.assert_allclose(
        forward(src, after=(k,), values={"k.factor": 2.0}), 2.0 * forward(src), rtol=1e-12
    )


def test_paths_summed_before_the_rate_must_continue_alike():
    instrument, obs = synthetic(Square())
    model = Model()
    model.add(obs, Powerlaw(alpha=1.5, norm=1e-2).named("a"), instrument)
    model.add_path(
        Powerlaw(alpha=1.5, norm=1e-2).named("b"), instrument, Scale(factor=2.0), obs.exposure, obs
    )

    with pytest.raises(ValueError, match="continue alike"):
        model.forward()


def test_an_effect_on_the_rate_needs_an_arf():
    instrument, _ = synthetic()
    with pytest.raises(ValueError, match="needs the effective area"):
        Instrument((instrument.grid, instrument.rmf), Pileup(frame_time=3.2, frac_expo=1.0))


# --- Pile-up ---------------------------------------------------------------------------


def constants(case):
    return {k.split("/")[1]: GOLDEN[k] for k in GOLDEN.files if k.startswith(f"{case}/")}


def pileup_of(c):
    return Pileup(
        frame_time=float(c["frame_time"]),
        frac_expo=float(c["frac_expo"]),
        num_regions=float(c["num_regions"]),
        g0=float(c["g0"]),
        npiled=c["npiled"],
    )


def davis(rate, e_low, c):
    """Davis (2001) pile-up by direct convolutions (numpy): ``p`` photons of the bins
    ``i_1, ..., i_p`` are recorded in the bin starting at ``e_low[i_1] + ... + e_low[i_p]``,
    and lost when it is above the grid."""
    n = rate.size
    start = round(e_low[0] / (e_low[1] - e_low[0]))
    exposed = rate * c["psf_frac"] / c["num_regions"] / c["frac_expo"]
    total = exposed.sum()
    piled, sums = exposed.copy(), exposed / total
    for p in range(2, int(c["npiled"]) + 1):
        sums = np.convolve(sums, exposed / total)  # by sum of the indices
        offset = (p - 1) * start
        term = np.zeros(n)
        term[offset:] = sums[: max(n - offset, 0)]
        piled += (c["alpha"] * c["frame_time"]) ** (p - 1) / math.factorial(p) * total**p * term
    survival = np.exp(-c["frame_time"] * total / c["g0"]) * c["num_regions"] * c["frac_expo"]
    return piled * survival + rate * max(1 - c["psf_frac"], 0)


def piled_counts(c, flux=None):
    """The expected counts of the pile-up capture for the constants ``c``."""
    instrument, obs = synthetic(pileup_of(c))
    model = Model()
    model.add(obs, Tabulated(GOLDEN["flux"] if flux is None else flux).named("src"), instrument)
    values = {
        "src.tabulated_1.norm": c["scale"],
        "det.pileup_1.alpha": c["alpha"],
        "det.pileup_1.psf_frac": c["psf_frac"],
    }
    return np.asarray(model.forward(values)["obs"]), obs


def test_pileup_matches_0_4_below_the_top_of_the_grid():
    """0.4 convolved circularly: what piled up above the top of the grid came back at its
    bottom (up to 1.3e-3 of the counts in the other captured cases). This spectrum piles up
    nothing above the grid; the groups 0.4 floored at 1e-10 are left out (0.5 floors at 1e-6).
    The atol absorbs FFT rounding in the faintest groups."""
    c = constants("confined")
    got, _ = piled_counts(c, GOLDEN["flux"] * (E_HIGH <= c["cutoff"]))

    kept = c["counts"] > 1e-6
    atol = 1e-14 * c["counts"].max()
    np.testing.assert_allclose(got[kept], c["counts"][kept], rtol=1e-12, atol=atol)


@pytest.mark.parametrize("case", ["strong", "constants", "faint", "confined"])
def test_pileup_matches_davis_2001(case):
    c = constants(case)
    flux = GOLDEN["flux"] * (E_HIGH <= c.get("cutoff", np.inf))
    got, obs = piled_counts(c, flux)

    expected = counts(obs, MATRIX @ davis(c["scale"] * AREA * flux, E_LOW, c))
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-14 * expected.max())


def test_pileup_loses_what_piles_up_above_the_grid():
    """Two photons of a line at 6 keV sum to 12 keV, above the grid (0.5-10.5 keV)."""
    rate = np.zeros(E_LOW.size)
    rate[55] = 0.3  # [6.0, 6.1] keV
    pileup = Pileup(frame_time=3.2, frac_expo=1.0)

    recorded = np.asarray(pileup.rate(rate, E_LOW, E_HIGH, alpha=0.5, psf_frac=0.95))

    assert recorded[55] > 0
    np.testing.assert_allclose(np.delete(recorded, 55), 0.0, atol=1e-15)


def test_pileup_does_not_depend_on_where_the_grid_starts():
    """A single-precision grid of 5 eV bins starting at 0.03 keV (an EPIC-MOS response
    without its empty bins) records the same piled-up events as the same grid down to 0."""
    edges = (np.arange(801) * 0.005).astype(np.float32).astype(np.float64)
    e_low, e_high = edges[:-1], edges[1:]
    rate = np.where((e_low >= edges[6]) & (e_low < 0.6), 1e-3, 0.0)  # nothing piles past 3 keV
    pileup = Pileup(frame_time=2.6, frac_expo=1.0)

    whole = pileup.rate(rate, e_low, e_high, alpha=0.5, psf_frac=0.95)
    cut = pileup.rate(rate[6:], e_low[6:], e_high[6:], alpha=0.5, psf_frac=0.95)

    np.testing.assert_allclose(np.asarray(cut), np.asarray(whole)[6:], rtol=1e-12, atol=1e-18)


def test_pileup_sums_the_sources_of_its_detector():
    """Two halves of a spectrum through one instrument pile up as the whole; through two
    instruments sharing the effect, each half piles up alone and records more."""
    c = constants("strong")
    values = {"det.pileup_1.alpha": c["alpha"], "det.pileup_1.psf_frac": c["psf_frac"]}
    halves = [Tabulated(GOLDEN["flux"], norm=0.5).named(n) for n in ("a", "b")]

    def expected_counts(*sources, split=False):
        instrument, obs = synthetic(pileup_of(c))
        model = Model()
        for i, source in enumerate(sources):
            if split and i:
                instrument = Instrument(instrument, name=f"det_{i}")
            model.add(obs, source, instrument)
        return np.asarray(model.forward(values)["obs"])

    whole = expected_counts(Tabulated(GOLDEN["flux"]).named("src"))
    np.testing.assert_allclose(expected_counts(*halves), whole, rtol=1e-12)
    assert expected_counts(*halves, split=True).sum() > 1.1 * whole.sum()


@pytest.mark.parametrize("offset", [-0.4, 0.0, 0.4])
def test_pileup_vanishes_at_low_rates_and_removes_counts_at_high_rates(offset):
    """With a shift too: pile-up acts on what the shifted model gives."""
    c = constants("strong")
    values = {"det.pileup_1.alpha": c["alpha"], "det.pileup_1.psf_frac": c["psf_frac"]}

    def expected_counts(norm, *effects):
        instrument, obs = synthetic(ConstantShift(offset=offset), *effects)
        model = Model()
        model.add(obs, Tabulated(GOLDEN["flux"], norm=norm).named("src"), instrument)
        return np.asarray(model.forward(values, strict=False)["obs"])

    np.testing.assert_allclose(
        expected_counts(1e-4, pileup_of(c)), expected_counts(1e-4), rtol=1e-3
    )
    assert expected_counts(1.0, pileup_of(c)).sum() < 0.7 * expected_counts(1.0).sum()


def test_pileup_on_a_real_response(observations):
    obs = observations[0]
    instrument = Instrument(obs.response, Pileup(frame_time=3.2, frac_expo=1.0), name="cal")
    model = Model()
    model.add(obs, Powerlaw(alpha=1.7, norm=1e-3).named("src"), instrument)

    expected = model.forward({"cal.pileup_1.alpha": 0.5, "cal.pileup_1.psf_frac": 0.95})
    assert np.all(np.isfinite(expected[obs.name])) and np.all(expected[obs.name] > 0)


def test_pileup_needs_its_frame_time_and_exposed_fraction():
    with pytest.raises(TypeError, match="frame_time"):
        Pileup(frac_expo=1.0)
    with pytest.raises(TypeError, match="frac_expo"):
        Pileup(frame_time=3.2)
    assert Pileup(frame_time=3.2, frac_expo=1.0, npiled=3.0).npiled == 3


def test_pileup_of_an_empty_spectrum_is_finite():
    pileup = Pileup(frame_time=3.2, frac_expo=1.0)
    rate = jnp.asarray(AREA * GOLDEN["flux"])

    def recorded(scale):
        return pileup.rate(scale * rate, E_LOW, E_HIGH, alpha=0.5, psf_frac=0.95).sum()

    assert recorded(0.0) == 0.0
    assert np.isfinite(jax.grad(recorded)(0.0))
