"""Parity of the forward graph with the 0.4 forward model (``tests/golden``).

Each case rebuilds, with nodes, a configuration captured on 0.4 by
``tests/golden/capture.py``, and compares the expected counts of every observation at
the captured parameter values.
"""

from pathlib import Path

import numpy as np
import numpyro.distributions as dist
import pytest

from jaxspec.forward import EnergyGrid, Instrument, Model, Observation, load_example_observations
from jaxspec.model.additive import Blackbodyrad, Powerlaw
from jaxspec.model.instrument import ConstantGain, ConstantShift
from jaxspec.model.multiplicative import Tbabs

REFERENCE = np.load(Path(__file__).parent / "golden" / "golden.npz")
CAMERAS = ("PN", "MOS1", "MOS2")

PRIORS = {
    "src.powerlaw_1.alpha": dist.Uniform(0, 5),
    "src.powerlaw_1.norm": dist.LogUniform(1e-5, 1e-2),
    "src.blackbodyrad_1.kT": dist.Uniform(0, 5),
    "src.blackbodyrad_1.norm": dist.LogUniform(1e-2, 1e2),
    "src.tbabs_1.nh": dist.Uniform(0, 1),
}


def half(x):
    return 0.5 * x


def build(case: str):
    """The 0.5 model of a golden case, and the 0.4 -> 0.5 renaming of its parameters."""
    observations = load_example_observations("NGC7793_ULX4_ALL")
    src = (Tbabs() * (Powerlaw() + Blackbodyrad())).named("src")
    model = Model()
    rename = {"spectrum." + k.removeprefix("src."): k for k in PRIORS}
    priors = dict(PRIORS)

    if case in ("C1", "C5a", "C5b", "C6"):
        for obs in observations.values():
            model.add(obs, src)
    elif case == "C2":
        model.add(observations["PN"], src)
        for camera in ("MOS1", "MOS2"):
            gain = ConstantGain(factor=dist.Uniform(0.8, 1.2))
            shift = ConstantShift(offset=dist.Uniform(-0.05, 0.05))
            obs = observations[camera]
            model.add(obs, src, Instrument(obs.response, gain, shift, name=f"{camera}_cal"))
            rename[f"forward.instrument.{camera}.gain.factor"] = (
                f"{camera}_cal.constantgain_1.factor"
            )
            rename[f"forward.instrument.{camera}.shift.offset"] = (
                f"{camera}_cal.constantshift_1.offset"
            )
    elif case == "C3":
        lows = [obs.response.grid.e_low.min() for obs in observations.values()]
        highs = [obs.response.grid.e_high.max() for obs in observations.values()]
        grid = EnergyGrid.from_edges(np.geomspace(0.8 * min(lows), 1.2 * max(highs), 3000))
        shift = ConstantShift(offset=dist.Uniform(-0.05, 0.05))
        for camera, obs in observations.items():
            effects = (shift,) if camera == "PN" else ()
            model.add(obs, src, (grid, Instrument(obs.response, *effects, name=f"{camera}_cal")))
        rename["instrument.shift.offset"] = "PN_cal.constantshift_1.offset"

    if case in ("C5a", "C5b"):
        for camera, obs in observations.items():
            bkg = Observation.from_file(
                obs.background_file, response=obs.response, name=f"{camera}_bkg"
            )
            model.add_background(obs, bkg, "fixed" if case == "C5a" else None)
            rename[f"forward.background.{camera}.countrate"] = f"{camera}_background.counts"
    if case == "C6":
        del priors["src.blackbodyrad_1.kT"]
        model.parameters.link("src.blackbodyrad_1.kT", half, "src.powerlaw_1.alpha")

    model.parameters.set_priors(priors, strict=False)
    return model, rename


def theta(case, point, rename):
    prefix = f"forward/{case}/{point}/theta/"
    return {rename[k[len(prefix) :]]: REFERENCE[k] for k in REFERENCE.files if k.startswith(prefix)}


def site(name):
    """0.4 likelihood site name -> 0.5 observation name."""
    name = name.removeprefix("observed.")
    return f"{name.removeprefix('observed_background.')}_bkg" if "background" in name else name


# C3 evaluates on a user grid with a shift: 0.4 resampled onto the shifted native bins,
# 0.5 shifts the model before resampling. Both approximate the exact shifted integral
# (measured: 0.4 within 0.6 %, 0.5 within 0.9 % of it); they differ by up to 0.3 %.
CASES = {"C1": 1e-9, "C2": 1e-9, "C3": 5e-3, "C5a": 1e-9, "C5b": 1e-9, "C6": 1e-9}


@pytest.mark.parametrize("point", range(3))
@pytest.mark.parametrize("case", CASES)
def test_expected_counts_match_0_4(case, point):
    model, rename = build(case)
    expected = model.forward(theta(case, point, rename))

    prefix = f"forward/{case}/{point}/rate/"
    references = {
        site(k[len(prefix) :]): REFERENCE[k] for k in REFERENCE.files if k.startswith(prefix)
    }
    assert set(expected) == set(references)
    for name, reference in references.items():
        np.testing.assert_allclose(np.asarray(expected[name]), reference, rtol=CASES[case])


@pytest.mark.parametrize("case", CASES)
def test_observed_counts_match_0_4(case):
    model, _ = build(case)
    for camera in CAMERAS:
        np.testing.assert_array_equal(
            np.asarray(model.arrays["data"][camera]), REFERENCE[f"forward/counts/{camera}"]
        )


@pytest.mark.parametrize("point", range(3))
@pytest.mark.parametrize("case", CASES)
def test_densities_match_0_4(case, point):
    """Log posterior and per-factor log-likelihood, with the priors of the 0.4 capture."""
    model, rename = build(case)
    values = theta(case, point, rename)

    prefix = f"forward/{case}/{point}/loglik/"
    references = {
        site(k[len(prefix) :]): REFERENCE[k] for k in REFERENCE.files if k.startswith(prefix)
    }
    per_obs = model.log_likelihood(values, per_obs=True)
    assert set(per_obs) == set(references)
    for name, reference in references.items():
        np.testing.assert_allclose(per_obs[name], reference, rtol=CASES[case])

    log_posterior = REFERENCE[f"forward/{case}/{point}/log_posterior"]
    if case == "C5b":
        # 0.4 gave the latent background counts a Gamma(counts + 1, 1) prior (counts + 1 is
        # the value of the row), which used the measured counts twice; 0.5 gives them a
        # weak exponential prior of the same mean.
        for camera in CAMERAS:
            name = f"{camera}_background.counts"
            row, latent = model.parameters[name], values[name]
            log_posterior += np.sum(row.prior.log_prob(latent))
            log_posterior -= np.sum(dist.Gamma(row.value, 1.0).log_prob(latent))
    np.testing.assert_allclose(model.log_posterior_prob(values), log_posterior, rtol=CASES[case])
