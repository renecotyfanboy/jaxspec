"""Parity of the forward model with the 0.4 forward model (``tests/golden``).

Cases of ``tests/golden/capture.py``, compared at the captured parameter values: C1, one
source shared by the three EPIC cameras; C2, the same with a normalisation and an energy
shift for each MOS; C3, the source on a grid of its own, with a shift for the pn; C5a and
C5b, C1 with the background of each camera, fixed or latent. The case with a link (C6)
waits in ``tests/_deferred/test_golden_forward_effects.py``.
"""

from functools import cache
from pathlib import Path

import numpy as np
import numpyro.distributions as dist
import pytest

from jaxspec.forward import AreaFactor, EnergyShift, Model, Observation, load_example_observations
from jaxspec.graph import EnergyGrid, Node
from jaxspec.model.additive import Blackbodyrad, Powerlaw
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

# The parity of each case. C2 is compared at its first point, where the MOS shifts are whole
# bins (0.01 and -0.02 keV, bins of 5 eV). Shifted by a fraction of a bin, a group holding an
# absorption edge differs by up to 3 %: 0.4 averaged the absorption at the edges of the
# shifted bins, the shift moves the binned flux, and both are about 1 % from the exact
# integral (test_instrument.py checks the shift on a fine grid). C3 evaluates the source on
# a fine grid, where they agree.
TOLERANCES = {"C1": 1e-9, "C2": 1e-6, "C3": 1e-4, "C5a": 1e-9, "C5b": 1e-9}
POINTS = {"C2": (0,)}
PAIRS = [(case, point) for case in TOLERANCES for point in POINTS.get(case, range(3))]


@cache
def build(case: str) -> Model:
    """The model of a case. C5a adds the measured background of each camera, C5b one free
    count per group of it, with the prior 0.4 gave them, Gamma(counts + 1, 1)."""
    observations = load_example_observations("NGC7793_ULX4_ALL")
    src = (Tbabs() * (Powerlaw() + Blackbodyrad())).named("src")
    model = Model()
    if case == "C3":
        lows = [obs.response.grid.e_low.min() for obs in observations.values()]
        highs = [obs.response.grid.e_high.max() for obs in observations.values()]
        grid = EnergyGrid.from_edges(np.geomspace(0.8 * min(lows), 1.2 * max(highs), 3000))
        fine = Node(name="fine", space=grid)
    for camera, obs in observations.items():
        instrument = obs.response
        if case == "C2" and camera != "PN":
            shift = EnergyShift(f"{camera}_shift", dist.Uniform(-0.05, 0.05))
            area = AreaFactor(f"{camera}_area", dist.Uniform(0.8, 1.2))
            instrument = (shift, area, *obs.response)
        elif case == "C3":
            shift = (EnergyShift("PN_shift", dist.Uniform(-0.05, 0.05)),) if camera == "PN" else ()
            instrument = (*shift, fine, *obs.response)
        model.add(obs, src, instrument=instrument)
        if case in ("C5a", "C5b"):
            bkg = Observation.from_file(
                obs.background_file,
                response=obs.response,
                grouping=obs.grouping,
                band=(0.5, 8.0),
                name=f"{camera}_bkg",
            )
            counts = np.asarray(bkg.grouped_counts, dtype=float)
            prior = None if case == "C5a" else dist.Gamma(counts + 1.0, 1.0)
            model.add_background(obs, bkg, prior)
    return model.set_parameters(PRIORS)


def name(key: str) -> str:
    """A 0.4 name, of a parameter or of a likelihood site, in 0.5."""
    if key.startswith("forward.background."):
        return f"{key.split('.')[2]}_bkg_counts.values"
    if key.startswith("forward.instrument."):  # forward.instrument.<camera>.<effect>.<param>
        camera, effect = key.split(".")[2:4]
        return f"{camera}_area.factor" if effect == "gain" else f"{camera}_shift.offset"
    if key == "instrument.shift.offset":
        return "PN_shift.offset"
    if key.startswith("observed_background."):
        return f"{key.removeprefix('observed_background.')}_bkg"
    return key.removeprefix("observed.").replace("spectrum.", "src.")


def stored(case, point, what):
    """What 0.4 gave at a point of ``case``, under the 0.5 names."""
    prefix = f"forward/{case}/{point}/{what}/"
    return {name(k[len(prefix) :]): REFERENCE[k] for k in REFERENCE.files if k.startswith(prefix)}


@pytest.mark.parametrize("case, point", PAIRS)
def test_expected_counts_match_0_4(case, point):
    expected = build(case).forward(stored(case, point, "theta"))
    references = stored(case, point, "rate")

    assert set(expected) == set(references)
    for obs, reference in references.items():
        np.testing.assert_allclose(np.asarray(expected[obs]), reference, rtol=TOLERANCES[case])


@pytest.mark.parametrize("case", TOLERANCES)
def test_observed_counts_match_0_4(case):
    for camera in CAMERAS:
        np.testing.assert_array_equal(
            np.asarray(build(case).arrays["data"][camera]), REFERENCE[f"forward/counts/{camera}"]
        )


@pytest.mark.parametrize("case, point", PAIRS)
def test_densities_match_0_4(case, point):
    """Log posterior and per-factor log-likelihood, with the priors of the 0.4 capture."""
    model, values = build(case), stored(case, point, "theta")
    references = stored(case, point, "loglik")

    per_obs = model.log_likelihood(values, per_obs=True)
    assert set(per_obs) == set(references)
    for obs, reference in references.items():
        np.testing.assert_allclose(per_obs[obs], reference, rtol=TOLERANCES[case])

    log_posterior = REFERENCE[f"forward/{case}/{point}/log_posterior"]
    np.testing.assert_allclose(
        model.log_posterior_prob(values), log_posterior, rtol=TOLERANCES[case]
    )
