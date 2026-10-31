"""Parity of the forward model with the 0.4 forward model (``tests/golden``).

Cases of ``tests/golden/capture.py``, compared at the captured parameter values: C1, one
source shared by the three EPIC cameras, then C5a and C5b, the same with the background of
each camera, fixed or latent. The cases with instrument effects (C2, C3) and links (C6)
wait in ``tests/_deferred/test_golden_forward_effects.py``.
"""

from pathlib import Path

import numpy as np
import numpyro.distributions as dist
import pytest

from jaxspec.forward import Model, Observation, load_example_observations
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


@pytest.fixture(scope="module", params=["C1", "C5a", "C5b"])
def golden(request):
    """A case and its model. C5a adds the measured background of each camera, C5b one free
    count per group of it, with the prior 0.4 gave them, Gamma(counts + 1, 1)."""
    case, model = request.param, Model()
    src = (Tbabs() * (Powerlaw() + Blackbodyrad())).named("src")
    for obs in load_example_observations("NGC7793_ULX4_ALL").values():
        model.add(obs, src)
        if case == "C1":
            continue
        bkg = Observation.from_file(
            obs.background_file,
            response=obs.response,
            grouping=obs.grouping,
            band=(0.5, 8.0),
            name=f"{obs.name}_bkg",
        )
        counts = np.asarray(bkg.grouped_counts, dtype=float)
        model.add_background(obs, bkg, None if case == "C5a" else dist.Gamma(counts + 1.0, 1.0))
    return case, model.set_parameters(PRIORS)


def name(key: str) -> str:
    """A 0.4 name, of a parameter or of a likelihood site, in 0.5."""
    if key.startswith("forward.background."):
        return f"{key.split('.')[2]}_bkg_counts.values"
    if key.startswith("observed_background."):
        return f"{key.removeprefix('observed_background.')}_bkg"
    return key.removeprefix("observed.").replace("spectrum.", "src.")


def stored(case, point, what):
    """What 0.4 gave at a point of ``case``, under the 0.5 names."""
    prefix = f"forward/{case}/{point}/{what}/"
    return {name(k[len(prefix) :]): REFERENCE[k] for k in REFERENCE.files if k.startswith(prefix)}


@pytest.mark.parametrize("point", range(3))
def test_expected_counts_match_0_4(golden, point):
    case, model = golden
    expected = model.forward(stored(case, point, "theta"))
    references = stored(case, point, "rate")

    assert set(expected) == set(references)
    for obs, reference in references.items():
        np.testing.assert_allclose(np.asarray(expected[obs]), reference, rtol=1e-9)


def test_observed_counts_match_0_4(golden):
    _, model = golden
    for camera in CAMERAS:
        np.testing.assert_array_equal(
            np.asarray(model.arrays["data"][camera]), REFERENCE[f"forward/counts/{camera}"]
        )


@pytest.mark.parametrize("point", range(3))
def test_densities_match_0_4(golden, point):
    """Log posterior and per-factor log-likelihood, with the priors of the 0.4 capture."""
    case, model = golden
    values = stored(case, point, "theta")
    references = stored(case, point, "loglik")

    per_obs = model.log_likelihood(values, per_obs=True)
    assert set(per_obs) == set(references)
    for obs, reference in references.items():
        np.testing.assert_allclose(per_obs[obs], reference, rtol=1e-9)

    log_posterior = REFERENCE[f"forward/{case}/{point}/log_posterior"]
    np.testing.assert_allclose(model.log_posterior_prob(values), log_posterior, rtol=1e-9)
