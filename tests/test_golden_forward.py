"""Parity of the forward model with the 0.4 forward model (``tests/golden``).

Case C1 of ``tests/golden/capture.py``: one source shared by the three EPIC cameras,
compared at the captured parameter values. The cases with instrument effects (C2, C3),
fixed or latent backgrounds (C5a, C5b) and links (C6) wait in
``tests/_deferred/test_golden_forward_effects.py``.
"""

from pathlib import Path

import numpy as np
import numpyro.distributions as dist
import pytest

from jaxspec.forward import Model, load_example_observations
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


@pytest.fixture(scope="module")
def model():
    model = Model()
    src = (Tbabs() * (Powerlaw() + Blackbodyrad())).named("src")
    for obs in load_example_observations("NGC7793_ULX4_ALL").values():
        model.add(obs, src)
    return model.set_parameters(PRIORS)


def theta(point):
    """The parameter values of a point of case C1, under their 0.5 names."""
    prefix = f"forward/C1/{point}/theta/"
    rename = {"spectrum." + k.removeprefix("src."): k for k in PRIORS}
    return {rename[k[len(prefix) :]]: REFERENCE[k] for k in REFERENCE.files if k.startswith(prefix)}


def stored(point, what):
    prefix = f"forward/C1/{point}/{what}/"
    return {
        k[len(prefix) :].removeprefix("observed."): REFERENCE[k]
        for k in REFERENCE.files
        if k.startswith(prefix)
    }


@pytest.mark.parametrize("point", range(3))
def test_expected_counts_match_0_4(model, point):
    expected = model.forward(theta(point))
    references = stored(point, "rate")

    assert set(expected) == set(references) == set(CAMERAS)
    for name, reference in references.items():
        np.testing.assert_allclose(np.asarray(expected[name]), reference, rtol=1e-9)


def test_observed_counts_match_0_4(model):
    for camera in CAMERAS:
        np.testing.assert_array_equal(
            np.asarray(model.arrays["data"][camera]), REFERENCE[f"forward/counts/{camera}"]
        )


@pytest.mark.parametrize("point", range(3))
def test_densities_match_0_4(model, point):
    """Log posterior and per-factor log-likelihood, with the priors of the 0.4 capture."""
    values = theta(point)
    references = stored(point, "loglik")

    per_obs = model.log_likelihood(values, per_obs=True)
    assert set(per_obs) == set(references)
    for name, reference in references.items():
        np.testing.assert_allclose(per_obs[name], reference, rtol=1e-9)

    log_posterior = REFERENCE[f"forward/C1/{point}/log_posterior"]
    np.testing.assert_allclose(model.log_posterior_prob(values), log_posterior, rtol=1e-9)
