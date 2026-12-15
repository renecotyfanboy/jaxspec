# ruff: noqa: E402

import matplotlib

matplotlib.use("Agg")  # headless backend — avoids the macOS _macosx segfault

import matplotlib.pyplot as plt
import numpy as np
import numpyro
import pytest

from jax import config

config.update("jax_enable_x64", True)
numpyro.set_platform("cpu")
numpyro.set_host_device_count(4)

import numpyro.distributions as dist

from helpers import download_curated_data, no_captured_constants

from jaxspec.fit import MCMCFitter
from jaxspec.forward import Model, Observation, load_example_observations
from jaxspec.graph import DiagonalNode, Param
from jaxspec.model import Blackbodyrad, Diskbb, Powerlaw, Tbabs

# Not collected: tests deferred past 0.5.0 (live XSPEC comparisons, pile-up).
collect_ignore = ["_deferred"]


def pytest_addoption(parser):
    """``--notebooks``: also run the notebooks of the documentation (tests/test_docs.py)."""
    parser.addoption(
        "--notebooks",
        action="store_true",
        help="run the notebooks of the documentation: they fit for real, and take hours",
    )


@pytest.fixture(autouse=True)
def _close_figures():
    """Close any matplotlib figures a test opened, preventing cross-test leakage."""
    yield
    plt.close("all")


@pytest.fixture(scope="session")
def observations_by_name():
    """The three example observations of NGC 7793 ULX-4, by name."""
    return load_example_observations("NGC7793_ULX4_ALL")


@pytest.fixture(scope="session")
def observations(observations_by_name):
    """The same, as a list: PN, MOS1, MOS2."""
    return list(observations_by_name.values())


@pytest.fixture(scope="session")
def curated_data_dir():
    """Download the HEACIT curated multi-mission files; only the curated-data
    tests depend on this, so unrelated runs never trigger the fetch."""
    return download_curated_data()


def source_model():
    """The reference spectral model of the fit fixtures, named "src", with its priors."""
    return (
        Tbabs(nh=dist.Uniform(0, 1))
        * (
            Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-5, 1e-2))
            + Blackbodyrad(kT=dist.Uniform(0, 5), norm=dist.LogUniform(1e-2, 1e2))
        )
    ).named("src")


def joint_model(observations, source=None):
    """``source`` on every observation, through the header responses."""
    source = source_model() if source is None else source
    model = Model()
    for obs in observations:
        model.add(obs, source)
    return model


def split_model(observations):
    """One source per observation, all sharing their parameters but the powerlaw norm."""
    reference = source_model()
    model = Model()
    model.add(observations[0], reference)
    for obs in observations[1:]:
        powerlaw = Powerlaw(alpha=reference.powerlaw_1.alpha, norm=dist.LogUniform(1e-5, 1e-2))
        blackbody = Blackbodyrad(kT=reference.blackbodyrad_1.kT, norm=reference.blackbodyrad_1.norm)
        source = Tbabs(nh=reference.tbabs_1.nh) * (powerlaw + blackbody)
        model.add(obs, source.named(f"src_{obs.name}"))
    return model


# The four models of the end-to-end tests: one or three observations, with one source or
# one per observation.
CASES = pytest.mark.parametrize(
    "n_obs, priors",
    [(1, "shared"), (1, "split"), (3, "shared"), (3, "split")],
    ids=["1 obs-shared", "1 obs-split", "3 obs-shared", "3 obs-split"],
)


def build(observations, n_obs, priors):
    """The model of a case of `CASES`."""
    selected = observations[:n_obs]
    return split_model(selected) if priors == "split" else joint_model(selected)


def background_of(obs, **kwargs):
    """The background spectrum of ``obs``, through its response (``grouping=obs.grouping``
    to group it alike)."""
    return Observation.from_file(
        obs.background_file,
        response=obs.response,
        band=(0.5, 8.0),
        name=f"{obs.name}_bkg",
        **kwargs,
    )


# --- Fast fixtures for the structural smoke test -----------------------------
#
# A 20-warmup / 20-sample / 1-chain fit produces a fully functional FitResult in
# a few seconds. The suites that fit for real (test_inference / test_results) are
# slow: these fixtures bring the numpyro trace path into `-m "not slow"`, a quick
# regression net for refactors.


def _quick_fit(model):
    """A short fit, which must compile no array of the model: compiled code receives them
    as arguments (`helpers.no_captured_constants`)."""
    with no_captured_constants():
        return MCMCFitter(model).fit(
            num_warmup=20, num_samples=20, num_chains=1, mcmc_kwargs={"progress_bar": False}
        )


@pytest.fixture(scope="session")
def quick_result(observations):
    """One observation — the simplest complete FitResult."""
    return _quick_fit(joint_model(observations[:1]))


@pytest.fixture(scope="session")
def quick_joint_result(observations):
    """Three observations sharing the source model."""
    return _quick_fit(joint_model(observations))


@pytest.fixture(scope="session")
def quick_disk_result(observations):
    """A fit whose model publishes a derived quantity (``Diskbb`` is the shipped one)."""
    source = (
        Tbabs(nh=dist.Uniform(0.0, 1.0))
        * Diskbb(Tin=dist.Uniform(0.1, 5.0), norm=dist.LogUniform(1e-6, 1e-2))
    ).named("src")
    return _quick_fit(joint_model(observations[:1], source))


@pytest.fixture(scope="session")
def quick_bkg_result(observations):
    """A background model in the background and source regions of PN, and a
    cross-calibration constant shared by the two MOS."""
    pn, mos1, mos2 = observations
    source = source_model()
    cross = DiagonalNode("MOS_cal", Param(1.0, prior=dist.Uniform(0.8, 1.2)))
    model = Model()
    model.add(pn, source)
    for mos in (mos1, mos2):
        model.add(mos, source, cross)
    bkg = Observation.from_file(pn.background_file, response=pn.response, name="PN_bkg")
    nxb = Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-7, 1e-3)).named("bkg")
    model.add(bkg, nxb)
    model.add(pn, nxb, pn.background_scale(bkg))
    return _quick_fit(model)


@pytest.fixture(scope="session")
def quick_gaussian_result(observations):
    """PN with its counts (Poisson), and MOS1 read as a spectrum that is not counts: its
    counts with errors √(counts + 1), a Gaussian likelihood."""
    pn, mos1, _ = observations
    gaussian = Observation(
        mos1.counts,
        mos1.channels,
        exposure=mos1.exposure_time,
        errors=np.sqrt(mos1.counts + 1.0),
        grouping=mos1.grouping,
        response=mos1.response,
        name="MOS1_gauss",
    )
    return _quick_fit(joint_model([pn, gaussian]))


# --- Real fits, for the slow suites --------------------------------------------


@pytest.fixture(scope="session")
def get_individual_mcmc_results(observations):
    return [MCMCFitter(joint_model([obs])).fit(num_samples=1000) for obs in observations]


@pytest.fixture(scope="session")
def get_failed_mcmc_results(observations):
    return [
        MCMCFitter(joint_model([obs])).fit(num_warmup=10, num_samples=10) for obs in observations
    ]


@pytest.fixture(scope="session")
def get_joint_mcmc_result(observations):
    return [MCMCFitter(joint_model(observations)).fit(num_samples=1000)]
