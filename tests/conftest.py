# ruff: noqa: E402

import chex

chex.set_n_cpu_devices(n=4)

import matplotlib

matplotlib.use("Agg")  # headless backend — avoids the macOS _macosx segfault

import matplotlib.pyplot as plt
import numpyro
import pytest

from jax import config

config.update("jax_enable_x64", True)
numpyro.set_platform("cpu")
numpyro.set_host_device_count(4)

# Not collected: tests deferred past 0.5.0 (live XSPEC comparisons, pile-up) and the
# golden-capture script.
collect_ignore = [
    "_deferred",
    "golden",
]


def pytest_collection_modifyitems(items):
    """Complete the fast/slow taxonomy: anything not explicitly ``slow`` is ``fast``.

    Keeps the marker split exhaustive without sprinkling ``@pytest.mark.fast``
    everywhere, and auto-classifies future tests. CI's ``-m "not slow"`` selector
    is unaffected.

    ``xspec`` tests are promoted to ``slow`` first: they shell out to a live PyXSPEC and
    take minutes, so on a machine that *has* HEASOFT they would otherwise be pulled into
    ``-m fast`` / ``-m "not slow"``.
    """
    for item in items:
        if "xspec" in item.keywords:
            item.add_marker(pytest.mark.slow)
        if "slow" not in item.keywords:
            item.add_marker(pytest.mark.fast)


@pytest.fixture(autouse=True)
def _close_figures():
    """Close any matplotlib figures a test opened, preventing cross-test leakage."""
    yield
    plt.close("all")


@pytest.fixture(scope="session")
def observations():
    from jaxspec.forward import load_example_observations

    return list(load_example_observations("NGC7793_ULX4_ALL").values())


@pytest.fixture(scope="session")
def curated_data_dir():
    """Download the HEACIT curated multi-mission files; only the curated-data
    tests depend on this, so unrelated runs never trigger the fetch."""
    from helpers import download_curated_data

    return download_curated_data()


def source_model():
    """The reference spectral model of the fit fixtures, named "src", with its priors."""
    import numpyro.distributions as dist

    from jaxspec.model.additive import Blackbodyrad, Powerlaw
    from jaxspec.model.multiplicative import Tbabs

    return (
        Tbabs(nh=dist.Uniform(0, 1))
        * (
            Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-5, 1e-2))
            + Blackbodyrad(kT=dist.Uniform(0, 5), norm=dist.LogUniform(1e-2, 1e2))
        )
    ).named("src")


def joint_model(observations, source=None):
    """``source`` on every observation, through the header responses."""
    from jaxspec.forward import Model

    source = source_model() if source is None else source
    model = Model()
    for obs in observations:
        model.add(obs, source)
    return model


def split_model(observations):
    """One source per observation, all sharing their parameters but the powerlaw norm."""
    import numpyro.distributions as dist

    from jaxspec.forward import Model
    from jaxspec.model import Blackbodyrad, Powerlaw, Tbabs

    reference = source_model()
    model = Model()
    model.add(observations[0], reference)
    for obs in observations[1:]:
        powerlaw = Powerlaw(alpha=reference.powerlaw_1.alpha, norm=dist.LogUniform(1e-5, 1e-2))
        blackbody = Blackbodyrad(kT=reference.blackbodyrad_1.kT, norm=reference.blackbodyrad_1.norm)
        source = Tbabs(nh=reference.tbabs_1.nh) * (powerlaw + blackbody)
        model.add(obs, source.named(f"src_{obs.name}"))
    return model


def background_of(obs):
    from jaxspec.forward import Observation

    return Observation.from_file(
        obs.background_file, response=obs.response, band=(0.5, 8.0), name=f"{obs.name}_bkg"
    )


# --- Fast fixtures for the structural smoke test -----------------------------
#
# A 20-warmup / 20-sample / 1-chain fit produces a fully functional FitResult in
# a few seconds. The suites that fit for real (test_inference / test_results) are
# slow: these fixtures bring the numpyro trace path into `-m "not slow"`, a quick
# regression net for refactors.


def _quick_fit(model, **kwargs):
    from jaxspec.fit import MCMCFitter

    return MCMCFitter(model).fit(
        num_warmup=20, num_samples=20, num_chains=1, mcmc_kwargs={"progress_bar": False}, **kwargs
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
    import numpyro.distributions as dist

    from jaxspec.model.additive import Diskbb
    from jaxspec.model.multiplicative import Tbabs

    source = (
        Tbabs(nh=dist.Uniform(0.0, 1.0))
        * Diskbb(Tin=dist.Uniform(0.1, 5.0), norm=dist.LogUniform(1e-6, 1e-2))
    ).named("src")
    return _quick_fit(joint_model(observations[:1], source))


@pytest.fixture(scope="session")
def quick_bkg_result(observations):
    """A background model in the background and source regions of PN, and a
    cross-calibration constant shared by the two MOS."""
    import numpyro.distributions as dist

    from jaxspec.forward import Model, Observation
    from jaxspec.graph import DiagonalNode, Param
    from jaxspec.model.additive import Powerlaw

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


def _fit(model, **kwargs):
    from jaxspec.fit import MCMCFitter

    return MCMCFitter(model).fit(**kwargs)


@pytest.fixture(scope="session")
def get_individual_mcmc_results(observations):
    return [_fit(joint_model([obs]), num_samples=1000) for obs in observations]


@pytest.fixture(scope="session")
def get_failed_mcmc_results(observations):
    return [_fit(joint_model([obs]), num_warmup=10, num_samples=10) for obs in observations]


@pytest.fixture(scope="session")
def get_joint_mcmc_result(observations):
    return [_fit(joint_model(observations), num_samples=1000)]


@pytest.fixture(scope="session")
def get_result_list(get_individual_mcmc_results, get_joint_mcmc_result):
    names = ["PN_mcmc", "MOS1_mcmc", "MOS2_mcmc", "Joint_mcmc"]
    return names, [*get_individual_mcmc_results, *get_joint_mcmc_result]
