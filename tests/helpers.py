"""Shared building blocks for the jaxspec test suite: parametrize markers, post-fit smoke
helpers and the curated multi-mission test data. The module imports no jaxspec API at
import time.
"""

from pathlib import Path

import pytest
import yaml

# --- Reusable parametrize markers --------------------------------------------

sparsify_marker = pytest.mark.parametrize(
    "sparse",
    [
        pytest.param(True, id="sparse matrix"),
        pytest.param(False, id="dense matrix"),
    ],
)

mcmc_marker = pytest.mark.parametrize(
    "sampler",
    [
        pytest.param("nuts", id="NUTS"),
        pytest.param("aies", id="AIES"),
        pytest.param("ess", id="ESS"),
    ],
)

# --- Compilation ----------------------------------------------------------------


def assert_no_captured_constants(model):
    """The compiled evaluation of ``model`` receives its arrays as arguments."""
    import warnings

    import jax

    run = model._compile()[2]
    previous = jax.config.jax_captured_constants_warn_bytes
    jax.config.update("jax_captured_constants_warn_bytes", 1_000_000)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="A large amount of constants")
            jax.jit(run).lower(model.arrays, model.parameters.values())
    finally:
        jax.config.update("jax_captured_constants_warn_bytes", previous)


# --- Disk reference fluxes -----------------------------------------------------


def disk_photon_flux(energy, tin, p):
    """Disk photon-flux density at unit XSPEC normalization."""
    import jax.numpy as jnp

    from jaxspec.model._additive.disk import STANDARD_RADIAL_EXPONENT, _disk_log_shape

    log_shape, positive = _disk_log_shape(energy, tin, p)
    flux = 2.78e-3 * (STANDARD_RADIAL_EXPONENT / p) * tin**2 * jnp.exp(log_shape)
    return jnp.where(positive, flux, 0.0)


def disk_band_photon_flux(tin, p, e_min, e_max):
    """Disk photon flux at unit XSPEC normalization over ``[e_min, e_max]``."""
    import jax.numpy as jnp

    from jaxspec.model._additive.disk import STANDARD_RADIAL_EXPONENT, _disk_log_band_shape

    tin = jnp.asarray(tin)
    prefactor = 2.78e-3 * (STANDARD_RADIAL_EXPONENT / p) * tin**2
    return prefactor * jnp.exp(_disk_log_band_shape(tin, p, e_min, e_max))


# --- Post-fit smoke helpers --------------------------------------------------

#: Short MCMC fit settings shared by the end-to-end inference smoke tests.
SHORT_MCMC_FIT = dict(
    num_chains=4,
    num_warmup=10,
    num_samples=10,
    mcmc_kwargs={"progress_bar": False},
)


def assert_result_smoke(result, *, model=None, redshift=0.01, e_min=0.7, e_max=1.2):
    """Exercise the common post-fit API surface used across inference tests.

    Computes/registers the standard fluxes of ``model`` (the only spectral model by
    default), touches ``c_stat``, evaluates the contributions to every observation for
    the PPC overlays, and serialises to a chain. Returns the chain so callers can inspect
    its columns.
    """
    from jaxspec.plot._predictive import _expected_counts

    result.photon_flux(e_min, e_max, register=True, model=model)
    result.energy_flux(e_min, e_max, register=True, model=model)
    result.luminosity(e_min, e_max, redshift=redshift, register=True, model=model)
    result.c_stat
    [_expected_counts(result, name) for name in result.observations]
    return result.to_chain("test")


# --- Curated multi-mission test data (HEACIT) --------------------------------

_TESTS_DIR = Path(__file__).parent.resolve()
data_directory = _TESTS_DIR / "data"

with open(_TESTS_DIR / "data_files.yml") as _fh:
    #: List of curated observations (name + ogip paths) used by test_instruments.
    data_collection = yaml.safe_load(_fh)

with open(_TESTS_DIR / "data_hash.yml") as _fh:
    _data_hash = yaml.safe_load(_fh)


def download_curated_data():
    """Fetch the HEACIT curated multi-mission test files via pooch (idempotent)."""
    import pooch

    data_directory.mkdir(exist_ok=True)
    dataset = pooch.create(
        base_url="https://github.com/HEACIT/curated-test-data/raw/main/",
        path=str(data_directory),
        registry=_data_hash,
        retry_if_failed=10,
    )
    for fname in _data_hash:
        dataset.fetch(fname)
    return data_directory


def curated_params(unsupported: set[str], reason: str):
    """Build a ``parametrize`` list over ``data_collection``.

    Observations whose ``name`` is in ``unsupported`` are tagged with a real
    ``skip`` mark (and ``reason``) so they surface as skipped rather than as a
    silent vacuous pass.
    """
    return [
        pytest.param(
            obs,
            id=obs["name"],
            marks=pytest.mark.skip(reason=reason) if obs["name"] in unsupported else (),
        )
        for obs in data_collection
    ]
