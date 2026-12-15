"""Shared building blocks for the jaxspec test suite: parametrize markers, helpers on
nodes, compiled code and figures, post-fit smoke helpers and the curated multi-mission test
data."""

import warnings

from contextlib import contextmanager
from pathlib import Path

import astropy.units as u
import jax
import jax.numpy as jnp
import pooch
import pytest
import yaml

from jaxspec.model._additive.disk import (
    STANDARD_RADIAL_EXPONENT,
    _disk_log_band_shape,
    _disk_log_shape,
)

# --- Reusable parametrize markers --------------------------------------------

mcmc_marker = pytest.mark.parametrize(
    "sampler",
    [
        pytest.param("nuts", id="NUTS"),
        pytest.param("aies", id="AIES"),
        pytest.param("ess", id="ESS"),
    ],
)

# --- Nodes --------------------------------------------------------------------


def through(node, x, **params):
    """``x`` through ``node`` as a single contribution."""
    return node.apply({"x": x}, {}, **params)["x"]


# --- Compilation ----------------------------------------------------------------


@contextmanager
def no_captured_constants(limit: int = 1_000_000):
    """Turn the warning about arrays of more than ``limit`` bytes embedded in a compiled
    program into an error: compiled code must receive them as arguments."""
    previous = jax.config.jax_captured_constants_warn_bytes
    jax.config.update("jax_captured_constants_warn_bytes", limit)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="A large amount of constants")
            yield
    finally:
        jax.config.update("jax_captured_constants_warn_bytes", previous)


def products(fn, *args):
    """The output shapes of the matrix products of ``fn``."""
    jaxpr = jax.make_jaxpr(fn)(*args)
    return [eqn.outvars[0].aval.shape for eqn in jaxpr.eqns if eqn.primitive.name == "dot_general"]


# --- Figures --------------------------------------------------------------------


def legend_texts(figure):
    """The texts of the legend of the first axes of ``figure``."""
    return [text.get_text() for text in figure.axes[0].get_legend().get_texts()]


# --- Disk reference fluxes -----------------------------------------------------


def disk_photon_flux(energy, tin, p):
    """Disk photon-flux density at unit XSPEC normalization."""
    log_shape, positive = _disk_log_shape(energy, tin, p)
    flux = 2.78e-3 * (STANDARD_RADIAL_EXPONENT / p) * tin**2 * jnp.exp(log_shape)
    return jnp.where(positive, flux, 0.0)


def disk_band_photon_flux(tin, p, e_min, e_max):
    """Disk photon flux at unit XSPEC normalization over ``[e_min, e_max]``."""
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
    default), touches ``statistic``, evaluates the contributions to every observation for
    the PPC overlays, and serialises to a chain. Returns the chain so callers can inspect
    its columns.
    """
    result.flux(e_min, e_max, u.photon / u.cm**2 / u.s, register=True, model=model)
    result.flux(e_min, e_max, register=True, model=model)
    result.luminosity(e_min, e_max, redshift=redshift, register=True, model=model)
    result.statistic.total()
    [result.expected.of(obs) for obs in result.observations.values()]
    return result.to_chain("test")


# --- Curated multi-mission test data (HEACIT) --------------------------------

_TESTS_DIR = Path(__file__).parent.resolve()
data_directory = _TESTS_DIR / "data"

with open(_TESTS_DIR / "data_files.yml") as _fh:
    #: List of curated observations (name + ogip paths) used by test_curated_files.
    data_collection = yaml.safe_load(_fh)

with open(_TESTS_DIR / "data_hash.yml") as _fh:
    _data_hash = yaml.safe_load(_fh)


def download_curated_data():
    """Fetch the HEACIT curated multi-mission test files via pooch (idempotent)."""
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
