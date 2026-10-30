"""Parity of every spectral model with the 0.4 reference numbers (``tests/golden``).

The references were captured on 0.4 by ``tests/golden/capture.py``: photon fluxes and
branch fluxes at the default parameters and three random draws. ``names.json`` maps
the renamed branches and parameters.
"""

import json

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from test_tabulated import write_table

from jaxspec.model import additive, multiplicative
from jaxspec.model.additive import APEC, Additiveconstant, Blackbodyrad, Gauss, Powerlaw
from jaxspec.model.multiplicative import Tbabs
from jaxspec.model.spectral import SpectralModel
from jaxspec.model.tabulated import ATable, ETable, MTable

GOLDEN = Path(__file__).parent / "golden"
REFERENCE = np.load(GOLDEN / "golden.npz")
NAMES = json.loads((GOLDEN / "names.json").read_text())
GRID = np.geomspace(0.3, 10.0, 401)
SEED = 20260925  # as in capture.py
APEC_VARIANTS = {
    f"{'b' if broadening else ''}{prefix}apec": dict(broadening=broadening, abundances=abundances)
    for broadening in (False, True)
    for abundances, prefix in [("fixed", ""), ("free", "v"), ("all", "vv")]
}
# Intentional divergences from 0.4 by more than a tolerance: no longer compared with it, each is
# tested against an independent reference in test_models.py instead.
REPLACED = {
    # 0.4 used exp(-D (E(1+z)/Ec)^3) above Ec; now xszedg.f, exp(-D x^-3) for x = E(1+z)/Ec >= 1.
    "Zedge*Additiveconstant": "test_zedge_follows_xspec",
    # 0.4 integrated the line with a two-point trapezoid; now its exact primitive (arctan, cdf).
    "Lorentz": "test_lines_are_integrated_exactly_in_each_bin",
    "Zgauss": "test_lines_are_integrated_exactly_in_each_bin",
    # 0.4 interpolated the table linearly in T and g (XSPEC: in log T and log g), and gave NaN
    # above the energies of the table (XSPEC: zero).
    "NSatmos": "test_nsatmos_follows_xspec",
}


def _write_tables(directory: Path) -> dict[str, Path]:
    """The three tables of capture.py, rewritten identically from the same seed."""
    rng = np.random.default_rng(SEED)
    edges = np.geomspace(0.2, 12.0, 121)
    specs = [
        {"name": "logxi", "method": 1, "values": [1.0, 10.0, 100.0], "initial": 10.0},
        {"name": "gamma", "method": 0, "values": [1.5, 2.0, 2.5, 3.0], "initial": 2.0},
    ]
    shape = (3 * 4, len(edges) - 1)
    paths = {}
    for kind, is_additive, spectra in [
        ("atable", True, rng.uniform(0.1, 1.0, shape) * np.diff(edges)),
        ("mtable", False, rng.uniform(0.2, 1.0, shape)),
        ("etable", False, rng.uniform(0.0, 2.0, shape)),
    ]:
        paths[kind] = directory / f"{kind}.fits"
        write_table(
            paths[kind],
            param_specs=specs,
            energ_lo=edges[:-1],
            energ_hi=edges[1:],
            spectra=spectra,
            additive=is_additive,
            redshift=True,
        )
    return paths


def _composites():
    p, t, sub = Powerlaw(), Tbabs(), Tbabs() * Powerlaw()
    return {
        "tbabs*(powerlaw+blackbodyrad)": Tbabs() * (Powerlaw() + Blackbodyrad()),
        "p+p": p + p,
        "t*powerlaw+t*gauss": t * Powerlaw() + t * Gauss(),
        "sub+sub": sub + sub,
    }


def build(name, tables=None):
    """The 0.5 model of a golden entry."""
    if name in additive.__all__:
        return SpectralModel.from_component(getattr(additive, name)())
    if name.endswith("*Additiveconstant") and name.split("*")[0] in multiplicative.__all__:
        return getattr(multiplicative, name.split("*")[0])() * Additiveconstant()
    if name in APEC_VARIANTS:
        return SpectralModel.from_component(APEC(**APEC_VARIANTS[name]))
    if name == "atable":
        return SpectralModel.from_component(ATable(tables["atable"]))
    if name == "mtable*Additiveconstant":
        return MTable(tables["mtable"]) * Additiveconstant()
    if name == "etable*Additiveconstant":
        return ETable(tables["etable"]) * Additiveconstant()
    return _composites()[name]


def _grid(name):
    """APEC was captured on the native PN grid, everything else on ``GRID``."""
    if name in APEC_VARIANTS:
        return tuple(jnp.asarray(x) for x in REFERENCE["responses/PN/in_energies"])
    return jnp.asarray(GRID[:-1]), jnp.asarray(GRID[1:])


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    return _write_tables(tmp_path_factory.mktemp("tables"))


MODELS = sorted(
    {k.split("/")[1] for k in REFERENCE.files if k.startswith("models/")} - set(REPLACED)
)


def _stored_under(prefix):
    """The reference arrays whose key starts with ``prefix``, keyed by the rest."""
    return {k.removeprefix(prefix): REFERENCE[k] for k in REFERENCE.files if k.startswith(prefix)}


def _entry(name, i):
    prefix = f"models/{name}/{i}/"
    rename = NAMES["params"].get(name, {})
    params = {rename.get(k, k): v for k, v in _stored_under(prefix + "params/").items()}
    return params, REFERENCE[prefix + "flux"], _stored_under(prefix + "branches/")


@pytest.mark.parametrize("draw", range(4))
@pytest.mark.parametrize("name", MODELS)
def test_photon_flux_matches_0_4(name, draw, tables):
    model = build(name, tables)  # conftest enables x64, as the capture did
    params, flux, old_branches = _entry(name, draw)
    e_low, e_high = _grid(name)

    got = model.photon_flux(e_low, e_high, params=params)
    branches = {}  # a branch per path, those of a component added twice summed
    for branch, value in model.photon_flux(e_low, e_high, params=params, components=True).items():
        branches[branch.split("#")[0]] = branches.get(branch.split("#")[0], 0) + value

    factor = 2.0 if name == "sub+sub" else 1.0  # 0.4 merged the two copies of ``sub``
    np.testing.assert_allclose(np.asarray(got), factor * flux, rtol=1e-12, atol=0)

    # A branch is named after its additive component, 0.4 named it after its factors too.
    mapping = NAMES["branches"].get(name, {b: [b] for b in old_branches})
    mapping = {new.split("*")[-1]: old for new, old in mapping.items()}
    assert set(branches) == set(mapping)
    for new, old in mapping.items():
        expected = sum(old_branches[b] for b in old)
        np.testing.assert_allclose(np.asarray(branches[new]), expected, rtol=1e-12, atol=0)
