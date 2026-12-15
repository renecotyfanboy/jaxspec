# ruff: noqa: F403, F405
"""Deferred until after 0.5.0: live XSPEC comparisons split out of tests/test_tabulated.py.

Not collected (see ``collect_ignore`` in tests/conftest.py). The code below still
targets the 0.4 API and is ported with the XSPEC harness.
"""

from test_tabulated import *

# --- Live XSPEC comparisons (run via `bash scripts/run_xspec_tests.sh`) -------------


def _xspec_table_flux(expression, values, e_min, e_max, n_bins):
    import xspec

    xspec.AllModels.clear()
    xspec.AllModels.setEnergies(f"{e_min} {e_max} {n_bins} log")
    model = xspec.Model(expression)
    model.setPars(*values)
    return np.asarray(model.values(0), dtype=np.float64)


@pytest.mark.xspec
def test_atable_vs_live_xspec(tmp_path):
    pytest.importorskip("xspec")
    edges = np.geomspace(0.1, 30.0, 201)
    grid_a, grid_b = [1.0, 1.5, 2.0], [1.0, 10.0, 100.0]
    spectra = [np.diff(edges) * edges[:-1] ** (-a) * np.log10(b) for a in grid_a for b in grid_b]
    path = write_table(
        tmp_path / "cmp_atable.fits",
        param_specs=[
            {"name": "alpha", "method": 0, "values": grid_a, "initial": 1.0},
            {"name": "xi", "method": 1, "values": grid_b, "initial": 10.0},
        ],
        energ_lo=edges[:-1],
        energ_hi=edges[1:],
        spectra=spectra,
        redshift=True,
    )
    e_low = jnp.asarray(np.geomspace(0.5, 9.0, 121)[:-1])
    e_high = jnp.asarray(np.geomspace(0.5, 9.0, 121)[1:])
    for alpha, xi, z in [(1.3, 4.0, 0.0), (1.9, 55.0, 0.12)]:
        reference = _xspec_table_flux(f"atable{{{path}}}", [alpha, xi, z, 1.0], 0.5, 9.0, 120)
        flux = np.asarray(
            ATable(path).photon_flux(
                e_low,
                e_high,
                params={
                    "atable_1.alpha": alpha,
                    "atable_1.xi": xi,
                    "atable_1.z": z,
                    "atable_1.norm": 1.0,
                },
            )
        )
        mask = reference > reference.max() * 1e-6
        assert np.median(np.abs(flux[mask] / reference[mask] - 1)) < 1e-4


@pytest.mark.xspec
def test_mtable_vs_live_xspec(tmp_path):
    pytest.importorskip("xspec")
    edges = np.geomspace(0.1, 30.0, 201)
    factors = [np.exp(-t / edges[:-1]) for t in (0.1, 1.0, 5.0)]
    path = write_table(
        tmp_path / "cmp_mtable.fits",
        param_specs=[{"name": "tau", "method": 0, "values": [0.1, 1.0, 5.0], "initial": 1.0}],
        energ_lo=edges[:-1],
        energ_hi=edges[1:],
        spectra=factors,
        additive=False,
    )
    # Probe the factor with a flat frozen powerlaw, like tests/xspec_utils.py does.
    reference = _xspec_table_flux(f"mtable{{{path}}}*powerlaw", [0.7, 0.0, 1.0], 0.5, 9.0, 120)
    e_low = jnp.asarray(np.geomspace(0.5, 9.0, 121)[:-1])
    e_high = jnp.asarray(np.geomspace(0.5, 9.0, 121)[1:])
    from jaxspec.model.additive import Powerlaw

    flux = np.asarray(
        (MTable(path) * Powerlaw()).photon_flux(
            e_low,
            e_high,
            params={"mtable_1.tau": 0.7, "powerlaw_1.alpha": 0.0, "powerlaw_1.norm": 1.0},
        )
    )
    mask = reference > reference.max() * 1e-6
    assert np.median(np.abs(flux[mask] / reference[mask] - 1)) < 1e-3


@pytest.mark.xspec
def test_etable_vs_live_xspec(tmp_path):
    pytest.importorskip("xspec")
    edges = np.geomspace(0.1, 30.0, 201)
    depths = [t / edges[:-1] for t in (0.1, 1.0, 5.0)]
    path = write_table(
        tmp_path / "cmp_etable.fits",
        param_specs=[{"name": "tau", "method": 0, "values": [0.1, 1.0, 5.0], "initial": 1.0}],
        energ_lo=edges[:-1],
        energ_hi=edges[1:],
        spectra=depths,
        additive=False,
    )
    reference = _xspec_table_flux(f"etable{{{path}}}*powerlaw", [0.7, 0.0, 1.0], 0.5, 9.0, 120)
    e_low = jnp.asarray(np.geomspace(0.5, 9.0, 121)[:-1])
    e_high = jnp.asarray(np.geomspace(0.5, 9.0, 121)[1:])
    from jaxspec.model.additive import Powerlaw

    flux = np.asarray(
        (ETable(path) * Powerlaw()).photon_flux(
            e_low,
            e_high,
            params={"etable_1.tau": 0.7, "powerlaw_1.alpha": 0.0, "powerlaw_1.norm": 1.0},
        )
    )
    mask = reference > reference.max() * 1e-6
    assert np.median(np.abs(flux[mask] / reference[mask] - 1)) < 1e-3


@pytest.mark.xspec
def test_redshift_escale_composition_vs_live_xspec(tmp_path):
    pytest.importorskip("xspec")
    edges = np.geomspace(0.1, 30.0, 201)
    path = write_table(
        tmp_path / "cmp_zesc.fits",
        param_specs=[{"name": "slope", "method": 0, "values": [1.0, 3.0], "initial": 2.0}],
        energ_lo=edges[:-1],
        energ_hi=edges[1:],
        spectra=[np.diff(edges) * edges[:-1] ** -s for s in (1.0, 3.0)],
        redshift=True,
        escale=True,
    )
    # Parameter order in the file: slope, Escale, z, norm.
    reference = _xspec_table_flux(f"atable{{{path}}}", [1.8, 2.0, 0.5, 1.0], 0.5, 9.0, 120)
    e_low = jnp.asarray(np.geomspace(0.5, 9.0, 121)[:-1])
    e_high = jnp.asarray(np.geomspace(0.5, 9.0, 121)[1:])
    flux = np.asarray(
        ATable(path).photon_flux(
            e_low,
            e_high,
            params={
                "atable_1.slope": 1.8,
                "atable_1.escale": 2.0,
                "atable_1.z": 0.5,
                "atable_1.norm": 1.0,
            },
        )
    )
    mask = reference > reference.max() * 1e-6
    assert np.median(np.abs(flux[mask] / reference[mask] - 1)) < 1e-4


@pytest.mark.xspec
@pytest.mark.skipif(not os.path.exists(REFLIONX), reason="local HEASOFT reflionx.mod not found")
def test_reflionx_vs_live_xspec():
    pytest.importorskip("xspec")
    e_low = jnp.asarray(np.geomspace(1.0, 9.0, 121)[:-1])
    e_high = jnp.asarray(np.geomspace(1.0, 9.0, 121)[1:])
    for fe, gamma, xi in [(1.0, 2.0, 300.0), (2.5, 1.7, 40.0)]:
        reference = _xspec_table_flux(
            f"atable{{{REFLIONX}}}", [fe, gamma, xi, 0.0, 1.0], 1.0, 9.0, 120
        )
        flux = np.asarray(
            ATable(REFLIONX).photon_flux(
                e_low,
                e_high,
                params={
                    "atable_1.Fe_solar": fe,
                    "atable_1.Gamma": gamma,
                    "atable_1.Xi": xi,
                    "atable_1.z": 0.0,
                    "atable_1.norm": 1.0,
                },
            )
        )
        mask = reference > reference.max() * 1e-6
        assert np.median(np.abs(flux[mask] / reference[mask] - 1)) < 1e-3
