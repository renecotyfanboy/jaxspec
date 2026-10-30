# ruff: noqa: F403, F405
"""Deferred until after 0.5.0: live XSPEC comparisons split out of tests/test_apec.py.

Not collected (see ``collect_ignore`` in tests/conftest.py). The code below still
targets the 0.4 API and is ported with the XSPEC harness.
"""

from test_apec import *

# --- XSPEC comparison (requires a HEASOFT install with PyXSPEC) -----------------
# Run via `bash scripts/run_xspec_tests.sh`; skips cleanly without XSPEC.


@pytest.mark.xspec
@pytest.mark.parametrize("case, pset", as_pytest_params(APEC_CASES))
def test_apec_family_vs_xspec(case, pset):
    """Every APEC variant against its XSPEC counterpart, evaluated live."""
    pytest.importorskip("xspec")
    from xspec_utils import assert_close_to_xspec

    assert_close_to_xspec(case, pset)


@pytest.mark.xspec
@pytest.mark.slow
def test_against_xspec_bvapec():
    pytest.importorskip("xspec")
    from xspec import AllModels, Model, Xset

    Xset.chatter = 0
    Xset.abund = "angr"
    Xset.addModelString("APECROOT", "3.1.3")  # match the packaged table
    Xset.addModelString("APECTHERMAL", "yes")
    Xset.addModelString("APECBROADPSEUDO", "yes")

    AllModels.clear()
    AllModels.setEnergies("2.0 10.0 1000 lin")

    xspec_model = Model("bvapec")
    xspec_model.bvapec.kT = 6.0
    xspec_model.bvapec.O = 1.3
    xspec_model.bvapec.Si = 0.5
    xspec_model.bvapec.Fe = 0.7
    xspec_model.bvapec.Redshift = 0.05
    xspec_model.bvapec.Velocity = 200.0
    xspec_model.bvapec.norm = 1.0

    edges = np.linspace(2.0, 10.0, 1001)
    expected = np.array(xspec_model.values(0))  # per-bin integrated photon flux

    got = evaluate(
        APEC(broadening=True, abundances="free"),
        jnp.asarray(edges[:-1]),
        jnp.asarray(edges[1:]),
        kT=6.0,
        velocity=200.0,
        redshift=0.05,
        norm=1.0,
        Fe=0.7,
        O=1.3,
        Si=0.5,
    )

    mask = expected > expected.max() * 1e-4
    rel = np.abs(got[mask] - expected[mask]) / expected[mask]

    assert np.median(rel) < 5e-3
    assert np.percentile(rel, 99) < 3e-2
