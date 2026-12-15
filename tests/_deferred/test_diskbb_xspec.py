# ruff: noqa: F403, F405
"""Deferred until after 0.5.0: live XSPEC comparisons split out of tests/test_diskbb.py.

Not collected (see ``collect_ignore`` in tests/conftest.py). The code below still
targets the 0.4 API and is ported with the XSPEC harness.
"""

from test_diskbb import *

# --- XSPEC comparison (requires a HEASOFT install with PyXSPEC) -----------------
# Run via `bash scripts/run_xspec_tests.sh`; skips cleanly without XSPEC.
#
# The harness maps XSPEC's norm through its own calcFlux over the band, comparing
# the spectral shape and jaxspec's band-flux contract independently.


@pytest.mark.xspec
@pytest.mark.parametrize("case, pset", as_pytest_params(DISK_CASES))
def test_disk_models_vs_xspec(case, pset):
    pytest.importorskip("xspec")
    from xspec_utils import assert_close_to_xspec

    assert_close_to_xspec(case, pset)


@pytest.mark.xspec
@pytest.mark.parametrize("case, pset", as_pytest_params(DISK_CASES))
def test_published_norm_xspec_recovers_the_xspec_normalization(case, pset):
    """The harness sets ``norm`` to the band photon flux XSPEC reports for ``pset``,
    so the published normalization must return the value XSPEC was given.

    The tolerance covers XSPEC's diskbb approximation, ~0.36% off the exact integral.
    """
    pytest.importorskip("xspec")

    model = case.jaxspec_factory()
    params = case.jaxspec_params(pset)
    component = next(iter(params)).split(".")[0]
    for path, value in params.items():
        getattr(model, path.split(".", 1)[1]).set_value(jnp.asarray(value))

    published = float(model.derived_quantities()["norm_xspec"])
    expected = pset[f"{case.xspec_expression}.norm"]

    assert np.isclose(published, expected, rtol=5e-3 if component == "diskbb_1" else 2e-2)
