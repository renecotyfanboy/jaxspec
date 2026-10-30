import subprocess
import sys

import pytest


def test_debug_info_script_runs():
    """`jaxspec-debug-info` is the command users run when their install is broken.

    It must therefore depend on nothing beyond the standard library and the packages it
    reports on. Run it out-of-process so an already-imported module cannot mask a
    missing dependency.
    """
    result = subprocess.run(
        [sys.executable, "-c", "from jaxspec.scripts.debug import debug_info; debug_info()"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "jaxspec" in result.stdout
    assert "not installed" not in result.stdout.split("JAX")[0].split("Packages")[1]


def test_data_path_finder_resolves_siblings_when_not_required():
    """`require_*=False` must still *look* for the file, only not raise on a miss.

    `Observation.from_file` passes False when given a response, and still needs the
    background file sitting next to the PHA.
    """
    import os

    from jaxspec.data.util import data_path_finder

    pha = "docs/examples/data/PN_spectrum_grp20.fits"
    if not os.path.exists(pha):
        pytest.skip("bundled example PHA not available")

    arf, rmf, bkg = data_path_finder(pha, require_arf=False, require_rmf=False, require_bkg=False)

    assert arf is not None and os.path.basename(arf) == "PN.arf"
    assert rmf is not None and os.path.basename(rmf) == "PN.rmf"
    assert bkg is not None and "background" in os.path.basename(bkg).lower()


def test_from_file_picks_up_the_background():
    import os

    from jaxspec.forward import Observation

    pha = "docs/examples/data/PN_spectrum_grp20.fits"
    if not os.path.exists(pha):
        pytest.skip("bundled example PHA not available")

    observation = Observation.from_file(pha)

    assert "background" in os.path.basename(observation.background_file).lower()


def test_quality_column_wins_over_a_stale_keyword():
    """The ULX-4 spectra flag their bad channels in the QUALITY column but keep a stale
    ``QUALITY = 0`` keyword: the column must win."""
    import numpy as np

    from astropy.io import fits

    from jaxspec.data.ogip import DataPHA
    from jaxspec.data.util import example_files
    from jaxspec.forward import Observation

    pha = example_files("NGC7793_ULX4_ALL")["MOS1"]["pha"]
    assert fits.getheader(pha, "SPECTRUM")["QUALITY"] == 0

    bad = np.r_[0:22, 1998:2400]  # below 0.11 keV and above 9.99 keV
    np.testing.assert_array_equal(np.flatnonzero(DataPHA.from_file(pha).quality), bad)

    obs = Observation.from_file(pha, band=(0.3, 10.0))
    assert not obs.grouping.toarray()[:, bad].any()
    # The last group was channel 1998 alone, [9.99, 9.995] keV.
    assert obs.groups.e_max[-1] == pytest.approx(9.99)


def test_a_response_without_arf():
    """``(grid, rmf)`` is the response without ARF (e.g. a particle background)."""
    import numpy as np

    from jaxspec.data.util import example_files
    from jaxspec.forward import Model, Observation, load_example_observations, load_response
    from jaxspec.model.additive import Powerlaw

    files = example_files("NGC7793_ULX4_PN")["PN"]
    response = load_response(files["rmf"])
    grid, rmf = response.grid, response.rmf
    read = Observation.from_file(files["pha"], response=(grid, rmf), band=(0.5, 8.0), name="read")
    mock = Observation.mock((grid, rmf), 1e4, band=(0.5, 8.0), name="mock")
    reference = load_example_observations("NGC7793_ULX4_PN")["PN"]

    np.testing.assert_array_equal(read.grouped_counts, reference.grouped_counts)
    model = Model()
    for obs in (read, mock):
        assert obs.response.grid is grid and obs.response.arf is None
        assert obs.response.rmf is rmf
        model.add(obs, Powerlaw().named(f"src_{obs.name}"))

    counts = model.forward()
    for obs in (read, mock):
        assert counts[obs.name].shape == obs.grouped_counts.shape
        assert np.all(np.isfinite(counts[obs.name])) and np.all(counts[obs.name] > 0)
