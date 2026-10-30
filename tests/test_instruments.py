import shutil

import matplotlib.pyplot as plt
import pytest

from astropy.io import fits
from helpers import curated_params, data_directory

from jaxspec.forward import Observation, load_response
from jaxspec.plot import plot_counts

# Reasons a curated file can't be exercised by a given operation (wrong headers,
# or the file is a pha2). Centralised here so each case surfaces as a real skip
# rather than a silent vacuous pass.
_PHA2_OR_BAD_HEADER = "unsupported curated file (pha2 or non-conforming header)"


def test_loading_non_existent_files():
    path = "this/path/does/not/exist"

    with pytest.raises(FileNotFoundError):
        load_response(path)

    with pytest.raises(FileNotFoundError):
        Observation.from_file(path)


@pytest.mark.parametrize(
    "observation",
    curated_params({"XMM-Newton/RGS", "XRISM/Resolve", "Chandra/LETGS"}, _PHA2_OR_BAD_HEADER),
)
@pytest.mark.slow
def test_loading_curated_data_files_from_pha(observation, curated_data_dir):
    Observation.from_file(data_directory / observation["pha_path"])


@pytest.mark.parametrize(
    "observation",
    curated_params({"Chandra/LETGS", "IXPE/GPD"}, _PHA2_OR_BAD_HEADER),
)
@pytest.mark.slow
def test_plot_curated_data_files_grouping(observation, curated_data_dir):
    # Some headers name no response file; the plot only needs the channel energies.
    arf = observation.get("arf_path")
    response = load_response(
        data_directory / observation["rmf_path"],
        data_directory / arf if arf is not None else None,
    )
    obs = Observation.from_file(data_directory / observation["pha_path"], response=response)

    if observation["name"] in ["XRISM/Resolve", "Hitomi/SXS"]:
        plot_counts(obs, step=True)
    else:
        obs.plot_grouping()
    plt.suptitle(observation["name"])
    plt.show()


@pytest.mark.parametrize(
    "observation",
    curated_params({"Chandra/LETGS"}, _PHA2_OR_BAD_HEADER),
)
@pytest.mark.slow
def test_loading_curated_data_files_from_pha_with_explicit_files(observation, curated_data_dir):
    arf = observation.get("arf_path")
    response = load_response(
        data_directory / observation["rmf_path"],
        data_directory / arf if arf is not None else None,
    )
    Observation.from_file(data_directory / observation["pha_path"], response=response)


@pytest.mark.parametrize(
    "observation",
    curated_params({"Chandra/LETGS"}, _PHA2_OR_BAD_HEADER),
)
@pytest.mark.slow
def test_plot_instruments_from_curated_data_files(observation, curated_data_dir):
    title = observation["name"]

    if "arf_path" in observation:
        response = load_response(
            data_directory / observation["rmf_path"], data_directory / observation["arf_path"]
        )
        response.arf.plot()
        plt.suptitle(title + " (ARF included)")
        plt.show()
    else:
        response = load_response(data_directory / observation["rmf_path"])
    rmf = response.rmf

    # Resolve/SXS calorimeters have a near-diagonal redistribution that the
    # generic plot doesn't handle — skip that sub-step for them only.
    if observation["name"] not in ["XRISM/Resolve", "Hitomi/SXS"]:
        rmf.plot()
        plt.suptitle(observation["name"])
        plt.show()


@pytest.mark.slow
def test_plot_exemple_instruments(observations: list[Observation]):
    for observation in observations:
        arf, rmf = observation.response.arf, observation.response.rmf
        plt.figure(figsize=(10, 5))
        plt.subplot(121)
        rmf.plot()
        plt.subplot(122)
        arf.plot()
        plt.show()


@pytest.mark.slow
def test_plot_exemple_observations(observations: list[Observation]):
    for observation in observations:
        observation.plot_grouping()
        plt.show()


@pytest.mark.slow
@pytest.mark.parametrize("missing", ["GROUPING", "BACKSCAL", "AREASCAL"])
def test_loading_file_without_a_required_entry(missing, tmp_path, curated_data_dir):
    pn = data_directory / "XMM-Newton/EPIC-PN"
    file_path = tmp_path / f"no_{missing.lower()}.fits"
    shutil.copyfile(pn / "PN_spectrum_grp20.fits", file_path)
    for sibling in ("PN.arf", "PN.rmf", "PNbackground_spectrum.fits"):
        shutil.copyfile(pn / sibling, tmp_path / sibling)

    with fits.open(file_path) as hdul:
        if missing == "GROUPING":
            hdul[1].columns.del_col(missing)
        else:
            del hdul[1].header[missing]
        hdul.writeto(file_path, overwrite=True)

    with pytest.raises(ValueError):
        Observation.from_file(file_path)
