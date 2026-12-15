"""Reading the curated multi-mission files (HEACIT), and the quick looks of responses and
groupings, on them and on the example observations."""

import matplotlib.pyplot as plt
import pytest

from helpers import curated_params, data_directory

from jaxspec.forward import Observation, load_response
from jaxspec.plot import plot_counts

# Reasons a curated file can't be exercised by a given operation (wrong headers,
# or the file is a pha2). Centralised here so each case surfaces as a real skip
# rather than a silent vacuous pass.
_PHA2_OR_BAD_HEADER = "unsupported curated file (pha2 or non-conforming header)"

# Calorimeters: thousands of channels, and a near-diagonal redistribution that the generic
# plots do not handle.
CALORIMETERS = ["XRISM/Resolve", "Hitomi/SXS"]


def response_of(observation):
    """The response of a curated observation, from its files: some name no ARF."""
    arf = observation.get("arf_path")
    return load_response(
        data_directory / observation["rmf_path"],
        data_directory / arf if arf is not None else None,
    )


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
    curated_params({"Chandra/LETGS"}, _PHA2_OR_BAD_HEADER),
)
@pytest.mark.slow
def test_plot_curated_data_files_grouping(observation, curated_data_dir):
    # Some headers name no response file; the plot only needs the channel energies.
    obs = Observation.from_file(
        data_directory / observation["pha_path"], response=response_of(observation)
    )

    if observation["name"] in CALORIMETERS:
        plot_counts(obs, step=True)
    else:
        obs.plot_grouping()


@pytest.mark.parametrize("observation", curated_params(set(), _PHA2_OR_BAD_HEADER))
@pytest.mark.slow
def test_plot_instruments_from_curated_data_files(observation, curated_data_dir):
    response = response_of(observation)

    if response.arf is not None:
        response.arf.plot()
    if observation["name"] not in CALORIMETERS:
        response.rmf.plot()


def test_plot_example_instruments(observations: list[Observation]):
    for observation in observations:
        arf, rmf = observation.response
        plt.figure(figsize=(10, 5))
        plt.subplot(121)
        rmf.plot()
        # The mean of the matrix over blocks: at most 512 of them on each axis.
        assert max(plt.gca().collections[0].get_coordinates().shape[:2]) <= 513
        plt.subplot(122)
        arf.plot()


def test_plot_example_observations(observations: list[Observation]):
    for observation in observations:
        observation.plot_grouping()
