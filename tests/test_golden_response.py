"""Parity of the response and observation nodes with the 0.4 ``ObsConfiguration``."""

from pathlib import Path

import numpy as np
import pytest
import scipy.sparse

from jaxspec.forward import Observation, load_example_observations

REFERENCE = np.load(Path(__file__).parent / "golden" / "golden.npz")


@pytest.fixture(scope="module")
def observations():
    return load_example_observations("NGC7793_ULX4_ALL")


@pytest.mark.parametrize("name", ["PN", "MOS1", "MOS2"])
def test_response_matches_0_4(observations, name):
    obs = observations[name]
    grid, arf, rmf = obs.response.grid, obs.response.arf, obs.response.rmf
    ref = {
        k.split("/")[-1]: REFERENCE[k]
        for k in REFERENCE.files
        if k.startswith(f"responses/{name}/")
    }

    # The 0.4 transfer matrix, from the node matrices in the same order: G @ ((R * A) * t).
    area_weighted = rmf.operator().astype(np.float64) @ scipy.sparse.diags_array(arf.area)
    transfer = (obs.grouping.operator() @ (area_weighted * obs.exposure_time)).toarray()

    assert transfer.shape == tuple(ref["shape"])
    for i in range(2):
        np.testing.assert_allclose(transfer @ ref[f"probe_{i}"], ref[f"tm_probe_{i}"], rtol=1e-12)
    np.testing.assert_array_equal(np.stack([grid.e_low, grid.e_high]), ref["in_energies"])
    np.testing.assert_array_equal(
        np.stack([obs.groups.e_min, obs.groups.e_max]), ref["out_energies"]
    )
    np.testing.assert_array_equal(obs.in_energies, ref["in_energies"])
    np.testing.assert_array_equal(obs.out_energies, ref["out_energies"])
    np.testing.assert_array_equal(obs.grouped_counts, ref["folded_counts"])
    assert obs.exposure_time == float(ref["exposure"])
    assert scipy.sparse.issparse(obs.grouping.operator())


def test_in_energies_need_a_response(observations):
    obs = observations["PN"]
    bare = Observation(obs.counts, obs.channels, exposure=1.0, name="bare")

    assert bare.out_energies.shape == (2, len(obs.channels))
    with pytest.raises(ValueError, match="bare has no response"):
        bare.in_energies
