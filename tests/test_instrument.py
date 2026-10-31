"""Instrument effects: nodes of the chain of an observation, correcting its effective area
(`AreaFactor`, `AreaTilt`) or its energy scale (`EnergyShift`)."""

import jax
import numpy as np
import numpyro.distributions as dist
import pytest

from conftest import source_model

from jaxspec.forward import AreaFactor, AreaTilt, EnergyShift, Model, fakeit
from jaxspec.forward.instrument import _moved
from jaxspec.graph import EnergyGrid, Node
from jaxspec.model import Powerlaw

SOURCE = {
    "src.tbabs_1.nh": 0.15,
    "src.powerlaw_1.alpha": 1.8,
    "src.powerlaw_1.norm": 3e-4,
    "src.blackbodyrad_1.kT": 0.7,
    "src.blackbodyrad_1.norm": 10.0,
}


def counts(obs, *effects, values=None):
    """The expected counts of ``obs``, with ``effects`` before its response."""
    model = Model().add(obs, source_model(), instrument=(*effects, *obs.response))
    return np.asarray(model.forward(dict(SOURCE, **(values or {})))[obs.name])


def finer(grid, k):
    """``grid`` with each bin cut into ``k`` equal parts."""
    edges = np.append(grid.e_low, grid.e_high[-1])
    parts = edges[:-1, None] + np.diff(edges)[:, None] * np.arange(k) / k
    return EnergyGrid.from_edges(np.append(parts.ravel(), edges[-1]))


def test_an_area_factor_multiplies_the_counts(observations):
    obs = observations[1]
    area = AreaFactor("MOS1_area", dist.Uniform(0.8, 1.2))

    assert Model().add(obs, Powerlaw(), instrument=(area, *obs.response)).parameters.keys() >= {
        "MOS1_area.factor"
    }
    np.testing.assert_allclose(
        counts(obs, area, values={"MOS1_area.factor": 1.1}), 1.1 * counts(obs), rtol=1e-12
    )


def test_a_tilt_multiplies_each_bin_by_its_energy_to_the_slope(observations):
    obs = observations[1]
    arf, rmf = obs.response
    middle = 0.5 * (arf.grid.e_low + arf.grid.e_high)
    model = source_model()
    params = {k.removeprefix("src."): v for k, v in SOURCE.items()}
    flux = np.asarray(model.photon_flux(arf.grid.e_low, arf.grid.e_high, params=params))
    rate = rmf.redistribution @ (arf.area * middle**0.1 * flux)
    expected = obs.grouping.sparse @ (obs.exposure_time * obs.areascal * rate)

    tilted = counts(obs, AreaTilt("MOS_tilt", 0.1))
    np.testing.assert_allclose(tilted, expected, rtol=1e-12)


def test_a_tilt_shared_by_two_cameras_is_one_parameter(observations):
    tilt = AreaTilt("MOS_tilt", dist.Uniform(-0.2, 0.2))
    model, src = Model(), source_model()
    for obs in observations[1:]:
        model.add(obs, src, instrument=(tilt, *obs.response))

    assert [name for name in model.parameters if "tilt" in name] == ["MOS_tilt.slope"]


def test_a_shift_of_nothing_changes_nothing(observations):
    obs = observations[1]
    np.testing.assert_allclose(counts(obs, EnergyShift("MOS1_shift", 0.0)), counts(obs), rtol=1e-12)


def test_a_shift_by_whole_bins_moves_the_flux_bins_away():
    grid = EnergyGrid.from_edges(np.linspace(1.0, 2.0, 101))
    flux = np.random.default_rng(0).random(100)
    moved = np.asarray(_moved(flux, grid, 3 * 0.01))  # three bins

    # Bin i receives what was three bins above; nothing comes from beyond the grid.
    np.testing.assert_allclose(moved[:-3], flux[3:], rtol=1e-10)
    np.testing.assert_allclose(moved[-3:], 0.0, atol=1e-12)


def test_a_fine_grid_moves_sharp_features_finely(observations):
    """With the source on a grid ten times finer than the response, a shift by a fraction
    of a bin gives the model integrated on the shifted bins, absorption edges included."""
    obs, offset = observations[1], -0.0123
    arf, rmf = obs.response
    fine = Node(name="fine", space=finer(arf.grid, 10))
    shifted = counts(obs, EnergyShift("MOS1_shift", offset), fine)

    exact_grid = finer(arf.grid, 200)
    params = {k.removeprefix("src."): v for k, v in SOURCE.items()}
    flux = source_model().photon_flux(
        exact_grid.e_low + offset, exact_grid.e_high + offset, params=params
    )
    flux = np.asarray(flux).reshape(len(arf.grid), 200).sum(axis=1)
    rate = rmf.redistribution @ (arf.area * flux)
    exact = obs.grouping.sparse @ (obs.exposure_time * obs.areascal * rate)
    np.testing.assert_allclose(shifted, exact, rtol=2e-3)


def test_the_shift_has_a_gradient(observations):
    obs = observations[1]
    model = Model().add(
        obs, source_model(), instrument=(EnergyShift("MOS1_shift", 0.0), *obs.response)
    )
    weights = np.linspace(1.0, 2.0, len(obs.groups))

    def total(offset):
        values = dict(SOURCE, **{"MOS1_shift.offset": offset})
        return (weights * model.forward(values, model.arrays)[obs.name]).sum()

    # Linear between the offsets where a shifted edge crosses an edge of the grid, such as
    # whole bins: away from them.
    numerical = (total(0.012301) - total(0.012299)) / 2e-6
    np.testing.assert_allclose(jax.grad(total)(0.0123), numerical, rtol=1e-5)


def test_shifts_of_a_batch_keep_its_axis(observations):
    obs = observations[1]
    model = Model().add(
        obs, source_model(), instrument=(EnergyShift("MOS1_shift", 0.0), *obs.response)
    )
    values = dict(SOURCE, **{"MOS1_shift.offset": np.array([0.0, 0.02])})
    batch = fakeit(model, values, apply_stat=False)[obs.name]

    assert batch.shape == (2, len(obs.groups))
    np.testing.assert_allclose(batch[0], counts(obs), rtol=1e-12)
    assert not np.allclose(batch[1], batch[0])


def test_effects_and_components_do_not_mix(observations):
    obs = observations[1]
    with pytest.raises(TypeError):
        EnergyShift("MOS1_shift", 0.01) * Powerlaw()
    with pytest.raises(TypeError, match="not a node of the graph"):
        Model().add(obs, source_model(), instrument=(Powerlaw(), *obs.response))
