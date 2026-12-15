"""Energy grids and channels: validation, host-side bounds, grids in ln E, reprojections."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from helpers import through

from jaxspec.graph.node import Reprojection
from jaxspec.graph.space import Channels, EnergyGrid, LogGrid, log_grid, redistribute


@pytest.mark.parametrize(
    "edges, message",
    [
        (np.ones((2, 3)), "must be 1-D"),
        (np.array([1.0]), "at least 2 points"),
        (np.array([1.0, 3.0, 2.0]), "strictly increasing"),
        (np.array([-1.0, 1.0]), "strictly positive"),
        (np.array([1.0, np.inf]), "finite"),
        (np.array([1.0, np.nan, 2.0]), "finite"),
        (np.array(["1", "2"]), "real numbers"),
        (np.array([1.0 + 0j, 2.0]), "real numbers"),
    ],
)
def test_from_edges_rejects_bad_grids(edges, message):
    with pytest.raises(ValueError, match=message):
        EnergyGrid.from_edges(edges)


def test_integer_edges_are_floats():
    grid = EnergyGrid.from_edges(np.arange(1, 5))

    assert grid.e_low.dtype == np.float64 and list(grid.e_high) == [2.0, 3.0, 4.0]


def test_bins_must_survive_the_precision_of_jax():
    edges = [1.0, 1.0 + 1e-9, 2.0]  # distinct in double precision only
    EnergyGrid.from_edges(edges)  # the tests run in double precision
    with jax.enable_x64(False), pytest.raises(ValueError, match="float32"):
        EnergyGrid.from_edges(edges)


def test_bins_keep_host_arrays_and_contiguity():
    grid = EnergyGrid.from_edges(np.geomspace(0.3, 10.0, 11))
    bins = grid.bins()

    assert grid.contiguous and bins.contiguous
    assert bins.e_low is grid.e_low and isinstance(bins.e_low, np.ndarray)
    assert not EnergyGrid(np.array([1.0, 3.0]), np.array([2.0, 4.0])).contiguous


def test_grids_compare_by_identity_and_by_their_bins():
    grid = EnergyGrid.from_edges(np.linspace(1.0, 2.0, 5))
    other = EnergyGrid.from_edges(np.linspace(1.0, 2.0, 5))

    assert grid != other and len({grid, other}) == 2
    assert grid.same_bins(other) and not grid.same_bins(EnergyGrid.from_edges([1.0, 2.0]))


def test_a_grid_in_ln_e_keeps_its_step_and_reaches_what_moves_into_it():
    grid = EnergyGrid.from_edges(np.geomspace(1.0, 10.0, 101))
    wide = log_grid(grid, -0.01, 0.02, oversample=2)

    np.testing.assert_allclose(wide.step, np.log(10.0) / 100 / 2, rtol=1e-12)
    assert wide.e_low[0] <= grid.e_low[0] * np.exp(-0.02)
    assert wide.e_high[-1] >= grid.e_high[-1] * np.exp(0.01)
    np.testing.assert_allclose(np.diff(np.log(wide.e_low)), wide.step, rtol=1e-9)
    # On a grid in ln E, the step is kept.
    assert log_grid(LogGrid(1e-3, 0, 100), 0.0, 0.0).step == 1e-3


def test_a_reprojection_preserves_the_integral():
    edges = np.linspace(0.5, 10.0, 201)
    source = EnergyGrid.from_edges(edges)
    target = EnergyGrid.from_edges(edges[10:190:5])  # coarser bins on source edges
    flux = jnp.asarray(np.random.default_rng(0).uniform(size=200))

    moved = through(Reprojection(source, target), flux)

    np.testing.assert_allclose(
        np.asarray(moved), np.asarray(flux[10:185]).reshape(-1, 5).sum(axis=1), rtol=1e-10
    )
    np.testing.assert_allclose(
        np.asarray(moved),
        np.asarray(redistribute(flux, source.e_low, source.e_high, target.e_low, target.e_high)),
        rtol=1e-12,
    )


def test_a_reprojection_is_the_overlap_of_the_bins():
    """Each target bin, in any order and partly outside the source, receives the share of
    every source bin inside it: an independent overlap calculation."""
    rng = np.random.default_rng(1)
    source = EnergyGrid.from_edges(np.sort(rng.uniform(1.0, 10.0, 41)))
    low = rng.uniform(0.5, 10.5, 30)
    target = EnergyGrid(low, low + rng.uniform(0.0, 2.0, 30))
    flux = rng.uniform(size=40)

    overlap = np.clip(
        np.minimum(target.e_high[:, None], source.e_high)
        - np.maximum(target.e_low[:, None], source.e_low),
        0.0,
        None,
    )
    expected = overlap / (source.e_high - source.e_low) @ flux
    np.testing.assert_allclose(
        through(Reprojection(source, target), jnp.asarray(flux)), expected, rtol=1e-12
    )


def test_a_reprojection_leaves_the_gaps_of_the_source_empty():
    source = EnergyGrid(np.r_[1.0, 1.5, 3.0, 3.5], np.r_[1.5, 2.0, 3.5, 4.0])
    target = EnergyGrid.from_edges(np.arange(1.0, 4.01, 0.5))
    reprojection = Reprojection(source, target)

    moved = through(reprojection, jnp.ones(4))
    gradient = jax.grad(lambda flux: through(reprojection, flux).sum())(jnp.ones(4))

    np.testing.assert_allclose(np.asarray(moved), [1, 1, 0, 0, 1, 1], atol=1e-15)
    np.testing.assert_array_equal(np.asarray(gradient), np.ones(4))


def test_channels_compare_by_content():
    a = Channels(np.arange(3), np.array([0.1, 0.2, 0.3]), np.array([0.2, 0.3, 0.4]))
    b = Channels(np.arange(3), np.array([0.1, 0.2, 0.3]), np.array([0.2, 0.3, 0.4]))

    assert a == b and a is not b
    assert a != Channels(np.arange(3), a.e_min, a.e_max + 1)
