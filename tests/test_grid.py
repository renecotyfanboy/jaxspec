"""Energy grids and channels: validation, host-side bounds, redistribution."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxspec.forward.grid import Channels, EnergyGrid, redistribute
from jaxspec.model.node import MODEL


@pytest.mark.parametrize(
    "edges, message",
    [
        (np.ones((2, 3)), "must be 1-D"),
        (np.array([1.0]), "at least 2 points"),
        (np.array([1.0, 3.0, 2.0]), "strictly increasing"),
        (np.array([-1.0, 1.0]), "strictly positive"),
    ],
)
def test_from_edges_rejects_bad_grids(edges, message):
    with pytest.raises(ValueError, match=message):
        EnergyGrid.from_edges(edges)


def test_bins_keep_host_arrays_and_contiguity():
    grid = EnergyGrid.from_edges(np.geomspace(0.3, 10.0, 11))
    bins = grid.bins()

    assert grid.contiguous and bins.contiguous
    assert bins.e_low is grid.e_low and isinstance(bins.e_low, np.ndarray)
    assert not EnergyGrid(np.array([1.0, 3.0]), np.array([2.0, 4.0])).contiguous


def test_grid_space_rules():
    grid = EnergyGrid.from_edges(np.linspace(1.0, 2.0, 5))
    other = EnergyGrid.from_edges(np.linspace(1.0, 2.0, 5))

    assert grid.output_space(MODEL) is grid
    assert grid.output_space(other) is grid
    assert grid.same_bins(other) and not grid.same_bins(EnergyGrid.from_edges([1.0, 2.0]))
    with pytest.raises(TypeError):
        grid.output_space(Channels(np.arange(2), np.zeros(2), np.ones(2)))


def test_redistribute_preserves_the_integral():
    edges = np.linspace(0.5, 10.0, 201)
    source = EnergyGrid.from_edges(edges)
    target = EnergyGrid.from_edges(edges[10:190:5])  # coarser bins on source edges
    flux = jnp.asarray(np.random.default_rng(0).uniform(size=200))

    moved = target.redistribute(flux, source)

    np.testing.assert_allclose(
        np.asarray(moved), np.asarray(flux[10:185]).reshape(-1, 5).sum(axis=1), rtol=1e-10
    )
    np.testing.assert_array_equal(
        np.asarray(moved),
        np.asarray(redistribute(flux, source.e_low, source.e_high, target.e_low, target.e_high)),
    )


def test_redistribute_leaves_the_gaps_of_the_source_empty():
    source = EnergyGrid(np.r_[1.0, 1.5, 3.0, 3.5], np.r_[1.5, 2.0, 3.5, 4.0])
    target = EnergyGrid.from_edges(np.arange(1.0, 4.01, 0.5))

    moved = target.redistribute(jnp.ones(4), source)
    gradient = jax.grad(lambda flux: target.redistribute(flux, source).sum())(jnp.ones(4))

    np.testing.assert_allclose(np.asarray(moved), [1, 1, 0, 0, 1, 1], atol=1e-15)
    np.testing.assert_array_equal(np.asarray(gradient), np.ones(4))


def test_channels_compare_by_content():
    a = Channels(np.arange(3), np.array([0.1, 0.2, 0.3]), np.array([0.2, 0.3, 0.4]))
    b = Channels(np.arange(3), np.array([0.1, 0.2, 0.3]), np.array([0.2, 0.3, 0.4]))

    assert a == b and a is not b
    assert a != Channels(np.arange(3), a.e_min, a.e_max + 1)
