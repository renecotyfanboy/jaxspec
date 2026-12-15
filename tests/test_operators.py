"""Operators on a grid: Gsmooth against wider lines, Vbroad and Zashift
against the exact results of a velocity and a redshift, and their gradients. Narrow lines
(APEC) are compared through a response, in test_forward.py: on bins finer than the grid in
ln E, a line narrower than a bin loses its place in it."""

import jax
import jax.numpy as jnp
import jax.scipy.special
import numpy as np
import pytest

from jaxspec.graph.node import Reprojection
from jaxspec.graph.param import Param, param
from jaxspec.graph.space import EnergyGrid, LogGrid, log_grid
from jaxspec.model.abc import AdditiveComponent
from jaxspec.model.additive import Gauss, Powerlaw
from jaxspec.model.operators import C_KMS, Gsmooth, Vbroad, Zashift


class LogGauss(AdditiveComponent):
    """A line Gaussian in ln E, of width ``width``: what velocities make of a line."""

    El: Param = param(6.4)
    width: Param = param(1e-3)
    norm: Param = param(1.0)

    def cumulative_continuum(self, energy, *, El, width, norm):
        return norm * jax.scipy.special.ndtr((jnp.log(energy) - jnp.log(El)) / width)


STEP = 2e-4  # 2 eV at 10 keV
FIRST = int(np.floor(np.log(0.5) / STEP))
IN_LOG = LogGrid(STEP, FIRST, int(np.ceil((np.log(20.0) - np.log(0.5)) / STEP)))
IN_EV = EnergyGrid.from_edges(np.linspace(0.5, 10.0, 4751))  # 2 eV bins


def on(grid, model, **params):
    return np.asarray(model.photon_flux(grid.e_low, grid.e_high, params=params))


def error(value, expected):
    """The largest difference relative to the flux of each bin, on the bins holding at
    least a millionth of the largest."""
    kept = expected > 1e-6 * np.max(expected)
    return float(np.max(np.abs(value / expected - 1)[kept]))


def test_a_smoothed_line_is_a_wider_line():
    grid = EnergyGrid.from_edges(np.linspace(5.0, 8.0, 601))  # 5 eV bins
    smoothed = on(grid, Gsmooth(margin=0.5, sigma=0.08) @ Gauss(El=6.4, sigma=0.05, norm=1.0))
    wider = on(grid, Gauss(El=6.4, sigma=np.hypot(0.05, 0.08), norm=1.0))

    # The flux of a bin is spread from its middle: the width of the bins adds.
    assert np.max(np.abs(smoothed - wider)) < 1e-3 * np.max(wider)
    np.testing.assert_allclose(smoothed.sum(), 1.0, rtol=1e-6)  # no flux is lost


def test_smoothing_without_width_leaves_the_flux_as_it_is():
    grid = EnergyGrid.from_edges(np.linspace(5.0, 8.0, 601))
    line = Gauss(El=6.4, sigma=0.05, norm=1.0)

    np.testing.assert_allclose(
        on(grid, Gsmooth(margin=0.5, sigma=0.0) @ line), on(grid, line), rtol=1e-12
    )


def test_a_power_law_stays_one_through_a_velocity_and_a_redshift():
    z, sigma, alpha = 0.05, 30000.0, 3.0  # a wide kernel, for its factor to show
    factor = (1 + z) ** -alpha * np.exp((1 - alpha) ** 2 * (sigma / C_KMS) ** 2 / 2)
    moved = Zashift(z=z) @ Vbroad(sigma=sigma, v_max=8 * sigma) @ Powerlaw(alpha=alpha, norm=1.0)

    assert error(on(IN_LOG, moved), on(IN_LOG, Powerlaw(alpha=alpha, norm=factor))) < 1e-7


def test_a_line_moves_and_widens():
    z, sigma = 0.05, 300.0
    line = Zashift(z=z) @ Vbroad(sigma=sigma) @ LogGauss(El=6.4, width=1e-2)
    exact = LogGauss(El=6.4 / (1 + z), width=np.hypot(1e-2, sigma / C_KMS), norm=1 / (1 + z))
    flux, expected = on(IN_LOG, line), on(IN_LOG, exact)

    assert np.max(np.abs(flux - expected)) < 1e-4 * np.max(expected)


def test_a_redshift_is_that_of_a_component():
    z = 0.05
    moved = Zashift(z=z) @ Powerlaw(alpha=3.0, norm=1.0)

    assert error(on(IN_LOG, moved), on(IN_LOG, Powerlaw(alpha=3.0, norm=1.0, redshift=z))) < 1e-7


def test_without_move_nothing_changes():
    still = Zashift(z=0.0) @ Vbroad(sigma=0.0) @ Powerlaw(alpha=3.0, norm=1.0)
    alone = Powerlaw(alpha=3.0, norm=1.0)

    assert error(on(IN_LOG, still), on(IN_LOG, alone)) < 1e-11  # the rounding of the FFT
    # On bins uniform in energy, the reprojection back takes the flux as even in each bin
    # in ln E: first order in the width of the bins.
    assert error(on(IN_EV, still), on(IN_EV, alone)) < 1e-4


def test_grids_in_ln_e_of_one_step_share_their_edges():
    wider = log_grid(IN_LOG, -0.01, 0.01)
    reprojection = Reprojection(wider, IN_LOG)

    assert wider.step == IN_LOG.step and wider.first < IN_LOG.first
    np.testing.assert_allclose(reprojection.shares, 1.0, rtol=1e-9)  # it only picks bins
    assert len(reprojection.shares) == len(IN_LOG)


def test_the_kernel_is_cut_beyond_its_reach():
    # Velocities beyond v_max are lost: keep v_max above five times sigma.
    lost = Vbroad(sigma=1000.0, v_max=3000.0) @ LogGauss(El=6.4, width=1e-3)
    kept = Vbroad(sigma=1000.0, v_max=5000.0) @ LogGauss(El=6.4, width=1e-3)

    assert 1 - on(IN_LOG, lost).sum() > 1e-3
    assert abs(1 - on(IN_LOG, kept).sum()) < 1e-6


@pytest.mark.parametrize("name, value", [("zashift_1.z", 0.02), ("vbroad_1.sigma", 800.0)])
def test_the_gradients_are_those_of_finite_differences(name, value):
    model = (Zashift(z=0.0) @ Vbroad(sigma=500.0) @ LogGauss(El=6.4, width=2e-3)).named("line")
    weight = 0.5 * (IN_LOG.e_low + IN_LOG.e_high)  # a shift keeps the photons, not their energy

    def total(x):
        return jnp.sum(model.photon_flux(IN_LOG.e_low, IN_LOG.e_high, params={name: x}) * weight)

    # The total barely moves with sigma: a step of 1e-6 leaves the difference to rounding
    # (4e-5 on Linux); 1e-4 agrees to 5e-9.
    step = 1e-4 * value
    numerical = (total(value + step) - total(value - step)) / (2 * step)
    np.testing.assert_allclose(jax.grad(total)(value), numerical, rtol=1e-5)


def test_gsmooth_reads_a_window_of_bins_as_it_would_all_of_them():
    """Each bin reads the bins within the margin: the shares of every bin, where the
    Gaussian reaches."""
    import scipy.special

    from jaxspec.graph import EnergyGrid

    grid = EnergyGrid.from_edges(np.geomspace(1.0, 4.0, 301))
    flux = np.random.default_rng(0).uniform(1.0, 2.0, len(grid))
    middle = 0.5 * (grid.e_low + grid.e_high)
    width = 0.03 * (middle / 6.0) ** 1.0
    edges = np.append(grid.e_low, grid.e_high[-1])
    every = np.diff(scipy.special.ndtr((edges[:, None] - middle) / width), axis=0) @ flux

    smoothed = Gsmooth(sigma=0.03, index=1.0, margin=0.3).transform(
        flux, grid, sigma=0.03, index=1.0
    )
    np.testing.assert_allclose(smoothed, every, rtol=1e-6)
