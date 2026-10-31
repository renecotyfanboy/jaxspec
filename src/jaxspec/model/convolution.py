"""Convolution components: operators on the flux of what they multiply.

`Gsmooth` smooths by a Gaussian in energy, on the grid it is asked for, prolonged on both
sides. `Vbroad` and `Zashift` move photons by a factor on their energy, a velocity or a
redshift: in ln E, a convolution by a kernel that does not depend on the energy, which
they compute by FFT on a grid uniform in ln E.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.special
import jax.scipy.stats
import numpy as np

from ..graph.param import Param, param
from ..graph.space import EnergyGrid, LogGrid, log_grid
from .abc import ConvolutionComponent

__all__ = ["Gsmooth", "Vbroad", "Zashift"]

#: The speed of light, in km/s.
C_KMS = 299792.458


def extended(grid: EnergyGrid, margin: float) -> EnergyGrid:
    """`grid` prolonged by `margin` keV on both sides, with bins as wide as its end bins,
    above 1 eV."""
    if not grid.contiguous:
        raise ValueError("Only a contiguous grid can be prolonged.")
    first, last = grid.e_high[0] - grid.e_low[0], grid.e_high[-1] - grid.e_low[-1]
    above = int(np.floor((grid.e_low[0] - 1e-3) / first))  # bins that fit above 1 eV
    n_low = max(0, min(int(np.ceil(margin / first)), above))
    n_high = int(np.ceil(margin / last))
    edges = np.concatenate(
        [
            grid.e_low[0] - first * np.arange(n_low, 0, -1),
            grid.e_low,
            grid.e_high[-1:],
            grid.e_high[-1] + last * np.arange(1, n_high + 1),
        ]
    )
    return EnergyGrid.from_edges(edges, name=f"+{margin:g} keV")


class Gsmooth(ConvolutionComponent):
    r"""Gaussian smoothing, as XSPEC's gsmooth: the flux of each bin is spread around its
    middle by a Gaussian of width $\sigma (E / 6\,\mathrm{keV})^{\mathrm{index}}$.

    The flux is computed `margin` keV beyond the grid on both sides, from where it can
    move into the grid. Spreading each bin from its middle widens a line by the square
    of the bin width over 12.

    !!! abstract "Parameters"
        * $\sigma$ (`sigma`) $\left[\mathrm{keV}\right]$ : Width at 6 keV
        * `index` $\left[\text{dimensionless}\right]$ : How the width changes with energy
    """

    sigma: Param = param(0.01)
    index: Param = param(0.0)
    margin: float = eqx.field(static=True, default=0.5, kw_only=True)

    def input_grid(self, grid):
        return extended(grid, self.margin)

    def convolve(self, flux, grid, *, sigma, index):
        middle = 0.5 * (grid.e_low + grid.e_high)
        width = jnp.clip(sigma * (middle / 6.0) ** index, min=1e-9)
        edges = np.append(grid.e_low, grid.e_high[-1])
        below = jax.scipy.special.ndtr((edges[:, None] - middle) / width)  # (edges, bins)
        return jnp.diff(below, axis=0) @ flux  # the share of each bin in each bin


def moved_shares(offset, mean, width):
    """The share of the flux of a bin that lands `offset` bins away, when it is spread
    evenly across the bin and moved by a Gaussian of mean `mean` and width `width` (in
    bins): E[Λ(X - offset)], Λ the unit triangle. It is positive and sums to one; without
    width, a shift shares the flux between the two nearest bins, as a linear
    interpolation."""
    d = -jnp.abs(mean - offset)  # Λ is even: on the far side nothing cancels
    s = jnp.maximum(width, 1e-12)

    def ramp(a):  # E[(a + s Z)+], Z a standard normal
        return s * jax.scipy.stats.norm.pdf(a / s) + a * jax.scipy.special.ndtr(a / s)

    return ramp(d + 1) - 2 * ramp(d) + ramp(d - 1)


class LogConvolution(ConvolutionComponent):
    """An operator moving each photon by a factor on its energy, the same at all energies
    (a velocity, a redshift): in ln E, a convolution by a kernel that does not depend on
    the energy.

    It takes its input on a grid uniform in ln E (`log_grid`): at the smallest step in
    ln E of the grid asked over `oversample`, or at its step when it is uniform in ln E
    already; wider by how far photons travel. There the convolution is one product per
    frequency of an FFT. The kernel moves photons by a Gaussian of the mean and width that
    `displacement` gives in ln E, never beyond `reach`.
    """

    oversample: int = eqx.field(static=True, default=1, kw_only=True)

    def reach(self) -> tuple[float, float]:
        """The lowest and highest moves of a photon in ln E."""
        raise NotImplementedError

    def displacement(self, **values):
        """The mean and width of the move of a photon in ln E."""
        raise NotImplementedError

    def input_grid(self, grid):
        return log_grid(grid, *self.reach(), oversample=self.oversample)

    def convolve(self, flux, grid: LogGrid, **values):
        mean, width = self.displacement(**values)
        low, high = self.reach()
        offsets = np.arange(np.floor(low / grid.step) - 1, np.ceil(high / grid.step) + 2)
        shares = moved_shares(offsets, mean / grid.step, width / grid.step)
        n = len(grid)  # the kernel wraps around, as the FFT sees it
        kernel = jnp.zeros(n).at[offsets.astype(int) % n].set(shares)
        return jnp.fft.irfft(jnp.fft.rfft(flux) * jnp.fft.rfft(kernel), n)


class Vbroad(LogConvolution):
    r"""Velocity broadening: each photon is moved in ln E by a velocity of Gaussian
    dispersion `sigma`, over c.

    Velocities beyond ±`v_max` are cut: keep `v_max` above five times the largest sigma,
    or the kernel loses flux.

    !!! abstract "Parameters"
        * $\sigma$ (`sigma`) $\left[\mathrm{km/s}\right]$ : Velocity dispersion
    """

    sigma: Param = param(100.0)
    v_max: float = eqx.field(static=True, default=5000.0, kw_only=True)

    def reach(self):
        return -self.v_max / C_KMS, self.v_max / C_KMS

    def displacement(self, *, sigma):
        return 0.0, sigma / C_KMS


class Zashift(LogConvolution):
    r"""A redshift, as XSPEC's zashift: the energy of each photon divided by 1 + z, the
    photons kept.

    z is between 1 / (1 + `z_max`) - 1 and `z_max`.

    !!! abstract "Parameters"
        * $z$ (`z`) $\left[\text{dimensionless}\right]$ : Redshift
    """

    z: Param = param(0.0)
    z_max: float = eqx.field(static=True, default=0.1, kw_only=True)

    def reach(self):
        return -np.log1p(self.z_max), np.log1p(self.z_max)

    def displacement(self, *, z):
        return -jnp.log1p(z), 0.0
