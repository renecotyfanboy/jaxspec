"""Operators, which transform the flux of the expression they are applied to.

`Gsmooth` smooths the flux with a Gaussian in energy. It works on the requested grid,
extended on both sides. `Vbroad` and `Zashift` multiply the energy of each photon by a
factor, which comes from a velocity or a redshift. In ln E, this is a convolution with a
kernel that does not depend on the energy. These two operators compute this convolution
with an FFT, on a grid that is uniform in ln E.
"""

from __future__ import annotations

import astropy.constants
import astropy.units as u
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.special
import jax.scipy.stats
import numpy as np

from ..graph.param import Param, param
from ..graph.space import LogGrid, extended, log_grid
from .abc import OperatorComponent

__all__ = ["Gsmooth", "Vbroad", "Zashift"]

#: The speed of light, in km/s.
C_KMS = astropy.constants.c.to_value(u.km / u.s)


class Gsmooth(OperatorComponent):
    r"""Gaussian smoothing, as the gsmooth model of XSPEC.

    The operator spreads the flux of each bin around the middle of this bin, with a Gaussian
    of width $\sigma (E / 6\,\mathrm{keV})^{\mathrm{index}}$.

    The flux is computed up to `margin` keV beyond the grid on both sides, because the
    smoothing can move this flux into the grid. Each bin receives the flux of the bins that
    are within `margin` of it. Use a `margin` of five times the largest width, for instance
    `Gsmooth(margin=0.05)` for widths up to 10 eV. The cost of an evaluation does not depend
    on the width: each bin reads all the bins within `margin` of it, which is 2001 bins for a
    `margin` of 0.5 keV on the 0.5 eV bins of Resolve. Since the flux of a bin is spread from
    the middle of this bin, the variance of a line increases by the square of the bin width
    divided by 12.

    !!! abstract "Parameters"
        * $\sigma$ (`sigma`) $\left[\mathrm{keV}\right]$ : Width at 6 keV
        * `index` $\left[\text{dimensionless}\right]$ : How the width changes with energy
    """

    sigma: Param = param(0.01)
    index: Param = param(0.0)
    margin: float = eqx.field(static=True, kw_only=True)

    def input_grid(self, grid):
        return extended(grid, self.margin)

    def transform(self, flux, grid, *, sigma, index):
        middle = 0.5 * (grid.e_low + grid.e_high)
        width = jnp.clip(sigma * (middle / 6.0) ** index, min=1e-9)
        # Each bin reads the bins whose middle is within `margin` of it, a static window
        # of them: (bins, window) shares, where every bin for every bin is (bins, bins).
        first = np.searchsorted(middle, grid.e_low - self.margin)
        stop = np.searchsorted(middle, grid.e_high + self.margin)
        read = first[:, None] + jnp.arange(int((stop - first).max()))  # (bins, window)
        inside = read < stop[:, None]
        read = jnp.minimum(read, len(grid) - 1)
        centre, spread = jnp.asarray(middle)[read], width[read]
        ndtr = jax.scipy.special.ndtr
        share = ndtr((grid.e_high[:, None] - centre) / spread) - ndtr(
            (grid.e_low[:, None] - centre) / spread
        )
        return jnp.sum(jnp.where(inside, share * flux[..., read], 0.0), axis=-1)


def moved_shares(offset, mean, width):
    """Return the share of the flux of a bin that lands `offset` bins away.

    The flux is spread evenly across the bin, and it is moved by a Gaussian of mean `mean` and
    width `width`, both in bins. The share is E[Λ(X - offset)], where X is this Gaussian move
    and Λ is the unit triangle. The shares are positive and sum to one. With a width of zero,
    a shift shares the flux between the two nearest bins, as a linear interpolation does.
    """
    d = -jnp.abs(mean - offset)  # Λ is even: on the far side nothing cancels
    s = jnp.maximum(width, 1e-12)

    def ramp(a):  # E[(a + s Z)+], Z a standard normal
        return s * jax.scipy.stats.norm.pdf(a / s) + a * jax.scipy.special.ndtr(a / s)

    return ramp(d + 1) - 2 * ramp(d) + ramp(d - 1)


class LogConvolution(OperatorComponent):
    """An operator that multiplies the energy of each photon by a factor.

    This factor does not depend on the energy of the photon: it comes from a velocity or a
    redshift. In ln E, the operator is therefore a convolution with a kernel that does not
    depend on the energy.

    The operator takes its input on a grid that is uniform in ln E (`log_grid`). The step of
    this grid is the smallest step in ln E of the requested grid, divided by `oversample`.
    When the requested grid is already uniform in ln E, the operator keeps the step of this
    grid. The input grid is wider than the requested grid, by the distance that the photons
    can travel. On the input grid, the convolution is one product per frequency of an FFT.
    The kernel moves the photons in ln E by a Gaussian. `displacement` gives the mean and the
    width of this Gaussian, and the kernel never moves a photon beyond `reach`.
    """

    oversample: int = eqx.field(static=True, default=1, kw_only=True)

    def reach(self) -> tuple[float, float]:
        """Return the lowest and the highest move of a photon in ln E."""
        raise NotImplementedError

    def displacement(self, **values):
        """Return the mean and the width of the move of a photon in ln E."""
        raise NotImplementedError

    def input_grid(self, grid):
        return log_grid(grid, *self.reach(), oversample=self.oversample)

    def transform(self, flux, grid: LogGrid, **values):
        mean, width = self.displacement(**values)
        low, high = self.reach()
        offsets = np.arange(np.floor(low / grid.step) - 1, np.ceil(high / grid.step) + 2)
        shares = moved_shares(offsets, mean / grid.step, width / grid.step)
        n = len(grid)  # the kernel wraps around, as the FFT sees it
        kernel = jnp.zeros(n).at[offsets.astype(int) % n].set(shares)
        return jnp.fft.irfft(jnp.fft.rfft(flux) * jnp.fft.rfft(kernel), n)


class Vbroad(LogConvolution):
    r"""Velocity broadening.

    The operator moves each photon in $\ln E$ by $v / c$, where the velocity $v$ follows a
    Gaussian of dispersion $\sigma$.

    The velocities beyond $\pm v_\max$ (`v_max`) are cut. Keep $v_\max$ above five times the
    largest $\sigma$, otherwise the kernel loses flux.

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
    r"""A redshift, as the zashift model of XSPEC.

    The operator divides the energy of each photon by $1 + z$. It also divides the flux by
    $1 + z$, because the photons emitted during one second at the source are received over
    $1 + z$ seconds. `Zashift` gives for a whole expression the result that the `redshift`
    argument gives for a single component.

    The redshift $z$ must stay between $1 / (1 + z_\max) - 1$ and $z_\max$ (`z_max`).

    !!! abstract "Parameters"
        * $z$ (`z`) $\left[\text{dimensionless}\right]$ : Redshift
    """

    z: Param = param(0.0)
    z_max: float = eqx.field(static=True, default=0.1, kw_only=True)

    def reach(self):
        return -np.log1p(self.z_max), np.log1p(self.z_max)

    def displacement(self, *, z):
        return -jnp.log1p(z), 0.0

    def transform(self, flux, grid, *, z):
        return super().transform(flux, grid, z=z) / (1 + z)
