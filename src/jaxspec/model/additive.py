from __future__ import annotations

from functools import cache

import astropy.constants
import astropy.units as u
import equinox as eqx
import interpax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np

from astropy.table import Table

from ..graph.param import Param, param
from ..util.online_storage import table_manager
from ._additive import APEC, Diskbb, Diskpbb
from .abc import AdditiveComponent

# Explicit, because griffe treats an imported name as private unless it is listed
# here: without this the components implemented under ``_additive`` (APEC, Diskbb,
# Diskpbb) silently vanish from the rendered API reference.
__all__ = [
    "APEC",
    "Additiveconstant",
    "Agauss",
    "Band",
    "Blackbody",
    "Blackbodyrad",
    "Cutoffpl",
    "Diskbb",
    "Diskpbb",
    "Gauss",
    "Logparabola",
    "Lorentz",
    "NSatmos",
    "Powerlaw",
    "Zagauss",
    "Zgauss",
]

# h * c in keV * Angström, to convert an energy into a wavelength.
_HC = (astropy.constants.h * astropy.constants.c).to(u.angstrom * u.keV).value


def _delta_step(energy, *, line, flux, sigma):
    """Primitive of a line of width ``sigma <= 0``: a step of ``flux`` at ``line``, which puts
    the whole flux in the bin ``e_low <= line < e_high``.

    Exactly zero for ``sigma > 0``, so adding it to the line profile changes nothing there.
    """
    return jnp.where((sigma <= 0) & (energy > line), flux, 0.0)


class Powerlaw(AdditiveComponent):
    r"""
    A power law model

    $$\mathcal{M}\left( E \right) = K \left( \frac{E}{E_0} \right)^{-\alpha}$$

    !!! abstract "Parameters"
        * $\alpha$ (`alpha`) $\left[\text{dimensionless}\right]$ : Photon index of the power law
        * $E_0$ $\left[ \mathrm{keV}\right]$ : Reference energy fixed at 1 keV
        * $K$ (`norm`) $\left[\frac{\text{photons}}{\text{keV}\text{cm}^2\text{s}}\right]$ : Normalization at the reference energy (1 keV)
    """

    alpha: Param = param(1.7)
    norm: Param = param(1e-4)

    def cumulative_continuum(self, energy, *, alpha, norm):
        # E**s / s with s = 1 - alpha, and near alpha = 1, where it cancels in the bin
        # differences, (E**s - 1) / s: ln(E) times a series in x = s ln(E), exact at s = 0.
        s = 1 - alpha
        near = jnp.abs(s) < 0.1
        safe = jnp.where(near, 1.0, s)
        log_energy = jnp.log(energy)
        x = jnp.where(near, s, 0.0) * log_energy
        series = 1.0
        for k in range(16, 1, -1):  # sum of x**(k - 1) / k! for k = 1..16
            series = 1.0 + series * x / k

        return jnp.where(near, norm * log_energy * series, (norm / safe) * energy**safe)


class Additiveconstant(AdditiveComponent):
    r"""
    A constant model

    $$\mathcal{M}\left( E \right) = K$$

    !!! abstract "Parameters"
        * $K$ (`norm`) $\left[\frac{\text{photons}}{\text{keV}\text{cm}^2\text{s}}\right]$ : Normalization
    """

    norm: Param = param(1.0)

    def integrated_continuum(self, e_low, e_high, *, norm):
        return (e_high - e_low) * norm


class Lorentz(AdditiveComponent):
    r"""
    A Lorentzian line profile. A width $\sigma \leq 0$ gives a delta line, a flux $K$ in the
    bin $E_\min \leq E_L < E_\max$.

    $$\mathcal{M}\left( E \right) = K\frac{\frac{\sigma}{2\pi}}{(E-E_L)^2 + \left(\frac{\sigma}{2}\right)^2}$$

    !!! abstract "Parameters"
        - $E_L$ (`E_l`) $\left[\text{keV}\right]$ : Energy of the line
        - $\sigma$ (`sigma`) $\left[\text{keV}\right]$ : FWHM of the line
        - $K$ (`norm`) $\left[\frac{\text{photons}}{\text{cm}^2\text{s}}\right]$ : Normalization
    """

    E_l: Param = param(1.0)
    sigma: Param = param(1e-3)
    norm: Param = param(1.0)

    def integrated_continuum(self, e_low, e_high, *, E_l, sigma, norm):
        # A safe width keeps the unused branch, and so the gradients, finite.
        is_delta = sigma <= 0
        safe = jnp.where(is_delta, 1.0, sigma)
        a, b = 2 * (e_high - E_l) / safe, 2 * (e_low - E_l) / safe
        # arctan(a) - arctan(b), in (0, pi) as a > b: no cancellation in the wings
        line = norm * jnp.arctan2(2 * (e_high - e_low) / safe, 1 + a * b) / jnp.pi
        delta = jnp.where((e_low <= E_l) & (E_l < e_high), norm, 0.0)
        return jnp.where(is_delta, delta, line)


class Logparabola(AdditiveComponent):
    r"""
    A LogParabola model

    $$
    \mathcal{M}\left( E \right) = K  \left( \frac{E}{E_{\text{Pivot}}} \right)
    ^{-(a - b ~ \log (E/E_{\text{Pivot}})) }
    $$

    !!! abstract "Parameters"
        * $a$ (`a`) $\left[\text{dimensionless}\right]$ : Slope of the LogParabola at the pivot energy
        * $b$ (`b`) $\left[\text{dimensionless}\right]$ : Curve parameter of the LogParabola
        * $E_{\text{Pivot}}$ $\left[ \mathrm{keV}\right]$ : Pivot energy fixed at 1 keV
        * $K$ (`norm`) $\left[\frac{\text{photons}}{\text{keV}\text{cm}^2\text{s}}\right]$ : Normalization
    """

    a: Param = param(1.0)
    b: Param = param(1.0)
    norm: Param = param(1.0)

    def continuum(self, energy, *, a, b, norm):
        return norm * energy ** (-(a - b * jnp.log(energy)))


class Blackbody(AdditiveComponent):
    r"""
    A black body model

    $$\mathcal{M}\left( E \right) = \frac{K \times 8.0525 E^{2}}{(k_B T)^{4}\left(\exp(E/k_BT)-1\right)}$$

    !!! abstract "Parameters"
        * $k_B T$ (`kT`) $\left[\text{keV}\right]$ : Temperature
        * $K$ (`norm`) $\left[\text{dimensionless}\right]$ : $L_{39}/D_{10}^{2}$, where $L_{39}$ is the source luminosity [$10^{39} \frac{\text{erg}}{\text{s}}$]
        and $D_{10}$ is the distance to the source [$10 \text{kpc}$]
    """

    # TODO : rewrite constant as a astropy unit stuff

    kT: Param = param(0.5)
    norm: Param = param(1.0)

    def continuum(self, energy, *, kT, norm):
        # exp(-x) / (1 - exp(-x)) = 1 / expm1(x), without overflow (and NaN gradients).
        x = energy / kT
        return norm * 8.0525 * energy**2 * jnp.exp(-x) / (kT**4 * -jnp.expm1(-x))


class Blackbodyrad(AdditiveComponent):
    r"""
    A black body model in radius normalization

    $$\mathcal{M}\left( E \right) = \frac{K \times 1.0344\times 10^{-3} E^{2}}{\left(\exp (E/k_BT)-1\right)}$$

    !!! abstract "Parameters"
        * $k_B T$ (`kT`) $\left[\text{keV}\right]$ : Temperature
        * $K$ (`norm`) [dimensionless] : $R^2_{km}/D_{10}^{2}$, where $R_{km}$ is the source radius [$\text{km}$]
        and $D_{10}$ is the distance to the source [$10 \text{kpc}$]
    """

    kT: Param = param(0.5)
    norm: Param = param(1.0)

    def continuum(self, energy, *, kT, norm):
        # exp(-x) / (1 - exp(-x)) = 1 / expm1(x), without overflow (and NaN gradients).
        x = energy / kT
        return norm * 1.0344e-3 * energy**2 * jnp.exp(-x) / -jnp.expm1(-x)


class Gauss(AdditiveComponent):
    r"""
    A Gaussian line profile. The `Zgauss` variant computes a redshifted Gaussian.
    A width $\sigma \leq 0$ gives a delta line, a flux $K$ in the bin $E_\min \leq E_L < E_\max$.

    $$\mathcal{M}\left( E \right) = \frac{K}{\sigma \sqrt{2 \pi}}\exp\left(\frac{-(E-E_L)^2}{2\sigma^2}\right)$$

    !!! abstract "Parameters"
        * $E_L$ (`El`) $\left[\text{keV}\right]$ : Energy of the line
        * $\sigma$ (`sigma`) $\left[\text{keV}\right]$ : Width of the line
        * $K$ (`norm`) $\left[\frac{\text{photons}}{\text{cm}^2\text{s}}\right]$ : Normalization
    """

    El: Param = param(2.0)
    sigma: Param = param(1e-2)
    norm: Param = param(1.0)

    def cumulative_continuum(self, energy, *, El, sigma, norm):
        # A safe width keeps the unused branch, and so the gradients, finite.
        is_delta = sigma <= 0
        safe = jnp.where(is_delta, 1.0, sigma)
        cdf = jsp.stats.norm.cdf(energy, loc=El, scale=safe)
        # Normalized over E > 0 rather than over the whole real line.
        factor = 2 / (1 - jsp.special.erf(-El / (safe * jnp.sqrt(2))))
        return jnp.where(is_delta, 0.0, (norm * factor) * cdf) + _delta_step(
            energy, line=El, flux=norm, sigma=sigma
        )


class Cutoffpl(AdditiveComponent):
    r"""
    A power law model with high energy exponential cutoff

    $$\mathcal{M}\left( E \right) = K \left( \frac{E}{E_0} \right)^{-\alpha} \exp(-E/\beta)$$

    !!! abstract "Parameters"
        * $\alpha$ (`alpha`) $\left[\text{dimensionless}\right]$ : Photon index of the power law
        * $\beta$ (`beta`) $\left[\text{keV}\right]$ : Folding energy of the exponential cutoff
        * $E_0$ $\left[ \mathrm{keV}\right]$ : Reference energy fixed at 1 keV
        * $K$ (`norm`) $\left[\frac{\text{photons}}{\text{keV}\text{cm}^2\text{s}}\right]$ : Normalization
    """

    alpha: Param = param(1.7)
    beta: Param = param(15.0)
    norm: Param = param(1e-4)

    def continuum(self, energy, *, alpha, beta, norm):
        return norm * energy ** (-alpha) * jnp.exp(-energy / beta)


def _wavelength_gauss(energy, *, lambdal, sigma, norm, redshift=0.0):
    # A safe width keeps the unused branch, and so the gradients, finite.
    is_delta = sigma <= 0
    line = (
        norm
        * (1 + redshift)
        * jsp.stats.norm.pdf(
            (_HC / energy) / (1 + redshift), loc=lambdal, scale=jnp.where(is_delta, 1.0, sigma)
        )
    )
    return jnp.where(is_delta, 0.0, line)


def _wavelength_gauss_delta(energy, *, lambdal, sigma, norm, redshift=0.0):
    line = _HC / (lambdal * (1 + redshift))
    return _delta_step(energy, line=line, flux=norm * _HC / lambdal**2, sigma=sigma)


class Agauss(AdditiveComponent):
    r"""
    A simple Gaussian line profile in wavelength space.
    The `Zagauss` variant computes a redshifted Gaussian.
    A width $\sigma \leq 0$ gives a delta line, a flux $K hc / \lambda_L^2$ in the bin
    $E_\min \leq hc / \lambda_L < E_\max$.

    $$\mathcal{M}\left( \lambda \right) =
    \frac{K}{\sigma \sqrt{2 \pi}} \exp\left(\frac{-(\lambda - \lambda_L)^2}{2 \sigma^2}\right)$$

    !!! abstract "Parameters"
        * $\lambda_L$ (`lambdal`) $\left[\unicode{x212B}\right]$ : Wavelength of the line in Angström
        * $\sigma$ (`sigma`) $\left[\unicode{x212B}\right]$ : Width of the line width in Angström
        * $K$ (`norm`) $\left[\frac{\unicode{x212B}~\text{photons}}{\text{keV}\text{cm}^2\text{s}}\right]$: Normalization
    """

    lambdal: Param = param(12.0)
    sigma: Param = param(1e-2)
    norm: Param = param(1.0)

    def continuum(self, energy, *, lambdal, sigma, norm):
        return _wavelength_gauss(energy, lambdal=lambdal, sigma=sigma, norm=norm)

    def cumulative_continuum(self, energy, *, lambdal, sigma, norm):
        return _wavelength_gauss_delta(energy, lambdal=lambdal, sigma=sigma, norm=norm)


class Zagauss(AdditiveComponent):
    r"""
    A redshifted Gaussian line profile in wavelength space. A width $\sigma \leq 0$ gives a
    delta line, a flux $K hc / \lambda_L^2$ in the bin $E_\min \leq hc / (\lambda_L (1+z)) < E_\max$.

    $$\mathcal{M}\left( \lambda \right) =
    \frac{K (1+z)}{\sigma \sqrt{2 \pi}} \exp\left(\frac{-(\lambda/(1+z) - \lambda_L)^2}{2 \sigma^2}\right)$$

    !!! abstract "Parameters"
        * $\lambda_L$ (`lambdal`) $\left[\unicode{x212B}\right]$  : Wavelength of the line in Angström
        * $\sigma$ (`sigma`) $\left[\unicode{x212B}\right]$  : Width of the line width in Angström
        * $z$ (`redshift`) $\left[\text{dimensionless}\right]$ : Redshift
        * $K$ (`norm`) $\left[\frac{\unicode{x212B}~\text{photons}}{\text{keV}\text{cm}^2\text{s}}\right]$ : Normalization
    """

    lambdal: Param = param(12.0)
    sigma: Param = param(1e-2)
    redshift: Param = param(0.0)
    norm: Param = param(1.0)

    def continuum(self, energy, *, lambdal, sigma, redshift, norm):
        return _wavelength_gauss(energy, lambdal=lambdal, sigma=sigma, norm=norm, redshift=redshift)

    def cumulative_continuum(self, energy, *, lambdal, sigma, redshift, norm):
        return _wavelength_gauss_delta(
            energy, lambdal=lambdal, sigma=sigma, norm=norm, redshift=redshift
        )


class Zgauss(AdditiveComponent):
    r"""
    A redshifted Gaussian line profile. A width $\sigma \leq 0$ gives a delta line, a flux
    $K / (1+z)^2$ in the bin $E_\min \leq E_L / (1+z) < E_\max$.

    $$\mathcal{M}\left( E \right) =
    \frac{K}{(1+z) \sigma \sqrt{2 \pi}}\exp\left(\frac{-(E(1+z)-E_L)^2}{2\sigma^2}\right)$$

    !!! abstract "Parameters"
        * $E_L$ (`El`) $\left[\text{keV}\right]$ : Energy of the line
        * $\sigma$ (`sigma`) $\left[\text{keV}\right]$ : Width of the line
        * $K$ (`norm`) $\left[\frac{\text{photons}}{\text{cm}^2\text{s}}\right]$ : Normalization
        * $z$ (`redshift`) $\left[\text{dimensionless}\right]$ : Redshift
    """

    El: Param = param(2.0)
    sigma: Param = param(1e-2)
    redshift: Param = param(0.0)
    norm: Param = param(1.0)

    def cumulative_continuum(self, energy, *, El, sigma, redshift, norm):
        # A safe width keeps the unused branch, and so the gradients, finite.
        is_delta = sigma <= 0
        flux = norm / (1 + redshift) ** 2
        cdf = jsp.stats.norm.cdf(
            energy * (1 + redshift), loc=El, scale=jnp.where(is_delta, 1.0, sigma)
        )
        return jnp.where(is_delta, 0.0, flux * cdf) + _delta_step(
            energy, line=El / (1 + redshift), flux=flux, sigma=sigma
        )


@cache
def _load_nsatmos() -> tuple[np.ndarray, ...]:
    """The NSATMOS table: log10 T (K), log10 g (cm/s^2), MUCRIT and energy axes, and the flux.

    Cached, so that every instance shares the same arrays and an evaluation receives them once.
    """
    path = table_manager.fetch("nsatmosdata.fits")
    axes = Table.read(path, 1)
    temperature, gravity, mucrit, energy = (
        np.asarray(axes[key][0], dtype=float) for key in ("TEMP", "GRAVITY", "MUCRIT", "ENERGY")
    )
    # One FLUX row per (temperature, gravity, mucrit) node, in C order.
    flux = np.stack(Table.read(path, 2)["FLUX"]).astype(float)
    shape = (temperature.size, gravity.size, mucrit.size, energy.size)
    return temperature, gravity, mucrit, energy, flux.reshape(shape)


class NSatmos(AdditiveComponent):
    r"""
    A neutron star atmosphere model based on the `NSATMOS` model from `XSPEC`. See [this page](https://heasarc.gsfc.nasa.gov/docs/xanadu/xspec/manual/node205.html)

    !!! warning
        The boundary case of $R_{\text{NS}} < 1.125 R_{\text{S}}$ is handled with a null flux instead of a constant value as in `XSPEC`.

    !!! abstract "Parameters"
        * $\log_{10} T_{eff}$ (`Tinf`) $\left[\text{dimensionless}\right]$ : Base-10 logarithm of the effective temperature at the surface in Kelvin (no redshift applied)
        * $M_{ns}$ (`mass`) $\left[M_{\odot}\right]$ : Mass of the NS
        * $R_{ns}$ (`radius`) $\left[\text{km}\right]$ : Radius of the neutron star
        * $D$ (`distance`) $\left[\text{kpc}\right]$ : Distance to the neutron star
        * norm (`norm`) $\left[\text{dimensionless}\right]$ : fraction of the neutron star surface emitting
    """

    Tinf: Param = param(6.0)
    mass: Param = param(1.4)
    radius: Param = param(10.0)
    distance: Param = param(10.0)
    norm: Param = param(1.0)
    _tab_temperature: np.ndarray = eqx.field(repr=False)
    _tab_gravity: np.ndarray = eqx.field(repr=False)
    _tab_mucrit: np.ndarray = eqx.field(repr=False)
    _tab_energy: np.ndarray = eqx.field(repr=False)
    _tab_flux: np.ndarray = eqx.field(repr=False)

    def __init__(self, *, Tinf=None, mass=None, radius=None, distance=None, norm=None, name=None):
        self.Tinf = Tinf
        self.mass = mass
        self.radius = radius
        self.distance = distance
        self.norm = norm
        self.name = name
        (
            self._tab_temperature,
            self._tab_gravity,
            self._tab_mucrit,
            self._tab_energy,
            self._tab_flux,
        ) = _load_nsatmos()

    def continuum(self, energy, *, Tinf, mass, radius, distance, norm):
        Rcgs = 1e5 * radius  # radius in cm
        schwarzschild = 2.95e5 * mass
        # Dark below 1.125 R_S; a safe radius keeps the unused branch, and the gradients, finite.
        dark = Rcgs < 1.125 * schwarzschild
        Rcgs = jnp.where(dark, 2.0 * schwarzschild, Rcgs)
        r = Rcgs / schwarzschild  # radius over the Schwarzschild radius
        zred1 = 1 / jnp.sqrt(1 - 1 / r)  # 1 + gravitational redshift
        gravity_log = jnp.log10(6.67e-8 * 1.99e33 * mass / Rcgs**2 * zred1)  # g in cm/s^2
        # The table's MUCRIT coordinate, zero unless R < 1.5 R_S
        cmu = jnp.where(r < 1.5, jnp.sqrt(1.0 - 6.75 / r**2 + 6.75 / r**3), 0.0)

        # log10 of the flux at the surface, at 10^6 K, interpolated in log T and log g as
        # XSPEC does
        flux = interpax.interp3d(
            Tinf,
            gravity_log,
            cmu,
            self._tab_temperature,
            self._tab_gravity,
            self._tab_mucrit,
            self._tab_flux,
            method="linear",
        )
        # Back to the temperature, redshifted, then in photons/keV at the observer: times the
        # area of the star over the distance squared (1 kpc = 3.09e21 cm), over 1.602e-9 E
        E = self._tab_energy * 10.0 ** (Tinf - 6.0) / zred1
        flux = flux + 3.0 * (Tinf - 6.0) - jnp.log10(zred1)
        flux = flux + 2 * jnp.log10(Rcgs / (3.09e21 * distance))
        log_counts = jnp.log(10.0) * (flux - jnp.log10(1.602e-9 * E))

        # Interpolated in log-log, zero outside the energies of the table as in XSPEC.
        interpolated = jnp.interp(
            jnp.log(energy), jnp.log(E), log_counts, left=-jnp.inf, right=-jnp.inf
        )
        return jnp.where(dark, 0.0, norm * jnp.exp(interpolated))


class Band(AdditiveComponent):
    r"""
    A Band function model

    $$
    \mathcal{M}(E) = \begin{cases} K \left( \frac{E}{100 \, \text{keV}}\right)^{\alpha_1}\exp(-\frac{E}{E_c})  &
    \text{if $E < E_c (\alpha_1 - \alpha_2)$} \\
    K \left[ (\alpha_1 - \alpha_2) \frac{E_c}{100 \, \text{keV}} \right]^{\alpha_1-\alpha_2} \left( \frac{E}{100 \, \text{keV}}\right)^{\alpha_2} \exp(-(\alpha_1 - \alpha_2))  & \text{if $E > E_c (\alpha_1 - \alpha_2)$}
    \end{cases}
    $$

    !!! abstract "Parameters"
        * $\alpha_1$ (`alpha1`) $\left[\text{dimensionless}\right]$ : First powerlaw index
        * $\alpha_2$  (`alpha2`) $\left[\text{dimensionless}\right]$ : Second powerlaw index
        * $E_c$  (`Ec`) $\left[\text{keV}\right]$ : Characteristic energy of the exponential cutoff
        * norm (`norm`) $\left[\frac{\text{photons}}{\text{keV}\text{cm}^2\text{s}}\right]$ : Normalization at the reference energy (100 keV)
    """

    alpha1: Param = param(-1.0)
    alpha2: Param = param(-2.0)
    Ec: Param = param(200.0)
    norm: Param = param(1e-4)

    def continuum(self, energy, *, alpha1, alpha2, Ec, norm):
        Epivot = 100.0
        alpha_diff = alpha1 - alpha2

        spectrum = jnp.where(
            energy < Ec * alpha_diff,
            (energy / Epivot) ** alpha1 * jnp.exp(-energy / Ec),
            (alpha_diff * (Ec / Epivot)) ** alpha_diff
            * (energy / Epivot) ** alpha2
            * jnp.exp(-alpha_diff),
        )

        return norm * spectrum
