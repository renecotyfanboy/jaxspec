from __future__ import annotations

from functools import cache
from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
import jax.scipy.special as jsp
import numpy as np

from astropy.table import Table

from ..graph.param import Param, param
from ..util.online_storage import table_manager
from .abc import MultiplicativeComponent

__all__ = [
    "Edge",
    "Expfac",
    "FDcut",
    "Gabs",
    "Highecut",
    "MultiplicativeConstant",
    "Phabs",
    "Tbabs",
    "Tbpcf",
    "Wabs",
]


@cache
def _load_xsect(filename: str) -> tuple[np.ndarray, np.ndarray]:
    """Load a photoelectric cross-section table as ``(energy, sigma)``.

    The result is cached, so each file is read once, whatever the number of components that
    use it (``Tbabs`` and ``Tbpcf`` share the Wilms table). The function returns plain
    ``np.ndarray``s. The instances share these arrays by identity, so an evaluation receives
    each table once.
    """
    table = Table.read(table_manager.fetch(filename))
    return (
        np.asarray(table["ENERGY"], dtype=np.float64),
        np.asarray(table["SIGMA"], dtype=np.float64),
    )


def _interp_loglog(log_energy, table_energy, table_sigma):
    """The cross-section at ``exp(log_energy)``, interpolated and extrapolated in log-log."""
    return jnp.exp(
        jnp.interp(
            log_energy,
            jnp.log(table_energy),
            jnp.log(table_sigma),
            left="extrapolate",
            right="extrapolate",
        )
    )


class MultiplicativeConstant(MultiplicativeComponent):
    r"""
    A multiplicative constant

    !!! abstract "Parameters"
        * $K$ (`norm`) $\left[\text{dimensionless}\right]$: The multiplicative constant.

    """

    norm: Param = param(1.0)

    def factor(self, energy, *, norm):
        return norm


class Expfac(MultiplicativeComponent):
    r"""
    An exponential modification of a spectrum.

    $$
    \mathcal{M}(E) = \begin{cases}1 + A \exp \left(-fE\right) &
    \text{if $E>E_c$}\\1 & \text{if $E<E_c$}\end{cases}
    $$

    !!! abstract "Parameters"
        * $A$ (`A`) $\left[\text{dimensionless}\right]$ : Amplitude of the modification
        * $f$ (`f`) $\left[\text{keV}^{-1}\right]$ : Exponential factor
        * $E_c$ (`E_c`) $\left[\text{keV}\right]$: Start energy of modification

    """

    A: Param = param(1.0)
    f: Param = param(1.0)
    E_c: Param = param(1.0)

    def factor(self, energy, *, A, f, E_c):
        return jnp.where(energy >= E_c, 1.0 + A * jnp.exp(-f * energy), 1.0)


class _TabulatedAbsorption(MultiplicativeComponent):
    """Photoelectric absorption by the cross-sections of the table ``_table``."""

    _table: ClassVar[str]
    nh: Param = param(1.0)
    _energy: np.ndarray = eqx.field(repr=False)
    _sigma: np.ndarray = eqx.field(repr=False)

    def __init__(self, *, nh=None, redshift=None, name=None):
        self.redshift = redshift
        self._energy, self._sigma = _load_xsect(self._table)
        self.nh = nh
        self.name = name

    def _cross_section(self, energy):
        """Return the cross-section at ``energy``. It is interpolated linearly inside the table
        and extrapolated in log-log outside the table."""
        inside = (energy >= self._energy[0]) & (energy <= self._energy[-1])
        return jnp.where(
            inside,
            jnp.interp(energy, self._energy, self._sigma),
            _interp_loglog(jnp.log(energy), self._energy, self._sigma),
        )

    def factor(self, energy, *, nh):
        return jnp.exp(-nh * self._cross_section(energy))


class Tbabs(_TabulatedAbsorption):
    r"""
    The Tuebingen-Boulder ISM absorption model. This model calculates the cross section for X-ray absorption by the ISM
    as the sum of the cross sections for X-ray absorption due to the gas-phase ISM, the grain-phase ISM,
    and the molecules in the ISM.

    $$
        \mathcal{M}(E) = \exp^{-N_{\text{H}}\sigma(E)}
    $$

    !!! abstract "Parameters"
        * $N_{\text{H}}$ (`nh`) $\left[\frac{\text{atoms}~10^{22}}{\text{cm}^2}\right]$ : Equivalent hydrogen column density


    !!! note
        The cross-sections $\sigma$ are the cross-sections of Wilms et al. (2000), computed
        with the abundances of the same article (`abund wilm` in XSPEC). They do not change
        with the abundance table that the rest of the model uses.
    """

    _table = "xsect_tbabs_wilm.fits"

    def _cross_section(self, energy):
        return _interp_loglog(jnp.log(energy), self._energy, self._sigma)


class Phabs(_TabulatedAbsorption):
    r"""
    A photoelectric absorption model.

    !!! abstract "Parameters"
        * $N_{\text{H}}$ (`nh`) $\left[\frac{\text{atoms}~10^{22}}{\text{cm}^2}\right]$ : Equivalent hydrogen column density

    !!! note
        This component uses the cross-sections of the phabs model of XSPEC, computed with the
        abundances of Asplund et al. (2009). These abundances correspond to `abund aspl` in
        XSPEC, which is not its default (`angr`). As a result, the same $N_{\text{H}}$ absorbs
        less below 2 keV than with the defaults of XSPEC.
    """

    _table = "xsect_phabs_aspl.fits"


class Wabs(_TabulatedAbsorption):
    r"""
    A photo-electric absorption using Wisconsin (Morrison & McCammon 1983) cross-sections.

    ??? abstract "Parameters"
        * $N_{\text{H}}$ (`nh`) $\left[\frac{\text{atoms}~10^{22}}{\text{cm}^2}\right]$ : Equivalent hydrogen column density

    !!! note
        The table was computed with the abundances of Anders & Grevesse (1989), which
        correspond to `abund angr` in XSPEC. However, the wabs model of XSPEC ignores `abund`
        and keeps the abundances of Morrison & McCammon (1983), which come from Anders &
        Ebihara (1982).
    """

    _table = "xsect_wabs_angr.fits"


class Gabs(MultiplicativeComponent):
    r"""
    A Gaussian absorption model.

    $$
        \mathcal{M}(E) = \exp \left( - \frac{\tau}{\sqrt{2 \pi} \sigma} \exp
        \left( -\frac{\left(E-E_0\right)^2}{2 \sigma^2} \right) \right)
    $$

    !!! abstract "Parameters"
        * $\tau$ (`tau`) $\left[\text{dimensionless}\right]$ : Absorption strength
        * $\sigma$ (`sigma`) $\left[\text{keV}\right]$ : Absorption width
        * $E_0$ (`E0`) $\left[\text{keV}\right]$ : Absorption center

    !!! note
        The optical depth at line center is $\tau/(\sqrt{2 \pi} \sigma)$ when
        $E_0 \gg \sigma$. The profile is normalised over $E > 0$, so this depth is larger
        when the line is close to $E = 0$.

    In each bin, the factor is computed from the mean optical depth over the bin. A line that
    is narrower than a bin therefore keeps its whole depth. This is exact for a shallow line.
    For a deep line that is narrower than a bin, the equivalent width is slightly too large
    (+5 to +15 % for a depth of 0.8 at the centre of the line). A width $\sigma \leq 0$ gives
    a delta line: its whole depth is in the bin such that $E_\min \leq E_0 < E_\max$.
    """

    tau: Param = param(1.0)
    sigma: Param = param(1.0)
    E0: Param = param(1.0)

    def g(self, E, *, sigma, E0):
        """The line profile: a Gaussian of unit integral over $E > 0$."""
        return (
            2
            / (sigma * jnp.sqrt(2 * jnp.pi) * (1 - jsp.erf(-E0 / (sigma * jnp.sqrt(2)))))
            * jnp.exp(-((E - E0) ** 2) / (2 * sigma**2))
        )

    def factor(self, energy, *, tau, sigma, E0):
        return jnp.exp(-tau * self.g(energy, sigma=sigma, E0=E0))

    def _factor(self, bins, values, n_points=2):
        # The mean of the profile over each bin, from its integral: a line between the
        # bounds of a bin, which `factor` reads, is not missed.
        bins, values, _ = self._rest_frame(bins, values)
        tau, sigma, E0 = values["tau"], values["sigma"], values["E0"]
        is_delta = sigma <= 0
        safe = jnp.where(is_delta, 1.0, sigma)  # keeps the unused branch finite

        def below(energy):  # the share of the line under `energy`, normalised over E > 0
            return jnp.where(
                is_delta, energy > E0, jsp.ndtr((energy - E0) / safe) / jsp.ndtr(E0 / safe)
            )

        width = bins.e_high - bins.e_low
        depth = tau * bins.difference(below) / jnp.where(width > 0, width, 1.0)
        return jnp.where(width > 0, jnp.exp(-depth), 0.0)


class Highecut(MultiplicativeComponent):
    r"""
    A high-energy cutoff model.

    $$
        \mathcal{M}(E) = \begin{cases} \exp
        \left( \frac{E_c - E}{E_f} \right)& \text{if $E > E_c$}\\ 1 & \text{if $E < E_c$}\end{cases}
    $$

    !!! abstract "Parameters"
        * $E_c$ (`Ec`) $\left[\text{keV}\right]$ : Cutoff energy
        * $E_f$ (`Ef`) $\left[\text{keV}\right]$ : Folding energy
    """

    Ec: Param = param(1.0)
    Ef: Param = param(1.0)

    def factor(self, energy, *, Ec, Ef):
        # The exponent is clipped at 0, rather than masked, so it never overflows.
        return jnp.exp(jnp.minimum(Ec - energy, 0.0) / Ef)


class Edge(MultiplicativeComponent):
    r"""
    An absorption edge model.

    $$
        \mathcal{M}(E) = \begin{cases} \exp \left( -D \left(\frac{E}{E_c}\right)^{-3} \right)
        & \text{if $E \geq E_c$}\\ 1 & \text{if $E < E_c$}\end{cases}
    $$

    !!! abstract "Parameters"
        * $E_c$ (`Ec`) $\left[\text{keV}\right]$ : Threshold energy
        * $D$ (`D`) $\left[\text{dimensionless}\right]$ : Absorption depth at the threshold
    """

    Ec: Param = param(1.0)
    D: Param = param(1.0)

    def factor(self, energy, *, Ec, D):
        # A safe ratio keeps the unused branch, and so the gradients, finite.
        x = energy / Ec
        return jnp.where(x < 1.0, 1.0, jnp.exp(-D / jnp.maximum(x, 1.0) ** 3))


class Tbpcf(Tbabs):
    r"""
    Partial covering model using the Tuebingen-Boulder ISM absorption model (for more details, see `Tbabs`).

    $$
        \mathcal{M}(E) = f \exp^{-N_{\text{H}}\sigma(E)} + (1-f)
    $$

    !!! abstract "Parameters"
        * $N_{\text{H}}$ (`nh`) $\left[\frac{\text{atoms}~10^{22}}{\text{cm}^2}\right]$ : Equivalent hydrogen column density
        * $f$ (`f`) $\left[\text{dimensionless}\right]$ : Partial covering fraction, ranges between 0 and 1

    !!! note
        The cross-sections $\sigma$ are the cross-sections of Wilms et al. (2000), computed
        with the abundances of the same article (`abund wilm` in XSPEC). They do not change
        with the abundance table that the rest of the model uses.
    """

    f: Param = param(0.2)

    def __init__(self, *, nh=None, f=None, redshift=None, name=None):
        super().__init__(nh=nh, redshift=redshift, name=name)
        self.f = f

    def factor(self, energy, *, nh, f):
        return f * jnp.exp(-nh * self._cross_section(energy)) + (1.0 - f)


class FDcut(MultiplicativeComponent):
    r"""
    A Fermi-Dirac cutoff model.

    $$
        \mathcal{M}(E) = \left( 1 + \exp \left( \frac{E - E_c}{E_f} \right) \right)^{-1}
    $$

    ??? abstract "Parameters"
        * $E_c$ (`Ec`) $\left[\text{keV}\right]$ : Cutoff energy
        * $E_f$ (`Ef`) $\left[\text{keV}\right]$ : Folding energy
    """

    Ec: Param = param(1.0)
    Ef: Param = param(3.0)

    def factor(self, energy, *, Ec, Ef):
        return jsp.expit((Ec - energy) / Ef)
