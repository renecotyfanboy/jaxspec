"""The base classes of spectral components: additive, multiplicative and convolution.

A component declares its parameters as fields (`param`) and receives their values as
keyword arguments in the methods it defines. Components combine with ``+`` and ``*``
into a [`SpectralModel`][jaxspec.model.spectral.SpectralModel].
"""

from __future__ import annotations

import difflib

from collections.abc import Mapping
from functools import partial
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import jax.scipy as jsp

from jax.typing import ArrayLike

from ..graph.param import Parametrised
from ..graph.space import EnergyBins

if TYPE_CHECKING:
    from ..graph.space import EnergyGrid
    from .spectral import SpectralModel


class ModelComponent(Parametrised):
    """
    Abstract class for model components.

    A component declares its parameters as fields and receives their values as keyword
    arguments in the methods below. It is combined with ``+`` and ``*`` into a
    [`SpectralModel`][jaxspec.model.spectral.SpectralModel].
    """

    def prepare(self, e_low, e_high) -> ModelComponent:
        """Return a copy ready to be evaluated on these (concrete) bins; itself by default.

        Components that take static decisions from the energy grid (e.g. APEC sizing its
        line window) make them here, on the host, before any evaluation is traced. The
        copy may differ in its static fields only: its arrays are those of the component.
        """
        return self

    def derived_quantities(self, **values) -> dict[str, Any]:
        """Quantities to publish in the posterior, as ``{name: value}``.

        Names are non-empty and dot-free; values are computed from the parameter values
        given as keyword arguments.
        """
        return {}

    def named(self, name: str) -> SpectralModel:
        """A spectral model of this component alone, named ``name``."""
        from .spectral import SpectralModel

        return SpectralModel.from_component(self).named(name)

    def __add__(self, other):
        from .spectral import SpectralModel

        return SpectralModel.from_component(self) + other

    def __mul__(self, other):
        from .spectral import SpectralModel

        return SpectralModel.from_component(self) * other

    def _alone(self, e_low, e_high, params: Mapping | None) -> tuple[ModelComponent, dict]:
        """The component ready for these bins (unless they are traced), and the values of
        its parameters: theirs, or those ``params`` gives under the names they have in a
        model of the component alone (``powerlaw_1.alpha``)."""
        prefix = self.name or f"{type(self).__name__.lower()}_1"
        own = {f"{prefix}.{local}": local for local in self.parameters()}
        values = {local: p.value for local, p in self.parameters().items()}
        for name, value in (params or {}).items():
            if name not in own:
                close = difflib.get_close_matches(name, list(own), n=1)
                hint = f" Did you mean {close[0]!r}?" if close else ""
                raise KeyError(f"{type(self).__name__} has no parameter {name!r}.{hint}")
            values[own[name]] = value
        traced = isinstance(e_low, jax.core.Tracer) or isinstance(e_high, jax.core.Tracer)
        return (self if traced else self.prepare(e_low, e_high)), values


class AdditiveComponent(ModelComponent):
    """
    Abstract class for additive components.

    A component defines its spectrum with one or more of three methods:
    [`continuum`][jaxspec.model.abc.AdditiveComponent.continuum] gives the spectrum at
    given energies,
    [`integrated_continuum`][jaxspec.model.abc.AdditiveComponent.integrated_continuum]
    its integral over each bin, and
    [`cumulative_continuum`][jaxspec.model.abc.AdditiveComponent.cumulative_continuum] a
    primitive of it. The flux in a bin is the integrated continuum (by default, the
    difference of the primitive between the bin bounds) plus the continuum integrated
    numerically. Each method receives the parameter values as keyword arguments.
    """

    type = "additive"

    def continuum(self, energy: ArrayLike, **values):
        r"""
        Compute the continuum of the component.

        It is integrated numerically over each bin, with `n_points` evaluations per bin.

        Parameters:
            energy: The energy at which to compute the continuum.
        """
        return jnp.zeros_like(energy)

    def integrated_continuum(self, e_low: ArrayLike, e_high: ArrayLike, **values):
        r"""
        Compute the integrated continuum between $E_\min$ and $E_\max$.

        By default, this is the difference of
        [`cumulative_continuum`][jaxspec.model.abc.AdditiveComponent.cumulative_continuum]
        between the two bounds, or zero if the component defines no primitive.

        Parameters:
            e_low: Lower bound of the energy bin.
            e_high: Upper bound of the energy bin.
        """
        if _overrides(self, "cumulative_continuum"):
            return EnergyBins(e_low, e_high).difference(
                partial(self.cumulative_continuum, **values)
            )
        return jnp.zeros_like((e_low + e_high) / 2)

    def cumulative_continuum(self, energy: ArrayLike, **values):
        r"""
        Compute a primitive of the continuum: a function $F$ such that
        $F(E_\max) - F(E_\min) = \int_{E_\min}^{E_\max} \mathcal{M}(E) \, \mathrm{d}E$.

        The model evaluates it once at each bin bound and takes the differences, which is
        exact and cheaper than integrating the continuum. Any additive constant works;
        choose one that keeps $F$ small where the flux is faint, since single precision
        loses the difference of two large, close values.

        Parameters:
            energy: The energy at which to compute the primitive.
        """
        return jnp.zeros_like(energy)

    def _no_integrated_part(self):
        """Return 0, after checking that the continuum alone defines the flux."""
        if not _overrides(self, "continuum"):
            raise NotImplementedError(
                f"{type(self).__name__} defines none of continuum, integrated_continuum or "
                "cumulative_continuum, so it has no flux. An additive component must define "
                "at least one of them."
            )
        return 0.0

    def _photon_flux(self, bins: EnergyBins, values: Mapping, n_points: int = 2):
        if _overrides(self, "integrated_continuum"):
            # The bounds as given: components may read them as concrete arrays.
            flux = self.integrated_continuum(bins.e_low, bins.e_high, **values)
        elif _overrides(self, "cumulative_continuum"):
            flux = bins.difference(partial(self.cumulative_continuum, **values))
        else:
            flux = self._no_integrated_part()

        if _overrides(self, "continuum"):
            continuum = jsp.integrate.trapezoid(
                bins.sample(partial(self.continuum, **values), n_points),
                bins.grid(n_points),
                axis=-1,
            )
            flux = continuum + flux

        return flux

    def _energy_flux(self, bins: EnergyBins, values: Mapping, n_points: int = 2):
        if _overrides(self, "integrated_continuum"):
            integrated = self.integrated_continuum(bins.e_low, bins.e_high, **values)
            flux = integrated * (bins.e_high + bins.e_low) / 2.0
        elif _overrides(self, "cumulative_continuum"):
            # Exact flux in each of the n_points - 1 sub-bins, weighted by its mid energy.
            energy = bins.grid(n_points)
            primitive = bins.sample(partial(self.cumulative_continuum, **values), n_points)
            increments = jnp.diff(primitive, axis=-1)
            flux = jnp.sum(increments * (energy[..., 1:] + energy[..., :-1]) / 2.0, axis=-1)
        else:
            flux = self._no_integrated_part()

        if _overrides(self, "continuum"):
            energy = bins.grid(n_points)
            continuum = jsp.integrate.trapezoid(
                bins.sample(partial(self.continuum, **values), n_points) * energy**2,
                jnp.log(energy),
                axis=-1,
            )
            flux = continuum + flux

        return flux

    def photon_flux(
        self, e_low: ArrayLike, e_high: ArrayLike, *, params: dict | None = None, n_points: int = 2
    ):
        """The photon flux of the component alone in each bin ``[e_low, e_high]``.

        Parameters:
            e_low: Lower bounds of the bins, possibly traced.
            e_high: Upper bounds of the bins, possibly traced.
            params: Values of parameters, named as in a model of the component alone
                (``powerlaw_1.alpha``); the others take their value.
            n_points: Evaluations of the continuum per bin.
        """
        if n_points < 2:
            raise ValueError(f"n_points must be at least 2, got {n_points}.")
        component, values = self._alone(e_low, e_high, params)
        return jnp.asarray(component._photon_flux(EnergyBins(e_low, e_high), values, n_points))

    def energy_flux(self, e_low, e_high, *, params: dict | None = None, n_points: int = 2):
        """The energy flux of the component alone in each bin, as `photon_flux`."""
        if n_points < 2:
            raise ValueError(f"n_points must be at least 2, got {n_points}.")
        component, values = self._alone(e_low, e_high, params)
        return jnp.asarray(component._energy_flux(EnergyBins(e_low, e_high), values, n_points))


def _overrides(component: AdditiveComponent, name: str) -> bool:
    """Whether the class of ``component`` redefines the ``AdditiveComponent`` method ``name``.

    Read from the class while tracing, so skipping an undefined method costs nothing.
    """
    return getattr(type(component), name) is not getattr(AdditiveComponent, name)


class MultiplicativeComponent(ModelComponent):
    """
    Abstract class for multiplicative components.

    A component defines [`factor`][jaxspec.model.abc.MultiplicativeComponent.factor], the
    factor applied to the spectrum at given energies; the model averages it over each bin.
    It receives the parameter values as keyword arguments.
    """

    type = "multiplicative"

    def _factor(self, bins: EnergyBins, values: Mapping, n_points: int = 2):
        energy = bins.grid(n_points)
        factor = bins.sample(partial(self.factor, **values), n_points)
        bin_width = bins.e_high - bins.e_low
        # Shift clipping can collapse a bin; avoid division by zero.
        safe_width = jnp.where(bin_width > 0, bin_width, 1.0)
        avg = jsp.integrate.trapezoid(factor * energy, jnp.log(energy), axis=-1) / safe_width
        return jnp.where(bin_width > 0, avg, 0.0)

    def factor(self, energy: ArrayLike, **values):
        """
        The factor applied to the spectrum at the given energies.

        Parameters:
            energy: The energy at which to compute the factor.
        """
        return jnp.ones_like(energy)


class ConvolutionComponent(ModelComponent):
    """
    Abstract class for convolution components: they act on the flux of what they
    multiply, ``Gsmooth() * (a + b)``, in the order written (``Tbabs() * Gsmooth() * x``
    smooths, then absorbs; ``x * Gsmooth()`` is refused).

    [`convolve`][jaxspec.model.abc.ConvolutionComponent.convolve] gives the flux per bin
    of a grid from the flux per bin of the same grid.
    [`input_grid`][jaxspec.model.abc.ConvolutionComponent.input_grid] is the grid the
    flux must be computed on for the result to be right on a grid: wider when the
    operator moves flux across its bounds, uniform in ln E for a velocity.
    """

    type = "convolution"

    def input_grid(self, grid: EnergyGrid) -> EnergyGrid:
        """The grid to compute the flux on, for the result to be right on ``grid``."""
        return grid

    def convolve(self, flux, grid: EnergyGrid, **values):
        """The flux per bin of ``grid`` after the operator, from the flux per bin before."""
        return flux
