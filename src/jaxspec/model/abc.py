"""The base classes of spectral components: additive components, multiplicative components
and operators.

A component declares its parameters as fields with `param`. The methods it defines receive
the values of these parameters as keyword arguments. Components are combined with ``+``,
``*`` and ``@`` to build a [`SpectralModel`][jaxspec.model.spectral.SpectralModel].
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import jax.scipy as jsp

from jax.typing import ArrayLike

from ..graph.param import Param, Parametrised, check_known, param
from ..graph.space import EnergyBins

if TYPE_CHECKING:
    from ..graph.space import EnergyGrid
    from .spectral import SpectralModel


class ModelComponent(Parametrised):
    """
    Abstract class for model components.

    A component declares its parameters as fields. The methods below receive the values of
    these parameters as keyword arguments. Components are combined with ``+``, ``*`` and
    ``@`` to build a [`SpectralModel`][jaxspec.model.spectral.SpectralModel].
    """

    def prepare(self, e_low, e_high) -> ModelComponent:
        """Return a copy of the component that is ready to be evaluated on these bins.

        The bins are concrete arrays. By default, the component returns itself. Some
        components take static decisions from the energy grid: APEC, for instance, sizes its
        line window. They take these decisions here, on the host, before any evaluation is
        traced. The copy can only differ from the component in its static fields: it keeps
        the arrays of the component.
        """
        return self

    def derived_quantities(self, **values) -> dict[str, Any]:
        """Return the quantities to publish in the posterior, as ``{name: value}``.

        A name must not be empty and must not contain a dot. The values are computed from
        the values of the parameters, which are given as keyword arguments.
        """
        return {}

    def _rest_frame(self, bins: EnergyBins, values: Mapping):
        """Return the bins in the rest frame of the source, the values that the methods of the
        component receive (without the redshift), and 1 + z."""
        if "redshift" not in values:
            return bins, values, 1.0
        values = dict(values)
        stretch = 1.0 + values.pop("redshift")
        rest = EnergyBins(bins.e_low * stretch, bins.e_high * stretch, bins.contiguous)
        return rest, values, stretch

    def named(self, name: str) -> SpectralModel:
        """Return a spectral model made of this component alone, named ``name``."""
        from .spectral import SpectralModel

        return SpectralModel.from_component(self).named(name)

    @property
    def _model_name(self) -> str:
        """The name of the component in a spectral model: its own name, or ``<class>_1``."""
        return self.name or f"{type(self).__name__.lower()}_1"

    def __add__(self, other):
        from .spectral import SpectralModel

        return SpectralModel.from_component(self) + other

    def __mul__(self, other):
        from .spectral import SpectralModel

        return SpectralModel.from_component(self) * other

    def __matmul__(self, other):
        from .spectral import SpectralModel

        return SpectralModel.from_component(self) @ other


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

    Every additive component accepts a `redshift` $z$. When it is given, the methods of the
    component describe the spectrum in the rest frame of the source, and the observed
    spectrum is this spectrum evaluated at $E(1+z)$. This is the convention of the
    redshifted models of XSPEC. An observed bin $[E_1, E_2]$ receives the photons emitted
    between $E_1(1+z)$ and $E_2(1+z)$. Their flux is divided by $1+z$, because the photons
    emitted during one second are received over $1+z$ seconds.
    """

    type = "additive"
    redshift: Param | None = param(0.0, optional=True)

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
        exact and cheaper than integrating the continuum. Any additive constant works:
        choose one that keeps $F$ small where the flux is faint, since single precision
        loses the difference of two large, close values.

        Parameters:
            energy: The energy at which to compute the primitive.
        """
        return jnp.zeros_like(energy)

    def _photon_flux(self, bins: EnergyBins, values: Mapping, n_points: int = 2):
        bins, values, stretch = self._rest_frame(bins, values)
        if _overrides(self, "integrated_continuum"):
            # The bounds as given: components may read them as concrete arrays.
            flux = self.integrated_continuum(bins.e_low, bins.e_high, **values)
        elif _overrides(self, "cumulative_continuum"):
            flux = bins.difference(partial(self.cumulative_continuum, **values))
        elif _overrides(self, "continuum"):
            flux = 0.0  # the continuum alone defines the flux
        else:
            raise NotImplementedError(
                f"{type(self).__name__} defines none of continuum, integrated_continuum or "
                "cumulative_continuum, so it has no flux. An additive component must define "
                "at least one of them."
            )

        if _overrides(self, "continuum"):
            continuum = jsp.integrate.trapezoid(
                bins.sample(partial(self.continuum, **values), n_points),
                bins.grid(n_points),
                axis=-1,
            )
            flux = continuum + flux

        return flux / stretch

    def photon_flux(
        self, e_low: ArrayLike, e_high: ArrayLike, *, params: dict | None = None, n_points: int = 2
    ):
        """Compute the photon flux of the component alone in each bin ``[e_low, e_high]``.

        Parameters:
            e_low: Lower bounds of the bins. They can be traced.
            e_high: Upper bounds of the bins. They can be traced.
            params: Values of some parameters. They are named as in a model that contains
                this component alone (``powerlaw_1.alpha``). The other parameters keep their
                current value.
            n_points: Number of evaluations of the continuum in each bin.
        """
        if n_points < 2:
            raise ValueError(f"n_points must be at least 2, got {n_points}.")
        # The values of the parameters: theirs, or those params gives under the names they
        # have in a model of the component alone.
        own = {f"{self._model_name}.{local}": local for local in self.parameters()}
        params = params or {}
        check_known(params, own, type(self).__name__)
        values = {local: p.value for local, p in self.parameters().items()}
        values |= {own[name]: value for name, value in params.items()}
        # Prepared for these bins, unless they are traced.
        traced = isinstance(e_low, jax.core.Tracer) or isinstance(e_high, jax.core.Tracer)
        component = self if traced else self.prepare(e_low, e_high)
        return jnp.asarray(component._photon_flux(EnergyBins(e_low, e_high), values, n_points))


def _overrides(component: AdditiveComponent, name: str) -> bool:
    """Whether the class of ``component`` redefines the ``AdditiveComponent`` method ``name``.

    The base class defines ``continuum``, ``integrated_continuum`` and
    ``cumulative_continuum`` as zeros, so a component can define any of them. The flux only
    calls the methods that the component defines:

    - a method left as zeros is never evaluated, so it adds nothing to the compiled code;
    - ``integrated_continuum`` takes precedence over ``cumulative_continuum``, so a
      component that defines both does not count its flux twice;
    - a component that defines none of them raises an error instead of giving no flux.
    """
    return getattr(type(component), name) is not getattr(AdditiveComponent, name)


class MultiplicativeComponent(ModelComponent):
    """
    Abstract class for multiplicative components.

    A component defines [`factor`][jaxspec.model.abc.MultiplicativeComponent.factor], which
    gives the factor applied to the spectrum at given energies. The model averages this
    factor over each bin. `factor` receives the parameter values as keyword arguments.

    Every multiplicative component accepts a `redshift` $z$. When it is given, `factor`
    describes the factor in the rest frame of the absorber, and the model evaluates it at
    $E(1+z)$.
    """

    type = "multiplicative"
    redshift: Param | None = param(0.0, optional=True)

    def _factor(self, bins: EnergyBins, values: Mapping, n_points: int = 2):
        bins, values, _ = self._rest_frame(bins, values)
        energy = bins.grid(n_points)
        factor = bins.sample(partial(self.factor, **values), n_points)
        bin_width = bins.e_high - bins.e_low
        # The mean over the bin, in energy: a constant factor is itself. A grid written by
        # hand, EnergyGrid(e_low, e_high), may have bins of no width: their factor is 0.
        safe_width = jnp.where(bin_width > 0, bin_width, 1.0)
        avg = jsp.integrate.trapezoid(factor, energy, axis=-1) / safe_width
        return jnp.where(bin_width > 0, avg, 0.0)

    def factor(self, energy: ArrayLike, **values):
        """
        The factor applied to the spectrum at the given energies.

        Parameters:
            energy: The energy at which to compute the factor.
        """
        return jnp.ones_like(energy)


class OperatorComponent(ModelComponent):
    """
    Abstract class for operators.

    An operator transforms the flux of the expression written on its right. It is applied
    with ``@``, as in ``Vbroad() @ (a + b)``. For instance, ``Tbabs() * Vbroad() @ x``
    broadens ``x`` and then absorbs it. ``Vbroad() * x`` and ``x @ Vbroad()`` are refused.

    An operator defines two methods.
    [`transform`][jaxspec.model.abc.OperatorComponent.transform] computes the flux in each
    bin of a grid after the operator, from the flux in each bin of the same grid before it.
    [`input_grid`][jaxspec.model.abc.OperatorComponent.input_grid] returns the grid on which
    the input flux must be computed to get a correct result on a given grid. This grid is
    wider when the operator moves flux across the bounds of the grid, and it is uniform in
    ln E when the operator depends on a velocity.
    """

    type = "operator"

    def input_grid(self, grid: EnergyGrid) -> EnergyGrid:
        """Return the grid on which the input flux must be computed to get a correct result on
        ``grid``."""
        return grid

    def transform(self, flux, grid: EnergyGrid, **values):
        """Return the flux in each bin of ``grid`` after the operator, from the flux in each bin
        before it."""
        return flux
