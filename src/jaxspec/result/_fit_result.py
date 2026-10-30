from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import arviz as az
import astropy.cosmology.units as cu
import astropy.units as u
import jax
import numpy as np
import pandas as pd
import xarray as xr

from astropy.cosmology import Cosmology, Planck18
from astropy.units import Unit
from chainconsumer import Chain, ChainConsumer, PlotConfig
from jax.typing import ArrayLike
from scipy.special import gammaln, xlogy

from ..model.abc import integrate
from ..plot import _corner, _predictive
from ..plot._bins import YType

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from ..forward.model import Model


def _plain(attrs: Mapping) -> dict:
    """Attributes compared alike, whether set here or read back from a file."""
    return {k: np.asarray(v).tolist() for k, v in attrs.items()}


class FitResult:
    """
    Container for the result of a fit of a forward model.

    Parameters:
        model: The fitted forward model.
        inference_data: The samples and the predictive checks.
    """

    def __init__(self, model: Model, inference_data: az.InferenceData):
        self.model = model
        self.inference_data = inference_data
        self.observations = model.observations

    @property
    def converged(self) -> bool:
        r"""
        Convergence of the chains as computed by the $\hat{R}$ statistic of the posterior
        variables. Those that cannot vary, such as quantities derived from fixed parameters
        only, have none and are left out.
        """
        rhat = az.rhat(self.inference_data, var_names=self._varying())

        return bool((rhat.to_array() < 1.01).all())

    def _varying(self) -> list[str]:
        """The posterior variables but those that cannot vary: parameters fixed or linked
        to fixed ones only, and quantities derived from such parameters alone, those of one
        component (``derived.<model>.<component>.<name>``) or of a whole spectral model."""
        table = self.model.parameters
        aliases, rows = table.aliases, set(table.constant)
        constant = {name for name, canonical in aliases.items() if canonical in rows}
        models = self.model._spectral_models

        def varies(name):
            if name in aliases:
                return name not in constant
            parts = name.split(".")
            if parts[0] != "derived" or len(parts) < 3 or parts[1] not in models:
                return True
            components = models[parts[1]].components
            chosen = [parts[2]] if parts[2] in components else list(components)
            return any(
                f"{parts[1]}.{c}.{local}" not in constant
                for c in chosen
                for local in components[c].params()
            )

        return [name for name in self.inference_data.posterior if varies(name)]

    @property
    def input_parameters(self) -> dict[str, ArrayLike]:
        """
        The value of every parameter of the model for each draw, keyed by name
        (e.g. ``"src.powerlaw_1.alpha"``), with shape ``(chain, draw, *shape)``.

        Free parameters come from the posterior, fixed ones are repeated, and linked ones
        are computed from the others.
        """
        posterior = self.inference_data.posterior
        leading = (posterior.sizes["chain"], posterior.sizes["draw"])
        return {k: v.reshape(leading + v.shape[1:]) for k, v in self._draws().items()}

    def _draws(self, links: bool = True) -> dict[str, np.ndarray]:
        """The value of every parameter for each draw, ``(chain * draw, *shape)``: free ones
        from the posterior, fixed ones repeated and, with ``links``, linked ones computed."""
        posterior = self.inference_data.posterior
        table = self.model.parameters
        free, linked = set(table.free), set(table.linked)
        missing = sorted(free - set(posterior))
        if missing:
            raise ValueError(
                f"{missing} are free but not in the posterior. A NumPyro model of your own "
                "must record each value it gives model.forward as a site named after its "
                "parameter, e.g. numpyro.deterministic(name, value)."
            )
        n = posterior.sizes["chain"] * posterior.sizes["draw"]
        flat = {
            name: np.reshape(posterior[name].values, (n, *posterior[name].shape[2:]))
            if name in free
            else np.broadcast_to(table[name].value, (n, *np.shape(table[name].value)))
            for name in table.names
            if name not in linked
        }
        if links and linked:
            resolved = jax.vmap(table.resolve_links)(dict(flat))
            flat |= {name: np.asarray(resolved[name]) for name in linked}
        return {name: flat[name] for name in table.names if name in flat}

    def _spectral_model(self, name: str | None):
        """``(name, spectral model)`` for ``name``, or for the only spectral model."""
        models = self.model._spectral_models
        if name is None:
            if len(models) != 1:
                raise ValueError(
                    f"The model has several spectral models {list(models)}: pass model=..."
                )
            name = next(iter(models))
        return name, models[name]

    def _register(self, name: str, value: ArrayLike, band: tuple[float, float], **attrs) -> None:
        """Store the ``(chain, draw)`` values of a quantity of ``band`` with the posterior, as
        ``<name>_<e_min>_<e_max>``. The band and ``attrs``, what else the value depends on,
        are its attributes: a name already taken for other ones raises."""
        e_min, e_max = band
        name = f"{name}_{e_min:g}_{e_max:g}"
        attrs = {"band": band, **attrs}
        posterior = self.inference_data.posterior
        if name in posterior and _plain(posterior[name].attrs) != _plain(attrs):
            raise ValueError(
                f"{name!r} already holds the value for {dict(posterior[name].attrs)}, which its "
                f"name does not tell apart from {attrs}."
            )
        posterior[name] = (("chain", "draw"), value, attrs)

    def _integrated(self, model, e_min, e_max, *, energy, n_points, n_grid):
        """``(name, flux)``: the name of the spectral model ``model`` (optional when there is
        only one), and its photon or energy flux over ``[e_min, e_max]`` for each draw, a
        ``(chain, draw)`` Quantity evaluated from the value of every parameter, links
        included."""
        name, spectral_model = self._spectral_model(model)
        values = self.model.parameters.by_param(self._draws())
        flux = integrate(
            spectral_model, e_min, e_max, values, energy=energy, n_points=n_points, n_grid=n_grid
        )
        posterior = self.inference_data.posterior
        leading = (posterior.sizes["chain"], posterior.sizes["draw"])
        return name, np.asarray(flux).reshape(leading) * (
            (u.keV if energy else u.photon) / u.cm**2 / u.s
        )

    def photon_flux(
        self,
        e_min: float,
        e_max: float,
        unit: Unit = u.photon / u.cm**2 / u.s,
        register: bool = False,
        n_points: int = 5,
        n_grid: int = 1_000,
        model: str | None = None,
    ) -> ArrayLike:
        """
        Compute the unfolded photon flux in a given energy band, for each posterior draw.
        With ``register=True``, the flux is also added to the posterior so that its
        covariance with the parameters can be plotted.

        Parameters:
            e_min: The lower bound of the energy band in observer frame.
            e_max: The upper bound of the energy band in observer frame.
            unit: The unit of the photon flux.
            register: Whether to register the flux with the other posterior parameters.
            n_points: The number of points per bin to use for computing the unfolded spectrum.
            n_grid: The number of grid points to use for computing the unfolded spectrum.
            model: The name of the spectral model (optional when there is only one).
        """
        name, flux = self._integrated(
            model, e_min, e_max, energy=False, n_points=n_points, n_grid=n_grid
        )
        value = flux.to_value(unit)
        if register:
            self._register(f"derived.{name}.photon_flux", value, (e_min, e_max), unit=str(unit))
        return value

    def energy_flux(
        self,
        e_min: float,
        e_max: float,
        unit: Unit = u.erg / u.cm**2 / u.s,
        register: bool = False,
        n_points: int = 5,
        n_grid: int = 1_000,
        model: str | None = None,
    ) -> ArrayLike:
        """
        Compute the unfolded energy flux in a given energy band, for each posterior draw.
        With ``register=True``, the flux is also added to the posterior so that its
        covariance with the parameters can be plotted.

        Parameters:
            e_min: The lower bound of the energy band in observer frame.
            e_max: The upper bound of the energy band in observer frame.
            unit: The unit of the energy flux.
            register: Whether to register the flux with the other posterior parameters.
            n_points: The number of points per bin to use for computing the unfolded spectrum.
            n_grid: The number of grid points to use for computing the unfolded spectrum.
            model: The name of the spectral model (optional when there is only one).
        """
        name, flux = self._integrated(
            model, e_min, e_max, energy=True, n_points=n_points, n_grid=n_grid
        )
        value = flux.to_value(unit)
        if register:
            self._register(f"derived.{name}.energy_flux", value, (e_min, e_max), unit=str(unit))
        return value

    def luminosity(
        self,
        e_min: float,
        e_max: float,
        redshift: float | None = None,
        distance: u.Quantity | None = None,
        observer_frame: bool = True,
        cosmology: Cosmology = Planck18,
        unit: Unit = u.erg / u.s,
        register: bool = False,
        n_points: int = 5,
        n_grid: int = 1_000,
        model: str | None = None,
    ) -> ArrayLike:
        r"""
        Compute the luminosity of the source in a given energy band, for each posterior draw,
        from its redshift or its distance. With ``register=True``, the luminosity is also
        added to the posterior so that its covariance with the parameters can be plotted.

        The luminosity is $4 \pi D_L^2$ times the flux observed in the band. With a band in
        the observer frame, this is the luminosity emitted between $E_\min(1 + z)$ and
        $E_\max(1 + z)$ in the frame of the source. With ``observer_frame=False``, it is the
        one emitted between $E_\min$ and $E_\max$ in the frame of the source (the band is
        divided by $1 + z$ before integrating, as XSPEC's ``lumin`` does).

        Parameters:
            e_min: The lower bound of the energy band, in the frame given by
                ``observer_frame``.
            e_max: The upper bound of the energy band, in the frame given by
                ``observer_frame``.
            redshift: The redshift of the source. Incompatible with distance.
            distance: The distance of the source (multiplied by an astropy.unit). Incompatible with redshift.
            observer_frame: Whether the band is in the observer frame, or in the frame of
                the source.
            cosmology: Chosen cosmology.
            unit: The unit of the luminosity.
            register: Whether to register the luminosity with the other posterior parameters.
            n_points: The number of points per bin to use for computing the unfolded spectrum.
            n_grid: The number of grid points to use for computing the unfolded spectrum.
            model: The name of the spectral model (optional when there is only one).
        """
        if redshift is None and distance is None:
            raise ValueError("Either redshift or distance must be specified.")

        if distance is not None:
            if redshift is not None:
                raise ValueError("Redshift must be None as a distance is specified.")
            redshift = distance.to(
                cu.redshift, cu.redshift_distance(cosmology, kind="luminosity")
            ).value

        shift = 1.0 if observer_frame else 1.0 / (1 + redshift)
        name, flux = self._integrated(
            model, e_min * shift, e_max * shift, energy=True, n_points=n_points, n_grid=n_grid
        )
        value = np.asarray(
            (flux * (4 * np.pi * cosmology.luminosity_distance(redshift) ** 2)).to(unit)
        )

        if register:
            self._register(
                f"derived.{name}.luminosity",
                value,
                (e_min, e_max),
                frame="observer" if observer_frame else "source",
                redshift=float(redshift),
                unit=str(unit),
                cosmology=str(cosmology),
            )

        return value

    def to_chain(self, name: str) -> Chain:
        """
        Return a ChainConsumer Chain of the scalar posterior variables (sampled
        parameters and ``derived.*`` quantities), one column per name. Linked parameters,
        computed from others, and the quantities that cannot vary are left out.

        Parameters:
            name: The name of the chain.
        """
        linked = set(self.model.parameters.linked)
        posterior = self.inference_data.posterior
        columns = [key for key in self._varying() if posterior[key].ndim == 2 and key not in linked]
        df = pd.DataFrame({key: posterior[key].values.reshape(-1) for key in columns})
        return Chain(samples=df, name=name)

    @property
    def log_likelihood(self) -> xr.Dataset:
        """
        Return the log_likelihood of each observation
        """
        log_likelihood = az.extract(self.inference_data, group="log_likelihood")
        dimensions_to_reduce = [
            coord for coord in log_likelihood.coords if coord not in ["sample", "draw", "chain"]
        ]
        return log_likelihood.sum(dimensions_to_reduce)

    @property
    def c_stat(self):
        r"""
        Return the C-statistic of the model

        The C-statistic is defined as:

        $$ C = 2 \sum_{i} M - D*log(M) + D*log(D) - D $$
        or
        $$ C = 2 \sum_{i} M - D*log(M)$$
        for bins with no counts

        """
        observed_data = self.inference_data.observed_data
        log_likelihood = self.log_likelihood
        c_stat: dict[str, xr.DataArray] = {}

        for var_name, data in observed_data.data_vars.items():
            constant = (gammaln(data + 1) - xlogy(data, data) + data).sum()
            c_stat[var_name] = -2 * (log_likelihood[var_name] + constant)

        if len(c_stat) > 1:
            c_stat["full"] = xr.concat(list(c_stat.values()), dim="_cstat_component").sum(
                "_cstat_component"
            )

        return xr.Dataset(c_stat)

    def plot_ppc(
        self,
        *,
        components: bool | Sequence[str] | Mapping[str, str] = False,
        background: bool = True,
        residuals: Literal["sigma", "ratio"] = "sigma",
        y_type: YType = "countrate_density",
        x_unit: str | u.Unit = "keV",
        scale: Literal["linear", "semilogx", "semilogy", "loglog"] = "loglog",
        n_sigmas: int = 1,
        step: bool = False,
        min_counts: int | None = None,
        grouping: int | None = None,
    ) -> list[Figure]:
        """
        Plot the posterior predictive counts of every observation against its data, one
        figure each. The options are those of
        [`plot_ppc`][jaxspec.plot.plot_ppc], which draws one observation into axes of
        your own.

        Parameters:
            components: The parts of the model drawn apart: ``True`` for every additive
                component, or their names (``"<model>.<component>"``, or the name of a
                source), as a list or as a mapping to their legend labels. Each figure
                draws the names that reach its observation.
            background: Draw the backgrounds, summed.
            residuals: ``"sigma"`` or ``"ratio"`` (data over model).
            y_type: ``"counts"``, ``"countrate"``, ``"countrate_density"``,
                ``"photon_flux"`` or ``"photon_flux_density"``.
            x_unit: The unit of the x axis, an energy, a wavelength or a frequency.
            scale: ``"linear"``, ``"semilogx"``, ``"semilogy"`` or ``"loglog"``.
            n_sigmas: The number of bands around the model.
            step: Draw the data and the residuals as step lines rather than points.
            min_counts: Merge adjacent groups until each has this many observed counts.
            grouping: Merge groups by this many. Exclusive with ``min_counts``.

        Returns:
            One figure per observation of the model.
        """
        return _predictive._plot_all(
            self,
            components=components,
            background=background,
            residuals=residuals,
            y_type=y_type,
            x_unit=x_unit,
            scale=scale,
            n_sigmas=n_sigmas,
            step=step,
            min_counts=min_counts,
            grouping=grouping,
        )

    def table(self) -> str:
        r"""
        Return a formatted $\LaTeX$ table of the results of the fit.
        """

        consumer = ChainConsumer()
        consumer.add_chain(self.to_chain("Model"))

        return consumer.analysis.get_latex_table(caption="Fit result", label="tab:results")

    def plot_corner(
        self,
        config: PlotConfig | None = None,
        **kwargs: Any,
    ) -> Figure:
        """
        Plot the corner plot of the posterior distribution of the parameters, with ChainConsumer.
        The same as [`plot_corner`][jaxspec.plot.plot_corner].

        Parameters:
            config: The configuration of the plot. By default, no LaTeX, no summary and
                labels of size 12.
            **kwargs: Additional arguments passed to ChainConsumer.plotter.plot. Some useful parameters are :
                - columns : list of parameters to plot.
        """
        return _corner.plot_corner(self, config, **kwargs)
