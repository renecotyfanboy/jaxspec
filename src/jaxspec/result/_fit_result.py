from __future__ import annotations

import functools

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

import arviz as az
import astropy.units as u
import numpy as np
import pandas as pd

from astropy.cosmology import Cosmology, Planck18
from astropy.units import Unit
from chainconsumer import Chain, ChainConsumer, PlotConfig
from jax.typing import ArrayLike
from xarray import DataTree, Variable

from ..forward.observation import _saturated
from ..graph.param import Param
from ..model.spectral import _as_model, integrate
from ..plot import _corner, _predictive
from ._readers import Expected, Reader

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from ..forward.model import Model
    from ..model.abc import ModelComponent
    from ..model.spectral import SpectralModel


def _plain(attrs: Mapping) -> dict:
    """Convert attributes to plain Python values, so that attributes set here and attributes
    read back from a file compare equal."""
    return {k: np.asarray(v).tolist() for k, v in attrs.items()}


class FitResult:
    """
    Container for the result of a fit of a forward model.

    The results for an observation, a lot, an observation of a lot or a parameter are read
    by passing the object itself: ``result.predictive.of(lot[7])``,
    ``result.posterior.of(param)`` (see `predictive`). A result loaded from a file has its
    own objects, which must be used instead: ``result.observations["pulses"][7]``.

    Parameters:
        model: The fitted forward model.
        inference_data: The samples and the predictive checks.
    """

    def __init__(self, model: Model, inference_data: DataTree):
        self.model = model
        self.inference_data = inference_data
        self.observations = model.observations
        # The parameters as they were fitted: what is free, and the value of what is fixed,
        # kept here since a Param can be set again later.
        self._parameters = dict(model.parameters)
        # A NumPyro model of one's own may sample a parameter that has no prior here.
        self._free = [
            name
            for name, p in self._parameters.items()
            if p.prior is not None or name in inference_data.posterior
        ]
        self._fixed = {
            name: np.array(p.value)
            for name, p in self._parameters.items()
            if name not in self._free
        }

    @property
    def converged(self) -> bool:
        r"""
        Whether the fit converged. The criterion depends on the fitter:

        - MCMC: the chains agree, i.e. $\hat{R} < 1.01$ for each posterior variable. The
          variables that cannot vary, such as the quantities derived from fixed parameters
          only, have no $\hat{R}$ and are left out.
        - VI: the loss has stopped moving. Its mean over the last tenth of the steps is
          within 1 of its mean over the previous tenth.
        - NS: the sampler stopped because it reached a convergence criterion. It did not
          stop because its budget was spent (`max_samples`, the likelihood evaluations),
          nor because of a failure.

        When ``inference_data.attrs`` has no ``converged`` entry, the MCMC criterion is used.
        """
        if "converged" in self.inference_data.attrs:
            return bool(self.inference_data.attrs["converged"])
        rhat = az.rhat(self.inference_data, var_names=self._varying())
        # Each variable apart: gathered in one array, their axes would be crossed.
        return all(bool((value < 1.01).all()) for value in rhat.data_vars.values())

    def _varying(self) -> list[str]:
        """The posterior variables that can vary. The variables left out are the fixed
        parameters and the quantities derived from fixed parameters only. A derived quantity
        depends either on the parameters of one component
        (``derived.<model>.<component>.<name>``) or on the parameters of a whole spectral
        model."""
        free = {self._parameters[name] for name in self._free}
        models = self.model.spectral_models

        def varies(name):
            if name in self._parameters:
                return name in self._free
            parts = name.split(".")
            if parts[0] != "derived" or len(parts) < 3 or parts[1] not in models:
                return True
            components = models[parts[1]].components
            chosen = [parts[2]] if parts[2] in components else list(components)
            return any(p in free for c in chosen for p in components[c].parameters().values())

        return [name for name in self.inference_data.posterior if varies(name)]

    @property
    def input_parameters(self) -> dict[str, ArrayLike]:
        """
        The value of every parameter of the model for each draw, keyed by name
        (e.g. ``"src.powerlaw_1.alpha"``), with shape ``(chain, draw, *shape)``.

        The values of the free parameters come from the posterior, and the values of the
        fixed parameters are repeated for each draw.
        """
        leading = self._leading
        return {k: v.reshape(leading + v.shape[1:]) for k, v in self._draws().items()}

    @property
    def _leading(self) -> tuple[int, int]:
        """The leading axes of every value read from the fit: ``(chain, draw)``."""
        posterior = self.inference_data.posterior
        return posterior.sizes["chain"], posterior.sizes["draw"]

    def _draws(self) -> dict[str, np.ndarray]:
        """The value of every parameter for each draw, with shape ``(chain * draw, *shape)``.
        The free parameters come from the posterior, and the fixed parameters are repeated."""
        posterior = self.inference_data.posterior
        missing = sorted(set(self._free) - set(posterior))
        if missing:
            raise ValueError(
                f"{missing} are free but not in the posterior. A NumPyro model of your own "
                "must record each value it gives model.forward as a site named after its "
                "parameter, e.g. numpyro.deterministic(name, value)."
            )
        n = int(np.prod(self._leading))
        return {
            name: np.reshape(posterior[name].values, (n, *posterior[name].shape[2:]))
            if name in self._free
            else np.broadcast_to(self._fixed[name], (n, *np.shape(self._fixed[name])))
            for name in self._parameters
        }

    def _spectral_model(self, model) -> tuple[str | None, SpectralModel]:
        """Return ``(name, spectral model)`` for ``model``. ``model`` is the name of a spectral
        model of the fit (None for the only one), or a model written with the components of
        the fit. Such a model has a name only if it was given one."""
        models = self.model.spectral_models
        if model is None:
            if len(models) != 1:
                raise ValueError(
                    f"The model has several spectral models {list(models)}: pass model=..."
                )
            model = next(iter(models))
        if isinstance(model, str):
            return model, models[model]
        model = _as_model(model)
        return model.name, model._with_name

    def _register(
        self, name: str, value: ArrayLike, band: tuple[float, float], dims=(), **attrs
    ) -> None:
        """Store the values of a quantity computed in ``band`` with the posterior, as
        ``<name>_<e_min>_<e_max>``. The values have the shape ``(chain, draw, *dims)``,
        where ``dims`` are the dims of a lot. The band and ``attrs``, which are the other
        things that the value depends on, become the attributes of the variable. An error is
        raised when the name is already used with other attributes."""
        e_min, e_max = band
        name = f"{name}_{e_min:g}_{e_max:g}"
        attrs = {"band": band, **attrs}
        posterior = self.inference_data.posterior
        if name in posterior and _plain(posterior[name].attrs) != _plain(attrs):
            raise ValueError(
                f"{name!r} already holds the value for {dict(posterior[name].attrs)}, which its "
                f"name does not tell apart from {attrs}."
            )
        # A DataTree takes a tuple for something else: a Variable, not (dims, value, attrs).
        posterior[name] = Variable(("chain", "draw", *dims), value, attrs)

    def _integrated(self, model, e_min, e_max, *, energy, register):
        """Return ``(name, flux, dims)`` for the spectral model ``model`` (see `flux`).
        ``name`` is the name of the model. ``flux`` is its photon or energy flux over
        ``[e_min, e_max]`` for each draw: a Quantity of shape ``(chain, draw, *lot)``,
        evaluated from the value of every parameter. ``dims`` are the dims of the lot when
        the parameters of the model take one value per observation of a lot."""
        name, spectral_model = self._spectral_model(model)
        if register and name is None:
            raise ValueError(
                "Name the model to register its flux: `(a + b).named('disks')` gives "
                "`derived.disks.<quantity>_<e_min>_<e_max>`."
            )
        values = {self._parameters[name]: v for name, v in self.input_parameters.items()}
        flux = np.asarray(integrate(spectral_model, e_min, e_max, values, energy=energy))
        dims = next(
            (
                param.dims
                for component in spectral_model.components.values()
                for param in component.parameters().values()
                if param.dims
            ),
            (),
        )
        return name, flux * ((u.keV if energy else u.photon) / u.cm**2 / u.s), dims

    def flux(
        self,
        e_min: float,
        e_max: float,
        unit: Unit = u.erg / u.cm**2 / u.s,
        model: str | SpectralModel | ModelComponent | None = None,
        register: bool = False,
    ) -> ArrayLike:
        """
        Compute the unfolded flux in a given energy band, for each posterior draw. The
        result is a photon flux when ``unit`` counts photons (``u.photon / u.cm**2 / u.s``),
        and an energy flux otherwise.

        ``model`` may be any model written with the components of the fit. These components
        then take their posterior values. For instance, the flux of two components without
        their absorption is ``result.flux(0.3, 10, model=disk_1 + disk_2)``.

        Parameters:
            e_min: The lower bound of the energy band in observer frame.
            e_max: The upper bound of the energy band in observer frame.
            unit: The unit of the flux, which determines whether the flux is in photons or
                in energy.
            model: The name of a spectral model of the fit (optional when there is only
                one), or a spectral model or a component written with the components of the
                fit.
            register: Whether to add the flux to the posterior, so that its covariance with
                the parameters can be plotted. The flux is added as
                ``derived.<model>.photon_flux_<e_min>_<e_max>`` or
                ``derived.<model>.energy_flux_<e_min>_<e_max>``. A model passed as an object
                (not by its name) must be named: ``(disk_1 + disk_2).named("disks")``.
        """
        energy = not Unit(unit).is_equivalent(u.photon / u.cm**2 / u.s)
        name, flux, dims = self._integrated(model, e_min, e_max, energy=energy, register=register)
        value = flux.to_value(unit)
        if register:
            kind = "energy" if energy else "photon"
            self._register(
                f"derived.{name}.{kind}_flux", value, (e_min, e_max), dims, unit=str(unit)
            )
        return value

    def luminosity(
        self,
        e_min: float,
        e_max: float,
        redshift: float | Param | None = None,
        distance: u.Quantity | None = None,
        frame: Literal["source", "observer"] = "source",
        cosmology: Cosmology = Planck18,
        unit: Unit = u.erg / u.s,
        model: str | SpectralModel | ModelComponent | None = None,
        register: bool = False,
    ) -> ArrayLike:
        r"""
        Compute the luminosity of the source in a given energy band, for each posterior draw,
        from its redshift or its distance.

        The luminosity is $4 \pi D_L^2$ times the flux observed in the band. By default, the
        band is given in the frame of the source: the result is the luminosity emitted
        between $E_\min$ and $E_\max$ in this frame. To do so, the band is divided by
        $1 + z$ before the integration, as XSPEC's ``lumin`` does. With
        ``frame="observer"``, the band is integrated as given. The result is then the
        luminosity emitted between $E_\min(1 + z)$ and $E_\max(1 + z)$ in the frame of the
        source. A ``distance`` is meant for a nearby source: it is used as $D_L$, and the
        band is not shifted.

        As for `flux`, ``model`` may be any model written with the components of the fit.
        For instance, ``result.luminosity(0.3, 10, redshift=0.01, model=disk_1 + disk_2)``
        is the luminosity of two components without their absorption.

        Parameters:
            e_min: The lower bound of the energy band, in the frame given by ``frame``.
            e_max: The upper bound of the energy band, in the frame given by ``frame``.
            redshift: The redshift of the source, or the parameter of the fit that holds
                it (``apec.redshift``). For a parameter, the method uses its value, or its
                posterior when it is free: each draw then has its own distance and its own
                band. Incompatible with distance.
            distance: The luminosity distance of a nearby source, with its unit
                (``8 * u.kpc``). Incompatible with redshift.
            frame: The frame of the band: the frame of the source, or the frame of the
                observer.
            cosmology: Chosen cosmology.
            unit: The unit of the luminosity.
            model: The name of a spectral model of the fit (optional when there is only
                one), or a spectral model or a component written with the components of the
                fit.
            register: Whether to add the luminosity to the posterior, as
                ``derived.<model>.luminosity_<e_min>_<e_max>`` (see `flux`).
        """
        if redshift is None and distance is None:
            raise ValueError("Either redshift or distance must be specified.")
        if distance is not None and redshift is not None:
            raise ValueError("Redshift must be None as a distance is specified.")

        # Converted to a redshift and back, a distance under 43 pc would fail (z < 1e-8).
        if distance is None:
            if isinstance(redshift, Param):  # one redshift per draw
                site = next((n for n, p in self._parameters.items() if p is redshift), None)
                if site is None:
                    raise ValueError("This redshift is not a parameter of the fit.")
                redshift, given = self.input_parameters[site], {"redshift": site}
            else:
                given = {"redshift": float(redshift)}
            shift = {"observer": 1.0, "source": 1.0 / (1 + redshift)}[frame]
            d_l = cosmology.luminosity_distance(redshift)  # (chain, draw), or one number
        else:
            shift, d_l, given = 1.0, distance, {"distance": str(distance)}
        name, flux, dims = self._integrated(
            model, e_min * shift, e_max * shift, energy=True, register=register
        )
        value = np.asarray((flux * (4 * np.pi * d_l**2)).to(unit))

        if register:
            self._register(
                f"derived.{name}.luminosity",
                value,
                (e_min, e_max),
                dims,
                frame=frame,
                **given,
                unit=str(unit),
                cosmology=str(cosmology),
            )

        return value

    def to_chain(self, name: str) -> Chain:
        """
        Return a ChainConsumer Chain of the scalar posterior variables (sampled
        parameters and ``derived.*`` quantities), with one column per name. The quantities
        that cannot vary are left out. The quantities with one value per observation of a
        lot are left out too (read them with `posterior`).

        Parameters:
            name: The name of the chain.
        """
        posterior = self.inference_data.posterior
        columns = [key for key in self._varying() if posterior[key].ndim == 2]
        df = pd.DataFrame({key: posterior[key].values.reshape(-1) for key in columns})
        return Chain(samples=df, name=name)

    def _outputs(self, group: str, lead: int = 2) -> Reader:
        """A reader of the sites of the outputs in ``group`` of the inference data, by output."""
        data = getattr(self.inference_data, group)
        sites = {name: f"observed.{name}" for name in self.model.observations}
        arrays = {name: data[site].values for name, site in sites.items() if site in data}
        return Reader(arrays, self.model._place, lead)

    @property
    def predictive(self) -> Reader:
        """
        The posterior predictive counts of each draw. They are read by passing the object
        itself to ``of``, and they have the shape ``(chain, draw, groups)`` for an
        observation:

        ```python
        result.predictive.of(pn)
        result.predictive.of(lot)          # (chain, draw, *lot, groups)
        result.predictive.of(lot[3, 4])    # one observation of the lot
        ```

        `expected`, `log_likelihood`, `observed` and `statistic` are read in the same way.
        `posterior` is read by passing a parameter.
        """
        return self._outputs("posterior_predictive")

    @functools.cached_property
    def expected(self) -> Expected:
        """
        The expected counts of each draw, without the noise. They are read like
        `predictive`: ``result.expected.of(obs)``. With ``.of(obs, components=True)``, the
        counts are returned for each contribution, as ``{label: counts}``. The counts are
        computed only for the object that is read.
        """
        return Expected(self)

    @property
    def log_likelihood(self) -> Reader:
        """
        The log-likelihood of each group, for each draw. ``.of(obs)`` has the shape
        ``(chain, draw, groups)``. ``.total()`` sums over all the groups of all the
        observations, and has the shape ``(chain, draw)``.
        """
        return self._outputs("log_likelihood")

    @property
    def observed(self) -> Reader:
        """The observed counts per group: ``.of(obs)`` has the shape ``(groups,)``."""
        return self._outputs("observed_data", lead=0)

    @property
    def posterior(self) -> Reader:
        """
        The value of each parameter for each draw. It is read by passing the parameter
        itself: ``result.posterior.of(param)`` has the shape ``(chain, draw, *shape)``. A
        parameter of a lot has one value per observation, with the shape
        ``(chain, draw, *lot)``. The values of the fixed parameters are repeated.
        """
        names = {param: name for name, param in self._parameters.items()}
        return Reader(self.input_parameters, lambda param: (names[param], ()))

    @property
    def statistic(self) -> Reader:
        r"""
        The fit statistic of each observation, for each draw. It is the C-statistic for a
        Poisson likelihood, and $\chi^2$ for a Gaussian likelihood. ``.of(obs)`` has the
        shape ``(chain, draw)``. ``.of(lot)`` gives one value per observation of the lot,
        with the shape ``(chain, draw, *lot)``. ``.total()`` sums all of them, which gives
        the total fit statistic.

        Both statistics are $-2 \log(L / L_{\text{max}})$, summed over the groups $i$, for
        observed counts $D_i$, expected counts $M_i$ and errors $\sigma_i$:

        $$ C = 2 \sum_{i} M_i - D_i \log M_i + D_i \log D_i - D_i $$

        ($D_i \log D_i = 0$ for a group without counts), and

        $$ \chi^2 = \sum_{i} \left( \frac{D_i - M_i}{\sigma_i} \right)^2 $$
        """
        observed, arrays = self.observed, {}
        for output, value in self.log_likelihood.arrays.items():
            best = _saturated(observed.arrays[output], self.observations[output].grouped_errors)
            arrays[output] = -2 * (value.sum(-1) - best.sum(-1))
        return Reader(arrays, self.model._place)

    def plot_ppc(self, **options) -> list[Figure]:
        """
        Plot the posterior predictive counts of every observation against its data, with
        one figure per observation. The observations of the lots are included.

        The options are those of [`plot_ppc`][jaxspec.plot.plot_ppc], which draws a single
        observation into your own axes. Each figure draws the ``components`` and the
        ``background`` that reach its observation. An observation without response (a
        background fitted with the source) shows its count rate when a photon flux is
        asked.
        """
        return _predictive._plot_all(self, **options)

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
        [`plot_corner_comparison`][jaxspec.plot.plot_corner_comparison] draws several fits.

        Parameters:
            config: The configuration of the plot. By default, no LaTeX, no summary and
                labels of size 12.
            **kwargs: Additional arguments passed to ChainConsumer.plotter.plot. Some useful parameters are :
                - columns : list of parameters to plot.
        """
        return _corner.plot_corner_comparison({"Results": self}, config, **kwargs)
