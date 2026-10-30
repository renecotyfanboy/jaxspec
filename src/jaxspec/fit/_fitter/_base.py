from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING

import arviz as az
import jax
import numpyro

from jax import Array, random
from jax.numpy import concatenate
from numpyro.infer import Predictive

if TYPE_CHECKING:
    from ...forward.model import Model
    from ...result import FitResult


class Fitter(ABC):
    """Base class of the fitters: a forward model and the NumPyro model sampled from it.

    The fitter works on a copy of ``model``, and each result on a copy of its own: editing
    one of them afterwards changes neither the others nor the fits to come. A NumPyro
    model of your own calls ``model`` itself, so the fitter then fits ``model`` as it is
    when ``fit`` runs.

    Parameters:
        model: The forward model to fit.
        numpyro_model: A NumPyro model to sample instead of ``model.numpyro_model``, with
            the signature ``(arrays, observed=True)``. It receives ``model.arrays``, should
            pass them to ``model.forward(values, arrays)`` and declare one
            ``observed.<observation>`` site per observation, conditioned on the data only
            when ``observed`` is true (the predictive draws pass ``observed=False``). Each
            value it gives ``forward`` must be a site named after its parameter, sampled or
            recorded with ``numpyro.deterministic``: the result reads the parameters from
            these sites, for its fluxes and plots.
    """

    def __init__(self, model: Model, numpyro_model: Callable | None = None):
        if numpyro_model is None:
            model = model.copy()
            numpyro_model = model.numpyro_model
        self.model = model
        self.numpyro_model = numpyro_model

    def build_inference_data(
        self,
        posterior_samples,
        num_chains: int = 1,
        num_predictive_samples: int = 1000,
        key: Array | None = None,
    ) -> az.InferenceData:
        """
        Build an [InferenceData][arviz.InferenceData] object from posterior samples.

        The posterior and prior groups leave out the observed sites and the private sites:
        the names starting with "_" (e.g. ``_auto_latent``) that are not parameters of the
        model. The log-likelihood group holds one factor per observation.

        Parameters:
            posterior_samples: the samples from the posterior distribution.
            num_chains: the number of chains used to sample the posterior.
            num_predictive_samples: the number of prior draws per chain.
            key: the random key of the predictive draws.
        """
        arrays = self.model.arrays
        observations = {f"observed.{name}": value for name, value in arrays["data"].items()}
        # Gathered on one device, the (possibly sharded) samples bound the memory of the
        # predictive passes.
        posterior_samples = jax.device_put(posterior_samples, jax.devices()[0])

        keys = random.split(random.key(42) if key is None else key, 2)
        likelihood = numpyro.infer.log_likelihood(self.numpyro_model, posterior_samples, arrays)
        posterior_predictive = Predictive(self.numpyro_model, posterior_samples)(
            keys[0], arrays, observed=False
        )
        # VI draws the guide, which has no deterministic sites: take them from the
        # predictive pass. MCMC and NS already carry theirs.
        posterior_samples = posterior_samples | {
            site: value
            for site, value in posterior_predictive.items()
            if site not in likelihood and site not in posterior_samples
        }
        # A node name may start with "_" too: its parameters are not private.
        parameters = set(self.model.parameters.names)
        posterior_samples = {
            k: v for k, v in posterior_samples.items() if k in parameters or not k.startswith("_")
        }
        # Limited to these sites, the prior pass skips the forward model and the Poisson draws.
        prior = Predictive(
            self.numpyro_model,
            num_samples=num_predictive_samples * num_chains,
            return_sites=list(posterior_samples),
        )(keys[1], arrays, observed=False)

        log_likelihood = {site: value for site, value in likelihood.items() if site in observations}
        if len(log_likelihood) > 1:
            log_likelihood["full"] = concatenate(list(log_likelihood.values()), axis=1)

        def chains(value):
            return value.reshape((num_chains, value.shape[0] // num_chains, *value.shape[1:]))

        return az.from_dict(
            {k: chains(v) for k, v in posterior_samples.items()},
            # In the order of the posterior.
            prior={k: prior[k][None, :] for k in posterior_samples if k in prior},
            posterior_predictive={
                k: chains(v) for k, v in posterior_predictive.items() if k in observations
            },
            log_likelihood={k: chains(v) for k, v in log_likelihood.items()},
            observed_data=observations,
        )

    def _result(self, inference_data) -> FitResult:
        from ...result import FitResult

        return FitResult(self.model.copy(), inference_data)

    @abstractmethod
    def fit(self, **kwargs) -> FitResult: ...
