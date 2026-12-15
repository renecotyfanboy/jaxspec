from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING

import arviz as az
import jax

from jax import Array, random
from jax.numpy import concatenate, pad
from numpyro.handlers import seed, substitute, trace
from numpyro.infer import Predictive
from xarray import DataTree

from ...model.spectral import BATCH

if TYPE_CHECKING:
    from ...forward.model import Model
    from ...result import FitResult

#: Prior draws per chain in the prior group of the results.
_PRIOR_DRAWS = 1000


def _predictive(numpyro_model: Callable, samples: dict, arrays: dict, key: Array):
    """Compute the predictive sites of each posterior draw, and the log-likelihood of each
    output.

    A single run of the model per draw gives both results, and ``BATCH`` draws are run at a
    time. In comparison, NumPyro's `Predictive` and `log_likelihood` each run the model once
    per draw, one draw at a time. Each draw uses the key that `Predictive` would give it, so
    the same counts are drawn.
    """

    def one(key, draw, arrays):
        # As Predictive: the deterministic sites computed again, the others substituted.
        def given(msg):
            return None if msg["type"] == "deterministic" else draw.get(msg["name"])

        model = seed(substitute(numpyro_model, substitute_fn=given), key)
        sites = trace(model).get_trace(arrays, observed=False)
        predictive = {
            name: site["value"]
            for name, site in sites.items()
            if site["type"] == "deterministic"
            or (site["type"] == "sample" and not site["is_observed"] and name not in draw)
        }
        likelihood = {
            f"observed.{name}": sites[f"observed.{name}"]["fn"].log_prob(counts)
            for name, counts in arrays["data"].items()
        }
        return predictive, likelihood

    @jax.jit
    def run(keys, samples, arrays):  # the arrays an argument, never constants
        # Padded to whole batches with the last draw: lax.map would compile the model a
        # second time for the rest.
        draws = len(keys)
        padded = jax.tree.map(
            lambda x: pad(x, [(0, -draws % BATCH)] + [(0, 0)] * (x.ndim - 1), mode="edge"),
            (keys, samples),
        )
        out = jax.lax.map(lambda draw: one(*draw, arrays), padded, batch_size=BATCH)
        return jax.tree.map(lambda x: x[:draws], out)

    draws = len(next(iter(samples.values())))
    return run(random.key_data(random.split(key, draws)), samples, arrays)


class Fitter(ABC):
    """Base class of the fitters. A fitter holds a forward model and the NumPyro model that it
    samples.

    Set up ``model`` completely (paths, priors, values) before creating the fitter.

    Parameters:
        model: The forward model to fit.
        numpyro_model: A NumPyro model to sample instead of ``model.numpyro_model``, with
            the signature ``(arrays, observed=True)``. This model receives ``model.arrays``
            and should pass them to ``model.forward(values, arrays)``. It should declare one
            ``observed.<output>`` site per output (an observation or a lot), with the
            distribution given by the ``likelihood`` of this output. This site is
            conditioned on ``arrays["data"][<output>]`` only when ``observed`` is true: the
            predictive draws pass ``observed=False``, and the log-likelihood of the results
            reads the counts in ``arrays["data"]``. Each value that the model gives to
            ``forward`` must be a site named after its parameter, either sampled or recorded
            with ``numpyro.deterministic``. The result reads the parameters from these
            sites, for its fluxes and plots.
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
        key: Array | None = None,
    ) -> DataTree:
        """
        Build the [DataTree][xarray.DataTree] of a fit from posterior samples, in the form
        that ArviZ reads.

        The DataTree has the following groups:

        - ``posterior``: the free parameters and the derived quantities, with one variable
          per site. The sites whose name starts with "_" are left out (e.g.
          ``_auto_latent``, which NumPyro adds for its own use), unless they are parameters
          of the model.
        - ``prior``: the same variables, drawn from the priors.
        - ``posterior_predictive`` and ``observed_data``: the simulated counts and the
          observed counts of each output (an observation or a lot), named
          ``observed.<output>``.
        - ``log_likelihood``: the log-likelihood of each output, with one value per group of
          channels, named ``observed.<output>``. With several outputs, the variable ``full``
          holds all of them side by side, to compare models over the whole data set.

        The variables of a lot (its counts and the parameters that take one value per
        observation) are labelled with the dims of the lot. The counts have one more
        dimension for the groups, ``<lot>_groups``.

        Parameters:
            posterior_samples: the samples from the posterior distribution.
            num_chains: the number of chains used to sample the posterior.
            key: the random key of the predictive draws.
        """
        arrays = self.model.arrays
        observations = {f"observed.{name}": value for name, value in arrays["data"].items()}
        # Gathered on one device, the (possibly sharded) samples bound the memory of the
        # predictive passes.
        posterior_samples = jax.device_put(posterior_samples, jax.devices()[0])

        keys = random.split(random.key(42) if key is None else key, 2)
        posterior_predictive, log_likelihood = _predictive(
            self.numpyro_model, posterior_samples, arrays, keys[0]
        )
        # VI draws the guide, which has no deterministic sites: take them from the
        # predictive pass. MCMC and NS already carry theirs.
        posterior_samples = posterior_samples | {
            site: value
            for site, value in posterior_predictive.items()
            if site not in observations and site not in posterior_samples
        }
        # A node name may start with "_" too: its parameters are not private.
        parameters = set(self.model.parameters)
        posterior_samples = {
            k: v for k, v in posterior_samples.items() if k in parameters or not k.startswith("_")
        }
        # Limited to these sites, the prior pass skips the forward model and the noise draws.
        prior = Predictive(
            self.numpyro_model,
            num_samples=_PRIOR_DRAWS * num_chains,
            return_sites=list(posterior_samples),
        )(keys[1], arrays, observed=False)

        if len(log_likelihood) > 1:  # a lot has more axes than an observation: flattened
            flat = [value.reshape(len(value), -1) for value in log_likelihood.values()]
            log_likelihood["full"] = concatenate(flat, axis=1)

        def chains(value):
            return value.reshape((num_chains, value.shape[0] // num_chains, *value.shape[1:]))

        # Two parameters of a lot share its axes, and so do its sites, then their groups.
        dims = {name: list(p.dims) for name, p in self.model.parameters.items() if p.dims}
        for name, output in self.model.observations.items():
            if output.dims:
                dims[f"observed.{name}"] = [*output.dims, f"{name}_groups"]

        return az.from_dict(
            {
                "posterior": {k: chains(v) for k, v in posterior_samples.items()},
                # In the order of the posterior.
                "prior": {k: prior[k][None, :] for k in posterior_samples if k in prior},
                "posterior_predictive": {
                    k: chains(v) for k, v in posterior_predictive.items() if k in observations
                },
                "log_likelihood": {k: chains(v) for k, v in log_likelihood.items()},
                "observed_data": observations,
            },
            dims=dims,
        )

    def _result(self, inference_data) -> FitResult:
        from ...result import FitResult

        return FitResult(self.model.copy(), inference_data)

    @abstractmethod
    def fit(self, **kwargs) -> FitResult: ...
