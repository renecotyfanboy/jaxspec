from __future__ import annotations

import re

from typing import TYPE_CHECKING

import jax

from jax import random
from numpyro.primitives import Messenger

from ._base import Fitter

if TYPE_CHECKING:
    from ...result import FitResult


#: The bits of jaxns' termination reason that are no convergence: a budget spent (max
#: samples, max likelihood evaluations) or a failure (efficiency too low, live points on a
#: plateau, no seed points left). Any other bit is a criterion reached.
_BUDGET = 1 << 0 | 1 << 4
_FAILURE = 1 << 6 | 1 << 7 | 1 << 10


def _converged(reason: int) -> bool:
    """Whether jaxns stopped because it reached a convergence criterion, without any failure."""
    return bool(reason & ~(_BUDGET | _FAILURE)) and not reason & _FAILURE


def _sanitise_name(name: str) -> str:
    """Turn ``name`` into a Python identifier."""
    sanitised = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if sanitised and sanitised[0].isdigit():
        sanitised = "_" + sanitised
    return sanitised


class _RenameSites(Messenger):
    """Numpyro effect handler that turns the names of the latent sample sites into
    identifiers, as jaxns requires. The handler keeps the original name of each renamed
    site in ``original``.

    The other sites keep their names.
    """

    def __init__(self, fn):
        super().__init__(fn)
        self.original: dict[str, str] = {}

    def process_message(self, msg):
        if msg["type"] == "sample" and not msg["is_observed"]:
            safe = _sanitise_name(msg["name"])
            self.original[safe], msg["name"] = msg["name"], safe


class NSFitter(Fitter):
    r"""
    Fit a model using the Nested Sampling algorithm via
    [`jaxns`](https://jaxns.readthedocs.io/en/latest/) through the
    [`numpyro.contrib.nested_sampling.NestedSampler`][] wrapper.

    Because `jaxns` requires sample-site names to be valid Python identifiers,
    this fitter transparently renames sites that contain characters such as
    ``.`` (e.g. ``src.powerlaw_1.alpha``) before passing
    the model to the nested sampler, and maps them back afterwards.

    !!! info
        Ensure the prior distributions cover a large enough volume for the
        algorithm to yield proper results.
    """

    def fit(
        self,
        rng_key: int = 0,
        num_samples: int = 1000,
        num_live_points: int = 1000,
        plot_diagnostics: bool = False,
        termination_kwargs: dict | None = None,
        constructor_kwargs: dict | None = None,
        verbose: bool = True,
    ) -> FitResult:
        """
        Fit the model to the data using the Phantom-Powered nested sampling algorithm.

        Parameters:
            rng_key: the seed of the sampler and of the predictive draws.
            num_samples: the number of posterior samples to draw.
            num_live_points: the number of live points used by the NS algorithm.
            plot_diagnostics: whether to plot the diagnostics of the NS algorithm.
            termination_kwargs: keyword arguments forwarded to the jaxns termination
                criterion.
            constructor_kwargs: extra keyword arguments forwarded to
                ``jaxns.DefaultNestedSampler``.
            verbose: whether to print progress.

        Returns:
            A [`FitResult`][jaxspec.result.FitResult] instance. Its `inference_data.attrs`
                hold the log-evidence (`log_Z_mean`, `log_Z_uncert`), the statistics of the
                run, and whether the run `converged`.
        """
        from numpyro.contrib.nested_sampling import NestedSampler

        arrays = self.model.arrays
        wrapped_model = _RenameSites(self.numpyro_model)

        run_key, draw_key, predictive_key = random.split(random.key(rng_key), 3)

        constructor_kwargs = dict(
            verbose=verbose,
            difficult_model=True,
            max_samples=1e5,
            parameter_estimation=True,
            gradient_guided=False,
            # A single device supports likelihood arrays with any number of bins.
            devices=jax.devices()[:1],
            num_live_points=num_live_points,
        ) | (constructor_kwargs or {})

        ns = NestedSampler(
            wrapped_model,
            constructor_kwargs=constructor_kwargs,
            termination_kwargs=termination_kwargs or {},
        )

        ns.run(run_key, arrays)

        if plot_diagnostics:
            ns.diagnostics()

        posterior = ns.get_samples(draw_key, num_samples=num_samples)

        posterior = {wrapped_model.original.get(k, k): v for k, v in posterior.items()}

        inference_data = self.build_inference_data(posterior, num_chains=1, key=predictive_key)

        results = ns._results
        inference_data.attrs.update(
            log_Z_mean=float(results.log_Z_mean),
            log_Z_uncert=float(results.log_Z_uncert),
            ESS=float(results.ESS),
            H_mean=float(results.H_mean),
            total_num_samples=int(results.total_num_samples),
            total_num_likelihood_evaluations=int(results.total_num_likelihood_evaluations),
            converged=int(_converged(int(results.termination_reason))),  # netCDF: no bool
        )

        return self._result(inference_data)
