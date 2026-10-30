from __future__ import annotations

import re

from typing import TYPE_CHECKING

import jax

from jax import random
from numpyro.primitives import Messenger

from ._base import Fitter

if TYPE_CHECKING:
    from ...result import FitResult


def _sanitise_name(name: str) -> str:
    """Turn ``name`` into a Python identifier."""
    sanitised = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if sanitised and sanitised[0].isdigit():
        sanitised = "_" + sanitised
    return sanitised


def _build_name_mapping(names: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    """Build bijective mappings *original → sanitised* and *sanitised → original*.

    Raises ``ValueError`` if two distinct original names would collide after
    sanitisation.
    """
    original_to_safe: dict[str, str] = {}
    safe_to_original: dict[str, str] = {}

    for name in names:
        safe = _sanitise_name(name)
        if safe in safe_to_original:
            raise ValueError(
                f"Name collision after sanitisation: both '{safe_to_original[safe]}' "
                f"and '{name}' map to '{safe}'."
            )
        original_to_safe[name] = safe
        safe_to_original[safe] = name

    return original_to_safe, safe_to_original


def _collect_site_names(model, *args) -> list[str]:
    """Trace a numpyro model and return the names of its latent sample sites."""
    from numpyro.handlers import seed, trace

    model_trace = trace(seed(model, random.PRNGKey(0))).get_trace(*args)
    return [
        site["name"]
        for site in model_trace.values()
        if site["type"] == "sample" and not site["is_observed"]
    ]


class _RenameSites(Messenger):
    """Numpyro effect handler that renames the sample sites found in *name_map*.

    Other sites keep their names: the nested sampler only needs the latent sample sites to
    be identifiers.
    """

    def __init__(self, fn, name_map: dict[str, str]):
        super().__init__(fn)
        self._name_map = name_map

    def process_message(self, msg):
        if msg["type"] == "sample":
            msg["name"] = self._name_map.get(msg["name"], msg["name"])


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
            rng_key: the random key used to initialize the sampler.
            num_samples: the number of posterior samples to draw.
            num_live_points: the number of live points used by the NS algorithm.
            plot_diagnostics: whether to plot the diagnostics of the NS algorithm.
            termination_kwargs: keyword arguments forwarded to the jaxns termination
                criterion.
            constructor_kwargs: extra keyword arguments forwarded to
                ``jaxns.DefaultNestedSampler``.
            verbose: whether to print progress.

        Returns:
            A [`FitResult`][jaxspec.result.FitResult] instance, whose
                `inference_data.attrs` hold the log-evidence (`log_Z_mean`, `log_Z_uncert`)
                and the statistics of the run.
        """
        from numpyro.contrib.nested_sampling import NestedSampler

        arrays = self.model.arrays
        original_to_safe, safe_to_original = _build_name_mapping(
            _collect_site_names(self.numpyro_model, arrays)
        )
        wrapped_model = _RenameSites(self.numpyro_model, original_to_safe)

        keys = random.split(random.PRNGKey(rng_key), 4)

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

        ns.run(keys[0], arrays)

        if plot_diagnostics:
            ns.diagnostics()

        posterior = ns.get_samples(keys[1], num_samples=num_samples)

        posterior = {safe_to_original.get(k, k): v for k, v in posterior.items()}

        inference_data = self.build_inference_data(posterior, num_chains=1)

        results = ns._results
        inference_data.attrs.update(
            log_Z_mean=float(results.log_Z_mean),
            log_Z_uncert=float(results.log_Z_uncert),
            ESS=float(results.ESS),
            H_mean=float(results.H_mean),
            total_num_samples=int(results.total_num_samples),
            total_num_likelihood_evaluations=int(results.total_num_likelihood_evaluations),
        )

        return self._result(inference_data)
