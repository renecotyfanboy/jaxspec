from __future__ import annotations

import jax
import jax.numpy as jnp
import numpyro.distributions as dist

from jax import random
from numpyro.primitives import Messenger

from ...result import FitResult
from ._base import Fitter


class _RejectNaN(Messenger):
    """Numpyro effect handler that gives a likelihood of zero to the parameters for which the
    log-likelihood is NaN (e.g. a `Band` with ``alpha1 < alpha2``).

    blackjax discards a point of zero likelihood, but a NaN among its live points stops the run.
    """

    def process_message(self, msg):
        if msg["type"] == "sample" and msg["is_observed"]:
            log_prob = msg["fn"].log_prob(msg["value"])
            msg["fn"] = dist.Unit(jnp.where(jnp.isnan(log_prob), -jnp.inf, log_prob))
            msg["value"] = msg["fn"].sample(None)


class NSFitter(Fitter):
    """
    Fit a model using nested slice sampling
    ([Yallup et al. 2026](https://arxiv.org/abs/2601.23252)). The sampler comes from
    [`blackjax`](https://blackjax-devs.github.io/blackjax/), and
    [`blackro`](https://juanitorduz.github.io/blackro/) runs it on the NumPyro model.

    `blackro` is not installed with `jaxspec`. Install it with `pip install blackro`.

    !!! info
        Ensure the prior distributions cover a large enough volume for the
        algorithm to yield proper results.
    """

    def fit(
        self,
        rng_key: int = 0,
        num_samples: int = 1000,
        num_live_points: int = 1000,
        nss_kwargs: dict | None = None,
    ) -> FitResult:
        """
        Fit the model to the data using nested slice sampling.

        Parameters:
            rng_key: the seed of the sampler and of the predictive draws.
            num_samples: the number of posterior samples to draw.
            num_live_points: the number of live points used by the NS algorithm.
            nss_kwargs: additional arguments to pass to the sampler, such as `tolerance`,
                `max_iterations` (5000 by default) or `num_inner_steps`. See
                [`blackro.nss`](https://juanitorduz.github.io/blackro/reference/ns.nss.html)
                for more details.

        Returns:
            A [`FitResult`][jaxspec.result.FitResult] instance. Its `inference_data.attrs`
                hold the log-evidence (`log_Z_mean`, `log_Z_uncert`), the effective sample size
                (`ESS`) and the number of iterations (`num_iterations`).
                `log_Z_uncert` does not include the error of the slice sampler. If your
                conclusion depends on a small difference of log-evidence, run the fit again
                with more `num_inner_steps` and compare.

        Raises:
            RuntimeError: the run stopped before it converged, usually because it reached
                `max_iterations`. Such a run has no posterior samples.
        """
        import blackro

        run_key, predictive_key = random.split(random.key(rng_key))
        sampler = blackro.nss(
            _RejectNaN(self.numpyro_model),
            num_live=num_live_points,
            num_draws=num_samples,
            # About 85 iterations per free value: blackro's 2000 would stop a fit of 24 values.
            **{"max_iterations": 5000, **(nss_kwargs or {})},
        )
        # Compiled as a whole, the run takes the model arrays as arguments, never as constants.
        run = jax.jit(sampler.run)(run_key, self.model.arrays)
        if not run.converged:  # blackro then gives NaN samples and a truncated evidence
            raise RuntimeError(
                f"The nested sampling stopped after {int(run.num_iterations)} iterations without "
                "converging: it has no posterior samples. Allow more iterations, e.g. with "
                'nss_kwargs={"max_iterations": 10000}.'
            )

        inference_data = self.build_inference_data(run.samples, key=predictive_key)
        inference_data.attrs.update(
            log_Z_mean=float(run.log_evidence),
            log_Z_uncert=float(run.log_evidence_sd),
            ESS=float(run.ess),
            num_iterations=int(run.num_iterations),
            converged=1,  # netCDF: no bool
        )
        return self._result(inference_data)
