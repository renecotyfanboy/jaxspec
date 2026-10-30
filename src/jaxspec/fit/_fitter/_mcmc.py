from __future__ import annotations

import warnings

from typing import TYPE_CHECKING, Literal

import jax

from jax import random
from numpyro.infer import AIES, ESS, MCMC, NUTS

from ._base import Fitter

if TYPE_CHECKING:
    from ...result import FitResult


class MCMCFitter(Fitter):
    """Fit a forward model by MCMC sampling (NUTS, AIES, or ESS)."""

    kernel_dict = {"nuts": NUTS, "aies": AIES, "ess": ESS}

    def fit(
        self,
        rng_key: int = 0,
        num_chains: int | None = None,
        num_warmup: int = 1000,
        num_samples: int = 1000,
        sampler: Literal["nuts", "aies", "ess"] = "nuts",
        kernel_kwargs: dict | None = None,
        mcmc_kwargs: dict | None = None,
    ) -> FitResult:
        """
        Fit the model to the data using a MCMC sampler from numpyro.

        Parameters:
            rng_key: the random key used to initialize the sampler.
            num_chains: the number of chains to run; one per device by default.
            num_warmup: the number of warmup steps.
            num_samples: the number of samples to draw.
            sampler: the sampler to use. Can be one of "nuts", "aies" or "ess".
            kernel_kwargs: additional arguments to pass to the kernel. See [`NUTS`][numpyro.infer.mcmc.MCMCKernel] for more details.
            mcmc_kwargs: additional arguments to pass to the MCMC sampler. See [`MCMC`][numpyro.infer.mcmc.MCMC] for more details.

        Returns:
            A [`FitResult`][jaxspec.result.FitResult] instance containing the results of the fit.
        """
        mcmc_kwargs = {
            "num_warmup": num_warmup,
            "num_samples": num_samples,
            "num_chains": len(jax.devices()) if num_chains is None else num_chains,
            # The model arrays (response operators, component tables) stay arguments of the
            # compiled potential instead of being embedded in it; numpyro still captures
            # them with chain_method="parallel" (several devices) and with AIES/ESS.
            "jit_model_args": True,
        } | (mcmc_kwargs or {})

        if sampler in ["aies", "ess"] and mcmc_kwargs.get("chain_method", None) != "vectorized":
            mcmc_kwargs["chain_method"] = "vectorized"
            warnings.warn("The chain_method is set to 'vectorized' for AIES and ESS samplers")

        kernel = self.kernel_dict[sampler](self.numpyro_model, **(kernel_kwargs or {}))
        mcmc = MCMC(kernel, **mcmc_kwargs)
        mcmc.run(random.split(random.PRNGKey(rng_key), 3)[0], self.model.arrays)

        inference_data = self.build_inference_data(
            mcmc.get_samples(), num_chains=mcmc_kwargs["num_chains"]
        )
        return self._result(inference_data)
