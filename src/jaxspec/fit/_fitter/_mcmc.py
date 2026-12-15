from __future__ import annotations

import math

from typing import TYPE_CHECKING, Literal

import jax

from jax import random
from numpyro.infer import AIES, ESS, MCMC, NUTS

from ._base import Fitter

if TYPE_CHECKING:
    from ...result import FitResult


class MCMCFitter(Fitter):
    """Fit a forward model by MCMC sampling (NUTS, AIES, or ESS)."""

    _KERNELS = {"nuts": NUTS, "aies": AIES, "ess": ESS}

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
            rng_key: the seed of the sampler and of the predictive draws.
            num_chains: the number of chains to run. By default, one chain runs per device.
                For "aies" and "ess", the chains are the walkers of the ensemble. By default,
                there are two walkers per free value of the model, which is the smallest
                number of walkers that spans its parameter space.
            num_warmup: the number of warmup steps.
            num_samples: the number of samples to draw.
            sampler: the sampler to use. Can be one of "nuts", "aies" or "ess".
            kernel_kwargs: additional arguments to pass to the kernel. See
                [`NUTS`][numpyro.infer.mcmc.MCMCKernel] for more details.
            mcmc_kwargs: additional arguments to pass to the MCMC sampler. See
                [`MCMC`][numpyro.infer.mcmc.MCMC] for more details.

        Returns:
            A [`FitResult`][jaxspec.result.FitResult] instance containing the results of the fit.
        """
        if num_chains is None:
            num_chains = len(jax.devices())
            if sampler in ("aies", "ess"):  # one walker would not move, whatever the devices
                parameters = self.model.parameters
                free = (parameters[name].shape for name in self.model.parameter_names)
                num_chains = max(2, 2 * sum(math.prod(shape) for shape in free))
        mcmc_kwargs = (
            {
                "num_warmup": num_warmup,
                "num_samples": num_samples,
                "num_chains": num_chains,
                # The model arrays (response operators, component tables) stay arguments of the
                # compiled potential instead of being embedded in it; numpyro still captures
                # them with chain_method="parallel" (several devices) and with AIES/ESS.
                "jit_model_args": True,
            }
            # The chains of AIES and ESS are the walkers of one ensemble: they move together.
            | ({"chain_method": "vectorized"} if sampler in ("aies", "ess") else {})
            | (mcmc_kwargs or {})
        )

        kernel = self._KERNELS[sampler](self.numpyro_model, **(kernel_kwargs or {}))
        mcmc = MCMC(kernel, **mcmc_kwargs)
        run_key, predictive_key = random.split(random.key(rng_key))
        mcmc.run(run_key, self.model.arrays)

        inference_data = self.build_inference_data(
            mcmc.get_samples(), num_chains=mcmc_kwargs["num_chains"], key=predictive_key
        )
        return self._result(inference_data)
