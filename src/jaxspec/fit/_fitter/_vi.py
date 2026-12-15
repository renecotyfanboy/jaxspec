from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import numpyro

from jax import random
from numpyro.infer import SVI, Predictive, Trace_ELBO, init_to_median
from numpyro.infer.autoguide import AutoMultivariateNormal

from ._base import Fitter

if TYPE_CHECKING:
    from ...result import FitResult


def _settled(losses) -> bool:
    """Whether the loss has stopped moving. The loss has settled when its mean over the last
    tenth of the steps is within 1 of its mean over the previous tenth. In this case, more
    steps would barely change the ELBO, which is a log evidence. A NaN loss never settles."""
    n = max(len(losses) // 10, 1)
    return bool(abs(np.mean(losses[-2 * n : -n]) - np.mean(losses[-n:])) < 1)


class VIFitter(Fitter):
    """Fit a forward model by stochastic variational inference (numpyro's SVI)."""

    def fit(
        self,
        rng_key: int = 0,
        num_steps: int = 10_000,
        optimizer: numpyro.optim._NumPyroOptim | None = None,
        loss: numpyro.infer.elbo.ELBO | None = None,
        num_samples: int = 1000,
        guide: numpyro.infer.autoguide.AutoGuide | None = None,
        plot_diagnostics: bool = False,
        svi_kwargs: dict | None = None,
    ) -> FitResult:
        """
        Fit the model to the data using a variational inference approach from numpyro.

        Parameters:
            rng_key: the seed of the optimisation, of the posterior and predictive draws.
            num_steps: the number of steps for VI.
            optimizer: the optimizer to use. Defaults to `Adam(step_size=0.0005)`.
            loss: the loss function to use. Defaults to `Trace_ELBO()`.
            num_samples: the number of samples to draw from the fitted guide.
            guide: the guide to use. Defaults to an `AutoMultivariateNormal` guide starting
                at the median of the priors.
            plot_diagnostics: plot the loss during VI.
            svi_kwargs: additional arguments to pass to the SVI runner. See [`SVI.run`][numpyro.infer.svi.SVI.run] for more details.

        Returns:
            A [`FitResult`][jaxspec.result.FitResult] instance containing the results of the fit.
        """
        optimizer = numpyro.optim.Adam(step_size=0.0005) if optimizer is None else optimizer
        loss = Trace_ELBO() if loss is None else loss
        if guide is None:
            # numpyro starts from a random point of the priors, which can fall in the basin
            # of a local mode (NGC 7793 ULX-4: a cold black body instead of a hot one).
            guide = AutoMultivariateNormal(self.numpyro_model, init_loc_fn=init_to_median)
        arrays = self.model.arrays

        svi = SVI(self.numpyro_model, guide, optimizer, loss=loss)
        run_key, draw_key, predictive_key = random.split(random.key(rng_key), 3)
        # Without the progress bar, SVI scans eagerly and keeps the arrays as arguments.
        svi_result = svi.run(
            run_key, num_steps, arrays, **({"progress_bar": False} | (svi_kwargs or {}))
        )

        if plot_diagnostics:
            plt.plot(svi_result.losses)
            plt.xlabel("Steps")
            plt.ylabel("ELBO loss")
            plt.semilogy()

        # ``sample_posterior`` draws the fitted posterior (the covariance of a Laplace guide
        # lives in its transform, which ``Predictive(guide)`` never reaches).
        if hasattr(guide, "sample_posterior"):
            posterior = guide.sample_posterior(
                draw_key, svi_result.params, arrays, sample_shape=(num_samples,)
            )
        else:
            posterior = Predictive(guide, params=svi_result.params, num_samples=num_samples)(
                draw_key, arrays
            )

        inference_data = self.build_inference_data(posterior, num_chains=1, key=predictive_key)
        inference_data.attrs["converged"] = int(_settled(svi_result.losses))  # netCDF: no bool
        return self._result(inference_data)
