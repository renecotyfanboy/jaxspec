from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpyro

from jax import random
from numpyro.infer import SVI, Predictive, Trace_ELBO
from numpyro.infer.autoguide import AutoMultivariateNormal

from ._base import Fitter

if TYPE_CHECKING:
    from ...result import FitResult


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
            rng_key: the seed of the optimisation and of the posterior draws.
            num_steps: the number of steps for VI.
            optimizer: the optimizer to use. Defaults to `Adam(step_size=0.0005)`.
            loss: the loss function to use. Defaults to `Trace_ELBO()`.
            num_samples: the number of samples to draw from the fitted guide.
            guide: the guide to use. Defaults to an `AutoMultivariateNormal` guide.
            plot_diagnostics: plot the loss during VI.
            svi_kwargs: additional arguments to pass to the SVI runner. See [`SVI.run`][numpyro.infer.svi.SVI.run] for more details.

        Returns:
            A [`FitResult`][jaxspec.result.FitResult] instance containing the results of the fit.
        """
        optimizer = numpyro.optim.Adam(step_size=0.0005) if optimizer is None else optimizer
        loss = Trace_ELBO() if loss is None else loss
        guide = AutoMultivariateNormal(self.numpyro_model) if guide is None else guide
        arrays = self.model.arrays

        svi = SVI(self.numpyro_model, guide, optimizer, loss=loss)
        keys = random.split(random.PRNGKey(rng_key), 2)
        # Without the progress bar, SVI scans eagerly and keeps the arrays as arguments.
        svi_result = svi.run(
            keys[0], num_steps, arrays, **({"progress_bar": False} | (svi_kwargs or {}))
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
                keys[1], svi_result.params, arrays, sample_shape=(num_samples,)
            )
        else:
            posterior = Predictive(guide, params=svi_result.params, num_samples=num_samples)(
                keys[1], arrays
            )

        return self._result(self.build_inference_data(posterior, num_chains=1))
