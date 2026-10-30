"""Plots of observations, of fits and of the prior predictive of a model."""

from ._corner import plot_corner, plot_corner_comparison
from ._counts import plot_counts, plot_model, plot_residuals
from ._predictive import plot_ppc, prior_predictive_coverage

__all__ = [
    "plot_corner",
    "plot_corner_comparison",
    "plot_counts",
    "plot_model",
    "plot_ppc",
    "plot_residuals",
    "prior_predictive_coverage",
]
