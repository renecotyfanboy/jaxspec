"""Corner plots of the posterior of fits, drawn with ChainConsumer.

``jaxspec.result`` imports this module, so ``FitResult`` is imported for type checking only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt

if TYPE_CHECKING:
    from chainconsumer import PlotConfig
    from matplotlib.figure import Figure

    from ..result import FitResult


def plot_corner(
    result: FitResult,
    config: PlotConfig | None = None,
    **kwargs: Any,
) -> Figure:
    """
    Plot the corner plot of the posterior distribution of the parameters, with ChainConsumer.

    Parameters:
        result: The result of a fit.
        config: The configuration of the plot. By default, no LaTeX, no summary and labels
            of size 12.
        **kwargs: Additional arguments passed to ChainConsumer.plotter.plot. Some useful parameters are :
            - columns : list of parameters to plot.
    """

    from chainconsumer import ChainConsumer, PlotConfig

    if config is None:
        config = PlotConfig(usetex=False, summarise=False, label_font_size=12)
    consumer = ChainConsumer()
    consumer.add_chain(result.to_chain("Results"))
    consumer.set_plot_config(config)

    with plt.style.context("default"):
        return consumer.plotter.plot(**kwargs)


def plot_corner_comparison(obs_dict: dict[str, FitResult], **kwargs: Any) -> Figure:
    """Compare the posteriors of several fits in one corner plot.

    Parameters:
        obs_dict: Fit results keyed by the labels used in the comparison plot.
        **kwargs: Additional arguments passed to ``ChainConsumer.plotter.plot``.
    """
    from chainconsumer import ChainConsumer

    consumer = ChainConsumer()

    for name, result in obs_dict.items():
        consumer.add_chain(result.to_chain(name))

    return consumer.plotter.plot(**kwargs)
