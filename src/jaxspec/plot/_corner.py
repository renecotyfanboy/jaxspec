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


def plot_corner_comparison(
    results: dict[str, FitResult],
    config: PlotConfig | None = None,
    **kwargs: Any,
) -> Figure:
    """Compare the posteriors of several fits in one corner plot.

    Parameters:
        results: Fit results keyed by the labels used in the comparison plot.
        config: The configuration of the plot, as in
            [`FitResult.plot_corner`][jaxspec.result.FitResult.plot_corner].
        **kwargs: Additional arguments passed to ``ChainConsumer.plotter.plot``.
    """
    from chainconsumer import ChainConsumer, PlotConfig

    if config is None:
        config = PlotConfig(usetex=False, summarise=False, label_font_size=12)
    consumer = ChainConsumer()
    for name, result in results.items():
        consumer.add_chain(result.to_chain(name))
    consumer.set_plot_config(config)

    with plt.style.context("default"):
        return consumer.plotter.plot(**kwargs)
