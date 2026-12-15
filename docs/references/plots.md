# Plots

`jaxspec.plot` contains the plotting functions for observations and fits: the plots of
their spectra, and the corner plots of the posteriors. The prior predictive coverage of a
model is a check to run before a fit. It is documented with the
[fitting tools][jaxspec.plot.prior_predictive_coverage].

## Spectra

`plot_counts`, `plot_model` and `plot_residuals` draw into matplotlib axes and return
them. They use the current axes by default, or the axes given with `ax=...`. You can
therefore combine them in your own figures. `plot_ppc` draws into the axes you give, or
creates its own figure, and returns the figure. These four functions have the same
arguments for the unit of the x axis (`x_unit`) and for the merging of groups in the
display (`min_counts`, `grouping`). All of them except `plot_residuals` also have an
argument for the quantity shown on the y axis (`y_type`).

For instance, the following code draws the posterior predictive plot of an observation
into two axes of your own.

```python
import matplotlib.pyplot as plt
from jaxspec.plot import plot_ppc

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, height_ratios=[3, 1])
plot_ppc(result, obs, ax=(top, bottom), components=True)
```

::: jaxspec.plot.plot_counts
    options:
      show_root_heading: true
      show_root_full_path: false
      show_root_toc_entry: true
      heading_level: 3

::: jaxspec.plot.plot_model
    options:
      show_root_heading: true
      show_root_full_path: false
      show_root_toc_entry: true
      heading_level: 3

::: jaxspec.plot.plot_residuals
    options:
      show_root_heading: true
      show_root_full_path: false
      show_root_toc_entry: true
      heading_level: 3

::: jaxspec.plot.plot_ppc
    options:
      show_root_heading: true
      show_root_full_path: false
      show_root_toc_entry: true
      heading_level: 3

## Posteriors

`plot_corner_comparison` draws the posteriors of several fits in a single corner plot, in
order to compare them. The plot is drawn with ChainConsumer. For a single fit, use
`result.plot_corner()`.

::: jaxspec.plot.plot_corner_comparison
    options:
      show_root_heading: true
      show_root_full_path: false
      show_root_toc_entry: true
      heading_level: 3
