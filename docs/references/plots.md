# Plots

`jaxspec.plot` holds the plots of observations and fits: their spectra, and the corner
plots of posteriors. The prior predictive coverage of a model, a check
before fitting, is with the [fitting tools][jaxspec.plot.prior_predictive_coverage].

## Spectra

`plot_counts`, `plot_model` and `plot_residuals` draw into matplotlib axes (the current
ones, or `ax=...`) and return them, so that they combine into figures of your own.
`plot_ppc` draws into the axes you give it, or makes its own figure, and returns the
figure. They share the unit of the x axis (`x_unit`) and the merging of groups for
display (`min_counts`, `grouping`), and all but `plot_residuals` the quantity on the y
axis (`y_type`).

```python
import matplotlib.pyplot as plt
from jaxspec.plot import plot_ppc

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, height_ratios=[3, 1])
plot_ppc(result, "PN", ax=(top, bottom), components=True)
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

Corner plots of the posterior of one fit, or of several fits to compare them, drawn
with ChainConsumer.

::: jaxspec.plot.plot_corner
    options:
      show_root_heading: true
      show_root_full_path: false
      show_root_toc_entry: true
      heading_level: 3

::: jaxspec.plot.plot_corner_comparison
    options:
      show_root_heading: true
      show_root_full_path: false
      show_root_toc_entry: true
      heading_level: 3
