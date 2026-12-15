# Result containers

::: jaxspec.result.FitResult
    options:
      members:
        - converged
        - input_parameters
        - predictive
        - posterior
        - expected
        - observed
        - log_likelihood
        - statistic
        - to_chain
        - flux
        - luminosity
        - plot_ppc
        - plot_corner
        - table
      show_root_heading: true

## Readers

`predictive`, `posterior`, `expected`, `observed`, `log_likelihood` and `statistic` are
readers. To read one of them, give the object you are interested in to its `of` method:
`result.predictive.of(pn)` for an observation, `.of(lot)` for a lot, `.of(lot[3, 4])` for
one observation of a lot, and `result.posterior.of(param)` for a parameter.

::: jaxspec.result._readers.Reader
    options:
      members:
        - of
        - total
      show_root_heading: true

## Comparing fits

[`plot_corner_comparison`][jaxspec.plot.plot_corner_comparison] draws the posteriors
of several fits in one corner plot.
