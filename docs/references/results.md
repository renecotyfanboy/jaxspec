# Result containers

::: jaxspec.result.FitResult
    options:
      members:
        - converged
        - input_parameters
        - to_chain
        - log_likelihood
        - c_stat
        - photon_flux
        - energy_flux
        - luminosity
        - plot_ppc
        - plot_corner
        - table
      show_root_heading: true

## Comparing fits

[`plot_corner_comparison`][jaxspec.plot.plot_corner_comparison] draws the posteriors
of several fits in one corner plot.
