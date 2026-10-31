# Spectral model base

A spectral model is the set of its paths: each additive component, then what applies to
it, in the order it applies. Components are combined with `+` and `*`; each use of a
component is one node of the graph the model is evaluated on (see
[the graph engine](graph.md)).

::: jaxspec.model.spectral.SpectralModel
    options:
      members:
        - named
        - components
        - paths
        - photon_flux
        - integrated_flux
      show_root_heading: true
      show_root_toc_entry: false

::: jaxspec.model.abc.AdditiveComponent
    options:
      members:
        - continuum
        - integrated_continuum
        - cumulative_continuum
        - photon_flux
        - energy_flux
      show_root_heading: true
      show_root_toc_entry: false

::: jaxspec.model.abc.MultiplicativeComponent
    options:
      members:
        - factor
      show_root_heading: true
      show_root_toc_entry: false

::: jaxspec.model.abc.ConvolutionComponent
    options:
      members:
        - input_grid
        - convolve
      show_root_heading: true
      show_root_toc_entry: false

::: jaxspec.model.abc.ModelComponent
    options:
      members:
        - named
        - prepare
        - derived_quantities
      show_root_heading: true
      show_root_toc_entry: false

## Operators

::: jaxspec.model.convolution
    options:
      members:
        - Gsmooth
        - Vbroad
        - Zashift
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3

## Parameters

::: jaxspec.graph.param.Param
    options:
      members:
        - set
      show_root_heading: true
      show_root_toc_entry: false

::: jaxspec.graph.param.Parametrised
    options:
      members:
        - parameters
        - set_parameters
      show_root_heading: true
      show_root_toc_entry: false

::: jaxspec.graph.param.param
    options:
      show_root_heading: true
      show_root_toc_entry: false
