# Spectral model base

A spectral model is described by its paths. Each path starts with an additive component,
followed by the factors and the operators that are applied to it, in order. The
components are combined with `+` and `*`, and the operators are applied with `@`. Each
use of a component is a single node of the graph on which the model is evaluated (see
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
      show_root_heading: true
      show_root_toc_entry: false

::: jaxspec.model.abc.MultiplicativeComponent
    options:
      members:
        - factor
      show_root_heading: true
      show_root_toc_entry: false

::: jaxspec.model.abc.OperatorComponent
    options:
      members:
        - input_grid
        - transform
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

::: jaxspec.model.operators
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
