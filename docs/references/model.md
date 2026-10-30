# Spectral model base

::: jaxspec.model.abc.SpectralModel
    options:
      members:
        - named
        - photon_flux
        - energy_flux
        - integrated_flux
      show_root_heading: true
      show_root_toc_entry: false

::: jaxspec.model.abc.AdditiveComponent
    options:
      members:
        - continuum
        - integrated_continuum
        - cumulative_continuum
      show_root_heading: true
      show_root_toc_entry: false

::: jaxspec.model.abc.MultiplicativeComponent
    options:
      members:
        - factor
      show_root_heading: true
      show_root_toc_entry: false

::: jaxspec.model.abc.ModelComponent
    options:
      members:
        - named
        - derived_quantities
      show_root_heading: true
      show_root_toc_entry: false

## Parameters

::: jaxspec.model.node.Param
    options:
      show_root_heading: true
      show_root_toc_entry: false

::: jaxspec.model.node.Link
    options:
      show_root_heading: true
      show_root_toc_entry: false

::: jaxspec.model.node.param
    options:
      show_root_heading: true
      show_root_toc_entry: false

::: jaxspec.model.parameters.Parameters
    options:
      members:
        - names
        - free
        - fixed
        - linked
        - select
        - set_priors
        - fix
        - link
        - share
      show_root_heading: true
      show_root_toc_entry: false
