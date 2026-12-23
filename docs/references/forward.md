# Forward model

## The model

::: jaxspec.forward.model.Model
    options:
      show_root_heading: true
      show_root_full_path: false
      show_root_toc_entry: true
      heading_level: 3

::: jaxspec.forward.model.fakeit
    options:
      show_root_heading: true
      show_root_full_path: false
      show_root_toc_entry: true
      heading_level: 3

## Lots

A lot contains observations that are fitted with the same model. These observations are
given as a list for a time series, or as a grid for an image, and the lot is built with
[`Model.lot`][jaxspec.forward.model.Model.lot]. `lot[3, 4]` returns the observation at
this position, and `lot.each(prior)` returns a parameter with one value per observation.
The backgrounds of these observations are gathered in a second lot, which is built with
`along=lot` and given to `add_background`.

The observations of a lot must have the same grouping and the same redistribution matrix.
However, each observation can have its own effective area.

::: jaxspec.forward.lot.Lot
    options:
      members:
        - each
        - observations
        - counts_scale
        - background_scale
      show_root_heading: true
      show_root_full_path: false
      show_root_toc_entry: true
      heading_level: 3

## Observations and responses

::: jaxspec.forward.observation.Observation
    options:
      show_root_heading: true
      show_root_full_path: false
      show_root_toc_entry: true
      heading_level: 3

::: jaxspec.forward.observation.load_example_observations
    options:
      show_root_heading: true
      show_root_full_path: false
      show_root_toc_entry: true
      heading_level: 3

::: jaxspec.forward.instrument
    options:
      members:
        - AreaFactor
        - AreaTilt
        - EnergyShift
        - Pileup
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3

::: jaxspec.forward.response
    options:
      members:
        - ARF
        - RMF
        - Response
        - load_response
        - load_responses
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3

The energy grids and the channels are documented in [the graph engine](graph.md).
