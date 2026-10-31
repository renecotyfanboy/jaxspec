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
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3

Energy grids and channels are in [the graph engine](graph.md).
