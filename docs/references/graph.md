# Graph engine

`jaxspec.graph` is the engine used by the spectral models and the forward models. A graph
is a networkx `MultiDiGraph`. Each edge is keyed by the label of the contribution that it
carries. Each node receives a dictionary `{label: value}`, with one value for each
contribution that goes through it, and returns a dictionary with the same labels. Three
functions prepare and run the evaluation. First,
[`resolve`][jaxspec.graph.walk.resolve] adds the reprojections between energy grids.
Then, [`fuse`][jaxspec.graph.fuse.fuse] multiplies the fixed linear nodes ahead of time.
Finally, [`evaluate`][jaxspec.graph.walk.evaluate] walks the resulting graph.

## Spaces

::: jaxspec.graph.space
    options:
      members:
        - EnergyGrid
        - LogGrid
        - log_grid
        - extended
        - Channels
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3

## Nodes

::: jaxspec.graph.node
    options:
      members:
        - Node
        - ParamNode
        - Values
        - DiagonalNode
        - MatrixNode
        - Reprojection
        - DataNode
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3

## Building and walking

::: jaxspec.graph.walk
    options:
      members:
        - connect
        - resolve
        - plan
        - arrays
        - evaluate
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3

::: jaxspec.graph.fuse.fuse
    options:
      show_root_heading: true
      show_root_full_path: false
      heading_level: 3

## Drawings

::: jaxspec.graph.draw
    options:
      members:
        - to_mermaid
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
