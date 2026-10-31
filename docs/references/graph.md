# Graph engine

`jaxspec.graph` is the engine below spectral models and forward models. A graph is a
networkx `MultiDiGraph` whose edges are keyed by the label of the contribution they
carry. Each node receives one value per contribution going through it,
`{label: value}`, and returns the same labels. [`resolve`][jaxspec.graph.walk.resolve]
places the reprojections between energy grids, [`fuse`][jaxspec.graph.fuse.fuse]
multiplies the fixed linear nodes ahead of time, and
[`evaluate`][jaxspec.graph.walk.evaluate] walks the result.

## Spaces

::: jaxspec.graph.space
    options:
      members:
        - EnergyGrid
        - LogGrid
        - log_grid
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
        - draw
        - to_mermaid
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
