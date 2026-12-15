<!-- Written from graph.ipynb by scripts/render_notebooks.py: edit the notebook. -->

[:material-download:](graph.ipynb){ .md-content__button .md-icon title="Download this notebook" download }

# The graph engine

`jaxspec.graph` is the engine used by every model. It connects nodes, chooses the space on
which each node works, and walks the graph to evaluate the nodes. This engine does not
depend on spectra or files. In this page, we therefore build graphs by hand, with toy
nodes. A [`Model`](../references/forward.md#jaxspec.forward.model.Model) builds its own
graph with the same functions.

A graph computes **contributions**. A contribution is a path of nodes that goes from a
**source** to an **output**, and it is identified by a **label**. A node receives one
value for each contribution that goes through it, as a dictionary `{label: value}`, and it
returns a dictionary with the same labels.

````python
import networkx as nx
import numpy as np

from IPython.display import Markdown

from jaxspec.graph import Channels, EnergyGrid, Param, param
from jaxspec.graph import DataNode, DiagonalNode, MatrixNode, Node
from jaxspec.graph import connect, evaluate, parameter_nodes, paths, plan, resolve
from jaxspec.graph.draw import to_mermaid


def draw(graph):
    """The drawing of a graph, which `to_mermaid` writes as a mermaid flowchart."""
    return Markdown(f"```mermaid\n{to_mermaid(graph)}\n```")
````

## A source

A node is an [Equinox](https://docs.kidger.site/equinox/) module with a single method,
`apply(flows, spaces, **parameters)`. This method receives three inputs:

- `flows` gives the value of each contribution that reaches the node, by label.
- `spaces` gives the space of each of these values, by label. A space is either an energy
  grid or the channels of a detector.
- The parameters of the node are declared with `param(default)`, and their values are
  passed as keyword arguments.

A source is a node that starts contributions. No value flows into a source, so it receives
the labels of its contributions without any value. The source defined below gives a flat
spectrum. For each contribution, it returns the number of photons in each bin of the
requested grid.

```python
class Flat(Node):
    """A flat spectrum of `level` photons per keV."""

    level: Param = param(1.0)

    source = True

    def apply(self, flows, spaces, *, level):
        def photons(grid):
            return level * (grid.e_high - grid.e_low)

        return {label: photons(spaces[label]) for label in flows}
```

## A path

An instrument is a chain of nodes. It contains an effective area defined on an energy
grid, a redistribution matrix that goes from this grid to the channels of the detector,
and an exposure. The output is the last node of the path. The following cell builds such
an instrument, connects the source to it and draws the resulting graph.

```python
edges = np.linspace(1.0, 9.0, 5)
channels = Channels(np.arange(4), edges[:-1], edges[1:])


def instrument(name, area):
    """The nodes of an instrument, then its output. `area` is given on bins of equal
    width between 1 and 9 keV."""
    grid = EnergyGrid.from_edges(np.linspace(1.0, 9.0, len(area) + 1))
    # A perfect detector: each channel counts the photons of the bins it covers.
    matrix = np.kron(np.eye(4), np.ones(len(area) // 4))
    return [
        DiagonalNode(f"{name}_area", area, space=grid),
        MatrixNode(f"{name}_matrix", matrix, space=grid, output_space=channels),
        DiagonalNode(f"{name}_exposure", 100.0),
        DataNode(name, channels),
    ]


src = Flat(name="src")
to_a = instrument("A", area=np.arange(1.0, 9.0))

graph = nx.MultiDiGraph()
connect(graph, [src, *to_a], "A/src")
draw(graph)
```

/// html | div.result.nb-output

```mermaid
---
config:
  layout: elk
  flowchart:
    defaultRenderer: elk
    wrappingWidth: 400
---
flowchart LR
    n0("src<br/><small>on 8 bins</small>")
    n1("A_area<br/><small>8 bins</small>")
    n2("A_matrix<br/><small>8 bins → 4 channels</small>")
    n3("A_exposure<br/><small>&nbsp;</small>")
    n4("A<br/><small>4 channels</small>")
    n5("src.level<br/><small>&nbsp;</small>")
    n0 --- n1
    n1 --- n2
    n2 --- n3
    n3 --- n4
    n5 -.-> n0
    last[" "]
    n4 ~~~ last
    n4 ~~~ last
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#1f77b4,stroke-width:2px
    linkStyle 3 stroke:#1f77b4,stroke-width:2px
    linkStyle 5,6 display:none
    classDef scaffold display:none
    class last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef source fill:#3b82f61f,stroke:#c3d6ee
    class n0 source
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n4 output
```
///

[`connect`](../references/graph.md#jaxspec.graph.walk.connect) adds the path of one
contribution to the graph, which is a networkx `MultiDiGraph`. It adds an edge from each
node to the next one, and the key of each edge is the label of the contribution. A label
can be any string, as long as it differs from one contribution to another. For instance, a
`Model` uses labels of the form `<observation>/<model>/<component>`. `connect` also adds
the parameters of the nodes to the graph. As a result, `src.level` is a node too, and the
key of its edge is the argument that it feeds. We can check this by listing the edges of
the graph:

```python
[(u.name, v.name, key) for u, v, key in graph.edges(keys=True)]
```

/// html | div.result.nb-output

```text
[('src', 'A_area', 'A/src'),
 ('A_area', 'A_matrix', 'A/src'),
 ('A_matrix', 'A_exposure', 'A/src'),
 ('A_exposure', 'A', 'A/src'),
 ('src.level', 'src', 'level')]
```
///

[`evaluate`](../references/graph.md#jaxspec.graph.walk.evaluate) walks the graph and
returns the value that reaches each output:

```python
evaluate(graph)
```

/// html | div.result.nb-output

```text
{'A': Array([ 300.,  700., 1100., 1500.], dtype=float32)}
```
///

We can check the first value by hand. A flat spectrum of 1 photon per keV puts 1 photon in
each bin of 1 keV. The first channel covers the first two bins, whose areas are 1 and 2.
It therefore receives 3 photons, which are multiplied by the exposure of 100.

## Several contributions

A graph is built one path at a time. In the next cell, we add two paths. First, a
background goes into the same output as the source, through the same nodes. Second, the
source also feeds a second instrument, with a factor placed in front of its effective
area. Nodes are compared by identity. The same object used in two paths is therefore a
single node of the graph, and two nodes built in the same way are two different nodes.

```python
bkg = Flat(name="bkg", level=0.5)
connect(graph, [bkg, *to_a], "A/bkg")

to_b = instrument("B", area=np.full(16, 2.0))
factor = DiagonalNode("B_factor", Param(1.0))
connect(graph, [src, factor, *to_b], "B/src")
draw(graph)
```

/// html | div.result.nb-output

```mermaid
---
config:
  layout: elk
  flowchart:
    defaultRenderer: elk
    wrappingWidth: 400
---
flowchart LR
    n0("src<br/><small>on 8 bins, 16 bins</small>")
    n1("A_area<br/><small>8 bins</small>")
    n2("A_matrix<br/><small>8 bins → 4 channels</small>")
    n3("A_exposure<br/><small>&nbsp;</small>")
    n4("A<br/><small>4 channels</small>")
    n5("src.level<br/><small>&nbsp;</small>")
    n6("bkg<br/><small>on 8 bins</small>")
    n7("bkg.level<br/><small>&nbsp;</small>")
    n8("B_factor<br/><small>&nbsp;</small>")
    n9("B_area<br/><small>16 bins</small>")
    n10("B_matrix<br/><small>16 bins → 4 channels</small>")
    n11("B_exposure<br/><small>&nbsp;</small>")
    n12("B<br/><small>4 channels</small>")
    n13("B_factor.factor<br/><small>&nbsp;</small>")
    n0 --- n1
    n1 --- n2
    n1 --- n2
    n2 --- n3
    n2 --- n3
    n3 --- n4
    n3 --- n4
    n0 --- n8
    n8 --- n9
    n9 --- n10
    n10 --- n11
    n11 --- n12
    n6 --- n1
    n5 -.-> n0
    n7 -.-> n6
    n13 -.-> n8
    last[" "]
    n4 ~~~ last
    n4 ~~~ last
    n4 ~~~ last
    n12 ~~~ last
    n12 ~~~ last
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#ff7f0e,stroke-width:2px
    linkStyle 3 stroke:#1f77b4,stroke-width:2px
    linkStyle 4 stroke:#ff7f0e,stroke-width:2px
    linkStyle 5 stroke:#1f77b4,stroke-width:2px
    linkStyle 6 stroke:#ff7f0e,stroke-width:2px
    linkStyle 7 stroke:#1f77b4,stroke-width:2px
    linkStyle 8 stroke:#1f77b4,stroke-width:2px
    linkStyle 9 stroke:#1f77b4,stroke-width:2px
    linkStyle 10 stroke:#1f77b4,stroke-width:2px
    linkStyle 11 stroke:#1f77b4,stroke-width:2px
    linkStyle 12 stroke:#ff7f0e,stroke-width:2px
    linkStyle 16,17,18,19,20 display:none
    classDef scaffold display:none
    class last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef source fill:#3b82f61f,stroke:#c3d6ee
    class n0,n6 source
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n4,n12 output
```
///

The drawing shows one line for each source. Each node is applied only once, to all the
contributions that go through it. For instance, `src` receives two labels, `A/src` and
`B/src`. Each label comes with its own space, which is the grid of A for `A/src` and the
grid of B for `B/src`.

With `components=True`, `evaluate` returns each contribution separately:

```python
evaluate(graph, components=True)
```

/// html | div.result.nb-output

```text
{'A': {'A/src': Array([ 300.,  700., 1100., 1500.], dtype=float32),
  'A/bkg': Array([150., 350., 550., 750.], dtype=float32)},
 'B': {'B/src': Array([400., 400., 400., 400.], dtype=float32)}}
```
///

Without this option, `evaluate` returns the sum of the contributions that reach each
output:

```python
evaluate(graph)
```

/// html | div.result.nb-output

```text
{'A': Array([ 450., 1050., 1650., 2250.], dtype=float32),
 'B': Array([400., 400., 400., 400.], dtype=float32)}
```
///

In this case, the sum is computed as early as possible. From `A_area` onwards, `A/src` and
`A/bkg` go through the same nodes, and all these nodes are linear. The two contributions
are therefore summed at `A_area`, and each of the following nodes computes only once.

## Spaces

Each node declares the space on which it takes its input, in its `space` attribute. Here,
the area and the matrix take their input on their energy grid, and the output takes it on
its channels. A node without a space, such as the source, the factor or the exposure,
takes the space of the node that follows it.
[`resolve`](../references/graph.md#jaxspec.graph.walk.resolve) reads each path backwards
from its output and gives a space to each node. Then,
[`plan`](../references/graph.md#jaxspec.graph.walk.plan) describes the decisions that
`resolve` made for the sources:

```python
print(plan(graph))
```

/// html | div.result.nb-output

```text
A/src: src on 8 bins
B/src: src on 16 bins
A/bkg: bkg on 8 bins
```
///

A source is integrated directly on the grid of the node that follows it, so no conversion
is needed. However, a node can give its output on a grid that differs from the grid of the
next node. In this case, `resolve` places a
[`Reprojection`](../references/graph.md#jaxspec.graph.node.Reprojection) between the two
nodes, which moves the flux from the bins of the first grid onto the bins of the second
one. In the next cell, we add a node that does nothing but declare its own grid of 32
bins. As a result, the source is computed on these 32 bins:

```python
fine = Node(name="fine", space=EnergyGrid.from_edges(np.linspace(1.0, 9.0, 33)))

finer = nx.MultiDiGraph()
connect(finer, [src, fine, *to_a], "A/src")
print(plan(finer))
draw(finer)
```

/// html | div.result.nb-output

```text
A/src: src on 32 bins, reprojected onto 8 bins for A_area
```

```mermaid
---
config:
  layout: elk
  flowchart:
    defaultRenderer: elk
    wrappingWidth: 400
---
flowchart LR
    n0("src<br/><small>on 32 bins</small>")
    n1("fine<br/><small>32 bins</small>")
    n2("A_area<br/><small>8 bins</small>")
    n3("A_matrix<br/><small>8 bins → 4 channels</small>")
    n4("A_exposure<br/><small>&nbsp;</small>")
    n5("A<br/><small>4 channels</small>")
    n6("src.level<br/><small>&nbsp;</small>")
    n0 --- n1
    n1 ---|"reprojected"| n2
    n2 --- n3
    n3 --- n4
    n4 --- n5
    n6 -.-> n0
    last[" "]
    n5 ~~~ last
    n5 ~~~ last
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#1f77b4,stroke-width:2px
    linkStyle 3 stroke:#1f77b4,stroke-width:2px
    linkStyle 4 stroke:#1f77b4,stroke-width:2px
    linkStyle 6,7 display:none
    classDef scaffold display:none
    class last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef source fill:#3b82f61f,stroke:#c3d6ee
    class n0 source
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n5 output
```
///

`resolve` does not change the graph itself. It returns a new graph, which is the one that
`evaluate` walks. In this new graph, the reprojection is part of the path:

```python
[node.name for node in paths(resolve(finer))["A/src"]]
```

/// html | div.result.nb-output

```text
['src', 'fine', 'reprojection', 'A_area', 'A_matrix', 'A_exposure', 'A']
```
///

`resolve` raises an error in three cases: when a path does not start at a source or does
not end at an output, when two outputs have the same name, and when a node gives its
output on a space that differs from the space of the next node, unless both spaces are
energy grids.

## Parameters

A parameter is a [`Param`](../references/model.md#jaxspec.graph.param.Param). It holds a
value, and also a prior when the parameter is free. A node can declare its own parameters
with `param(default)`, as `Flat` does. A node can also receive a `Param` as an argument,
as `B_factor` does for its factor. In the graph, each `Param` is a node named
`<node>.<argument>`:

```python
list(parameter_nodes(graph))
```

/// html | div.result.nb-output

```text
['src.level', 'bkg.level', 'B_factor.factor']
```
///

`evaluate` accepts values for the parameters, given by these names. A parameter that is
not given takes the value of its `Param`:

```python
evaluate(graph, {"src.level": 2.0, "B_factor.factor": 1.5})
```

/// html | div.result.nb-output

```text
{'A': Array([ 750., 1750., 2750., 3750.], dtype=float32),
 'B': Array([1200., 1200., 1200., 1200.], dtype=float32)}
```
///

When the same `Param` is given to several nodes, it is a single parameter of the graph.
This parameter is named after the first node that it feeds:

```python
level = Param(1.0)

shared = nx.MultiDiGraph()
connect(shared, [Flat(name="src", level=level), *to_a], "A/src")
connect(shared, [Flat(name="other", level=level), *to_b], "B/other")
list(parameter_nodes(shared))
```

/// html | div.result.nb-output

```text
['src.level']
```
///

## A node of your own

To write a new node, we define a subclass of `Node` with its `apply` method. The node
below tilts the values that go through it: it multiplies each bin by a power of its
energy.

```python
class Tilt(Node):
    """Multiplies each bin by (E / 1 keV)^slope, E the middle of the bin."""

    slope: Param = param(0.0)

    linear = True

    def apply(self, flows, spaces, *, slope):
        def tilted(x, grid):
            middle = (grid.e_low + grid.e_high) / 2
            return x * middle**slope

        return {label: tilted(x, spaces[label]) for label, x in flows.items()}


tilt = Tilt(name="tilt")

tilted = nx.MultiDiGraph()
connect(tilted, [src, tilt, *to_a], "A/src")
connect(tilted, [bkg, tilt, *to_a], "A/bkg")
evaluate(tilted, {"tilt.slope": 1.0})
```

/// html | div.result.nb-output

```text
{'A': Array([  975.,  4275.,  9975., 18075.], dtype=float32)}
```
///

[`AreaTilt`](../references/forward.md#jaxspec.forward.instrument.AreaTilt), which tilts an
effective area, is written in the same way. In addition to `apply`, a node describes
itself with the following attributes:

| Attribute | Meaning |
|---|---|
| `source = True` | The node starts contributions. |
| `space` | The space on which the node takes its input. With `None`, the default, the node takes the space of the node that follows it. |
| `needs(space)`, `output(space)` | These methods are defined by a node that changes the space. `needs(space)` returns the space of its input when its output is needed on `space`, and `output(space)` returns the space of its output. For instance, a matrix gives its output on its channels, and an operator such as `Gsmooth` takes its input on a grid that is wider than the grid of the next node. |
| `linear = True` | The contributions can be summed before the node. |
| `operator()`, `scalar`, `key()` | These attributes are defined by a fixed linear node, and they are read by `fuse` (see [below](#fusing)). |

A node is not linear unless it declares `linear = True`. Each contribution goes separately
through a node that is not linear. `Tilt` is linear, so it receives the sum of the source
and of the background. In contrast, the node below receives the two contributions one by
one. It returns 1 and 0.25 photon in each bin, whereas the square of their sum would be
2.25.

```python
class Square(Node):
    def apply(self, flows, spaces):
        return {label: x**2 for label, x in flows.items()}


square = Square(name="square")

squared = nx.MultiDiGraph()
connect(squared, [src, square, *to_a], "A/src")
connect(squared, [bkg, square, *to_a], "A/bkg")
evaluate(squared)
```

/// html | div.result.nb-output

```text
{'A': Array([ 375.,  875., 1375., 1875.], dtype=float32)}
```
///

## Fusing

The quantities that do not depend on the parameters are computed only once. To do so,
[`fuse`](../references/graph.md#jaxspec.graph.fuse.fuse) rewrites the resolved graph. Each
run of consecutive fixed linear nodes is replaced by a single node, which is the product
of these nodes. A factor that is a single number, such as an exposure, is moved before
this product.

```python
from jaxspec.graph import fuse

fused = fuse(graph)
draw(fused)
```

/// html | div.result.nb-output

```mermaid
---
config:
  layout: elk
  flowchart:
    defaultRenderer: elk
    wrappingWidth: 400
---
flowchart LR
    n0("src<br/><small>on 8 bins, 16 bins</small>")
    n1("A_exposure<br/><small>&nbsp;</small>")
    n2("A_area·A_matrix<br/><small>8 bins → 4 channels</small>")
    n3("A<br/><small>4 channels</small>")
    n4("B_factor<br/><small>&nbsp;</small>")
    n5("B_exposure<br/><small>&nbsp;</small>")
    n6("B_area·B_matrix<br/><small>16 bins → 4 channels</small>")
    n7("B<br/><small>4 channels</small>")
    n8("bkg<br/><small>on 8 bins</small>")
    n9("src.level<br/><small>&nbsp;</small>")
    n10("bkg.level<br/><small>&nbsp;</small>")
    n11("B_factor.factor<br/><small>&nbsp;</small>")
    n0 --- n1
    n1 --- n2
    n1 --- n2
    n2 --- n3
    n2 --- n3
    n0 --- n4
    n4 --- n5
    n5 --- n6
    n6 --- n7
    n8 --- n1
    n9 -.-> n0
    n10 -.-> n8
    n11 -.-> n4
    last[" "]
    n3 ~~~ last
    n3 ~~~ last
    n3 ~~~ last
    n7 ~~~ last
    n7 ~~~ last
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#ff7f0e,stroke-width:2px
    linkStyle 3 stroke:#1f77b4,stroke-width:2px
    linkStyle 4 stroke:#ff7f0e,stroke-width:2px
    linkStyle 5 stroke:#1f77b4,stroke-width:2px
    linkStyle 6 stroke:#1f77b4,stroke-width:2px
    linkStyle 7 stroke:#1f77b4,stroke-width:2px
    linkStyle 8 stroke:#1f77b4,stroke-width:2px
    linkStyle 9 stroke:#ff7f0e,stroke-width:2px
    linkStyle 13,14,15,16,17 display:none
    classDef scaffold display:none
    class last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef source fill:#3b82f61f,stroke:#c3d6ee
    class n0,n8 source
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n3,n7 output
```
///

In the fused graph, `A_area·A_matrix` is a single matrix. `B_factor` remains a separate
node, because a parameter feeds it. The fused graph is walked like any other graph, and it
gives the same counts:

```python
evaluate(fused)
```

/// html | div.result.nb-output

```text
{'A': Array([ 450., 1050., 1650., 2250.], dtype=float32),
 'B': Array([400., 400., 400., 400.], dtype=float32)}
```
///

`fuse` reads three attributes of a node. `operator()` returns the node as a fixed vector
or matrix, or `None` when the node is not a fixed linear map. `scalar` tells whether the
node multiplies its input by a single number. `key()` identifies the computation of the
node, so that runs with the same keys share a single product. A model walks such a fused
graph: `model.evaluated` is `fuse(resolve(model.graph))`.

The [reference](../references/graph.md) lists the spaces, the nodes and the functions of
the engine. [Spectral models as paths](spectral_model.md) shows the nodes that are created
for the components of a spectral model.
