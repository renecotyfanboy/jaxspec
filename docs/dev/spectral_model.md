<!-- Written from spectral_model.ipynb by scripts/render_notebooks.py: edit the notebook. -->

[:material-download:](spectral_model.ipynb){ .md-content__button .md-icon title="Download this notebook" download }

# Spectral models as paths

A spectral model is written as an expression, such as
`Tbabs() * (Powerlaw() + Blackbodyrad())`. However, `jaxspec` does not store this
expression. A spectral model stores the **paths** of its additive components. Each path
starts with an additive component, and continues with the multiplicative components and
the operators that are applied to it. This page shows how `+`, `*` and `@` build these
paths, how each use of a component becomes a node of [the graph engine](graph.md), and
which quantities these nodes compute. To learn how to write models and components, see
[Model building made easy](../examples/build_model.md).

````python
import networkx as nx
import numpy as np

from IPython.display import Markdown

from jaxspec.graph import DataNode, EnergyGrid, Param, param
from jaxspec.graph import connect, evaluate, parameter_nodes, plan
from jaxspec.graph.draw import to_mermaid
from jaxspec.model import Blackbodyrad, Diskbb, Gauss, Powerlaw, Tbabs
from jaxspec.model import Gsmooth, Vbroad
from jaxspec.model.abc import AdditiveComponent


def draw(graph):
    """The drawing of a graph, without its parameters."""
    return Markdown(f"```mermaid\n{to_mermaid(graph, parameters=False)}\n```")
````

## A model is its paths

When we print a model, it shows its paths. Each path lists an additive component, followed
by the components that are applied to it, in the order in which they are applied.

```python
model = Tbabs() * (Powerlaw() + Blackbodyrad())
print(model)
```

/// html | div.result.nb-output

```text
SpectralModel(Powerlaw → Tbabs + Blackbodyrad → Tbabs)
```
///

The three symbols only build paths:

- `a + b` gathers the paths of `a` and the paths of `b` in one model. The sum is not an
  operation of its own: the paths simply meet at the node where they arrive.
- `f * m` adds the multiplicative component `f` at the end of every path of `m`.
- `op @ m` adds the operator `op` at the end of every path of `m`.

The component written on the right is applied first. As a result, an expression reads like
the physics that it describes:

```python
print(Tbabs() * Vbroad() @ Gauss())  # broadened, then absorbed
print(Vbroad() @ Tbabs() * Gauss())  # absorbed, then broadened
```

/// html | div.result.nb-output

```text
SpectralModel(Gauss → Vbroad → Tbabs)
SpectralModel(Gauss → Tbabs → Vbroad)
```
///

Python gives the same precedence to `*` and `@`, and reads them from left to right. The
second line is therefore evaluated as `(Vbroad() @ Tbabs()) * Gauss()`. This does not
change the paths. A product without an additive component, such as `Vbroad() @ Tbabs()`,
is stored unchanged, with its components in order, until an expression is written on its
right. The paths therefore do not depend on how Python groups the expression. In addition,
each component checks the symbol that is written after it. For instance,
`Vbroad() * Gauss()` and `Gauss() @ Vbroad()` raise an error.

## One node per use

A path is stored as a tuple of uses (`Use`). There is one use for each occurrence of a
component in the expression, and each use becomes one node of the graph. The name of a
node starts with the name of its model, so the model must be named first:

```python
src = model.named("src")
{branch: [node.name for node in path] for branch, path in src.paths.items()}
```

/// html | div.result.nb-output

```text
{'powerlaw_1': ['src.powerlaw_1', 'src.tbabs_1'],
 'blackbodyrad_1': ['src.blackbodyrad_1', 'src.tbabs_1']}
```
///

The names follow three rules. A component is named `<class>_<n>`, and the components of
the same class are numbered in the order in which they are written. A node is named
`<model>.<component>`. A path, which is also called a branch, is named after its additive
component. Here, `Tbabs` is used only once, so both branches go through the same node:

```python
src.paths["powerlaw_1"][1] is src.paths["blackbodyrad_1"][1]
```

/// html | div.result.nb-output

```text
True
```
///

`flux_graph` connects the branches to an output named `flux`, which is defined on an
energy grid. This is the graph that
[`photon_flux`](../references/model.md#jaxspec.model.spectral.SpectralModel.photon_flux)
evaluates:

```python
grid = EnergyGrid.from_edges(np.linspace(1.0, 9.0, 9))
draw(src.flux_graph(grid))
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
    subgraph frame0 ["src"]
        n0("powerlaw_1<br/><small>on 8 bins</small>")
        n1("tbabs_1<br/><small>&nbsp;</small>")
        n3("blackbodyrad_1<br/><small>on 8 bins</small>")
    end
    style frame0 fill:#3b82f61f,stroke:#c3d6ee
    n2("flux<br/><small>8 bins</small>")
    n0 --- n1
    n1 --- n2
    n3 --- n1
    first[" "]
    last[" "]
    first ~~~ n0
    first ~~~ n0
    first ~~~ n3
    first ~~~ n3
    n2 ~~~ last
    n2 ~~~ last
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#1f77b4,stroke-width:2px
    linkStyle 3,4,5,6,7,8 display:none
    classDef scaffold display:none
    class first,last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n2 output
```
///

When the same component is written twice in an expression, it is used twice, and each use
gives a node. In the following model, the black body is absorbed twice and the power law
is absorbed once:

```python
absorber = Tbabs()
twice = (absorber * (Powerlaw() + absorber * Blackbodyrad())).named("twice")
print(twice)
draw(twice.flux_graph(grid))
```

/// html | div.result.nb-output

```text
SpectralModel(twice: Powerlaw → Tbabs + Blackbodyrad → Tbabs → Tbabs)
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
    subgraph frame0 ["twice"]
        n0("powerlaw_1<br/><small>on 8 bins</small>")
        n1("tbabs_1<br/><small>&nbsp;</small>")
        n3("blackbodyrad_1<br/><small>on 8 bins</small>")
        n4("tbabs_1<br/><small>&nbsp;</small>")
    end
    style frame0 fill:#3b82f61f,stroke:#c3d6ee
    n2("flux<br/><small>8 bins</small>")
    n0 --- n1
    n1 --- n2
    n3 --- n4
    n4 --- n1
    first[" "]
    last[" "]
    first ~~~ n0
    first ~~~ n0
    first ~~~ n3
    first ~~~ n3
    n2 ~~~ last
    n2 ~~~ last
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#1f77b4,stroke-width:2px
    linkStyle 3 stroke:#1f77b4,stroke-width:2px
    linkStyle 4,5,6,7,8,9 display:none
    classDef scaffold display:none
    class first,last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n2 output
```
///

The two nodes use the parameters of the same component. The graph therefore holds these
parameters only once:

```python
list(parameter_nodes(twice.flux_graph(grid)))
```

/// html | div.result.nb-output

```text
['twice.powerlaw_1.alpha',
 'twice.powerlaw_1.norm',
 'twice.tbabs_1.nh',
 'twice.blackbodyrad_1.kT',
 'twice.blackbodyrad_1.norm']
```
///

In the same way, a component added to itself, as in `p + p`, gives two branches, which are
named `powerlaw_1` and `powerlaw_1#2`.

The nodes of a model are created only once. `src.paths` always returns the same nodes, so
every graph built on `src` shares them. In contrast, `src.named("other")` is another
model, which has its own nodes built on the same components.

## What the nodes compute

Each kind of component has its own kind of node, which calls the methods that the
component defines:

- An additive component becomes a `SourceNode`, which gives the flux of the component in
  each bin. This flux is `integrated_continuum`, or the difference of
  `cumulative_continuum` between the bounds of each bin, plus `continuum` integrated with
  the trapezoidal rule.
- A multiplicative component becomes a `FactorNode`, which multiplies each contribution by
  the mean of `factor` over each bin.
- An operator becomes an `OperatorNode`, which applies `transform` to each contribution.

A source and a factor have no grid of their own: they work on the grid of the node that
follows them. The quantities that depend on the grid are computed once per grid, for all
the contributions on this grid. Grids with the same bins also share a single computation.
To show this, the component below records each of its evaluations:

```python
calls = []


class Flat(AdditiveComponent):
    """A flat spectrum of `norm` photons per keV."""

    norm: Param = param(1.0)

    def cumulative_continuum(self, energy, *, norm):
        calls.append(len(energy))  # the number of energies asked for
        return norm * energy


flat = Flat().named("flat")

graph = nx.MultiDiGraph()
for name, n_bins in (("A", 8), ("B", 8), ("C", 16)):
    bins = EnergyGrid.from_edges(np.linspace(1.0, 9.0, n_bins + 1))
    connect(graph, [*flat.paths["flat_1"], DataNode(name, bins)], f"{name}/flat")

evaluate(graph)
calls
```

/// html | div.result.nb-output

```text
[9, 17]
```
///

The graph has three outputs, but the component is evaluated only twice. A and B have the
same 8 bins, so their 9 bounds are computed once. The 17 bounds of C are computed once
too. Observations whose responses have the same energy bins benefit from this.

The node also prepares its component. When `resolve` gives a grid to the node, the node
calls [`prepare`](../references/model.md#jaxspec.model.abc.ModelComponent.prepare) on the
bins of this grid. This call is made only once, before anything is compiled. For instance,
APEC sizes its line window in `prepare`.

The `redshift` of a component is applied in a single place, around these methods. The
methods are written in the rest frame of the source, and they receive the bounds of the
bins multiplied by $1+z$. The flux of an additive component is then divided by $1+z$. The
following cell checks this on a power law:

```python
z = 0.5
observed = Powerlaw(redshift=z).photon_flux(grid.e_low, grid.e_high)
emitted = Powerlaw().photon_flux(grid.e_low * (1 + z), grid.e_high * (1 + z))
np.allclose(observed, emitted / (1 + z))
```

/// html | div.result.nb-output

```text
True
```
///

## Operators and their grid

An operator moves flux from one energy to another. It therefore needs the flux beyond the
bounds of the requested grid, or on another kind of grid. When `resolve` reads the path
backwards, the node of the operator gets this grid from its component, with
[`input_grid`](../references/model.md#jaxspec.model.abc.OperatorComponent.input_grid).
The source placed before the operator is then computed on this grid, and a reprojection
brings the result back onto the requested grid:

```python
lines = (
    Powerlaw()
    + Gsmooth(margin=0.5) @ Gauss(El=6.4, sigma=0.0)
    + Vbroad() @ Gauss(El=2.0, sigma=0.0)
).named("lines")

graph = lines.flux_graph(EnergyGrid.from_edges(np.linspace(1.0, 9.0, 801)))
print(plan(graph))
draw(graph)
```

/// html | div.result.nb-output

```text
powerlaw_1: lines.powerlaw_1 on 800 bins
gauss_1: lines.gauss_1 on 901 bins (+0.5 keV), reprojected onto 800 bins for flux
gauss_2: lines.gauss_2 on 2025 bins (ln E, 1.1e-03), reprojected onto 800 bins for flux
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
    subgraph frame0 ["lines"]
        n0("powerlaw_1<br/><small>on 800 bins</small>")
        n2("gauss_1<br/><small>on 901 bins (+0.5 keV)</small>")
        n3("gsmooth_1<br/><small>&nbsp;</small>")
        n4("gauss_2<br/><small>on 2025 bins (ln E, 1.1e-03)</small>")
        n5("vbroad_1<br/><small>&nbsp;</small>")
    end
    style frame0 fill:#3b82f61f,stroke:#c3d6ee
    n1("flux<br/><small>800 bins</small>")
    n0 --- n1
    n2 --- n3
    n3 ---|"reprojected"| n1
    n4 --- n5
    n5 ---|"reprojected"| n1
    first[" "]
    last[" "]
    first ~~~ n0
    first ~~~ n0
    first ~~~ n2
    first ~~~ n2
    first ~~~ n4
    first ~~~ n4
    n1 ~~~ last
    n1 ~~~ last
    n1 ~~~ last
    n1 ~~~ last
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#1f77b4,stroke-width:2px
    linkStyle 3 stroke:#1f77b4,stroke-width:2px
    linkStyle 4 stroke:#1f77b4,stroke-width:2px
    linkStyle 5,6,7,8,9,10,11,12,13,14 display:none
    classDef scaffold display:none
    class first,last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n1 output
```
///

The power law is computed on the 800 requested bins. The first line is computed on these
bins extended by 0.5 keV on both sides, because
[`Gsmooth`](../references/model.md#jaxspec.model.operators.Gsmooth) can bring flux from
this margin into the grid. The second line is computed on bins that are uniform in ln E.
On such a grid, the velocity of
[`Vbroad`](../references/model.md#jaxspec.model.operators.Vbroad) moves every photon by
the same step.

## Derived quantities

A component can publish quantities that are computed from its parameters.
[`derived_quantities`](../references/model.md#jaxspec.model.abc.ModelComponent.derived_quantities)
returns these quantities by name, and the model collects them under the names
`<component>.<name>`:

```python
disk = (Tbabs() * Diskbb()).named("disk")
nodes = parameter_nodes(disk.flux_graph(grid)).values()
disk.derived({node.param: node.param.value for node in nodes})
```

/// html | div.result.nb-output

```text
{'diskbb_1.norm_xspec': Array(0.01342896, dtype=float32)}
```
///

In a fit, each derived quantity is a deterministic site named
`derived.<model>.<component>.<name>`, next to the parameters.

## Who walks these graphs

- `photon_flux` evaluates `flux_graph` on the bins that it receives.
- [`integrated_flux`](../references/model.md#jaxspec.model.spectral.SpectralModel.integrated_flux)
  and the fluxes of a `FitResult` evaluate `flux_graph` on a fine grid that covers the
  band. This evaluation is compiled once per band.
- [`Model.add`](../references/forward.md#jaxspec.forward.model.Model.add) writes the
  same branches in front of the nodes of an observation, with the labels
  `<observation>/<model>/<branch>` (see
  [Forward models, case by case](forward_model.md)).
