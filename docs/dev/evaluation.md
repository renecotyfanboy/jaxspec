<!-- Written from evaluation.ipynb by scripts/render_notebooks.py: edit the notebook. -->

[:material-download:](evaluation.ipynb){ .md-content__button .md-icon title="Download this notebook" download }

# What is computed once

`jaxspec` computes every quantity that does not depend on the parameters only once, before
the first evaluation, with NumPy and SciPy. These quantities are the space of each node,
the reprojections, and the products of the fixed steps of each path. The compiled code
then runs the remaining steps, which are the nodes of the graph `model.evaluated`. In this
page, we look at this graph for the cases of
[Forward models, case by case](forward_model.md).

```python
import textwrap
import warnings

import jax
import numpy as np
import numpyro.distributions as dist

from IPython.display import Markdown

from jaxspec.data import OGIPWarning
from jaxspec.forward import ARF, Model, Observation, load_example_observations
from jaxspec.graph import EnergyGrid, MatrixNode, Node, paths
from jaxspec.graph.draw import to_mermaid
from jaxspec.model import Powerlaw, Tbabs

# The example files depart a little from the OGIP standards.
warnings.simplefilter("ignore", OGIPWarning)


def routes(graph):
    """The nodes of each contribution of a graph, in order."""
    for label, path in paths(graph).items():
        nodes = " → ".join(node.name for node in path)
        print(label, textwrap.indent(textwrap.fill(nodes, 80), "    "), sep="\n")


def absorbed_powerlaw(name, norm=dist.LogUniform(1e-6, 1e-2)):
    """An absorbed power law with its priors, named `name`."""
    powerlaw = Powerlaw(alpha=dist.Uniform(0, 5), norm=norm)
    return (Tbabs(nh=dist.Uniform(0, 1)) * powerlaw).named(name)


observations = load_example_observations("NGC7793_ULX4_ALL")
pn = observations["PN"]
src = absorbed_powerlaw("src")
```

## The graph that is walked

A model stores its graph exactly as it was written:

```python
model = Model().add(pn, src)
routes(model.graph)
```

/// html | div.result.nb-output

```text
PN/src/powerlaw_1
    src.powerlaw_1 → src.tbabs_1 → PN_arf → PN_rmf → PN_exposure → PN_grouping → PN
```
///

However, [`forward`](../references/forward.md#jaxspec.forward.model.Model.forward) walks
another graph, `model.evaluated`. This graph is `fuse(resolve(model.graph))`. The model
builds it at the first evaluation, and keeps it until a path is added:

```python
routes(model.evaluated)
```

/// html | div.result.nb-output

```text
PN/src/powerlaw_1
    src.powerlaw_1 → src.tbabs_1 → PN_exposure → PN_arf·PN_rmf·PN_grouping → PN
```
///

[`fuse`](../references/graph.md#jaxspec.graph.fuse.fuse) replaced the area, the
redistribution and the grouping by a single node, which is their product. The exposure is
a single number. It therefore commutes with these three nodes, and `fuse` moved it before
the product. Because the exposure is not part of the product, the matrix does not depend
on the exposure. Paths that differ only by such numbers therefore end in the same matrix,
as shown [below](#shared-products). When `AREASCAL` changes from channel to channel, the
exposure changes from channel to channel too. In this case, the exposure is a vector, and
this vector enters the product.

## One matrix per response

The following cell shows the shapes of the pieces and of their product:

```python
arf, rmf = pn.response
product = next(node for node in model.evaluated if isinstance(node, MatrixNode))

for name, node in (("redistribution", rmf), ("grouping", pn.grouping)):
    print(f"{name:<15}", node.sparse.shape, f"{node.sparse.nnz:,} values, sparse")
print(f"{'product':<15}", product.matrix.shape, "dense")
```

/// html | div.result.nb-output

```text
redistribution  (4096, 2067) 929,478 values, sparse
grouping        (102, 4096) 1,460 values, sparse
product         (102, 2067) dense
```
///

The redistribution and the grouping remain sparse matrices. Here, neither of them is converted
to a dense matrix on its own. `fuse` multiplies them with SciPy. Only the product, which
has one row per group and one column per energy bin, is a dense array, and the compiled
code uses this array. Here, the product takes 0.8 MB in single precision. In comparison,
the redistribution alone would take 34 MB as a dense matrix, and tens of GB for a
calorimeter.

## Shared products

When several runs of nodes compute the same thing, `fuse` replaces them by a single node.
For instance, a background is grouped like its source observation and goes through the
same response. As a result, when the background is described by a spectral model, the
three contributions end in the same matrix:

````python
bkg = pn.background()
bkg_powerlaw = Powerlaw(alpha=dist.Uniform(0, 3), norm=dist.LogUniform(1e-7, 1e-3))

model = Model().add(pn, src)
model.add_background(pn, bkg, bkg_powerlaw.named("bkg"))
routes(model.evaluated)
Markdown(f"```mermaid\n{to_mermaid(model.evaluated, parameters=False)}\n```")
````

/// html | div.result.nb-output

```text
PN/src/powerlaw_1
    src.powerlaw_1 → src.tbabs_1 → PN_exposure → PN_arf·PN_rmf·PN_grouping → PN
PN/bkg/powerlaw_1
    bkg.powerlaw_1 → PN_bkg_to_PN → PN_exposure → PN_arf·PN_rmf·PN_grouping → PN
PN_bkg/bkg/powerlaw_1
    bkg.powerlaw_1 → PN_bkg_exposure → PN_arf·PN_rmf·PN_grouping → PN_bkg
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
    subgraph frame1 ["bkg"]
        n5("powerlaw_1<br/><small>on 2067 bins</small>")
    end
    style frame1 fill:#3b82f61f,stroke:#c3d6ee
    subgraph frame0 ["src"]
        n0("powerlaw_1<br/><small>on 2067 bins</small>")
        n1("tbabs_1<br/><small>&nbsp;</small>")
    end
    style frame0 fill:#3b82f61f,stroke:#c3d6ee
    n2("PN_exposure<br/><small>&nbsp;</small>")
    n3("PN_arf·PN_rmf·PN_grouping<br/><small>2067 bins → 102 groups</small>")
    n4("PN<br/><small>102 groups</small>")
    n6("PN_bkg_exposure<br/><small>&nbsp;</small>")
    n7("PN_bkg<br/><small>102 groups</small>")
    n8("PN_bkg_to_PN<br/><small>&nbsp;</small>")
    n0 --- n1
    n1 --- n2
    n2 --- n3
    n2 --- n3
    n3 --- n4
    n3 --- n4
    n5 --- n8
    n8 --- n2
    n5 --- n6
    n6 --- n3
    n3 --- n7
    first[" "]
    last[" "]
    first ~~~ n0
    first ~~~ n0
    first ~~~ n5
    first ~~~ n5
    first ~~~ n5
    n4 ~~~ last
    n4 ~~~ last
    n4 ~~~ last
    n7 ~~~ last
    n7 ~~~ last
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#1f77b4,stroke-width:2px
    linkStyle 3 stroke:#ff7f0e,stroke-width:2px
    linkStyle 4 stroke:#1f77b4,stroke-width:2px
    linkStyle 5 stroke:#ff7f0e,stroke-width:2px
    linkStyle 6 stroke:#ff7f0e,stroke-width:2px
    linkStyle 7 stroke:#ff7f0e,stroke-width:2px
    linkStyle 8 stroke:#ff7f0e,stroke-width:2px
    linkStyle 9 stroke:#ff7f0e,stroke-width:2px
    linkStyle 10 stroke:#ff7f0e,stroke-width:2px
    linkStyle 11,12,13,14,15,16,17,18,19,20 display:none
    classDef scaffold display:none
    class first,last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n4,n7 output
```
///

The two exposures and the ratio of the regions are single numbers, so `fuse` moved them
before the matrix. The remaining part of the three paths is then the same product. A
single number with a prior is moved in the same way. As a result, a free factor in the
middle of a chain does not split the product of this chain in two. The three paths are
multiplied by this matrix in a single product per evaluation. To check this, the function below lists the matrix products
of the program that JAX traces for one evaluation:

```python
def products(model, **options):
    """The shapes of the matrix products of one evaluation of a model."""
    program = jax.make_jaxpr(lambda arrays: model.forward(None, arrays, **options))
    steps = program(model.arrays).eqns
    dots = [step for step in steps if step.primitive.name == "dot_general"]
    return [dot.outvars[0].aval.shape for dot in dots]


products(model), products(model, components=True)
```

/// html | div.result.nb-output

```text
([(102, 2)], [(102, 3)])
```
///

The program contains a single product, which has two columns. One column holds the
spectrum that reaches `PN`, in which the source and its background are summed where their
paths meet. The other column holds the spectrum that reaches `PN_bkg`. With
`components=True`, each contribution keeps its own column, so the product has three
columns.

## Areas kept apart

So far, the area was part of the product, `PN_arf·PN_rmf·PN_grouping`. This is not always
the case. `fuse` splits each run of fixed linear nodes into two parts. The first part,
called the start, contains the vectors at the beginning of the run. Here, the start is the
area. The second part, called the rest, contains the other nodes. Here, the rest is the
redistribution followed by the grouping. `fuse` then applies the following rule:

- When a single start leads to a given rest in all the paths of the graph, the whole run
  becomes one product, as above.
- When several different starts lead to the same rest, each start remains a separate node,
  and the rest becomes one product, which is shared by all these paths.

Two rests are the same when their nodes compute the same thing: matrices with the same
content, and groupings with the same content. Two starts are different as soon as they are two
different objects. This rule uses no other criterion: it depends neither on a size nor on
a cost.

With several regions of the sky, each pair of a sky region and a detector has its own
area, which is placed in front of the same matrix. This gives four starts for a single
rest. If the areas were folded into the product, `fuse` would build four matrices of the
size of the response, and an evaluation would compute four products. As separate nodes,
the areas are four vectors, which multiply a spectrum bin by bin, and the graph contains a
single matrix:

```python
# The share of each region of the sky that falls in det1 and in det2.
shares = {"core": (0.8, 0.2), "ring": (0.3, 0.7)}
det1 = Observation.mock(pn.response, 1e4, name="det1")
det2 = Observation.mock(pn.response, 1e4, name="det2")

model = Model()
for sky, seen in shares.items():
    region = absorbed_powerlaw(sky)
    for detector, share in zip((det1, det2), seen):
        own = ARF(arf.grid, share * arf.area, name=f"{sky}_in_{detector.name}")
        model.add(detector, region, instrument=(own, rmf))

routes(model.evaluated)
products(model)
```

/// html | div.result.nb-output

```text
det1/core/powerlaw_1
    core.powerlaw_1 → core.tbabs_1 → det1_exposure → core_in_det1 →
    PN_rmf·det1_grouping → det1
det2/core/powerlaw_1
    core.powerlaw_1 → core.tbabs_1 → det2_exposure → core_in_det2 →
    PN_rmf·det1_grouping → det2
det1/ring/powerlaw_1
    ring.powerlaw_1 → ring.tbabs_1 → det1_exposure → ring_in_det1 →
    PN_rmf·det1_grouping → det1
det2/ring/powerlaw_1
    ring.powerlaw_1 → ring.tbabs_1 → det2_exposure → ring_in_det2 →
    PN_rmf·det1_grouping → det2
```

```text
[(4096, 2)]
```
///

The four paths end in a single matrix. This matrix is named after the first run that
created it, `PN_rmf·det1_grouping`, because `det2` is grouped like `det1`. During an
evaluation, the spectrum of each sky region is first multiplied by its areas. Then, the
two contributions that reach the same detector are summed. Finally, the matrix multiplies
the two sums at once. The program therefore contains a single product, with one column per
output.

## Where a product stops

A reprojection is also a fixed linear node, so it can enter a product. In this case,
`fuse` decides from a cost. It considers every way of cutting a run into consecutive
pieces, and it keeps the cut with the lowest total cost. When two cuts have the same cost,
`fuse` keeps the cut with the fewest pieces. The cost of a piece is the number of
multiplications per spectrum of the node that this piece would create:

- For a reprojection alone, the cost is the number of overlaps between the bins of its two
  grids.
- For vectors alone, the cost is their length.
- For any piece that contains a matrix, the cost is the number of rows of its output times
  the number of columns of its input, because the product is a dense matrix.

In the following cell, the source is computed on a grid that is four times finer than the
grid of the response:

```python
grid = pn.response.grid
edges = np.linspace(grid.e_low[0], grid.e_high[-1], 4 * len(grid) + 1)
fine = Node(name="fine", space=EnergyGrid.from_edges(edges))

model = Model()
model.add_path(src, fine, *pn.response, pn.exposure, pn.grouping, pn)
routes(model.evaluated)
```

/// html | div.result.nb-output

```text
PN/src/powerlaw_1
    src.powerlaw_1 → src.tbabs_1 → fine → PN_exposure → reprojection →
    PN_arf·PN_rmf·PN_grouping → PN
```
///

In this example, the run contains the reprojection, the area, the redistribution and the
grouping. The table below gives the cost of four ways of cutting this run:

| Cut | Cost |
|---|---|
| a single product, 102 by 8268 | 843 336 |
| the reprojection, then a product of 102 by 2067 | 10 334 + 210 834 = 221 168 |
| a cut after the area | 17 300 790 |
| a cut after the redistribution | 34 283 520 |

The second cut has the lowest cost, so the reprojection remains a separate node. This node
only sums the fine bins that lie under each bin of the response. The third cut would
make a dense matrix of 2067 by 8268 from the reprojection and the area. The last cut would
leave the redistribution as a dense matrix on its 4096 channels. A reprojection onto wider
bins almost always remains a separate node. Its cost grows with the number of fine bins,
whereas folding it into a product widens a dense matrix.

## Lots

A lot is a single output, so it has a single path and a single product:

```python
pulses = [Observation.mock(pn.response, 1e3, name=f"pulse_{i}") for i in range(5)]

model = Model()
lot = model.lot(pulses, name="pulses")
norm = lot.each(dist.LogUniform(1e-6, 1e-2))  # one value per pulse
model.add(lot, absorbed_powerlaw("pulsed", norm=norm))

routes(model.evaluated)
products(model)
```

/// html | div.result.nb-output

```text
pulses/pulsed/powerlaw_1
    pulsed.powerlaw_1 → pulsed.tbabs_1 → pulses_exposure →
    PN_arf·PN_rmf·pulse_0_grouping → pulses
```

```text
[(4096, 5)]
```
///

The values carry the axis of the lot, and the matrix multiplies the five spectra at once.
`pulses_exposure` holds one number per observation. This node still commutes with the
matrix, so `fuse` moved it before the matrix. When each observation has its own area, the
areas are stacked in a single node in front of the matrix, and the graph still contains a
single product.

## The arrays are arguments

`model.arrays` holds the arrays that an evaluation uses. Its `"nodes"` entry contains the
arrays of each node of the fused graph, in the order in which the nodes are walked:

```python
model = Model()
for observation in observations.values():
    model.add(observation, src)

arrays = model.arrays
[[x.shape for x in group] for group in arrays["nodes"] if group]
```

/// html | div.result.nb-output

```text
[[(10000,), (10000,)],
 [()],
 [()],
 [()],
 [(102, 2067)],
 [(99, 2394)],
 [(98, 2394)]]
```
///

These arrays are the two tables of `Tbabs`, the three exposures and the three matrices.
The `"data"` entry contains the observed counts, and the `"errors"` entry contains the
errors of the observations that have errors. A function that is compiled around `forward`
takes all these arrays as an argument. If the function closes over an array instead, JAX
writes this array into the compiled program as a constant:

```python
values = {name: parameter.value for name, parameter in model.parameters.items()}

closed = jax.make_jaxpr(lambda values: model.forward(values))(values)
passed = jax.make_jaxpr(model.forward)(values, arrays)


def megabytes(program):
    """The size of the constants of a traced program."""
    return round(sum(constant.nbytes for constant in program.consts) / 1e6, 2)


megabytes(closed), megabytes(passed)
```

/// html | div.result.nb-output

```text
(2.87, 0.06)
```
///

Here, the constants of the program that closes over the arrays take megabytes, and they
would take far more for a calorimeter. When the arrays are passed as an argument, the
remaining constants are a few vectors defined over the energy bins. These vectors remain
because the grids are known when the program is traced, like the nodes and the priors. The
fitters pass
[`model.arrays`](../references/forward.md#jaxspec.forward.model.Model.arrays) to the
functions that they compile, and any code that compiles a function around `forward` should
do the same.

A prior and a fixed value are also part of the compiled program. A `Model` keeps its
compiled functions until a parameter is set, and then compiles them again.

[From the graph to the fit](inference.md) shows the functions that the fitters compile
around `forward`.
