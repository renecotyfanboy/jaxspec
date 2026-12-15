<!-- Written from forward_model.ipynb by scripts/render_notebooks.py: edit the notebook. -->

[:material-download:](forward_model.ipynb){ .md-content__button .md-icon title="Download this notebook" download }

# Forward models, case by case

A [`Model`](../references/forward.md#jaxspec.forward.model.Model) holds a single graph,
`model.graph`. Its methods only add paths to this graph. These paths are made of sources,
of the nodes of an instrument and of outputs. In this page, we go through the cases
one by one, and we show the paths that each case adds. [The graph engine](graph.md)
explains paths and nodes, and [Spectral models as paths](spectral_model.md) describes the
nodes of a spectral model.

```python
import textwrap
import warnings

import numpy as np
import numpyro.distributions as dist

from jaxspec.data import OGIPWarning
from jaxspec.forward import ARF, RMF, AreaFactor, EnergyShift, Model, Observation
from jaxspec.forward import load_example_observations
from jaxspec.graph import EnergyGrid, Node, Values, paths, resolve
from jaxspec.model import Powerlaw, Tbabs

# The example files depart a little from the OGIP standards.
warnings.simplefilter("ignore", OGIPWarning)


def routes(model):
    """The nodes of each contribution of a model, in order."""
    for label, path in paths(resolve(model.graph)).items():
        nodes = " → ".join(node.name for node in path)
        print(label, textwrap.indent(textwrap.fill(nodes, 80), "    "), sep="\n")
```

The examples of this page use the spectra of NGC 7793 ULX-4 observed by the EPIC cameras,
and absorbed power laws as spectral models.

```python
observations = load_example_observations("NGC7793_ULX4_ALL")
pn, mos1 = observations["PN"], observations["MOS1"]


def absorbed_powerlaw(name, norm=dist.LogUniform(1e-6, 1e-2)):
    """An absorbed power law with its priors, named `name`."""
    powerlaw = Powerlaw(alpha=dist.Uniform(0, 5), norm=norm)
    return (Tbabs(nh=dist.Uniform(0, 1)) * powerlaw).named(name)


src = absorbed_powerlaw("src")
```

## One observation

[`add`](../references/forward.md#jaxspec.forward.model.Model.add) adds the paths that go
from a source to an observation, through the response, the exposure and the grouping of
this observation:

```python
model = Model()
model.add(pn, src)
routes(model)
```

/// html | div.result.nb-output

```text
PN/src/powerlaw_1
    src.powerlaw_1 → src.tbabs_1 → PN_arf → PN_rmf → PN_exposure → PN_grouping → PN
```
///

The label of the path is `<observation>/<model>/<branch>`. The first nodes of the path
come from the spectral model, and the other nodes come from the observation:

- `pn.response` is a `Response(arf, rmf)`. It contains the effective area, defined on its
  energy grid, followed by the matrix that goes from this grid to the channels.
  [`Observation.from_file`](../references/forward.md#jaxspec.forward.observation.Observation.from_file)
  loaded this response together with the spectrum, from the files named in the header of
  the spectrum (`RESPFILE` and `ANCRFILE`), unless a response was given with `response=`.
  `add` does not read any file.
- `pn.exposure` multiplies the values by the exposure time and by `AREASCAL`.
- `pn.grouping` is the matrix that goes from the channels to the groups that are kept.
  These are the groups of good quality that lie inside the band.
- `pn` itself, the
  [`Observation`](../references/forward.md#jaxspec.forward.observation.Observation), is
  the output of the path, defined on its groups.

`add` is a shortcut for
[`add_path`](../references/forward.md#jaxspec.forward.model.Model.add_path), which adds a
path exactly as it is written:

```python
same = Model().add_path(src, *pn.response, pn.exposure, pn.grouping, pn)
paths(same.graph) == paths(model.graph)
```

/// html | div.result.nb-output

```text
True
```
///

When we display a model, it draws its graph. `forward` then returns the expected counts in
each group:

```python
model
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
        n0("powerlaw_1<br/><small>on 2067 bins</small>")
        n1("tbabs_1<br/><small>&nbsp;</small>")
    end
    style frame0 fill:#3b82f61f,stroke:#c3d6ee
    n2("PN_arf<br/><small>2067 bins</small>")
    n3("PN_rmf<br/><small>2067 bins → 4096 channels</small>")
    n4("PN_exposure<br/><small>&nbsp;</small>")
    n5("PN_grouping<br/><small>4096 channels → 102 groups</small>")
    n6("PN<br/><small>102 groups</small>")
    n0 --- n1
    n1 --- n2
    n2 --- n3
    n3 --- n4
    n4 --- n5
    n5 --- n6
    first[" "]
    last[" "]
    first ~~~ n0
    first ~~~ n0
    n6 ~~~ last
    n6 ~~~ last
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#1f77b4,stroke-width:2px
    linkStyle 3 stroke:#1f77b4,stroke-width:2px
    linkStyle 4 stroke:#1f77b4,stroke-width:2px
    linkStyle 5 stroke:#1f77b4,stroke-width:2px
    linkStyle 6,7,8,9 display:none
    classDef scaffold display:none
    class first,last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n6 output
```
///

```python
{name: counts.shape for name, counts in model.forward().items()}
```

/// html | div.result.nb-output

```text
{'PN': (102,)}
```
///

A call adds either all its paths or none of them. When a path is refused, for instance
because it is already in the model, the model is left unchanged. A component or a model
without a name is named `model_<n>`.

## Several observations

In the following cell, we add the same source to each observation:

```python
model = Model()
for observation in observations.values():
    model.add(observation, src)
print(model.plan())
model
```

/// html | div.result.nb-output

```text
PN/src/powerlaw_1: src.powerlaw_1 on 2067 bins
MOS1/src/powerlaw_1: src.powerlaw_1 on 2394 bins
MOS2/src/powerlaw_1: src.powerlaw_1 on 2394 bins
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
    subgraph frame0 ["src"]
        n0("powerlaw_1<br/><small>on 2067 bins, 2394 bins</small>")
        n1("tbabs_1<br/><small>&nbsp;</small>")
    end
    style frame0 fill:#3b82f61f,stroke:#c3d6ee
    n2("PN_arf<br/><small>2067 bins</small>")
    n3("PN_rmf<br/><small>2067 bins → 4096 channels</small>")
    n4("PN_exposure<br/><small>&nbsp;</small>")
    n5("PN_grouping<br/><small>4096 channels → 102 groups</small>")
    n6("PN<br/><small>102 groups</small>")
    n7("MOS1_arf<br/><small>2394 bins</small>")
    n8("MOS1_rmf<br/><small>2394 bins → 2400 channels</small>")
    n9("MOS1_exposure<br/><small>&nbsp;</small>")
    n10("MOS1_grouping<br/><small>2400 channels → 99 groups</small>")
    n11("MOS1<br/><small>99 groups</small>")
    n12("MOS2_arf<br/><small>2394 bins</small>")
    n13("MOS2_rmf<br/><small>2394 bins → 2400 channels</small>")
    n14("MOS2_exposure<br/><small>&nbsp;</small>")
    n15("MOS2_grouping<br/><small>2400 channels → 98 groups</small>")
    n16("MOS2<br/><small>98 groups</small>")
    n0 --- n1
    n1 --- n2
    n2 --- n3
    n3 --- n4
    n4 --- n5
    n5 --- n6
    n1 --- n7
    n7 --- n8
    n8 --- n9
    n9 --- n10
    n10 --- n11
    n1 --- n12
    n12 --- n13
    n13 --- n14
    n14 --- n15
    n15 --- n16
    first[" "]
    last[" "]
    first ~~~ n0
    first ~~~ n0
    n6 ~~~ last
    n6 ~~~ last
    n11 ~~~ last
    n11 ~~~ last
    n16 ~~~ last
    n16 ~~~ last
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#1f77b4,stroke-width:2px
    linkStyle 3 stroke:#1f77b4,stroke-width:2px
    linkStyle 4 stroke:#1f77b4,stroke-width:2px
    linkStyle 5 stroke:#1f77b4,stroke-width:2px
    linkStyle 6 stroke:#1f77b4,stroke-width:2px
    linkStyle 7 stroke:#1f77b4,stroke-width:2px
    linkStyle 8 stroke:#1f77b4,stroke-width:2px
    linkStyle 9 stroke:#1f77b4,stroke-width:2px
    linkStyle 10 stroke:#1f77b4,stroke-width:2px
    linkStyle 11 stroke:#1f77b4,stroke-width:2px
    linkStyle 12 stroke:#1f77b4,stroke-width:2px
    linkStyle 13 stroke:#1f77b4,stroke-width:2px
    linkStyle 14 stroke:#1f77b4,stroke-width:2px
    linkStyle 15 stroke:#1f77b4,stroke-width:2px
    linkStyle 16,17,18,19,20,21,22,23 display:none
    classDef scaffold display:none
    class first,last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n6,n11,n16 output
```
///

The three paths start with the same nodes of `src`. `plan` gives the grid of each path.
MOS1 and MOS2 have the same energy bins, so the power law and the absorption are computed
on two grids instead of three. No option is needed for this: each node of the spectral
model groups the contributions whose grids have the same bins (see
[What the nodes compute](spectral_model.md#what-the-nodes-compute)).

## Backgrounds

A background is a separate observation, which uses the response and the groups of its
source observation. Like `add`,
[`add_background`](../references/forward.md#jaxspec.forward.model.Model.add_background)
is a helper. When it receives only the observation and its background, it adds the
measured counts of the background as a fixed expectation. These counts come from a
`Values` source. They are scaled to the region and to the exposure of the observation
before they reach it:

```python
bkg = pn.background()

model = Model().add(pn, src)
model.add_background(pn, bkg)
routes(model)
```

/// html | div.result.nb-output

```text
PN/src/powerlaw_1
    src.powerlaw_1 → src.tbabs_1 → PN_arf → PN_rmf → PN_exposure → PN_grouping → PN
PN/PN_bkg_counts
    PN_bkg_counts → PN_bkg_to_PN → PN
```
///

We can write the same path by hand, with the same pieces:

```python
counts = Values("PN_bkg_counts", bkg.grouped_counts.astype(float), pn.groups)

by_hand = Model().add(pn, src)
by_hand.add_path(counts, pn.counts_scale(bkg), pn)
routes(by_hand)
```

/// html | div.result.nb-output

```text
PN/src/powerlaw_1
    src.powerlaw_1 → src.tbabs_1 → PN_arf → PN_rmf → PN_exposure → PN_grouping → PN
PN/PN_bkg_counts
    PN_bkg_counts → PN_bkg_to_PN → PN
```
///

When `add_background` receives a prior, the counts of the background are free, with one
value per group. The `Values` source then has a second path, which goes into the
background itself. There, the values of the source are compared with the measured counts:

```python
model = Model().add(pn, src)
model.add_background(pn, bkg, dist.Exponential(0.1))
routes(model)
```

/// html | div.result.nb-output

```text
PN/src/powerlaw_1
    src.powerlaw_1 → src.tbabs_1 → PN_arf → PN_rmf → PN_exposure → PN_grouping → PN
PN_bkg/PN_bkg_counts
    PN_bkg_counts → PN_bkg
PN/PN_bkg_counts
    PN_bkg_counts → PN_bkg_to_PN → PN
```
///

When `add_background` receives a spectral model, the background is made of two
contributions of this model. The first contribution goes through the response into the
background. The second contribution goes through the response and through the ratio of the
two regions, into the observation.

```python
bkg_powerlaw = Powerlaw(alpha=dist.Uniform(0, 3), norm=dist.LogUniform(1e-7, 1e-3))
bkg_model = bkg_powerlaw.named("bkg")

model = Model().add(pn, src)
model.add_background(pn, bkg, bkg_model)
model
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
    subgraph frame1 ["bkg"]
        n7("powerlaw_1<br/><small>on 2067 bins</small>")
    end
    style frame1 fill:#3b82f61f,stroke:#c3d6ee
    subgraph frame0 ["src"]
        n0("powerlaw_1<br/><small>on 2067 bins</small>")
        n1("tbabs_1<br/><small>&nbsp;</small>")
    end
    style frame0 fill:#3b82f61f,stroke:#c3d6ee
    n2("PN_arf<br/><small>2067 bins</small>")
    n3("PN_rmf<br/><small>2067 bins → 4096 channels</small>")
    n4("PN_exposure<br/><small>&nbsp;</small>")
    n5("PN_grouping<br/><small>4096 channels → 102 groups</small>")
    n6("PN<br/><small>102 groups</small>")
    n8("PN_bkg_exposure<br/><small>&nbsp;</small>")
    n9("PN_bkg_grouping<br/><small>4096 channels → 102 groups</small>")
    n10("PN_bkg<br/><small>102 groups</small>")
    n11("PN_bkg_to_PN<br/><small>&nbsp;</small>")
    n0 --- n1
    n1 --- n2
    n2 --- n3
    n2 --- n3
    n3 --- n4
    n4 --- n5
    n4 --- n5
    n5 --- n6
    n5 --- n6
    n7 --- n2
    n3 --- n8
    n8 --- n9
    n9 --- n10
    n3 --- n11
    n11 --- n4
    first[" "]
    last[" "]
    first ~~~ n0
    first ~~~ n0
    first ~~~ n7
    first ~~~ n7
    n6 ~~~ last
    n6 ~~~ last
    n6 ~~~ last
    n10 ~~~ last
    n10 ~~~ last
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#1f77b4,stroke-width:2px
    linkStyle 3 stroke:#ff7f0e,stroke-width:2px
    linkStyle 4 stroke:#1f77b4,stroke-width:2px
    linkStyle 5 stroke:#1f77b4,stroke-width:2px
    linkStyle 6 stroke:#ff7f0e,stroke-width:2px
    linkStyle 7 stroke:#1f77b4,stroke-width:2px
    linkStyle 8 stroke:#ff7f0e,stroke-width:2px
    linkStyle 9 stroke:#ff7f0e,stroke-width:2px
    linkStyle 10 stroke:#ff7f0e,stroke-width:2px
    linkStyle 11 stroke:#ff7f0e,stroke-width:2px
    linkStyle 12 stroke:#ff7f0e,stroke-width:2px
    linkStyle 13 stroke:#ff7f0e,stroke-width:2px
    linkStyle 14 stroke:#ff7f0e,stroke-width:2px
    linkStyle 15,16,17,18,19,20,21,22,23 display:none
    classDef scaffold display:none
    class first,last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n6,n10 output
```
///

This call is equivalent to `model.add(bkg, bkg_model)` followed by
`model.add(pn, bkg_model, pn.background_scale(bkg))`. The nodes that `add` receives after
the source are placed after the response. The graph has no rule that is specific to
backgrounds. [Add a background](../examples/background.md) compares these three ways of
adding a background.

## Instrument effects

The instrument of an observation is a tuple of nodes. By default, this tuple is the
response of the observation. The tuple given as `instrument=` replaces this default, and
an observation built without a response requires this argument. Instrument effects are
placed in front of the response:

```python
effects = (
    EnergyShift("MOS1_shift", dist.Uniform(-0.05, 0.05)),
    AreaFactor("MOS1_area", dist.Uniform(0.8, 1.2)),
)

model = Model().add(pn, src)
model.add(mos1, src, instrument=(*effects, *mos1.response))
routes(model)
```

/// html | div.result.nb-output

```text
PN/src/powerlaw_1
    src.powerlaw_1 → src.tbabs_1 → PN_arf → PN_rmf → PN_exposure → PN_grouping → PN
MOS1/src/powerlaw_1
    src.powerlaw_1 → src.tbabs_1 → MOS1_shift → reprojection → MOS1_area → MOS1_arf
    → MOS1_rmf → MOS1_exposure → MOS1_grouping → MOS1
```
///

The energy shift moves flux from one energy to another. It therefore needs the flux beyond
the bins of the response. Like the node of an operator, the node of the shift requires a
wider grid, and the flux is reprojected after it. The parameters of the effects are named
after their nodes:

```python
list(model.parameters)
```

/// html | div.result.nb-output

```text
['src.powerlaw_1.alpha',
 'src.powerlaw_1.norm',
 'src.tbabs_1.nh',
 'MOS1_shift.offset',
 'MOS1_area.factor']
```
///

## A finer grid for a source

`add_path` accepts any node. When a node that has its own grid is placed after the source,
the source is computed on this grid:

```python
grid = pn.response.grid
edges = np.linspace(grid.e_low[0], grid.e_high[-1], 4 * len(grid) + 1)
fine = Node(name="fine", space=EnergyGrid.from_edges(edges))

model = Model()
model.add_path(src, fine, *pn.response, pn.exposure, pn.grouping, pn)
print(model.plan())
```

/// html | div.result.nb-output

```text
PN/src/powerlaw_1: src.powerlaw_1 on 8268 bins, reprojected onto 2067 bins for PN_arf
```
///

A narrow feature under an energy shift needs such a grid. On the bins of the response,
this feature would move by whole bins.

## One grid for all the observations

By default, the source is computed for each observation on the grid of its own response
(see [above](#several-observations)). To compute the source only once, on a single grid,
we place the same node, which has its own grid, in front of each response. A fine grid
makes the effect of the reprojection negligible. Here, we use 20 000 bins that are uniform
in ln E. At every energy, these bins are narrower than the bins of the three responses.

```python
grids = [observation.response.grid for observation in observations.values()]
low = min(grid.e_low[0] for grid in grids)
high = max(grid.e_high[-1] for grid in grids)
edges = np.geomspace(low, high, 20_001)  # uniform in ln E
common = Node(name="common", space=EnergyGrid.from_edges(edges))

model = Model()
for observation in observations.values():
    model.add(observation, src, instrument=(common, *observation.response))
print(model.plan().replace(", ", ",\n    "))
```

/// html | div.result.nb-output

```text
PN/src/powerlaw_1: src.powerlaw_1 on 20000 bins,
    reprojected onto 2067 bins for PN_arf
MOS1/src/powerlaw_1: src.powerlaw_1 on 20000 bins,
    reprojected onto 2394 bins for MOS1_arf
MOS2/src/powerlaw_1: src.powerlaw_1 on 20000 bins,
    reprojected onto 2394 bins for MOS2_arf
```
///

The source is computed once for the three cameras. Its flux is then summed into the bins
of each response. With such fine bins, the alignment between the fine bins and the bins of
a response does not matter. We can compare the resulting counts with the counts of the
default model:

```python
def largest_gap(source):
    """The largest relative difference of the counts with those of the default."""
    own, shared = Model(), Model()
    for observation in observations.values():
        own.add(observation, source)
        shared.add(observation, source, instrument=(common, *observation.response))
    own, shared = own.forward(), shared.forward()
    gaps = {name: np.max(np.abs(shared[name] / own[name] - 1)) for name in own}
    return {name: f"{gap:.0e}" for name, gap in gaps.items()}


powerlaw = Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-6, 1e-2))
alone, absorbed = largest_gap(powerlaw.named("alone")), largest_gap(src)
print("power law alone", alone)
print("absorbed       ", absorbed)
```

/// html | div.result.nb-output

```text
power law alone {'PN': '1e-06', 'MOS1': '1e-06', 'MOS2': '2e-06'}
absorbed        {'PN': '5e-03', 'MOS1': '1e-02', 'MOS2': '1e-02'}
```
///

With a power law alone, the counts are the same to about one part in a million, so the
reprojection adds no error. With the absorption, the counts differ by up to 1 %, in the
groups of the MOS cameras near 0.53 keV. The reprojection is not the cause of this
difference. A factor is averaged over each bin of the grid on which it is computed. The
absorption has structures that are narrower than the 5 eV bins of these cameras, and the
fine grid resolves them. Of the two results, the result of the fine grid is the closer to
an evaluation on bins that are twenty times finer still. However, the fine grid also costs
more: the model is computed on 20 000 bins. Without the fine grid, it is computed on 4461 bins,
which are the two distinct grids of the three responses.

## Two paths into one observation

A source can reach the same observation twice. For instance, the extra-large response of
XRISM/Resolve has two matrices behind a single effective area: its core and its
electron-loss continuum (see
[`load_responses`](../references/forward.md#jaxspec.forward.response.load_responses)).
The second path needs its own label. In the following cell, we build an artificial second
matrix from the first one:

```python
arf, rmf = pn.response
tail = RMF(rmf.grid, rmf.channels, 0.01 * rmf.redistribution, name="PN_rmf_tail")

model = Model().add(pn, src)
model.add(pn, src, instrument=(arf, tail), label="PN/src/tail")
routes(model)
```

/// html | div.result.nb-output

```text
PN/src/powerlaw_1
    src.powerlaw_1 → src.tbabs_1 → PN_arf → PN_rmf → PN_exposure → PN_grouping → PN
PN/src/tail/powerlaw_1
    src.powerlaw_1 → src.tbabs_1 → PN_arf → PN_rmf_tail → PN_exposure → PN_grouping
    → PN
```
///

Both paths go through the same `PN_arf` node.

## Several regions of the sky

Several regions of a detector can each see several regions of the sky. In this case, each
pair of a sky region and a detector region has its own effective area, which is placed in
front of the same matrix. In the following cell, we use two mock observations, and we
build artificial areas from the area of PN:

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
model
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
    subgraph frame1 ["ring"]
        n11("powerlaw_1<br/><small>on 2067 bins</small>")
        n12("tbabs_1<br/><small>&nbsp;</small>")
    end
    style frame1 fill:#3b82f61f,stroke:#c3d6ee
    subgraph frame0 ["core"]
        n0("powerlaw_1<br/><small>on 2067 bins</small>")
        n1("tbabs_1<br/><small>&nbsp;</small>")
    end
    style frame0 fill:#3b82f61f,stroke:#c3d6ee
    n2("core_in_det1<br/><small>2067 bins</small>")
    n3("PN_rmf<br/><small>2067 bins → 4096 channels</small>")
    n4("det1_exposure<br/><small>&nbsp;</small>")
    n5("det1_grouping<br/><small>4096 channels → 4096 groups</small>")
    n6("det1<br/><small>4096 groups</small>")
    n7("core_in_det2<br/><small>2067 bins</small>")
    n8("det2_exposure<br/><small>&nbsp;</small>")
    n9("det2_grouping<br/><small>4096 channels → 4096 groups</small>")
    n10("det2<br/><small>4096 groups</small>")
    n13("ring_in_det1<br/><small>2067 bins</small>")
    n14("ring_in_det2<br/><small>2067 bins</small>")
    n0 --- n1
    n1 --- n2
    n2 --- n3
    n3 --- n4
    n3 --- n4
    n4 --- n5
    n4 --- n5
    n5 --- n6
    n5 --- n6
    n1 --- n7
    n7 --- n3
    n3 --- n8
    n3 --- n8
    n8 --- n9
    n8 --- n9
    n9 --- n10
    n9 --- n10
    n11 --- n12
    n12 --- n13
    n13 --- n3
    n12 --- n14
    n14 --- n3
    first[" "]
    last[" "]
    first ~~~ n0
    first ~~~ n0
    first ~~~ n11
    first ~~~ n11
    n6 ~~~ last
    n6 ~~~ last
    n6 ~~~ last
    n10 ~~~ last
    n10 ~~~ last
    n10 ~~~ last
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#1f77b4,stroke-width:2px
    linkStyle 3 stroke:#1f77b4,stroke-width:2px
    linkStyle 4 stroke:#ff7f0e,stroke-width:2px
    linkStyle 5 stroke:#1f77b4,stroke-width:2px
    linkStyle 6 stroke:#ff7f0e,stroke-width:2px
    linkStyle 7 stroke:#1f77b4,stroke-width:2px
    linkStyle 8 stroke:#ff7f0e,stroke-width:2px
    linkStyle 9 stroke:#1f77b4,stroke-width:2px
    linkStyle 10 stroke:#1f77b4,stroke-width:2px
    linkStyle 11 stroke:#1f77b4,stroke-width:2px
    linkStyle 12 stroke:#ff7f0e,stroke-width:2px
    linkStyle 13 stroke:#1f77b4,stroke-width:2px
    linkStyle 14 stroke:#ff7f0e,stroke-width:2px
    linkStyle 15 stroke:#1f77b4,stroke-width:2px
    linkStyle 16 stroke:#ff7f0e,stroke-width:2px
    linkStyle 17 stroke:#ff7f0e,stroke-width:2px
    linkStyle 18 stroke:#ff7f0e,stroke-width:2px
    linkStyle 19 stroke:#ff7f0e,stroke-width:2px
    linkStyle 20 stroke:#ff7f0e,stroke-width:2px
    linkStyle 21 stroke:#ff7f0e,stroke-width:2px
    linkStyle 22,23,24,25,26,27,28,29,30,31 display:none
    classDef scaffold display:none
    class first,last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n6,n10 output
```
///

The graph has four paths, two into each output, and they all go through `PN_rmf`.

## A lot

A [`Lot`](../references/forward.md#jaxspec.forward.lot.Lot) is an array of observations
that share their grouping and the matrix of their response. A lot is a single output of
the graph, and `lot.each` creates a parameter with one value per observation:

```python
pulses = [Observation.mock(pn.response, 1e3, name=f"pulse_{i}") for i in range(5)]

model = Model()
lot = model.lot(pulses, name="pulses")
norm = lot.each(dist.LogUniform(1e-6, 1e-2))  # one value per pulse
model.add(lot, absorbed_powerlaw("pulsed", norm=norm))
model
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
    subgraph frame0 ["pulsed"]
        n0("powerlaw_1<br/><small>on 2067 bins</small>")
        n1("tbabs_1<br/><small>&nbsp;</small>")
    end
    style frame0 fill:#3b82f61f,stroke:#c3d6ee
    n2("PN_arf<br/><small>2067 bins</small>")
    n3("PN_rmf<br/><small>2067 bins → 4096 channels</small>")
    n4("pulses_exposure<br/><small>&nbsp;</small>")
    n5("pulse_0_grouping<br/><small>4096 channels → 4096 groups</small>")
    n6@{ shape: st-rect, label: "pulses<br/><small>5 × 4096 groups</small>" }
    n0 --- n1
    n1 --- n2
    n2 --- n3
    n3 --- n4
    n4 --- n5
    n5 --- n6
    first[" "]
    last[" "]
    first ~~~ n0
    first ~~~ n0
    n6 ~~~ last
    n6 ~~~ last
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#1f77b4,stroke-width:2px
    linkStyle 3 stroke:#1f77b4,stroke-width:2px
    linkStyle 4 stroke:#1f77b4,stroke-width:2px
    linkStyle 5 stroke:#1f77b4,stroke-width:2px
    linkStyle 6,7,8,9 display:none
    classDef scaffold display:none
    class first,last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n6 output
```
///

The graph has a single path, as it does for a single observation. The values carry the
axis of the lot in front of the axis of the energies or of the groups. As a result, each
node computes the five spectra at once:

```python
{name: (p.shape, p.dims) for name, p in model.parameters.items()}
```

/// html | div.result.nb-output

```text
{'pulsed.powerlaw_1.alpha': ((), ()),
 'pulsed.powerlaw_1.norm': ((5,), ('pulses',)),
 'pulsed.tbabs_1.nh': ((), ())}
```
///

```python
{name: counts.shape for name, counts in model.forward().items()}
```

/// html | div.result.nb-output

```text
{'pulses': (5, 4096)}
```
///

The backgrounds of a lot are given as a second lot, which is built along the first one
(see [Add a background](../examples/background.md#the-backgrounds-of-a-lot)).
[Pulse by pulse spectroscopy](../analysis/pulse_by_pulse.md) fits 99 pulses in this way.

[What is computed once](evaluation.md) shows how these graphs are transformed before they
are evaluated.
