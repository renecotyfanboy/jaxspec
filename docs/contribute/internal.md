# Internal working of `jaxspec`

## Four packages

- `jaxspec.graph` is the engine: the parameters, the energy grids, the nodes and the
  walk that evaluates them. It knows nothing of spectra or files.
- `jaxspec.data` reads the files: [OGIP](https://heasarc.gsfc.nasa.gov/docs/heasarc/ofwg/docs/spectra/ogip_92_007/node5.html)
  spectra, ARFs and RMFs. It knows nothing of models.
- `jaxspec.model` holds the spectral components, the operators (convolutions) and the
  spectral models.
- `jaxspec.forward` builds, from what `data` reads, the nodes of an observation (its
  effective area, its redistribution, its exposure, its grouping, its counts) and the
  graph that connects them to the spectral models: [`Model`][jaxspec.forward.model.Model].

## Contributions and paths

A model is a graph of nodes. Each contribution is a path from a source, an additive
component, to an output, an observation. A spectral model gives one contribution per
additive component: `Tbabs() * (Powerlaw() + Blackbodyrad())` gives two, the power law
then the absorption, and the black body then the absorption. Each use of a component is
one node: here a single node of `Tbabs`, which both contributions go through.

```mermaid
flowchart LR
    P("powerlaw");
    B("blackbody");
    T{{"tbabs"}};
    A("ARF");
    R("RMF");
    E[/"exposure"/];
    G("grouping");
    O[("observation")];
    P --> T;
    B --> T;
    T --> A;
    A --> R;
    R --> E;
    E --> G;
    G --> O;
```

The edges carry the label of their contribution, `<observation>/<model>/<component>`. A
node receives one value per contribution going through it and gives back as many: a
factor multiplies each of them, a matrix multiplies all of them at once. What reaches an
observation is summed; `model.forward(components=True)` gives each contribution apart.

A background is two contributions of its model: one through the background spectrum,
and one through the source spectrum, scaled by the ratio of their extraction areas.

## Grids

Each node says on which space it takes its input. The effective area and the
redistribution take their energy grid, the grouping its channels. A component or a
factor takes the space of the node after it, so that nothing is converted: a source is
integrated directly on the grid of the response. A convolution takes a grid of its own,
wider than the one after it, or uniform in ln E for a velocity. When a node gives
another grid than the next one takes, the flux is reprojected from one to the other.
`model.plan()` tells the grid of each source and the reprojections.

## Parameters

A parameter is a [`Param`][jaxspec.graph.param.Param]: a value, and a prior when it is
free. Components and nodes hold theirs, and `set_parameters` changes them in place. The
same `Param` in several places is one parameter of the model, named after the first node
it feeds.

## Evaluation

Everything that does not depend on the parameters is computed once, when the model is
first evaluated: the grids, the reprojections, and the products of the fixed steps of
each path (area, redistribution, grouping) into a single matrix. Single numbers, such as
the exposures, are applied before it. Paths through the same response into observations
grouped alike share this matrix, which multiplies their contributions at once.

When only the total counts are needed, as in a fit, the contributions that go on through
the same steps to the same observation are summed as soon as they meet: the matrix then
multiplies one spectrum per observation, not one per contribution.

The arrays of the model (matrices, tables of the components, observed counts) are
passed to the compiled functions as arguments, `model.arrays`, rather than embedded in
them: the fitters do this, and so should any code compiling around
[`model.forward`][jaxspec.forward.model.Model.forward].
