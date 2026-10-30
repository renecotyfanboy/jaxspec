# Internal working of `jaxspec`

## Three packages

- `jaxspec.data` reads the files: [OGIP](https://heasarc.gsfc.nasa.gov/docs/heasarc/ofwg/docs/spectra/ogip_92_007/node5.html)
  spectra, ARFs and RMFs. It knows nothing of models.
- `jaxspec.model` holds everything that has parameters: spectral components and models,
  the [instrument effects][jaxspec.model.instrument.InstrumentEffect] and
  [`Scale`][jaxspec.model.instrument.Scale].
- `jaxspec.forward` builds, from what `data` reads, the nodes that turn a spectrum into
  counts (energy grids, instruments, observations), and the graph that connects them to
  the models: [`Model`][jaxspec.forward.model.Model].

## Nodes and paths

Everything in the graph is a node. A path starts at a spectral model (or at counts,
for a background) and ends at an observation. Along the path, each node takes what the
previous one gives:

```mermaid
flowchart LR
    M("Spectral model");
    I("Instrument");
    E("Exposure");
    O("Observation");
    M --> |" spectrum "| I;
    I --> |" rate per channel "| E;
    E --> |" counts per channel "| O;
```

An instrument integrates the spectrum over its energy grid, then applies its effective
area and its redistribution. Its effects act at their step of this response: the
energies the model is evaluated at, a factor per energy bin, the rate reaching the
detector, the redistribution, or the rate per channel.

`add_path` checks each step when the path is added, and the error names the node that
cannot take its input. Every observation that receives a path is one Poisson factor of
the likelihood; its counts are grouped as in the file.

## Parameters

A parameter is a [`Param`][jaxspec.model.node.Param] held by a node: an initial value,
and a prior or a fixed value. The same `Param` on several nodes is one parameter. The
parameter table of the model names each one after the first path added that reaches it,
and records the changes made afterwards: nodes and parameters themselves never change.
A fixed parameter can only be given its own value.

## Evaluation

Everything that does not depend on the parameters is computed once, when the model is
first evaluated. The fixed steps of a path (area, redistribution, exposure, grouping)
become a single matrix, and each spectral model is evaluated once per energy grid,
whatever the number of observations using it. An evaluation is then one spectrum per
model and grid, and one matrix product per path.

A spectral model has a graph of its own, which records how its components combine. It
is computed as it is written: each component once, then one operation for each `+` and
`*` (`Tbabs() * (a + b)` is one sum and one product). This graph is kept apart from the
graph of the model. There, a node is an object and a path is a chain of steps. In a
spectral model, a node is one use of a component (`p + p` counts `p` twice) and an
operation combines two spectra: for the graph of the model, a spectral model is a single
node, where paths start.

The graph also shows which work paths share. Spectral models of the same structure
(same components, written and sharing their parameters the same way) are evaluated
together, in one vectorised call.
Observations grouped alike and seen through the same response share one matrix, the
exposure of each being applied apart: their spectra are stacked and folded in a single
product. The effects of an instrument apply
between these steps, and everything entering an instrument for one observation is
summed before its effects on the rate (such as pile-up), which may not be linear.

The arrays of the model (matrices, tables of the components, observed counts) are
passed to the compiled functions as arguments, `model.arrays`, rather than embedded in
them: the fitters do this, and so should any code compiling around
[`model.forward`][jaxspec.forward.model.Model.forward].
