# Internal working of `jaxspec`

## Internal packages

- `jaxspec.graph` contains the engine: the parameters, the energy grids, the nodes and the
  walk that evaluates them. This engine does not depend on spectra or files.
- `jaxspec.data` contains the file-reader methods: [OGIP](https://heasarc.gsfc.nasa.gov/docs/heasarc/ofwg/docs/spectra/ogip_92_007/node5.html)
  spectra, ARFs and RMFs.
- `jaxspec.model` contains the spectral model machinery and components.
- `jaxspec.forward` contains the classes to build the forward model [`Model`][jaxspec.forward.model.Model], which is
the link between data, instrument and spectral models.
- `jaxspec.plot` contains the plotting functions.
- `jaxspec.result` holds the result containers
  [`FitResult`][jaxspec.result.FitResult].
- `jaxspec.fit` holds the fitters (MCMC, variational inference, nested sampling).

## Contributions and paths

A forward model is a graph of nodes. This graph describes the links between the different quantities involved in X-ray spectroscopy,
and will track how the contributions, defined by the source terms (generally additive components from spectral models), will
contribute to the output terms (generally observations). A spectral model gives one
contribution for each of its additive components. For instance,
`Tbabs() * (Powerlaw() + Blackbodyrad())` gives two contributions: the power law followed
by the absorption, and the black body followed by the absorption. Each use of a component
in a model is a single node of the graph. Here, there is only one `Tbabs` node, and both
contributions go through it (see [Spectral models as paths](../dev/spectral_model.ipynb)).

The [fitting example](../examples/fitting_example.md#perform-the-inference) shows the
graph of this model for one observation. The page on [the graph engine](../dev/graph.ipynb)
shows how to build such graphs by hand, node by node.

In the drawing, each spectral model has one line. The contributions of the model share
this line where their paths go through the same nodes. Each edge of the graph carries the
label of its contribution, which is written `<observation>/<model>/<component>`. A node
receives one value for each contribution that goes through it, and returns one value for
each of them. For instance, a factor multiplies each value, while a matrix multiplies all
the values in a single product. The contributions that reach an observation are summed to
give its expected counts. You can also get each contribution separately with
`model.forward(components=True)`.

A background model adds two contributions to the graph. The first one goes into the
background spectrum. The second one goes into the source spectrum, and is scaled by the
ratio of the two extraction areas. The page
[Forward models, case by case](../dev/forward_model.ipynb) shows the graph obtained for each
way of building a model.

## Lots

A lot is an array of observations that share the same channels, the same grouping and the
same redistribution matrix. Typical examples are the pulses of a pulsar or the regions of
an image. A lot is a single output of the graph. Its values have the axes of the array in
front of the channel axis, so each node computes the values of all the observations at
once. A parameter with one value per observation (`lot.each(prior)`) has the same leading
axes.

## Grids

Each node declares the space on which it expects its input. The effective area and the
redistribution matrix work on their energy grid, and the grouping works on the channels of
the detector. A component or a factor has no space of its own: it uses the space of the
next node in the path. As a result, a source is integrated directly on the energy grid of
the response, without any conversion. An operator can require its own grid, for instance a
grid wider than the grid of the next node, or a grid uniform in $\ln E$ for a velocity
broadening. When the output grid of a node differs from the input grid of the next node,
the flux is reprojected from one grid to the other. `model.plan()` lists the grid of each
source and the reprojections.

## Parameters

A parameter is a [`Param`][jaxspec.graph.param.Param] object, which contains a value, and
a prior when the parameter is free. Components and nodes store their own parameters, and
`set_parameters` modifies these objects in place. If the same `Param` is used in several
places, it is a single parameter of the model. It is named after the first node that uses
it.

## Evaluation

Every quantity that does not depend on the parameters is computed only once, when the
model is evaluated for the first time. This includes the grids, the reprojections, and the
product of the fixed steps of each path (effective area, redistribution, grouping), which
is stored as a single matrix. Single numbers, such as the exposures, are applied before
this matrix. When several paths go through the same response into observations with the
same grouping, they share this matrix, and their contributions are multiplied in a single
product. The page [What is computed once](../dev/evaluation.ipynb) illustrates this with the
example observations.

A fit only needs the total counts of each observation. In this case, the contributions
that go through the same remaining steps to the same observation are summed as soon as
their paths meet. The matrix then multiplies one spectrum per observation, instead of one
spectrum per contribution.

The arrays of the model (matrices, tables of the components, observed counts) are gathered
in `model.arrays`. They are passed to the compiled functions as arguments, and are not
embedded in the compiled code as constants. The fitters already do this. If you compile
your own function around [`model.forward`][jaxspec.forward.model.Model.forward], you
should pass `model.arrays` as an argument too.

Finally, the page [From the graph to the fit](../dev/inference.ipynb) follows a model from
its graph to the NumPyro model, the fitters and the result.
