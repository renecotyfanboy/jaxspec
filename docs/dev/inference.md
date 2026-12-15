<!-- Written from inference.ipynb by scripts/render_notebooks.py: edit the notebook. -->

[:material-download:](inference.ipynb){ .md-content__button .md-icon title="Download this notebook" download }

# From the graph to the fit

A fit needs three things: a probabilistic model, a sampler, and a way to read the draws.
`Model` writes the probabilistic model from its graph. The fitters run the sampler. A
`FitResult` reads the draws, and we select the draws to read by giving it the objects of
the graph. In this page, we follow small models through these three steps.
[What is computed once](evaluation.md) shows the graph that an evaluation walks.

```python
import textwrap
import warnings

import numpy as np
import numpyro.distributions as dist

from numpyro import handlers

from jaxspec.data import OGIPWarning
from jaxspec.fit import MCMCFitter
from jaxspec.forward import Model, Observation, load_example_observations
from jaxspec.model import Diskbb, Powerlaw, Tbabs

# The example files depart a little from the OGIP standards.
warnings.simplefilter("ignore", OGIPWarning)


def sites(model):
    """The sites of a model: name, distribution, shape and plates."""
    seeded = handlers.seed(model.numpyro_model, 0)
    for name, site in handlers.trace(seeded).get_trace(model.arrays).items():
        if site["type"] == "plate":
            continue
        what = "deterministic"
        if site["type"] == "sample":
            fn = site["fn"]
            while isinstance(fn, dist.Independent | dist.ExpandedDistribution):
                fn = fn.base_dist  # what NumPyro wraps a prior in to give it a shape
            what = type(fn).__name__
        plates = ", ".join(frame.name for frame in site.get("cond_indep_stack", []))
        shape = np.shape(site["value"])
        print(f"{name:<32}{what:<14}{shape!s:<10}{plates}".rstrip())


def absorbed_powerlaw(name, norm=dist.LogUniform(1e-6, 1e-2)):
    """An absorbed power law with its priors, named `name`."""
    powerlaw = Powerlaw(alpha=dist.Uniform(0, 5), norm=norm)
    return (Tbabs(nh=dist.Uniform(0, 1)) * powerlaw).named(name)


pn = load_example_observations("NGC7793_ULX4_PN")["PN"]
```

## The NumPyro model

[`numpyro_model`](../references/forward.md#jaxspec.forward.model.Model.numpyro_model)
reads the parameters of the graph, evaluates the graph, and gives its likelihood to each
output. In the following cell, the model is an absorbed disk, and the counts of the
background are free:

```python
disk = Diskbb(Tin=dist.Uniform(0.1, 2), norm=dist.LogUniform(1e-5, 1e-1))
src = (Tbabs(nh=dist.Uniform(0, 1)) * disk).named("src")

model = Model().add(pn, src)
model.add_background(pn, pn.background(), dist.Exponential(0.1))
sites(model)
```

/// html | div.result.nb-output

```text
src.diskbb_1.Tin                Uniform       ()
src.diskbb_1.norm               LogUniform    ()
src.tbabs_1.nh                  Uniform       ()
PN_bkg_counts.values            Exponential   (102,)
derived.src.diskbb_1.norm_xspec deterministic ()
observed.PN_bkg                 Poisson       (102,)    observed_plate.PN_bkg
observed.PN                     Poisson       (102,)    observed_plate.PN
```
///

The model has three kinds of sites:

- A free parameter is a site that has the name of the parameter, and its prior as
  distribution. A fixed parameter is not a site: its value is passed to `forward`
  unchanged.
- A quantity that a component publishes with `derived_quantities` is a deterministic site,
  named `derived.<model>.<component>.<name>`.
- An output is an observed site, named `observed.<output>`, in a plate over its groups.
  The distribution of this site is given by the likelihood of the output, for the counts
  that `forward` expects.

When a parameter has neither a prior nor a fixed value, `numpyro_model` raises an error
that names this parameter:

```python
try:
    Model().add(pn, Powerlaw()).numpyro_model()
except ValueError as error:
    print(textwrap.fill(str(error), 84))
```

/// html | div.result.nb-output

```text
Neither prior nor fixed value for ['model_1.powerlaw_1.alpha',
'model_1.powerlaw_1.norm']: set them before inference, e.g. with
model.set_parameters.
```
///

## The likelihood of an output

The distribution of an observed site is given by the output itself. Its
`likelihood(expected, errors)` method returns a Poisson distribution for counts, and a
Gaussian distribution for an observation that was given errors, such as a net spectrum:

```python
net = Observation(
    np.full(len(pn.channels), 3.0),
    pn.channels,
    exposure=1e3,
    errors=0.5,
    grouping=pn.grouping,
    response=pn.response,
    name="net",
)
sites(Model().add(net, absorbed_powerlaw("src")))
```

/// html | div.result.nb-output

```text
src.powerlaw_1.alpha            Uniform       ()
src.powerlaw_1.norm             LogUniform    ()
src.tbabs_1.nh                  Uniform       ()
observed.net                    Normal        (102,)    observed_plate.net
```
///

The errors of the groups are part of the arrays of the model, in
`model.arrays["errors"]`, next to the observed counts. As a result, the likelihood
receives the errors and the counts as arguments, in the same way as the compiled code
receives the other arrays.

## Lots and plates

A parameter of a lot takes one value per observation. This parameter is a single site,
placed in a plate that is named after the axis of the lot:

```python
pulses = [Observation.mock(pn.response, 1e3, name=f"pulse_{i}") for i in range(5)]

model = Model()
lot = model.lot(pulses, name="pulses")
norm = lot.each(dist.LogUniform(1e-6, 1e-2))  # one value per pulse
model.add(lot, absorbed_powerlaw("pulsed", norm=norm))
sites(model)
```

/// html | div.result.nb-output

```text
pulsed.powerlaw_1.alpha         Uniform       ()
pulsed.powerlaw_1.norm          LogUniform    (5,)      pulses
pulsed.tbabs_1.nh               Uniform       ()
observed.pulses                 Poisson       (5, 4096) observed_plate.pulses, pulses
```
///

The likelihood of the lot is also a single site, placed in the plate of the lot and in the
plate of its groups. In the inference data, the axis of the lot keeps its name, `pulses`,
and the axis of the groups is named `pulses_groups`.

## The fitters

A fitter receives the model when it is created, and it works on a copy of this model. The
copy has its own graph, built on the same nodes and the same parameters. A path that is
added to the model afterwards is therefore not added to the copy. For this reason, build
the model completely before creating the fitter. In the following cell, we run a short
fit, so that we have a result to read:

```python
src = absorbed_powerlaw("src")
model = Model().add(pn, src)

fitter = MCMCFitter(model)
result = fitter.fit(
    num_warmup=200,
    num_samples=200,
    num_chains=1,
    mcmc_kwargs={"progress_bar": False},
)
fitter.model is model, fitter.model.parameters == model.parameters
```

/// html | div.result.nb-output

```text
(False, True)
```
///

The fitter samples `numpyro_model`, with `model.arrays` as its argument. Then, it builds
the inference data, which is an xarray `DataTree` in the form that ArviZ reads. The
variables of this `DataTree` are named after the sites:

```python
tree = result.inference_data
{group: list(tree[group].data_vars) for group in tree.children}
```

/// html | div.result.nb-output

```text
{'posterior': ['src.powerlaw_1.alpha',
  'src.powerlaw_1.norm',
  'src.tbabs_1.nh'],
 'prior': ['src.powerlaw_1.alpha', 'src.powerlaw_1.norm', 'src.tbabs_1.nh'],
 'posterior_predictive': ['observed.PN'],
 'log_likelihood': ['observed.PN'],
 'observed_data': ['observed.PN']}
```
///

[`MCMCFitter`](../references/fitting.md#jaxspec.fit.MCMCFitter),
[`VIFitter`](../references/fitting.md#jaxspec.fit.VIFitter) and
[`NSFitter`](../references/fitting.md#jaxspec.fit.NSFitter) draw the posterior in
different ways, and they all end with the same `build_inference_data`. A fitter also
accepts a NumPyro model of your own, written around `model.forward` (see
[`Fitter`](../references/fitting.md#jaxspec.fit.Fitter)).

## Reading a result

A [`FitResult`](../references/results.md#jaxspec.result.FitResult) holds the model and
the inference data. Its readers take the object itself as an argument: an observation, a
lot, an observation of a lot or a parameter. A reader then finds the place of this object
in the graph:

```python
alpha = src.powerlaw_1.alpha

print("posterior ", result.posterior.of(alpha).shape)
print("predictive", result.predictive.of(pn).shape)
print("expected  ", result.expected.of(pn).shape)
print("statistic ", result.statistic.of(pn).shape)
```

/// html | div.result.nb-output

```text
posterior  (1, 200)
predictive (1, 200, 102)
expected   (1, 200, 102)
statistic  (1, 200)
```
///

The first two axes are the chains and the draws. The posterior and the predictive counts
are read from the inference data. The expected counts, which have no noise, are computed
again with `forward` for each draw. This computation is compiled once per output. With
`components=True`, the expected counts are returned for each contribution:

```python
parts = result.expected.of(pn, components=True)
{label: counts.shape for label, counts in parts.items()}
```

/// html | div.result.nb-output

```text
{'PN/src/powerlaw_1': (1, 200, 102)}
```
///

When a result is created, it records which parameters are free, and the values of the
fixed parameters. Setting a parameter afterwards therefore does not change the values that
the result reads. After a result is loaded from a file, its graph contains its own
objects. To read such a result, use the objects that it holds, for instance
`result.observations["PN"]`.

## Without a fitter

To use a sampler from another library, the model provides its log-density directly, with
`parameter_names`, `array_to_dict`, `log_posterior_prob` and `log_likelihood` (see
[Interface with other frameworks](../examples/external_samplers.md)).
