# Setting the parameters

Every parameter of a model is either **free**, in which case it has a prior, or **fixed**
to a value. This page shows how to set the parameters, how to share them between
observations, and how to write your own NumPyro model when you need more flexibility.

## At construction

The simplest way is to set each parameter when you create its component.

```python
import numpyro.distributions as dist
from jaxspec.model import Blackbodyrad, Powerlaw, Tbabs

src = (
    Tbabs(nh=0.1)  # (1)!
    * (
        Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-5, 1e-2))  # (2)!
        + Blackbodyrad(kT=dist.Uniform(0, 5), norm=dist.LogUniform(1e-2, 1e2))
    )
).named("src")
```

1. If you give a number, the parameter is fixed to this value.
2. If you give a distribution, the parameter is free and this distribution is its prior.

If you do not set a parameter, it keeps its default value. This default value can be used
to evaluate the model, but not to fit it. Every parameter must be given either a prior or
a value before a fit. Otherwise, the fit does not start and the error lists the
parameters that remain to be set.

## Setting them later

Once the model is built, `model.parameters` lists every parameter by name, with its prior
or its value. You can change them with `model.set_parameters`, which takes a dictionary.
Its keys are parameter names, or patterns with `*` to select several parameters at once.
As before, a distribution makes the parameter free, while a number or an array fixes it.

```python
from jaxspec.forward import Model, load_example_observations

observations = load_example_observations("NGC7793_ULX4_ALL")
model = Model()
for obs in observations.values():
    model.add(obs, src)

model.set_parameters({
    "src.tbabs_1.nh": dist.Uniform(0, 1),
    "src.blackbodyrad_*": 1.0,  # (1)!
})
model.parameters
```

1. This pattern fixes every parameter of the black body to 1.

```
{'src.powerlaw_1.alpha': Param(1.7, Uniform(low=0, high=5)),
 'src.powerlaw_1.norm': Param(0.0001, LogUniform(low=1e-05, high=0.01)),
 'src.tbabs_1.nh': Param(0.1, Uniform(low=0, high=1)),
 'src.blackbodyrad_1.kT': Param(1.0, fixed),
 'src.blackbodyrad_1.norm': Param(1.0, fixed)}
```

You can also set the parameters of a single component with its own `set_parameters`
method. In this case, the keys are the names of the parameters inside the component:
`src.tbabs_1.set_parameters({"nh": dist.Uniform(0, 1)})`. In both cases, the parameter
itself is modified in place. As a result, the change applies to every model built with
this component.

Note that a fit stores the state of the parameters at the time it is run. Its result is
therefore not modified if you set the parameters again afterwards.

## Sharing parameters

When you add the same model to several observations, these observations share all its
parameters. If you want to share only some of the parameters, you can give the parameter
of one component to another component.

```python
sky = (Tbabs(nh=src.tbabs_1.nh) * Powerlaw(norm=dist.LogUniform(1e-5, 1e-2))).named("sky")
```

Here, `sky` uses the absorption column of `src`. There is a single parameter for both
models, and it is fitted only once. This parameter takes its name from the first of these
models that is added to the forward model.

You can use this to let a parameter vary between observations. To do so, build one model
per observation, and share all the other parameters between these models. In the
following example, each camera has its own normalisation for the power law, and all the
other parameters are common.

```python
model = Model()
for name, obs in observations.items():
    source = (
        Tbabs(nh=src.tbabs_1.nh)
        * (
            Powerlaw(alpha=src.powerlaw_1.alpha, norm=dist.LogUniform(1e-5, 1e-2))
            + Blackbodyrad(kT=src.blackbodyrad_1.kT, norm=src.blackbodyrad_1.norm)
        )
    ).named(f"src_{name}")
    model.add(obs, source)
```

The model now has three power-law normalisations: `src_PN.powerlaw_1.norm`,
`src_MOS1.powerlaw_1.norm` and `src_MOS2.powerlaw_1.norm`. The shared parameters come from
`src`, but `src` itself is not in the forward model. They are therefore named after the
first model that uses them: `src_PN.tbabs_1.nh`, `src_PN.powerlaw_1.alpha`, and so on.

## Parameter names

The names listed in `model.parameters` are also the names of the posterior samples. After
a fit, `result.inference_data.posterior["src_MOS1.powerlaw_1.norm"]` contains the
posterior draws of the following parameter:

```python
model.parameters["src_MOS1.powerlaw_1.norm"]
```

The parameters of the other nodes of the graph are named `<node>.<argument>`. For
instance, a cross-normalisation is a free factor applied to the effective area of one
camera. It is added as a node in the instrument of this camera, and its parameter is named
`MOS1_area.factor` in the following example.

```python
from jaxspec.forward import AreaFactor

mos1 = observations["MOS1"]
model.add(mos1, src, instrument=(AreaFactor("MOS1_area", dist.Uniform(0.8, 1.2)), *mos1.response))
```

## Your own NumPyro model

For more complex cases, such as hierarchical or correlated priors, you can write your own
NumPyro model. This function has to sample the parameters, compute the expected counts
with [`model.forward`][jaxspec.forward.model.Model.forward], and declare the observed
counts. In the following example, the cross-normalisations of the two MOS cameras are
drawn around a common mean.

```python
import numpyro
from jaxspec.fit import MCMCFitter
from jaxspec.forward import AreaFactor

model = Model()
model.add(observations["PN"], src)
for name in ("MOS1", "MOS2"):
    area = AreaFactor(f"{name}_area", dist.Uniform(0.5, 1.5))  # (1)!
    model.add(observations[name], src, instrument=(area, *observations[name].response))


def hierarchical(arrays, observed=True):
    mu = numpyro.sample("area_mu", dist.Normal(1.0, 0.1))
    sigma = numpyro.sample("area_sigma", dist.HalfNormal(0.1))
    values = {
        name: numpyro.sample(name, prior)
        for name, prior in {
            "src.powerlaw_1.alpha": dist.Uniform(0, 5),
            "src.powerlaw_1.norm": dist.LogUniform(1e-5, 1e-2),
            "src.blackbodyrad_1.kT": dist.Uniform(0, 5),
            "src.blackbodyrad_1.norm": dist.LogUniform(1e-2, 1e2),
            "MOS1_area.factor": dist.Normal(mu, sigma),
            "MOS2_area.factor": dist.Normal(mu, sigma),
        }.items()
    }
    for name, counts in model.forward(values, arrays).items():
        with numpyro.plate(f"observed_plate.{name}", counts.shape[-1]):
            numpyro.sample(
                f"observed.{name}",
                dist.Poisson(counts),
                obs=arrays["data"][name] if observed else None,
            )


result = MCMCFitter(model, numpyro_model=hierarchical).fit()
```

1. The NumPyro model below samples these factors, so they are free parameters of the fit.
   The prior given here is not used.

A NumPyro model given to a fitter must follow a few rules, because the fit and its result
rely on them:

- Its signature is `(arrays, observed=True)`. `arrays` contains the arrays of the model
  (responses, observed counts) and must be passed to `model.forward`. `observed` is a flag
  that is described below.
- Each value given to `model.forward` must be a NumPyro site named after its parameter.
  This site is either sampled under this name, as in the example, or recorded with
  `numpyro.deterministic(name, value)` when the function computes the value. The result
  reads the parameters from these sites to compute its fluxes and plots. The parameters
  that the function does not sample keep their value, such as the fixed absorption here.
- Each observation (or lot) must have a site named `observed.<name>`, which follows the
  distribution of its counts. This distribution is Poisson for an observation made of
  counts. For an observation that was read with errors, use the distribution returned by
  `model.observations[name].likelihood(counts, arrays["errors"][name])`.
- This site must be conditioned on `arrays["data"][name]` when `observed` is true, and
  left unconditioned otherwise. The fitter uses the unconditioned site to draw the
  predictive counts, and computes the log-likelihood of the result on
  `arrays["data"][name]`.
- You can add other observed sites, such as an external measurement or a
  `numpyro.factor`. They are taken into account in the fit. However, they are not part of
  the log-likelihood of an observation, and they are not variables of the posterior.

Finally, note that the fitter uses the state of `model` at the time `fit()` is called.
