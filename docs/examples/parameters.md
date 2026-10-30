# Setting the parameters

Every parameter of a model is either **free**, with a prior, or **fixed**, at a value.
This page shows how to set them, how to share them between observations or tie them
together, and how to go further with your own NumPyro model.

## At construction

The simplest is to set each parameter when its component is created:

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

1. A number fixes the parameter.
2. A distribution makes it free, with this prior.

A parameter left out keeps its default value, and a fit refuses to start until it is
given a prior or a value: the error lists the parameters to set.

## The parameter table

Once the model is built, `model.parameters` lists every parameter, with its prior or
its value. It can be changed there, by name, or with `*` patterns:

```python
from jaxspec.forward import Model, load_example_observations

observations = load_example_observations("NGC7793_ULX4_ALL")
model = Model()
for obs in observations.values():
    model.add(obs, src)

model.parameters.set_priors({"src.tbabs_1.nh": dist.Uniform(0, 1)})
model.parameters.fix("src.blackbodyrad_*")  # (1)!
model.parameters
```

1. Fixes every parameter of the black body at its current value; pass `value=` to fix
   them at another one.

```
{
  'src.tbabs_1.nh': Param(0.1, Uniform(low=0, high=1)),
  'src.powerlaw_1.alpha': Param(1.7, Uniform(low=0, high=5)),
  'src.powerlaw_1.norm': Param(0.0001, LogUniform(low=1e-05, high=0.01)),
  'src.blackbodyrad_1.kT': Param(0.5, fixed),
  'src.blackbodyrad_1.norm': Param(1.0, fixed),
  'PN_exposure.factor': Param(20265.98058616, fixed),
  ...
}
```

The exposures are parameters too, fixed at the exposure time of each observation.

## Sharing parameters

A model added to several observations has the same parameters for all of them. To
share only some of them, give the parameter of one component to another:

```python
sky = (Tbabs(nh=src.tbabs_1.nh) * Powerlaw(norm=dist.LogUniform(1e-5, 1e-2))).named("sky")
```

`sky` has the absorption of `src`: `sky.tbabs_1.nh` is another name for
`src.tbabs_1.nh`, and is fitted once.

This is how parameters that differ between observations are set: one model per
observation, sharing everything else. Here, the normalisation of the power law is free
for each camera, and the other parameters are common:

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

The parameters are then `src_PN.powerlaw_1.norm`, `src_MOS1.powerlaw_1.norm`,
`src_MOS2.powerlaw_1.norm`, and the shared ones. As `src` is not in the model, these are
named after the first of these models: `src_PN.tbabs_1.nh`, `src_PN.powerlaw_1.alpha`,
and so on.

Parameters of the table can also be shared afterwards, with
`model.parameters.share("src_*.powerlaw_1.norm")`.

## Linked parameters

A parameter can be computed from others rather than fitted:

```python
model.parameters.link("src_MOS2.powerlaw_1.norm", lambda norm: 0.9 * norm, "src_MOS1.powerlaw_1.norm")
```

Linked parameters are in the posterior, but not in the corner plots nor in the tables of
results, which only show what is fitted.

## Parameter names

The names of the table are the names of the posterior samples:

```python
result.inference_data.posterior["src_MOS1.powerlaw_1.norm"]
```

The effects of an instrument are named after it, e.g.
`Instrument(obs.response, ConstantGain(), name="MOS1_cal")` gives
`MOS1_cal.constantgain_1.factor`. See [cross calibration](calibration.ipynb).

## Your own NumPyro model

Anything else, such as hierarchical or correlated priors, can be written as a NumPyro
model. It samples the parameters, computes the expected counts with
[`model.forward`][jaxspec.forward.model.Model.forward], and declares the observed
counts. For instance, gains drawn around a common mean:

```python
import numpyro
from jaxspec.fit import MCMCFitter
from jaxspec.forward import Instrument
from jaxspec.model import ConstantGain

model = Model()
model.add(observations["PN"], src)
for name in ("MOS1", "MOS2"):
    obs = observations[name]
    gain = ConstantGain(factor=dist.Uniform(0.5, 1.5))  # (1)!
    model.add(obs, src, Instrument(obs.response, gain, name=f"{name}_cal"))


def hierarchical(arrays, observed=True):
    mu = numpyro.sample("gain_mu", dist.Normal(1.0, 0.1))
    sigma = numpyro.sample("gain_sigma", dist.HalfNormal(0.1))
    values = {
        name: numpyro.sample(name, prior)
        for name, prior in {
            "src.powerlaw_1.alpha": dist.Uniform(0, 5),
            "src.powerlaw_1.norm": dist.LogUniform(1e-5, 1e-2),
            "src.blackbodyrad_1.kT": dist.Uniform(0, 5),
            "src.blackbodyrad_1.norm": dist.LogUniform(1e-2, 1e2),
            "MOS1_cal.constantgain_1.factor": dist.Normal(mu, sigma),
            "MOS2_cal.constantgain_1.factor": dist.Normal(mu, sigma),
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

1. The function samples the gains, so they are free in the table. Their prior here is
   not used.

The function receives the arrays of the model (responses, observed counts), which it
passes to `model.forward`. Parameters it does not sample keep their value from the
table, here the fixed absorption. A fixed parameter cannot be given another value.

Each value given to `model.forward` must be a site named after its parameter: sampled
under that name, as here, or recorded with `numpyro.deterministic(name, value)` when the
function computes it. The result of the fit reads the parameters from these sites, for
its fluxes and plots. The fitter fits `model` as it is when `fit()` runs.
