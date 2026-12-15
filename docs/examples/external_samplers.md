<!-- Written from external_samplers.ipynb by scripts/render_notebooks.py: edit the notebook. -->

[:material-download:](external_samplers.ipynb){ .md-content__button .md-icon title="Download this notebook" download }

# Use `jaxspec` with external samplers

In this tutorial, we demonstrate how to use the vectorized and compilable log-likelihood and posterior log-probability
as implemented in `jaxspec` in external samplers. We will use the [`zeus`](https://zeus-mcmc.readthedocs.io/en/latest/) sampler. Let's first import all the necessary packages and setup the basic configuration for `JAX`.

```python
%%capture
# Hide the output of this cell
import warnings

from jaxspec.data import OGIPWarning

warnings.simplefilter("ignore", OGIPWarning)  # the example files depart a little from OGIP

import numpyro

numpyro.enable_x64()
numpyro.set_host_device_count(4)
numpyro.set_platform("cpu")

import arviz as az
import numpyro.distributions as dist
import matplotlib.pyplot as plt
import zeus
import jax
import numpy as np
from jaxspec.fit import MCMCFitter
from jaxspec.forward import Model, load_example_observations
from jaxspec.model import Blackbodyrad, Powerlaw, Tbabs
```

We build the forward [`Model`](../references/forward.md#jaxspec.forward.model.Model) as usual. The fitters of `jaxspec` sample this same object.

```python
spectral_model = (
    Tbabs(nh=dist.Uniform(0, 1))
    * (
        Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-5, 1e-2))
        + Blackbodyrad(kT=dist.Uniform(0, 5), norm=dist.LogUniform(1e-2, 1e2))
    )
).named("src")

model = Model()
for obs in load_example_observations("NGC7793_ULX4_ALL").values():
    model.add(obs, spectral_model)
```

The [`Model`](../references/forward.md#jaxspec.forward.model.Model) exposes methods to compute the log-likelihood and posterior log-probability associated with any set of parameters. These functions are pure `JAX` functions, so they can be freely nested with the `jit` or `vmap` operators. In the following cell, we also use the [`array_to_dict`](../references/forward.md#jaxspec.forward.model.Model.array_to_dict) method to build a compiled and vectorized posterior log-probability function that accepts `numpy` arrays as input. To check the parameter order in the function we build, use the following line:

> **Note.** `parameter_names` is **sorted**, and lists only *free* parameters. Never hand-write a positional starting vector to match the order you declared the parameters in. Build it with `dict_to_array`, as below.

```python
model.parameter_names
```

/// html | div.result.nb-output

```text
['src.blackbodyrad_1.kT',
 'src.blackbodyrad_1.norm',
 'src.powerlaw_1.alpha',
 'src.powerlaw_1.norm',
 'src.tbabs_1.nh']
```
///

```python
ndim, nwalkers = len(model.parameter_names), 40

start = {
    "src.powerlaw_1.alpha": 2.0,
    "src.powerlaw_1.norm": 3e-4,
    "src.blackbodyrad_1.kT": 0.7,
    "src.blackbodyrad_1.norm": 0.2,
    "src.tbabs_1.nh": 0.1,
}
p0 = np.asarray(model.dict_to_array(start)) * np.random.normal(
    loc=1, scale=0.1, size=(nwalkers, ndim)
)

# The arrays of the model are passed as an argument, rather than embedded in the
# compiled function.
arrays = model.arrays


@jax.jit
def log_prob(parameters, arrays):
    return jax.vmap(lambda p: model.log_posterior_prob(model.array_to_dict(p), arrays))(parameters)


def zeus_log_prob(parameters: np.ndarray) -> np.ndarray:
    return np.asarray(log_prob(parameters, arrays))


sampler = zeus.EnsembleSampler(nwalkers, ndim, zeus_log_prob, vectorize=True)

sampler.run_mcmc(p0, 10_000, progress=True);
```

/// html | div.result.nb-output

```text
Initialising ensemble of 40 walkers...
Sampling progress : 100%|██████████| 10000/10000 [03:16<00:00, 50.99it/s]
```
///

Note how we initialized the chains close to the expected values. Now let's check the convergence of the chain using `arviz`.

```python
inference_data_zeus = az.from_emcee(sampler, var_names=model.parameter_names).sel(
    draw=slice(1_000, None)
)

az.plot_trace_dist(inference_data_zeus, compact=False)
plt.show()
```

/// html | div.result.nb-output

![](external_samplers_files/external_samplers_1.png)
///

Everything seems fine, but never forget that assessing convergence should not be as trivial as looking at the trace plot, check the [good practices tutorial](work_with_arviz.md) on this topic. Let's check whether the results agree with those of the No U-Turn Sampler.

```python
result = MCMCFitter(model).fit()
```

/// html | div.result.nb-output

<div class="nb-widget">
Running chain 0: 100% <progress value="2000.0" max="2000.0"></progress>  2000/2000 [00:47&lt;00:00, 93.07it/s]
</div>

<div class="nb-widget">
Running chain 1: 100% <progress value="2000.0" max="2000.0"></progress>  2000/2000 [00:25&lt;00:00, 92.93it/s]
</div>

<div class="nb-widget">
Running chain 2: 100% <progress value="2000.0" max="2000.0"></progress>  2000/2000 [00:22&lt;00:00, 99.93it/s]
</div>

<div class="nb-widget">
Running chain 3: 100% <progress value="2000.0" max="2000.0"></progress>  2000/2000 [01:15&lt;00:00, 86.77it/s]
</div>
///

```python
from chainconsumer import ChainConsumer, Chain, PlotConfig

chain_zeus = Chain.from_emcee(sampler, model.parameter_names, "zeus")
chain_nuts = result.to_chain("nuts")

cc = ChainConsumer()
cc.set_plot_config(PlotConfig())
cc.add_chain(chain_zeus)
cc.add_chain(chain_nuts)

cc.plotter.plot_summary(errorbar=True, figsize=0.8)

for ax in plt.gcf().get_axes():
    ax.tick_params(axis="x", labelrotation=45)

plt.show()
```

/// html | div.result.nb-output

```text
Parameter src.blackbodyrad_1.kT in chain nuts is not constrained
findfont: Failed to find font weight medium, now using 400.
```

![](external_samplers_files/external_samplers_2.png)
///

We got equivalent results using `zeus` with few steps and a proper initialisation. The posterior log-probability function we built can be fed with any kind of `numpy` or `JAX` arrays, and should be easy to use with your favorite framework.
