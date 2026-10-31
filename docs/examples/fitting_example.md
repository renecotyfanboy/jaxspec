# `jaxspec` fitting speedrun

In this example, the basic spectral fitting workflow is illustrated on a XMM-Newton observation of the
pulsating candidate NGC 7793 ULX-4 from [Quintin & $al.$ (2021)](https://ui.adsabs.harvard.edu/abs/2021MNRAS.503.5485Q/abstract).

```python
import numpyro

numpyro.enable_x64()
numpyro.set_platform("cpu") # (1)!
numpyro.set_host_device_count(16) # (2)!
```

1. In general `JAX` will automatically look for `cuda` or `tpu` devices. If you work with GPUs/TPUs, remove this line.
2. Change this number to the number of cores you want to use. If you work with GPUs/TPUs, remove this line.


!!! warning

    These lines are extremely important and must be run **at the beginning** of most of your scripts. It tells `JAX` how
    many cores you want to use and enforces the double precision, which is crucial when running MCMC.

## Define your model

The first step consists in building a model using various components available in `jaxspec`.
The prior of each free parameter is given when the component is created, and the model
is given a name, which prefixes the names of its parameters.

```python
import numpyro.distributions as dist
from jaxspec.model import Blackbodyrad, Powerlaw, Tbabs

spectral_model = (
    Tbabs(nh=dist.Uniform(0, 1))
    * (
        Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-5, 1e-2))
        + Blackbodyrad(kT=dist.Uniform(0, 5), norm=dist.LogUniform(1e-2, 1e2))
    )
).named("src")
```

A spectral model is the set of its paths: each additive component, then what applies to
it. This one has two, the power law then the absorption, and the black body then the
absorption, which goes through a single node of `Tbabs`:

```python
>>> {branch: [node.name for node in path] for branch, path in spectral_model.paths.items()}
{'powerlaw_1': ['src.powerlaw_1', 'src.tbabs_1'],
 'blackbodyrad_1': ['src.blackbodyrad_1', 'src.tbabs_1']}
```

## Load your data

The second step consists in loading the data to be fitted. The observation comes with
its instrument response, `obs.response`: the effective area (ARF) and the
redistribution matrix (RMF) named in the header of the spectrum.

```python
from jaxspec.forward import Observation

obs = Observation.from_file("your.pha", band=(0.3, 12), name="PN") # (1)!
```

1.  In this example, we load the data using
    `#!python obs = load_example_observations("NGC7793_ULX4_PN")["PN"]`, which can be
    imported from `#!python jaxspec.forward`. To use other response files, pass
    `#!python response=load_response("your.rmf", "your.arf")`, with `load_response`
    from `#!python jaxspec.forward` too.

## Perform the inference

The forward model folds the spectral model through the response of the observation:
the spectrum is integrated over the energy bins of the response, multiplied by the
effective area, spread over the channels of the detector by the redistribution matrix,
and multiplied by the exposure. This gives the counts expected in each channel, which
are compared to the observed ones.

```python
from jaxspec.fit import MCMCFitter
from jaxspec.forward import Model

model = Model()
model.add(obs, spectral_model) # (1)!

result = MCMCFitter(model).fit(num_chains=16, num_warmup=1000, num_samples=5000) # (2)!
```

1.  The same as
    `#!python model.add_path(spectral_model, *obs.response, obs.exposure, obs.grouping, obs)`:
    the paths of the model, then the response, the exposure and the grouping of the
    observation, then the observation.
2.  1000 warmup steps and 1000 samples are a good starting point for most of the cases. We put 5000 to have smoother plots here.

The model is a graph, which JupyterLab draws when `model` is displayed
(`model.to_mermaid()` gives its mermaid code, `model.draw()` draws it with graphviz). Each
contribution, one per additive component, has its colour: both share the response, whose
matrices multiply them at once. `model.plan()` tells the grid each source is evaluated
on, here the 2067 energy bins of the response.

```mermaid
%%{init: {"flowchart": {"curve": "linear"}}}%%
flowchart LR
    n0("src.powerlaw_1")
    n1{{"src.tbabs_1"}}
    n2("PN_arf<br/><small>2067 bins</small>")
    n3("PN_rmf<br/><small>2067 bins → 4096 channels</small>")
    n4[/"PN_exposure"/]
    n5("PN_grouping<br/><small>4096 channels → 102 groups</small>")
    n6[("PN<br/><small>102 groups</small>")]
    n7("src.blackbodyrad_1")
    n0 -->|"on 2067 bins"| n1
    n1 --> n2
    n1 --> n2
    n2 --> n3
    n2 --> n3
    n3 --> n4
    n3 --> n4
    n4 --> n5
    n4 --> n5
    n5 --> n6
    n5 --> n6
    n7 -->|"on 2067 bins"| n1
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#ff7f0e,stroke-width:2px
    linkStyle 3 stroke:#1f77b4,stroke-width:2px
    linkStyle 4 stroke:#ff7f0e,stroke-width:2px
    linkStyle 5 stroke:#1f77b4,stroke-width:2px
    linkStyle 6 stroke:#ff7f0e,stroke-width:2px
    linkStyle 7 stroke:#1f77b4,stroke-width:2px
    linkStyle 8 stroke:#ff7f0e,stroke-width:2px
    linkStyle 9 stroke:#1f77b4,stroke-width:2px
    linkStyle 10 stroke:#ff7f0e,stroke-width:2px
    linkStyle 11 stroke:#ff7f0e,stroke-width:2px
    classDef SourceNode fill:#dbe8f7,stroke:#7f8c9d
    class n0,n7 SourceNode
    classDef FactorNode fill:#fbe3d0,stroke:#7f8c9d
    class n1 FactorNode
    classDef ARF fill:#e2f0d9,stroke:#7f8c9d
    class n2 ARF
    classDef RMF fill:#e6e1f5,stroke:#7f8c9d
    class n3 RMF
    classDef DiagonalNode fill:#e2f0d9,stroke:#7f8c9d
    class n4 DiagonalNode
    classDef MatrixNode fill:#e6e1f5,stroke:#7f8c9d
    class n5 MatrixNode
    classDef Observation fill:#fff2c2,stroke:#7f8c9d
    class n6 Observation
```

## Gather results

Finally, you can print the results, in a LaTeX table for example. The `result.table()`
will return a $\LaTeX$ compilable table. You can also plot the parameter covariances using the `plot_corner` method.

```python
result.plot_corner()
```

![Corner plot](statics/fitting_example_corner.png)

You can also plot the posterior predictive spectra on this observation, with the
additive components of the model and the residuals.

```python
result.plot_ppc(components=True, n_sigmas=2)
```

![Posterior predictive plot](statics/fitting_example_ppc.png)

`result.plot_ppc()` makes one figure per observation. To build figures of your own, the
functions of [`jaxspec.plot`](../references/plots.md) draw into the axes you give
them: the posterior predictive of one observation
([`plot_ppc`][jaxspec.plot.plot_ppc]), its data
([`plot_counts`][jaxspec.plot.plot_counts]), the counts of a model
([`plot_model`][jaxspec.plot.plot_model]) and the residuals
([`plot_residuals`][jaxspec.plot.plot_residuals]).

```python
import matplotlib.pyplot as plt
from jaxspec.plot import plot_ppc

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, height_ratios=[3, 1])
plot_ppc(result, "PN", ax=(top, bottom), components={"src.powerlaw_1": "Power law"})
top.legend()
```
