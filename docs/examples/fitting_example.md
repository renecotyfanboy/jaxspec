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
The prior of each free parameter is set when its component is created. The model is then
named with `named`, and this name is used as a prefix for the names of its parameters
(for instance `src.powerlaw_1.alpha`).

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

## Load your data

The second step consists in loading the data to be fitted. The header of the spectrum
gives the names of the files that contain the effective area (ARF) and the redistribution
matrix (RMF). `jaxspec` loads them together with the spectrum, and stores them in
`obs.response`.

```python
from jaxspec.forward import Observation

obs = Observation.from_file("your.pha", band=(0.3, 12), name="PN") # (1)!
```

1.  In this example, we load the data using
    `#!python obs = load_example_observations("NGC7793_ULX4_PN")["PN"]`, which can be
    imported from `#!python jaxspec.forward`. If you want to use other response files,
    you can pass `#!python response=load_response("your.rmf", "your.arf")`.
    `load_response` can also be imported from `#!python jaxspec.forward`.

## Perform the inference

The third step consists in building the forward model, which folds the spectral model
through the response of the observation. To do so, the spectrum is first integrated over
the energy bins of the response and multiplied by the effective area. It is then spread
over the channels of the detector by the redistribution matrix, and multiplied by the
exposure. This gives the expected counts in each channel, which are compared to the
observed counts during the fit.

```python
from jaxspec.fit import MCMCFitter
from jaxspec.forward import Model

model = Model()
model.add(obs, spectral_model) # (1)!

result = MCMCFitter(model).fit(num_chains=16, num_warmup=1000, num_samples=5000) # (2)!
```

1.  This line is equivalent to
    `#!python model.add_path(spectral_model, *obs.response, obs.exposure, obs.grouping, obs)`.
    The path starts from the spectral model, goes through the response, the exposure and
    the grouping of the observation, and ends at the observation itself.
2.  1000 warmup steps and 1000 samples are a good starting point for most of the cases. We put 5000 to have smoother plots here.

The forward model is a graph, and JupyterLab draws it when you display `model`. In this
graph, the spectral model goes through the response, the exposure and the grouping of the
observation. The components are computed on the energy bins of the response, and there
are 2067 of them here.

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
        n7("blackbodyrad_1<br/><small>on 2067 bins</small>")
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
    n7 --- n1
    first[" "]
    last[" "]
    first ~~~ n0
    first ~~~ n0
    first ~~~ n7
    first ~~~ n7
    n6 ~~~ last
    n6 ~~~ last
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#1f77b4,stroke-width:2px
    linkStyle 3 stroke:#1f77b4,stroke-width:2px
    linkStyle 4 stroke:#1f77b4,stroke-width:2px
    linkStyle 5 stroke:#1f77b4,stroke-width:2px
    linkStyle 6 stroke:#1f77b4,stroke-width:2px
    linkStyle 7,8,9,10,11,12 display:none
    classDef scaffold display:none
    class first,last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n6 output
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
