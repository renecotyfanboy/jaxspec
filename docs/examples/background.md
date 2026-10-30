# Add a background model to your fit

Most of the time, the X-ray spectrum is extracted around the source, and
an additional spectrum is extracted further away to get a *representative*
X-ray background in the vicinity of your observation. With `jaxspec`, this background
spectrum is an observation of its own, which you load with the response of the source:

```python
from jaxspec.forward import Model, Observation

bkg = Observation.from_file(
    obs.background_file, response=obs.response, band=(0.5, 8), name="PN_bkg"
)
```

It is then added to the source observation with
[`add_background`][jaxspec.forward.model.Model.add_background], in one of three ways.
In every case, the background counts are rescaled to the source region (exposure,
area and extraction region) before being added to the source counts.

The simplest approach is equivalent to subtracting the background from the observed
spectrum: the measured background is added as it is, as a fixed expectation.

```python
from jaxspec.fit import MCMCFitter

model = Model()
model.add(obs, src)
model.add_background(obs, bkg, "fixed")
```

The measured counts, `PN_background`, enter `PN` scaled to the source region by
`PN_background_ratio`:

```mermaid
flowchart LR
    subgraph n0 ["src"]
        n0_0("Tbabs (1)")
        n0_1{"×"}
        n0_2("Powerlaw (1)")
        n0_3{"+"}
        n0_4("Blackbodyrad (1)")
        n0_0 --> n0_1
        n0_2 --> n0_3
        n0_3 --> n0_1
        n0_4 --> n0_3
    end
    n1(["PN_background"])
    n2[["PN_response"]]
    n3[/"PN_background_ratio"/]
    n4[/"PN_exposure"/]
    n5[("PN")]
    n0_1 --> n2
    n1 --> n3
    n2 --> n4
    n3 --> n5
    n4 --> n5
```

```python
result_bkg_substracted = MCMCFitter(model).fit(num_chains=16, num_warmup=1000, num_samples=5000)
result_bkg_substracted.plot_ppc()
```

![Subtracted background](statics/subtract_background.png)

This does not propagate the uncertainty of the background counts, which is clearly bad
when we want spectral parameters with a comprehensive error budget. The simplest way to
deal with it is to consider each background bin as a Poisson realisation of a counting
process: with `None`, one expected count per bin is fitted, together with the source, to
the observed background. Their prior is weak: exponential, with the measured counts + 1
as its mean.

```python
model = Model()
model.add(obs, src)
model.add_background(obs, bkg, None)
```

`PN_background` now holds the fitted counts, which the background observation `PN_bkg`
constrains:

```mermaid
flowchart LR
    subgraph n0 ["src"]
        n0_0("Tbabs (1)")
        n0_1{"×"}
        n0_2("Powerlaw (1)")
        n0_3{"+"}
        n0_4("Blackbodyrad (1)")
        n0_0 --> n0_1
        n0_2 --> n0_3
        n0_3 --> n0_1
        n0_4 --> n0_3
    end
    n1(["PN_background"])
    n2[["PN_response"]]
    n3[/"PN_background_ratio"/]
    n4[/"PN_exposure"/]
    n5[("PN")]
    n6[("PN_bkg")]
    n0_1 --> n2
    n1 --> n3
    n1 --> n6
    n2 --> n4
    n3 --> n5
    n4 --> n5
```

```python
result_bkg_with_spread = MCMCFitter(model).fit(num_chains=16, num_warmup=1000, num_samples=5000)
result_bkg_with_spread.plot_ppc()
```

![Subtracted background with errors](statics/subtract_background_with_errors.png)

The background can also be described by a spectral model of its own, fitted to the
background spectrum. Add its path to the background observation, and the background to
the source (the default, `"own"`):

```python
import numpyro.distributions as dist
from jaxspec.model import Powerlaw, Tbabs

bkg_model = (
    Tbabs(nh=dist.Uniform(0, 1))
    * Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-8, 1e-3))
).named("bkg_model")

model = Model()
model.add(obs, src)
model.add(bkg, bkg_model)
model.add_background(obs, bkg)
```

The background model goes through the response to `PN_bkg`, whose expected counts, scaled
to the source region, enter `PN`:

```mermaid
flowchart LR
    subgraph n0 ["src"]
        n0_0("Tbabs (1)")
        n0_1{"×"}
        n0_2("Powerlaw (1)")
        n0_3{"+"}
        n0_4("Blackbodyrad (1)")
        n0_0 --> n0_1
        n0_2 --> n0_3
        n0_3 --> n0_1
        n0_4 --> n0_3
    end
    subgraph n1 ["bkg_model"]
        n1_0("Tbabs (1)")
        n1_1{"×"}
        n1_2("Powerlaw (1)")
        n1_0 --> n1_1
        n1_2 --> n1_1
    end
    n2[["PN_response"]]
    n3[/"PN_exposure"/]
    n4[/"PN_bkg_exposure"/]
    n5[("PN_bkg")]
    n6[/"PN_background_ratio"/]
    n7[("PN")]
    n0_1 --> n2
    n1_1 --> n2
    n2 --> n3
    n2 --> n4
    n3 --> n7
    n4 --> n5
    n5 --> n6
    n6 --> n7
```

```python
result_bkg_spectral = MCMCFitter(model).fit(num_chains=16, num_warmup=1000, num_samples=5000)
result_bkg_spectral.plot_ppc()
```

!!! info

    The background model reaches the source only through the background observation:
    do not add it to the source as well. A particle background, which does not go
    through the mirrors, can skip the ARF:
    `model.add(bkg, bkg_model, Instrument((bkg.response.grid, bkg.response.rmf)))`.

![Subtracted background with errors](statics/background_spectral.png)


We can compare the results for all these background models using the `plot_corner_comparison` function.

```python
from jaxspec.plot import plot_corner_comparison

plot_corner_comparison(
    {
        "Background with no spread" : result_bkg_substracted,
        "Background with spread" : result_bkg_with_spread,
        "Spectral background" : result_bkg_spectral
    }
)
```

![Background comparison](statics/background_comparison.png)
