# Add a background to your fit

Most of the time, the X-ray spectrum is extracted around the source, and an additional
spectrum is extracted further away to get a *representative* X-ray background in the
vicinity of your observation. With `jaxspec`, this background spectrum is loaded as a
separate observation using
[`obs.background()`][jaxspec.forward.observation.Observation.background]. This method
reads the background file named in the header of the source spectrum. The background
observation uses the response of the source observation, which gives the energies of its
channels, and the grouping of the source observation. As a result,
both spectra have the same groups, and their counts can be compared group by group. In
this page, `obs` and `spectral_model` are the ones defined in the
[fitting example](fitting_example.md).

```python
from jaxspec.forward import Model

bkg = obs.background()  # the observation PN_bkg
```

If the header does not name a background file, you can give its path directly:
`obs.background("background.fits")`.

The background is then added to the source observation with
[`add_background`][jaxspec.forward.model.Model.add_background]. This method can describe
the background in three different ways, depending on its third argument. In every case,
the background counts are rescaled to the source region before they are added to the
source counts. This rescaling accounts for the exposure, the area and the extraction
region of both spectra.

## The measured background

The simplest approach is equivalent to subtracting the background from the observed
spectrum. In this case, the measured background counts are added to the model as they
are, without any free parameter.

```python
from jaxspec.fit import MCMCFitter

model = Model()
model.add(obs, spectral_model)
model.add_background(obs, bkg)
```

In the graph, the measured counts appear as the `PN_bkg_counts` node. They are rescaled to
the source region by the `PN_bkg_to_PN` node, and then added to the `PN` observation.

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
    n8("PN_bkg_counts<br/><small>on 102 groups</small>")
    n9("PN_bkg_to_PN<br/><small>&nbsp;</small>")
    n0 --- n1
    n1 --- n2
    n2 --- n3
    n3 --- n4
    n4 --- n5
    n5 --- n6
    n7 --- n1
    n8 --- n9
    n9 --- n6
    first[" "]
    last[" "]
    first ~~~ n0
    first ~~~ n0
    first ~~~ n7
    first ~~~ n7
    n6 ~~~ last
    n6 ~~~ last
    n6 ~~~ last
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#1f77b4,stroke-width:2px
    linkStyle 3 stroke:#1f77b4,stroke-width:2px
    linkStyle 4 stroke:#1f77b4,stroke-width:2px
    linkStyle 5 stroke:#1f77b4,stroke-width:2px
    linkStyle 6 stroke:#1f77b4,stroke-width:2px
    linkStyle 7 stroke:#ff7f0e,stroke-width:2px
    linkStyle 8 stroke:#ff7f0e,stroke-width:2px
    linkStyle 9,10,11,12,13,14,15 display:none
    classDef scaffold display:none
    class first,last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef source fill:#3b82f61f,stroke:#c3d6ee
    class n8 source
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n6 output
```

To show the background in the posterior predictive plot, give the names of its sources to
the `background` argument of `plot_ppc`.

```python
from jaxspec.plot import plot_ppc

result_fixed = MCMCFitter(model).fit(num_warmup=1000, num_samples=1000)
plot_ppc(result_fixed, obs, background="PN_bkg_counts")
```

![Fixed background](statics/subtract_background.png)

## Fitted background counts

The previous approach simply accounts for the observed counts without propagating their
uncertainty, which is clearly bad when we want to get spectral parameters with a
comprehensive error budget. The simplest way to deal with it is to consider each
background group as a Poisson realisation of a counting process. To do so, give a prior as
the third argument of `add_background`. The expected background counts in each group then
become free parameters with this prior, and they are fitted to the observed background
together with the source model.

You have to choose this prior. For instance, an exponential distribution of mean $N + 1$,
where $N$ is the measured counts of the group, is a weakly informative choice. You can also
use a broad prior shared by every group, such as `dist.LogUniform(1e-2, 1e3)`, which does
not use the measured counts at all.

```python
import numpyro.distributions as dist

counts = bkg.grouped_counts

model = Model()
model.add(obs, spectral_model)
model.add_background(obs, bkg, dist.Exponential(1 / (counts + 1)))
```

The `PN_bkg_counts` node now contains the fitted counts. These counts are constrained by
the background observation `PN_bkg`, which appears as a second output of the graph.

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
    n8("PN_bkg_counts<br/><small>on 102 groups</small>")
    n9("PN_bkg<br/><small>102 groups</small>")
    n10("PN_bkg_to_PN<br/><small>&nbsp;</small>")
    n0 --- n1
    n1 --- n2
    n2 --- n3
    n3 --- n4
    n4 --- n5
    n5 --- n6
    n7 --- n1
    n8 --- n9
    n8 --- n10
    n10 --- n6
    first[" "]
    last[" "]
    first ~~~ n0
    first ~~~ n0
    first ~~~ n7
    first ~~~ n7
    n6 ~~~ last
    n6 ~~~ last
    n6 ~~~ last
    n9 ~~~ last
    n9 ~~~ last
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#1f77b4,stroke-width:2px
    linkStyle 3 stroke:#1f77b4,stroke-width:2px
    linkStyle 4 stroke:#1f77b4,stroke-width:2px
    linkStyle 5 stroke:#1f77b4,stroke-width:2px
    linkStyle 6 stroke:#1f77b4,stroke-width:2px
    linkStyle 7 stroke:#ff7f0e,stroke-width:2px
    linkStyle 8 stroke:#ff7f0e,stroke-width:2px
    linkStyle 9 stroke:#ff7f0e,stroke-width:2px
    linkStyle 10,11,12,13,14,15,16,17,18 display:none
    classDef scaffold display:none
    class first,last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef source fill:#3b82f61f,stroke:#c3d6ee
    class n8 source
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n6,n9 output
```

```python
result_latent = MCMCFitter(model).fit(num_warmup=1000, num_samples=1000)
plot_ppc(result_latent, obs, background="PN_bkg_counts")
```

![Fitted background counts](statics/subtract_background_with_errors.png)

## A model of the background

It is also possible to describe the background with a spectral model, which is fitted to
the background spectrum. When you give a spectral model as the third argument,
`add_background` adds it to the graph twice. First, the model is folded through the
response of the background and compared to the background observation. Second, the same
model is folded through the response of the source, rescaled by the ratio of the two
extraction regions, and added to the source observation.

```python
from jaxspec.model import Powerlaw, Tbabs

bkg_model = (
    Tbabs(nh=dist.Uniform(0, 1))
    * Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-8, 1e-3))
).named("bkg_model")

model = Model()
model.add(obs, spectral_model)
model.add_background(obs, bkg, bkg_model)
```

```mermaid
---
config:
  layout: elk
  flowchart:
    defaultRenderer: elk
    wrappingWidth: 400
---
flowchart LR
    subgraph frame1 ["bkg_model"]
        n8("powerlaw_1<br/><small>on 2067 bins</small>")
        n9("tbabs_1<br/><small>&nbsp;</small>")
    end
    style frame1 fill:#3b82f61f,stroke:#c3d6ee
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
    n10("PN_bkg_exposure<br/><small>&nbsp;</small>")
    n11("PN_bkg_grouping<br/><small>4096 channels → 102 groups</small>")
    n12("PN_bkg<br/><small>102 groups</small>")
    n13("PN_bkg_to_PN<br/><small>&nbsp;</small>")
    n0 --- n1
    n1 --- n2
    n2 --- n3
    n2 --- n3
    n3 --- n4
    n4 --- n5
    n4 --- n5
    n5 --- n6
    n5 --- n6
    n7 --- n1
    n8 --- n9
    n9 --- n2
    n3 --- n10
    n10 --- n11
    n11 --- n12
    n3 --- n13
    n13 --- n4
    first[" "]
    last[" "]
    first ~~~ n0
    first ~~~ n0
    first ~~~ n7
    first ~~~ n7
    first ~~~ n8
    first ~~~ n8
    n6 ~~~ last
    n6 ~~~ last
    n6 ~~~ last
    n12 ~~~ last
    n12 ~~~ last
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#1f77b4,stroke-width:2px
    linkStyle 3 stroke:#ff7f0e,stroke-width:2px
    linkStyle 4 stroke:#1f77b4,stroke-width:2px
    linkStyle 5 stroke:#1f77b4,stroke-width:2px
    linkStyle 6 stroke:#ff7f0e,stroke-width:2px
    linkStyle 7 stroke:#1f77b4,stroke-width:2px
    linkStyle 8 stroke:#ff7f0e,stroke-width:2px
    linkStyle 9 stroke:#1f77b4,stroke-width:2px
    linkStyle 10 stroke:#ff7f0e,stroke-width:2px
    linkStyle 11 stroke:#ff7f0e,stroke-width:2px
    linkStyle 12 stroke:#ff7f0e,stroke-width:2px
    linkStyle 13 stroke:#ff7f0e,stroke-width:2px
    linkStyle 14 stroke:#ff7f0e,stroke-width:2px
    linkStyle 15 stroke:#ff7f0e,stroke-width:2px
    linkStyle 16 stroke:#ff7f0e,stroke-width:2px
    linkStyle 17,18,19,20,21,22,23,24,25,26,27 display:none
    classDef scaffold display:none
    class first,last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n6,n12 output
```

```python
result_model = MCMCFitter(model).fit(num_warmup=1000, num_samples=1000)
plot_ppc(result_model, obs, background="bkg_model")
```

![Background model](statics/background_spectral.png)

!!! info

    `add_background` only adds these two paths, and you can also write them yourself with
    `model.add(bkg, bkg_model)` and `model.add(obs, bkg_model, obs.background_scale(bkg))`.
    This is useful for a particle background, which does not go through the mirrors and
    must not be multiplied by the ARF. In this case, give each path an instrument without
    the ARF: `instrument=(bkg.response.rmf,)` and `instrument=(obs.response.rmf,)`.

## Comparison

The three fits share the parameters of the source. We can compare the results for all
these background models using the
[`plot_corner_comparison`][jaxspec.plot.plot_corner_comparison] function.

```python
from jaxspec.plot import plot_corner_comparison

plot_corner_comparison(
    {
        "Fixed background": result_fixed,
        "Fitted background counts": result_latent,
        "Background model": result_model,
    },
    columns=result_fixed.model.parameter_names,
)
```

![Background comparison](statics/background_comparison.png)

## The backgrounds of a lot

A lot ([`Model.lot`][jaxspec.forward.model.Model.lot]) gathers many observations that are
fitted together. The backgrounds of these observations are gathered in a second lot,
in the same order. This second lot is built with `along=lot` to link it to the first one.
`add_background` accepts a lot of backgrounds with the same three options as above. In
addition, a background model can have parameters with one value per observation, defined
with `lot.each`. This is useful when the background changes from one observation to the
next.

```python
lot = model.lot(pulses, name="pulses")
bkg = model.lot(backgrounds, name="pulses_bkg", along=lot)
model.add(lot, spectral_model)
bkg_model = Powerlaw(alpha=dist.Uniform(0, 3), norm=lot.each(dist.LogUniform(1e-7, 1e-3)))
model.add_background(lot, bkg, bkg_model.named("bkg"))
```

If the background was measured only once for all the observations of the lot, you can
give this single background observation instead: `model.add_background(lot, bkg_obs)`. It
is then rescaled to each observation of the lot. The
[pulse by pulse analysis](../analysis/pulse_by_pulse.ipynb) shows a fit of 99 spectra with
their backgrounds.
