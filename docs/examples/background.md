# Add a background to your fit

Most of the time, the X-ray spectrum is extracted around the source, and an additional
spectrum is extracted further away to get a *representative* X-ray background in the
vicinity of your observation. With `jaxspec`, this background spectrum is an observation
of its own. Load it with the response of the source, which gives the energies of its
channels, and with the grouping of the source, which gives it the same groups, so that
their counts can be compared group by group (here `obs` and `spectral_model` are those of
the [fitting example](fitting_example.md)):

```python
from jaxspec.forward import Model, Observation

bkg = Observation.from_file(
    obs.background_file, response=obs.response, grouping=obs.grouping, name="PN_bkg"
)
```

[`add_background`][jaxspec.forward.model.Model.add_background] then adds it to the source
observation in one of three ways, depending on what you give it. In every case, the
background counts are rescaled to the source region (exposure, area and extraction region)
before being added to the source counts.

## The measured background

The simplest approach is equivalent to subtracting the background from the observed
spectrum: the measured counts are added as they are, as a fixed expectation.

```python
from jaxspec.fit import MCMCFitter

model = Model()
model.add(obs, spectral_model)
model.add_background(obs, bkg)
```

The measured counts, `PN_bkg_counts`, enter `PN` scaled to the source region by
`PN_bkg_to_PN`:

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
    n7(["src.powerlaw_1.alpha"])
    n8(["src.powerlaw_1.norm"])
    n9(["src.tbabs_1.nh"])
    n10("src.blackbodyrad_1")
    n11(["src.blackbodyrad_1.kT"])
    n12(["src.blackbodyrad_1.norm"])
    n13("PN_bkg_counts<br/><small>102 groups</small>")
    n14[/"PN_bkg_to_PN"/]
    n15(["PN_bkg_counts.values"])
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
    n10 -->|"on 2067 bins"| n1
    n13 -->|"on 102 groups"| n14
    n14 --> n6
    n7 -.-> n0
    n8 -.-> n0
    n9 -.-> n1
    n11 -.-> n10
    n12 -.-> n10
    n15 -.-> n13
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
    linkStyle 12 stroke:#2ca02c,stroke-width:2px
    linkStyle 13 stroke:#2ca02c,stroke-width:2px
    classDef SourceNode fill:#dbe8f7,stroke:#7f8c9d
    class n0,n10 SourceNode
    classDef FactorNode fill:#fbe3d0,stroke:#7f8c9d
    class n1 FactorNode
    classDef ARF fill:#e2f0d9,stroke:#7f8c9d
    class n2 ARF
    classDef RMF fill:#e6e1f5,stroke:#7f8c9d
    class n3 RMF
    classDef DiagonalNode fill:#e2f0d9,stroke:#7f8c9d
    class n4,n14 DiagonalNode
    classDef MatrixNode fill:#e6e1f5,stroke:#7f8c9d
    class n5 MatrixNode
    classDef Observation fill:#fff2c2,stroke:#7f8c9d
    class n6 Observation
    classDef ParamNode fill:#f4f4f4,stroke:#7f8c9d
    class n7,n8,n9,n11,n12,n15 ParamNode
    classDef Values fill:#fbe5d6,stroke:#7f8c9d
    class n13 Values
```

`plot_ppc` draws as the background the sources you name:

```python
from jaxspec.plot import plot_ppc

result_fixed = MCMCFitter(model).fit(num_warmup=1000, num_samples=1000)
plot_ppc(result_fixed, "PN", background="PN_bkg_counts")
```

![Fixed background](statics/subtract_background.png)

## Fitted background counts

This does not propagate the uncertainty of the background counts, which is clearly bad
when we want spectral parameters with a comprehensive error budget. The simplest way to
deal with it is to consider each background group as a Poisson realisation of a counting
process: given a prior, `add_background` fits one expected count per group, together with
the source, to the observed background. The prior is yours to choose. An exponential whose
mean is the measured counts + 1 is weak; a broad prior shared by every group, such as
`dist.LogUniform(1e-2, 1e3)`, does not use the measured counts at all.

```python
import numpyro.distributions as dist

counts = bkg.grouped_counts

model = Model()
model.add(obs, spectral_model)
model.add_background(obs, bkg, dist.Exponential(1 / (counts + 1)))
```

`PN_bkg_counts` now holds the fitted counts, which the background observation `PN_bkg`
constrains:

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
    n7(["src.powerlaw_1.alpha"])
    n8(["src.powerlaw_1.norm"])
    n9(["src.tbabs_1.nh"])
    n10("src.blackbodyrad_1")
    n11(["src.blackbodyrad_1.kT"])
    n12(["src.blackbodyrad_1.norm"])
    n13("PN_bkg_counts<br/><small>102 groups</small>")
    n14[("PN_bkg<br/><small>102 groups</small>")]
    n15(["PN_bkg_counts.values"])
    n16[/"PN_bkg_to_PN"/]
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
    n10 -->|"on 2067 bins"| n1
    n13 -->|"on 102 groups"| n14
    n13 -->|"on 102 groups"| n16
    n16 --> n6
    n7 -.-> n0
    n8 -.-> n0
    n9 -.-> n1
    n11 -.-> n10
    n12 -.-> n10
    n15 -.-> n13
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
    linkStyle 12 stroke:#2ca02c,stroke-width:2px
    linkStyle 13 stroke:#d62728,stroke-width:2px
    linkStyle 14 stroke:#d62728,stroke-width:2px
    classDef SourceNode fill:#dbe8f7,stroke:#7f8c9d
    class n0,n10 SourceNode
    classDef FactorNode fill:#fbe3d0,stroke:#7f8c9d
    class n1 FactorNode
    classDef ARF fill:#e2f0d9,stroke:#7f8c9d
    class n2 ARF
    classDef RMF fill:#e6e1f5,stroke:#7f8c9d
    class n3 RMF
    classDef DiagonalNode fill:#e2f0d9,stroke:#7f8c9d
    class n4,n16 DiagonalNode
    classDef MatrixNode fill:#e6e1f5,stroke:#7f8c9d
    class n5 MatrixNode
    classDef Observation fill:#fff2c2,stroke:#7f8c9d
    class n6,n14 Observation
    classDef ParamNode fill:#f4f4f4,stroke:#7f8c9d
    class n7,n8,n9,n11,n12,n15 ParamNode
    classDef Values fill:#fbe5d6,stroke:#7f8c9d
    class n13 Values
```

```python
result_latent = MCMCFitter(model).fit(num_warmup=1000, num_samples=1000)
plot_ppc(result_latent, "PN", background="PN_bkg_counts")
```

![Fitted background counts](statics/subtract_background_with_errors.png)

## A model of the background

The background can also be described by a spectral model of its own, fitted to the
background spectrum. Given a model, `add_background` adds it twice: through the response
of the background into the background observation, and through the response of the source,
scaled by the ratio of the two extraction regions, into the source.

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
%%{init: {"flowchart": {"curve": "linear"}}}%%
flowchart LR
    n0("src.powerlaw_1")
    n1{{"src.tbabs_1"}}
    n2("PN_arf<br/><small>2067 bins</small>")
    n3("PN_rmf<br/><small>2067 bins → 4096 channels</small>")
    n4[/"PN_exposure"/]
    n5("PN_grouping<br/><small>4096 channels → 102 groups</small>")
    n6[("PN<br/><small>102 groups</small>")]
    n7(["src.powerlaw_1.alpha"])
    n8(["src.powerlaw_1.norm"])
    n9(["src.tbabs_1.nh"])
    n10("src.blackbodyrad_1")
    n11(["src.blackbodyrad_1.kT"])
    n12(["src.blackbodyrad_1.norm"])
    n13("bkg_model.powerlaw_1")
    n14{{"bkg_model.tbabs_1"}}
    n15[/"PN_bkg_exposure"/]
    n16("PN_bkg_grouping<br/><small>4096 channels → 102 groups</small>")
    n17[("PN_bkg<br/><small>102 groups</small>")]
    n18(["bkg_model.powerlaw_1.alpha"])
    n19(["bkg_model.powerlaw_1.norm"])
    n20(["bkg_model.tbabs_1.nh"])
    n21[/"PN_bkg_to_PN"/]
    n0 -->|"on 2067 bins"| n1
    n1 --> n2
    n1 --> n2
    n2 --> n3
    n2 --> n3
    n2 --> n3
    n2 --> n3
    n3 --> n4
    n3 --> n4
    n4 --> n5
    n4 --> n5
    n4 --> n5
    n5 --> n6
    n5 --> n6
    n5 --> n6
    n10 -->|"on 2067 bins"| n1
    n13 -->|"on 2067 bins"| n14
    n13 --> n14
    n14 --> n2
    n14 --> n2
    n3 --> n15
    n15 --> n16
    n16 --> n17
    n3 --> n21
    n21 --> n4
    n7 -.-> n0
    n8 -.-> n0
    n9 -.-> n1
    n11 -.-> n10
    n12 -.-> n10
    n18 -.-> n13
    n19 -.-> n13
    n20 -.-> n14
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#ff7f0e,stroke-width:2px
    linkStyle 3 stroke:#1f77b4,stroke-width:2px
    linkStyle 4 stroke:#ff7f0e,stroke-width:2px
    linkStyle 5 stroke:#2ca02c,stroke-width:2px
    linkStyle 6 stroke:#d62728,stroke-width:2px
    linkStyle 7 stroke:#1f77b4,stroke-width:2px
    linkStyle 8 stroke:#ff7f0e,stroke-width:2px
    linkStyle 9 stroke:#1f77b4,stroke-width:2px
    linkStyle 10 stroke:#ff7f0e,stroke-width:2px
    linkStyle 11 stroke:#d62728,stroke-width:2px
    linkStyle 12 stroke:#1f77b4,stroke-width:2px
    linkStyle 13 stroke:#ff7f0e,stroke-width:2px
    linkStyle 14 stroke:#d62728,stroke-width:2px
    linkStyle 15 stroke:#ff7f0e,stroke-width:2px
    linkStyle 16 stroke:#2ca02c,stroke-width:2px
    linkStyle 17 stroke:#d62728,stroke-width:2px
    linkStyle 18 stroke:#2ca02c,stroke-width:2px
    linkStyle 19 stroke:#d62728,stroke-width:2px
    linkStyle 20 stroke:#2ca02c,stroke-width:2px
    linkStyle 21 stroke:#2ca02c,stroke-width:2px
    linkStyle 22 stroke:#2ca02c,stroke-width:2px
    linkStyle 23 stroke:#d62728,stroke-width:2px
    linkStyle 24 stroke:#d62728,stroke-width:2px
    classDef SourceNode fill:#dbe8f7,stroke:#7f8c9d
    class n0,n10,n13 SourceNode
    classDef FactorNode fill:#fbe3d0,stroke:#7f8c9d
    class n1,n14 FactorNode
    classDef ARF fill:#e2f0d9,stroke:#7f8c9d
    class n2 ARF
    classDef RMF fill:#e6e1f5,stroke:#7f8c9d
    class n3 RMF
    classDef DiagonalNode fill:#e2f0d9,stroke:#7f8c9d
    class n4,n15,n21 DiagonalNode
    classDef MatrixNode fill:#e6e1f5,stroke:#7f8c9d
    class n5,n16 MatrixNode
    classDef Observation fill:#fff2c2,stroke:#7f8c9d
    class n6,n17 Observation
    classDef ParamNode fill:#f4f4f4,stroke:#7f8c9d
    class n7,n8,n9,n11,n12,n18,n19,n20 ParamNode
```

```python
result_model = MCMCFitter(model).fit(num_warmup=1000, num_samples=1000)
plot_ppc(result_model, "PN", background="bkg_model")
```

![Background model](statics/background_spectral.png)

!!! info

    `add_background` only writes these two paths, which you can also write yourself:
    `model.add(bkg, bkg_model)` and `model.add(obs, bkg_model, obs.background_scale(bkg))`.
    A particle background, which does not go through the mirrors, skips the ARF: give each
    path an instrument without it, `instrument=(bkg.response.rmf,)` and
    `instrument=(obs.response.rmf,)`.

## Comparison

We can compare the parameters of the source, which the three fits share, with
[`plot_corner_comparison`][jaxspec.plot.plot_corner_comparison]:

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
