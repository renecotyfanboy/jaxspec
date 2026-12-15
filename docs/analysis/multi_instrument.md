<!-- Written from multi_instrument.ipynb by scripts/render_notebooks.py: edit the notebook. -->

[:material-download:](multi_instrument.ipynb){ .md-content__button .md-icon title="Download this notebook" download }

# Multi-instrument spectroscopy of NGC 7793 ULX-4

NGC 7793 ULX-4 is a transient ultraluminous X-ray source (ULX) located in NGC 7793, a
spiral galaxy at 3.9 Mpc. [Quintin et al. (2021)](https://arxiv.org/abs/2103.11650) found it
in the XMM-Newton observation 0693760101 of May 2012, at the peak of an outburst that lasted
about eight months. A candidate pulsation at 2.52 Hz suggests that the source is a neutron
star, which accretes far above its Eddington limit.

The three EPIC cameras (pn, MOS1 and MOS2) observed the source at the same time. Fitting
their spectra together allows us to use all the photons. However, the cameras are not
calibrated in the same way: the MOS cameras record a few percent more flux than the pn, and
this excess is larger at high energies
([Read et al. 2014](https://arxiv.org/abs/1403.3555)). In this example, we fit the three
spectra and their backgrounds at once. We add a calibration model to each MOS camera, and
we use the pn as the reference. Before this fit, we choose the model of the continuum
among four candidates using two criteria: the expected log predictive density of the
posterior sampled by NUTS, and the evidence computed by nested sampling.

```python
%%capture
# Hide the output of this cell
import numpyro

numpyro.enable_x64()
numpyro.set_platform("cpu")
numpyro.set_host_device_count(4)
```

## The data

Each camera comes with a spectrum, a response, and a background spectrum extracted next to
the source. We read the background spectrum with the response and the grouping of its
camera. This way, the counts of the source and the counts of the background can be
compared group by group. We keep the spectra between 0.3 and 8 keV, because above 8 keV
the pn does not record more counts than the background predicts.

```python
from jaxspec.data import example_files
from jaxspec.forward import Observation

band = (0.3, 8.0)  # keV
observations, backgrounds = {}, {}
for camera, paths in example_files("NGC7793_ULX4_ALL").items():
    obs = Observation.from_file(paths["pha"], band=band, name=camera)
    observations[camera] = obs
    backgrounds[camera] = obs.background()  # the file its header names

for camera, obs in observations.items():
    bkg = backgrounds[camera]
    expected = bkg.grouped_counts * obs.counts_scale(bkg).factor  # in the source region
    counts = obs.grouped_counts.sum()
    print(
        f"{camera}: {counts} counts in {obs.exposure_time / 1e3:.1f} ks, "
        f"of which {expected.sum() / counts:.1%} from the background"
    )
```

/// html | div.result.nb-output

```text
PN: 11123 counts in 20.3 ks, of which 2.3% from the background
MOS1: 6133 counts in 35.9 ks, of which 3.0% from the background
MOS2: 6310 counts in 36.8 ks, of which 2.4% from the background
```
///

The pn collected almost twice as many counts as each MOS camera, in about half the
exposure time. This is because the pn has several times the effective area of each MOS
camera, especially at low energies. The following figure shows the effective area and the
spectrum of each camera.

```python
import matplotlib.pyplot as plt
import numpy as np
from jaxspec.plot import plot_counts


def energy_axis(ax):
    """A logarithmic energy axis, labelled at a few energies."""
    ticks = [0.3, 0.5, 1, 2, 5]
    ax.set(xscale="log", xticks=ticks, xticklabels=[f"{t:g}" for t in ticks])
    ax.tick_params(axis="x", which="minor", labelbottom=False)
    ax.set_xlabel("Energy [keV]")


fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
for camera, obs in observations.items():
    arf = obs.response.arf
    left.stairs(arf.area, np.append(arf.grid.e_low, arf.grid.e_high[-1]), label=camera)
    plot_counts(obs, ax=right, alpha=0.5)
energy_axis(left)
left.set(xlim=band, ylabel="Effective area [cm$^2$]")
left.legend()
energy_axis(right)
right.set(yscale="log")
plt.show()
```

/// html | div.result.nb-output

![](multi_instrument_files/multi_instrument_1.png)
///

## The calibration

The responses were made with SAS 18, without the adjustment of the MOS effective areas to
the pn effective area (`applyxcaladjustment`, which is applied by default since SAS 22).
The calibration between the cameras is therefore left to the fit. We keep the pn response
as it is, and we add two effects in front of the response of each MOS camera:

- an [`AreaFactor`](../references/forward.md#jaxspec.forward.instrument.AreaFactor), which
  multiplies its effective area by a factor;
- an [`AreaTilt`](../references/forward.md#jaxspec.forward.instrument.AreaTilt), which
  multiplies its effective area by (<i>E</i> / 1 keV)<sup>slope</sup> and lets the
  calibration change with energy.

The two MOS cameras are twins. They therefore share one `AreaTilt`, which is the same node
in both instruments, while each camera has its own `AreaFactor`.

The function `model_of` builds the forward model of a given continuum. In this model, the
continuum is absorbed by the interstellar medium and seen by the three cameras. The
background of each camera is then added, either as the measured counts or as counts
fitted together with the source (see
[`add_background`](../references/forward.md#jaxspec.forward.model.Model.add_background)).

```python
import numpyro.distributions as dist
from jaxspec.forward import AreaFactor, AreaTilt, Model
from jaxspec.model import Tbabs


def model_of(continuum, fit_backgrounds=False):
    """The absorbed ``continuum`` seen by the three cameras, and their backgrounds: the
    measured counts, or one expected count per group fitted with the source."""
    src = (Tbabs(nh=dist.Uniform(0, 1)) * continuum).named("src")
    model = Model()
    model.add(observations["PN"], src)
    tilt = AreaTilt("MOS_tilt", dist.Uniform(-0.2, 0.2))
    for camera in ("MOS1", "MOS2"):
        obs = observations[camera]
        area = AreaFactor(f"{camera}_area", dist.Uniform(0.8, 1.2))
        model.add(obs, src, instrument=(area, tilt, *obs.response))
    for camera, obs in observations.items():
        bkg = backgrounds[camera]
        prior = dist.Exponential(1 / (bkg.grouped_counts + 1)) if fit_backgrounds else None
        model.add_background(obs, bkg, prior)
    return model
```

## Choosing the continuum

Quintin et al. describe the spectrum with two multicolour disks, a cool one and a hot one.
Here, we compare four usual models for the continuum of a ULX: two black bodies, a black
body with a power law, one multicolour disk, and two multicolour disks. In the models with
two components of the same kind, the priors on the two temperatures do not overlap, which
prevents the components from swapping. The normalisations have log-uniform priors over
four decades.

For this comparison, we fix the backgrounds to their measured counts. Indeed, nested
sampling could not explore the hundreds of background counts that the fit of the chosen
model will add. Each model therefore keeps 6 to 8 parameters.

### The expected log predictive density

We first sample the posterior of each model with NUTS. From these samples, the
leave-one-out cross-validation of [Vehtari et al. (2017)](https://arxiv.org/abs/1507.04544)
estimates the expected log predictive density (ELPD). The ELPD measures how well a model
predicts each group of the spectra when the model is fitted without this group.
[`az.compare`](https://python.arviz.org/en/stable/api/generated/arviz.compare.html) then
ranks the models by their ELPD, and `var_name="full"` selects the groups of the three
spectra.

```python
import arviz as az
from jaxspec.fit import MCMCFitter
from jaxspec.model import Blackbodyrad, Diskbb, Powerlaw


def disk(low, high):
    return Diskbb(Tin=dist.Uniform(low, high), norm=dist.LogUniform(1e-6, 1e-2))


def black_body(low, high):
    return Blackbodyrad(kT=dist.Uniform(low, high), norm=dist.LogUniform(1e-2, 1e2))


power_law = Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-6, 1e-2))
continua = {
    "double BB": black_body(0.05, 0.7) + black_body(0.7, 3.0),
    "BB + PL": black_body(0.05, 3.0) + power_law,
    "diskBB": disk(0.05, 3.0),
    "double diskBB": disk(0.05, 0.7) + disk(0.7, 3.0),
}
candidates = {name: model_of(continuum) for name, continuum in continua.items()}

fits = {
    name: MCMCFitter(model).fit(
        num_chains=4, num_warmup=1000, num_samples=1000, mcmc_kwargs={"progress_bar": False}
    )
    for name, model in candidates.items()
}
comparison = az.compare({name: fit.inference_data for name, fit in fits.items()}, var_name="full")
comparison.round(2)
```

/// html | div.result.nb-output

<div class="nb-html">
<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>rank</th>
      <th>elpd_loo</th>
      <th>p_loo</th>
      <th>elpd_diff</th>
      <th>weight</th>
      <th>se</th>
      <th>dse</th>
      <th>warning</th>
      <th>scale</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>double diskBB</th>
      <td>0</td>
      <td>-1096.11</td>
      <td>8.92</td>
      <td>0.00</td>
      <td>0.41</td>
      <td>15.97</td>
      <td>0.00</td>
      <td>False</td>
      <td>log</td>
    </tr>
    <tr>
      <th>BB + PL</th>
      <td>1</td>
      <td>-1098.10</td>
      <td>8.79</td>
      <td>1.99</td>
      <td>0.41</td>
      <td>15.60</td>
      <td>4.16</td>
      <td>False</td>
      <td>log</td>
    </tr>
    <tr>
      <th>diskBB</th>
      <td>2</td>
      <td>-1112.34</td>
      <td>7.13</td>
      <td>16.23</td>
      <td>0.12</td>
      <td>18.82</td>
      <td>6.60</td>
      <td>False</td>
      <td>log</td>
    </tr>
    <tr>
      <th>double BB</th>
      <td>3</td>
      <td>-1123.75</td>
      <td>9.30</td>
      <td>27.64</td>
      <td>0.06</td>
      <td>17.95</td>
      <td>7.80</td>
      <td>False</td>
      <td>log</td>
    </tr>
  </tbody>
</table>
</div>
</div>
///

[`az.plot_compare`](https://python.arviz.org/en/stable/api/generated/arviz.plot_compare.html)
draws this table. It shows the ELPD of each model (circles) and its difference to the ELPD
of the best model (triangles), each with its error. The errors of the ELPDs are large.
However, they come from the scatter of the data, which are the same for all the models.
The error that tells the models apart is therefore the error of the difference.

```python
az.plot_compare(comparison)
plt.show()
```

/// html | div.result.nb-output

![](multi_instrument_files/multi_instrument_2.png)
///

The model with two disks predicts the spectra best, and the black body with a power law
predicts them almost as well. Their ELPDs differ by 2.0 ± 4.2 (`elpd_diff` and its error
`dse`), which is well within the error. The model with one disk is behind by 16 ± 7, and
the model with two black bodies by 28 ± 8. With this criterion, two models remain.

To see where the models fail, we plot the residuals of the pn spectrum, which is the
spectrum with the most counts.

```python
from jaxspec.plot import plot_residuals

fig, axes = plt.subplots(2, 2, figsize=(10, 4.5), sharex=True, sharey=True, layout="constrained")
for ax, (name, fit) in zip(axes.flat, fits.items()):
    plot_residuals(observations["PN"], fit.predictive.of(observations["PN"]), ax=ax)
    ax.set_title(name)
for ax in axes[1]:
    energy_axis(ax)
plt.show()
```

/// html | div.result.nb-output

![](multi_instrument_files/multi_instrument_3.png)
///

The model with two black bodies leaves an excess above 5 keV, where the tail of the hot
black body falls too fast. The model with one disk leaves wavy residuals below 2 keV,
where the cool disk of Quintin et al. contributes. The two best models leave no trend.
Finally, all four models leave a high residual in the group at 0.53 keV. This group lies
on the oxygen edge of the effective area (see the first figure), where the calibration is
the least certain.

### The evidence

We then compute the evidence $Z$ of each model with nested sampling, using
[`NSFitter`](../references/fitting.md#jaxspec.fit.NSFitter). The evidence is the
probability of the data averaged over the prior of the model. This computation takes about
ten minutes per model on a laptop, whereas NUTS takes half a minute.
The ratio of the evidences of two models is their Bayes factor $B$. Following
[Kass & Raftery (1995)](https://doi.org/10.1080/01621459.1995.10476572), $2 \ln B > 10$, or
equivalently $\Delta \ln Z > 5$, is very strong evidence for the model with the higher
evidence. Unlike the ELPD, the evidence depends on the width of the priors: a parameter
that is free over a wide range costs evidence if the data do not need it.

```python
import pandas as pd
from jaxspec.fit import NSFitter

rows = {}
for name, model in candidates.items():
    attrs = NSFitter(model).fit(verbose=False).inference_data.attrs
    rows[name] = {"ln Z": attrs["log_Z_mean"], "error": attrs["log_Z_uncert"]}
evidence = pd.DataFrame(rows).T
evidence["Δ ln Z"] = evidence["ln Z"].max() - evidence["ln Z"]
evidence["Δ ln Z > 5"] = evidence["Δ ln Z"] > 5
evidence.sort_values("Δ ln Z").round(1)
```

/// html | div.result.nb-output

<div class="nb-html">
<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>ln Z</th>
      <th>error</th>
      <th>Δ ln Z</th>
      <th>Δ ln Z &gt; 5</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>double diskBB</th>
      <td>-1114.3</td>
      <td>0.6</td>
      <td>0.0</td>
      <td>False</td>
    </tr>
    <tr>
      <th>BB + PL</th>
      <td>-1118.9</td>
      <td>0.6</td>
      <td>4.5</td>
      <td>False</td>
    </tr>
    <tr>
      <th>diskBB</th>
      <td>-1128.2</td>
      <td>0.5</td>
      <td>13.9</td>
      <td>True</td>
    </tr>
    <tr>
      <th>double BB</th>
      <td>-1147.7</td>
      <td>0.7</td>
      <td>33.4</td>
      <td>True</td>
    </tr>
  </tbody>
</table>
</div>
</div>
///

The evidence ranks the models in the same order as the ELPD, and it also decides between
the two best models. The two disks are favoured over the black body with a power law by
Δ ln Z = 4.5 ± 0.8, which is strong evidence on the scale of Kass & Raftery
(3 < Δ ln Z < 5). They are favoured over the two other models by a much larger margin.
While the two best models fit the data equally well, the evidence also weighs how much of
its prior each model needs. We therefore keep the two disks of Quintin et al.

## The fit

We now fit the model with two disks again. This time, the backgrounds are fitted together
with the source. Each background is described by one expected count per group, which is
constrained by the background spectrum (see
[Add a background](../examples/background.md)). This way, the uncertainty of the
backgrounds is propagated.

```python
cool, hot = disk(0.05, 0.7), disk(0.7, 3.0)
model = model_of(cool + hot, fit_backgrounds=True)
```

The graph shows the structure of this model. The spectral model is drawn in its frame and
is seen by the three cameras. The two effects are placed in front of the response of each
MOS camera, and each camera receives its background.

```python
model
```

/// html | div.result.nb-output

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
        n0("diskbb_1<br/><small>on 2067 bins, 2394 bins</small>")
        n1("tbabs_1<br/><small>&nbsp;</small>")
        n7("diskbb_2<br/><small>on 2067 bins, 2394 bins</small>")
    end
    style frame0 fill:#3b82f61f,stroke:#c3d6ee
    n2("PN_arf<br/><small>2067 bins</small>")
    n3("PN_rmf<br/><small>2067 bins → 4096 channels</small>")
    n4("PN_exposure<br/><small>&nbsp;</small>")
    n5("PN_grouping<br/><small>4096 channels → 108 groups</small>")
    n6("PN<br/><small>108 groups</small>")
    n8("MOS1_area<br/><small>&nbsp;</small>")
    n9("MOS_tilt<br/><small>&nbsp;</small>")
    n10("MOS1_arf<br/><small>2394 bins</small>")
    n11("MOS1_rmf<br/><small>2394 bins → 2400 channels</small>")
    n12("MOS1_exposure<br/><small>&nbsp;</small>")
    n13("MOS1_grouping<br/><small>2400 channels → 105 groups</small>")
    n14("MOS1<br/><small>105 groups</small>")
    n15("MOS2_area<br/><small>&nbsp;</small>")
    n16("MOS2_arf<br/><small>2394 bins</small>")
    n17("MOS2_rmf<br/><small>2394 bins → 2400 channels</small>")
    n18("MOS2_exposure<br/><small>&nbsp;</small>")
    n19("MOS2_grouping<br/><small>2400 channels → 104 groups</small>")
    n20("MOS2<br/><small>104 groups</small>")
    n21("PN_bkg_counts<br/><small>on 108 groups</small>")
    n22("PN_bkg<br/><small>108 groups</small>")
    n23("PN_bkg_to_PN<br/><small>&nbsp;</small>")
    n24("MOS1_bkg_counts<br/><small>on 105 groups</small>")
    n25("MOS1_bkg<br/><small>105 groups</small>")
    n26("MOS1_bkg_to_MOS1<br/><small>&nbsp;</small>")
    n27("MOS2_bkg_counts<br/><small>on 104 groups</small>")
    n28("MOS2_bkg<br/><small>104 groups</small>")
    n29("MOS2_bkg_to_MOS2<br/><small>&nbsp;</small>")
    n0 --- n1
    n1 --- n2
    n2 --- n3
    n3 --- n4
    n4 --- n5
    n5 --- n6
    n1 --- n8
    n8 --- n9
    n9 --- n10
    n10 --- n11
    n11 --- n12
    n12 --- n13
    n13 --- n14
    n1 --- n15
    n15 --- n9
    n9 --- n16
    n16 --- n17
    n17 --- n18
    n18 --- n19
    n19 --- n20
    n7 --- n1
    n21 --- n22
    n21 --- n23
    n23 --- n6
    n24 --- n25
    n24 --- n26
    n26 --- n14
    n27 --- n28
    n27 --- n29
    n29 --- n20
    first[" "]
    last[" "]
    first ~~~ n0
    first ~~~ n0
    first ~~~ n7
    first ~~~ n7
    n6 ~~~ last
    n6 ~~~ last
    n6 ~~~ last
    n14 ~~~ last
    n14 ~~~ last
    n14 ~~~ last
    n20 ~~~ last
    n20 ~~~ last
    n20 ~~~ last
    n22 ~~~ last
    n22 ~~~ last
    n25 ~~~ last
    n25 ~~~ last
    n28 ~~~ last
    n28 ~~~ last
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#1f77b4,stroke-width:2px
    linkStyle 3 stroke:#1f77b4,stroke-width:2px
    linkStyle 4 stroke:#1f77b4,stroke-width:2px
    linkStyle 5 stroke:#1f77b4,stroke-width:2px
    linkStyle 6 stroke:#1f77b4,stroke-width:2px
    linkStyle 7 stroke:#1f77b4,stroke-width:2px
    linkStyle 8 stroke:#1f77b4,stroke-width:2px
    linkStyle 9 stroke:#1f77b4,stroke-width:2px
    linkStyle 10 stroke:#1f77b4,stroke-width:2px
    linkStyle 11 stroke:#1f77b4,stroke-width:2px
    linkStyle 12 stroke:#1f77b4,stroke-width:2px
    linkStyle 13 stroke:#1f77b4,stroke-width:2px
    linkStyle 14 stroke:#1f77b4,stroke-width:2px
    linkStyle 15 stroke:#1f77b4,stroke-width:2px
    linkStyle 16 stroke:#1f77b4,stroke-width:2px
    linkStyle 17 stroke:#1f77b4,stroke-width:2px
    linkStyle 18 stroke:#1f77b4,stroke-width:2px
    linkStyle 19 stroke:#1f77b4,stroke-width:2px
    linkStyle 20 stroke:#1f77b4,stroke-width:2px
    linkStyle 21 stroke:#ff7f0e,stroke-width:2px
    linkStyle 22 stroke:#ff7f0e,stroke-width:2px
    linkStyle 23 stroke:#ff7f0e,stroke-width:2px
    linkStyle 24 stroke:#2ca02c,stroke-width:2px
    linkStyle 25 stroke:#2ca02c,stroke-width:2px
    linkStyle 26 stroke:#2ca02c,stroke-width:2px
    linkStyle 27 stroke:#d62728,stroke-width:2px
    linkStyle 28 stroke:#d62728,stroke-width:2px
    linkStyle 29 stroke:#d62728,stroke-width:2px
    linkStyle 30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48 display:none
    classDef scaffold display:none
    class first,last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef source fill:#3b82f61f,stroke:#c3d6ee
    class n21,n24,n27 source
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n6,n14,n20,n22,n25,n28 output
```
///

The effects multiply the flux of the source in each energy bin of the MOS responses.
Their parameters are named after their nodes: `MOS1_area.factor` and `MOS2_area.factor`
for the area factors, and `MOS_tilt.slope` for the tilt shared by the two cameras.

## Fitting

The model has 325 parameters: 8 for the source and the calibration, and one expected
background count per group. NUTS samples them in a minute or two on a laptop, with four
chains run in parallel.

```python
from jaxspec.fit import MCMCFitter

result = MCMCFitter(model).fit(num_chains=4, num_warmup=1000, num_samples=1000)
```

## Results

We first look at the parameters of the absorption and of the two disks. The `norm` of a
`Diskbb` is its photon flux between 0.5 and 10 keV. The XSPEC normalisation is also
given, under the name `norm_xspec`.

```python
import arviz as az

posterior = result.inference_data.posterior
spectral = [
    "src.tbabs_1.nh",
    "src.diskbb_1.Tin",
    "derived.src.diskbb_1.norm_xspec",
    "src.diskbb_2.Tin",
    "derived.src.diskbb_2.norm_xspec",
]
az.summary(posterior, var_names=spectral)
```

/// html | div.result.nb-output

<div class="nb-html">
<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>mean</th>
      <th>sd</th>
      <th>hdi_3%</th>
      <th>hdi_97%</th>
      <th>mcse_mean</th>
      <th>mcse_sd</th>
      <th>ess_bulk</th>
      <th>ess_tail</th>
      <th>r_hat</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>src.tbabs_1.nh</th>
      <td>0.046</td>
      <td>0.014</td>
      <td>0.019</td>
      <td>0.071</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>1917.0</td>
      <td>1936.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>src.diskbb_1.Tin</th>
      <td>0.303</td>
      <td>0.059</td>
      <td>0.201</td>
      <td>0.408</td>
      <td>0.002</td>
      <td>0.002</td>
      <td>1612.0</td>
      <td>1405.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>derived.src.diskbb_1.norm_xspec</th>
      <td>1.706</td>
      <td>1.586</td>
      <td>0.084</td>
      <td>4.491</td>
      <td>0.033</td>
      <td>0.050</td>
      <td>1657.0</td>
      <td>1459.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>src.diskbb_2.Tin</th>
      <td>1.301</td>
      <td>0.029</td>
      <td>1.248</td>
      <td>1.355</td>
      <td>0.001</td>
      <td>0.001</td>
      <td>2057.0</td>
      <td>1475.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>derived.src.diskbb_2.norm_xspec</th>
      <td>0.027</td>
      <td>0.003</td>
      <td>0.023</td>
      <td>0.033</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>1806.0</td>
      <td>1311.0</td>
      <td>1.0</td>
    </tr>
  </tbody>
</table>
</div>
</div>
///

The column density is (4.6 ± 1.4) × 10²⁰ cm⁻², which is close to the Galactic column
density towards NGC 7793, 3.4 × 10²⁰ cm⁻². The two disks have inner temperatures of
0.30 ± 0.06 keV and 1.30 ± 0.03 keV. For comparison, Quintin et al. fitted the same
spectra with XSPEC and found 5.0 × 10²⁰ cm⁻², 0.27 keV and 1.27 keV, with XSPEC
normalisations of 2.1 and 0.031.

### The calibration

We now look at the parameters of the calibration: the area factor of each MOS camera,
which is its flux ratio to the pn at 1 keV, and the slope shared by the two cameras.

```python
calibration = ["MOS1_area.factor", "MOS2_area.factor", "MOS_tilt.slope"]
az.summary(posterior, var_names=calibration)
```

/// html | div.result.nb-output

<div class="nb-html">
<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>mean</th>
      <th>sd</th>
      <th>hdi_3%</th>
      <th>hdi_97%</th>
      <th>mcse_mean</th>
      <th>mcse_sd</th>
      <th>ess_bulk</th>
      <th>ess_tail</th>
      <th>r_hat</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>MOS1_area.factor</th>
      <td>1.036</td>
      <td>0.019</td>
      <td>1.001</td>
      <td>1.071</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>3256.0</td>
      <td>3063.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>MOS2_area.factor</th>
      <td>1.025</td>
      <td>0.019</td>
      <td>0.989</td>
      <td>1.060</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>3543.0</td>
      <td>2936.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>MOS_tilt.slope</th>
      <td>0.036</td>
      <td>0.022</td>
      <td>-0.008</td>
      <td>0.076</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>3374.0</td>
      <td>2881.0</td>
      <td>1.0</td>
    </tr>
  </tbody>
</table>
</div>
</div>
///

The following figure shows the flux ratio of each MOS camera to the pn across the band.

```python
energy = np.geomspace(*band, 100)
slope = np.ravel(posterior["MOS_tilt.slope"])

fig, ax = plt.subplots(figsize=(7, 3.5))
for camera in ("MOS1", "MOS2"):
    factor = np.ravel(posterior[f"{camera}_area.factor"])
    ratio = factor[:, None] * energy ** slope[:, None]
    low, median, high = np.percentile(ratio, [16, 50, 84], axis=0)
    ax.fill_between(energy, low, high, alpha=0.3)
    ax.plot(energy, median, label=f"{camera} / pn")

# The excess of the MOS cameras over the pn measured by Read et al. (2014)
ax.fill_between([0.3, 1], 1.0, 1.03, color="grey", alpha=0.3, lw=0, label="Read et al. (2014)")
ax.fill_between([3, 10], 1.05, 1.08, color="grey", alpha=0.3, lw=0)
ax.axhline(1, color="black", lw=0.8, ls="--")
energy_axis(ax)
ax.set(xlim=band, ylabel="Flux ratio to the pn")
ax.legend()
plt.show()
```

/// html | div.result.nb-output

![](multi_instrument_files/multi_instrument_4.png)
///

At 1 keV, MOS1 and MOS2 record 3.6 ± 1.9 % and 2.5 ± 1.9 % more flux than the pn. The
data prefer an excess that grows with energy, with a slope of 0.036 ± 0.022.
Read et al. (2014) found the same trend on 46 bright point sources (shaded areas): 0 to
3 % below 1 keV, and 5 to 8 % above 3 keV.

### The luminosity

The fluxes of the model are the fluxes seen by the pn, since the pn is the reference. To
get the luminosity of the source, we use the two disks without the absorption. They form
a spectral model, which we evaluate for every sample of the posterior.

```python
import astropy.units as u

distance = 3.9 * u.Mpc
disks = cool + hot
samples = {
    f"diskbb_{i}.{name}": posterior[f"src.diskbb_{i}.{name}"].values
    for i in (1, 2)
    for name in ("Tin", "norm")
}
flux = disks.integrated_flux(0.2, 12.0, params=samples, energy=True) * u.keV / u.cm**2 / u.s
luminosity = (4 * np.pi * distance**2 * flux).to(u.erg / u.s).value

low, median, high = np.percentile(luminosity, [16, 50, 84])
print(f"L(0.2-12 keV) = {median:.3g} (-{median - low:.2g}, +{high - median:.2g}) erg/s")
```

/// html | div.result.nb-output

```text
L(0.2-12 keV) = 3.31e+39 (-7.9e+37, +9.1e+37) erg/s
```
///

At the time of the observation, the source emitted 3.3 × 10³⁹ erg/s between 0.2 and
12 keV. This is close to the (3.43 +0.16 −0.12) × 10³⁹ erg/s of Quintin et al. It
corresponds to about 20 times the Eddington luminosity of a neutron star of 1.4 M☉, which
is 1.8 × 10³⁸ erg/s.

### The spectra

Finally, [`plot_ppc`](../references/plots.md#jaxspec.plot.plot_ppc) draws the posterior
predictive counts of each camera against its data, together with the two disks and the
background. The disks and the background are given by their names in the model:
`src.diskbb_1` is the first disk of `src`, and `PN_bkg_counts` holds the background counts of
the pn.

```python
from jaxspec.plot import plot_ppc

disks = {"src.diskbb_1": "Cool disk", "src.diskbb_2": "Hot disk"}
fig, axes = plt.subplots(
    2,
    3,
    figsize=(12, 5.5),
    sharex=True,
    sharey="row",
    height_ratios=[3, 1],
    layout="constrained",
)
for camera, column in zip(observations, axes.T):
    background = f"{camera}_bkg_counts"
    plot_ppc(result, observations[camera], ax=column, components=disks, background=background)
    column[0].set_title(camera)
for ax in axes[1]:
    energy_axis(ax)
axes[0, 0].set_ylim(1e-4, 1)
axes[0, 0].legend()
plt.show()
```

/// html | div.result.nb-output

![](multi_instrument_files/multi_instrument_5.png)
///

The hot disk produces most of the counts, and the cool disk produces the soft excess
below 1 keV. The background only matters above 5 keV. The residuals show no trend with
energy for any camera, which means that the three cameras agree once they are calibrated.
