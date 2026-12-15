<!-- Written from pulse_by_pulse.ipynb by scripts/render_notebooks.py: edit the notebook. -->

[:material-download:](pulse_by_pulse.ipynb){ .md-content__button .md-icon title="Download this notebook" download }

# Pulse by pulse spectroscopy of 4U 1538-52

4U 1538-52 is a high-mass X-ray binary, in which a neutron star accretes the clumpy wind
of its supergiant companion. The neutron star spins with a period of 526 s. During the
XMM-Newton observation 0951810101, the source shows a bright flare followed by a dip. This
feature is the "heartbeat" studied by
[Diez et al. (2026)](https://arxiv.org/abs/2608.14938). The clumps of wind that cross the
line of sight change the absorption from one pulse of the neutron star to the next.

In this example, we fit the EPIC-pn spectra of the 99 pulses of the observation at once,
together with their backgrounds. To do so, we gather the pulses in a **lot**, which uses
one model for all the pulses. In this model, the column densities of the absorbers and the
photon index are shared by all the pulses. The covering fraction of a partial absorber and
the normalisation change from pulse to pulse. The background of each pulse is fitted at
the same time as the pulse.

```python
%%capture
# Hide the output of this cell
import numpyro

numpyro.enable_x64()
numpyro.set_platform("cpu")
numpyro.set_host_device_count(4)
```

## The pulses

The observation is cut into 99 spectra, one for each spin period of the neutron star. Each
spectrum comes with the spectrum of its background, which is extracted from a region next
to the source. All these spectra share the same response, so we load it once and give it
to every spectrum. We also group them in the same way, here with the optimal binning of
the first pulse. This way, the counts of a pulse and the counts of its background can be
compared group by group.

```python
from jaxspec.data import example_files
from jaxspec.forward import Observation, load_response

files = example_files("4U1538_52_PULSES")
first = files["pulse_00"]

response = load_response(first["rmf"], first["arf"], name="EPIC-pn")
grouping = Observation.from_file(first["pha"], response=response).grouping


def read(path, name):
    return Observation.from_file(
        path, response=response, grouping=grouping, band=(0.5, 10.0), name=name
    )


pulses = [read(paths["pha"], name) for name, paths in files.items()]
backgrounds = [read(paths["bkg"], f"{name}_bkg") for name, paths in files.items()]
```

The following figure shows the count rate of the pulses and of their backgrounds along the
observation. The count rate of the pulses shows the flare and the dip that follows it. The
background, once scaled to the area of the source region, is about a thousand times
fainter. It also has two flares of its own, around 16 and 23 ks.

```python
import matplotlib.pyplot as plt
import numpy as np

period = 526.03  # s, the spin period of the neutron star
time = np.arange(len(pulses)) * period / 1e3  # ks since the first pulse
rate = [obs.grouped_counts.sum() / obs.exposure_time for obs in pulses]
area = pulses[0].backscal.mean() / backgrounds[0].backscal.mean()  # source over background
bkg_rate = [bkg.grouped_counts.sum() / bkg.exposure_time * area for bkg in backgrounds]

fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 4), sharex=True)
top.step(time, rate, where="post")
top.set_ylabel("Pulse [counts/s]")
bottom.step(time, bkg_rate, where="post", color="C1")
bottom.set_ylabel("Background [counts/s]")
bottom.set_xlabel("Time [ks]")
plt.show()
```

/// html | div.result.nb-output

![](pulse_by_pulse_files/pulse_by_pulse_1.png)
///

## The model

We first gather the pulses in a lot with `model.lot(pulses, name="pulses")`. A lot is a
set of observations that are fitted with one model. Here, the model is a power law
absorbed by two components: a fully covering absorber, `Tbabs`, and a partial absorber,
`Tbpcf`. The column density of `Tbabs`, the column density of `Tbpcf` and the photon index
are shared by all the pulses. In contrast, the covering fraction and the normalisation
take one value per pulse. Such a parameter is created with `lot.each`.

We then gather the backgrounds in a second lot, which is built along the lot of the pulses
with `along=lot`. This way, the background of each pulse is paired with its pulse, and a
parameter created with `lot.each` can be used in both lots. We describe the background
with a power law. Its slope is the same for all the pulses, and its normalisation takes
one value per pulse to follow the changes of the background. Finally, `add_background`
fits this model to the background of each pulse. It also adds this model to the pulse,
after scaling it to the source region.

```python
import numpyro.distributions as dist
from jaxspec.forward import Model
from jaxspec.model import Param, Powerlaw, Tbabs, Tbpcf

model = Model()
lot = model.lot(pulses, name="pulses")
f = lot.each(dist.Uniform(0, 1))  # one covering fraction per pulse
norm = lot.each(dist.LogUniform(1e-3, 1))  # one normalisation per pulse

absorption = Tbabs(nh=dist.Uniform(0, 3))
covering = Tbpcf(nh=Param(2.0, dist.LogUniform(0.1, 50)), f=f)
powerlaw = Powerlaw(alpha=Param(1.2, dist.Uniform(0, 3)), norm=norm)
model.add(lot, (absorption * covering * powerlaw).named("src"))

bkg = model.lot(backgrounds, name="backgrounds", along=lot)  # one per pulse
bkg_norm = lot.each(dist.LogUniform(1e-7, 1e-4))  # one background normalisation per pulse
bkg_model = Powerlaw(alpha=Param(0.5, dist.Uniform(-1, 3)), norm=bkg_norm)
model.add_background(lot, bkg, bkg_model.named("bkg"))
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
    subgraph frame1 ["bkg"]
        n8("powerlaw_1<br/><small>on 2067 bins</small>")
    end
    style frame1 fill:#3b82f61f,stroke:#c3d6ee
    subgraph frame0 ["src"]
        n0("powerlaw_1<br/><small>on 2067 bins</small>")
        n1("tbpcf_1<br/><small>&nbsp;</small>")
        n2("tbabs_1<br/><small>&nbsp;</small>")
    end
    style frame0 fill:#3b82f61f,stroke:#c3d6ee
    n3("EPIC-pn_arf<br/><small>2067 bins</small>")
    n4("EPIC-pn_rmf<br/><small>2067 bins → 4096 channels</small>")
    n5("pulses_exposure<br/><small>&nbsp;</small>")
    n6("pulse_00_grouping<br/><small>4096 channels → 89 groups</small>")
    n7@{ shape: st-rect, label: "pulses<br/><small>99 × 89 groups</small>" }
    n9("backgrounds_exposure<br/><small>&nbsp;</small>")
    n10("pulse_00_bkg_grouping<br/><small>4096 channels → 89 groups</small>")
    n11@{ shape: st-rect, label: "backgrounds<br/><small>99 × 89 groups</small>" }
    n12("backgrounds_to_pulses<br/><small>&nbsp;</small>")
    n0 --- n1
    n1 --- n2
    n2 --- n3
    n3 --- n4
    n3 --- n4
    n4 --- n5
    n5 --- n6
    n5 --- n6
    n6 --- n7
    n6 --- n7
    n8 --- n3
    n4 --- n9
    n9 --- n10
    n10 --- n11
    n4 --- n12
    n12 --- n5
    first[" "]
    last[" "]
    first ~~~ n0
    first ~~~ n0
    first ~~~ n8
    first ~~~ n8
    n7 ~~~ last
    n7 ~~~ last
    n7 ~~~ last
    n11 ~~~ last
    n11 ~~~ last
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#1f77b4,stroke-width:2px
    linkStyle 3 stroke:#1f77b4,stroke-width:2px
    linkStyle 4 stroke:#ff7f0e,stroke-width:2px
    linkStyle 5 stroke:#1f77b4,stroke-width:2px
    linkStyle 6 stroke:#1f77b4,stroke-width:2px
    linkStyle 7 stroke:#ff7f0e,stroke-width:2px
    linkStyle 8 stroke:#1f77b4,stroke-width:2px
    linkStyle 9 stroke:#ff7f0e,stroke-width:2px
    linkStyle 10 stroke:#ff7f0e,stroke-width:2px
    linkStyle 11 stroke:#ff7f0e,stroke-width:2px
    linkStyle 12 stroke:#ff7f0e,stroke-width:2px
    linkStyle 13 stroke:#ff7f0e,stroke-width:2px
    linkStyle 14 stroke:#ff7f0e,stroke-width:2px
    linkStyle 15 stroke:#ff7f0e,stroke-width:2px
    linkStyle 16,17,18,19,20,21,22,23,24 display:none
    classDef scaffold display:none
    class first,last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n7,n11 output
```
///

This graph is the same as the graph of a single spectrum with its background. Each
component has a path that goes through the response into the lot of the pulses. The
background model has a second path, which goes through the response into the lot of the
backgrounds. The graph
does not depend on the number of pulses.

The parameters shared by all the pulses are `src.tbabs_1.nh`, `src.tbpcf_1.nh`,
`src.powerlaw_1.alpha` and `bkg.powerlaw_1.alpha`, which is the slope of the background.
In contrast, `src.tbpcf_1.f`, `src.powerlaw_1.norm` and `bkg.powerlaw_1.norm` hold one
value per pulse. In total, the model has 301 free values. The shape of each parameter
shows it:

```python
{name: param.shape for name, param in model.parameters.items()}
```

/// html | div.result.nb-output

```text
{'src.powerlaw_1.alpha': (),
 'src.powerlaw_1.norm': (99,),
 'src.tbpcf_1.nh': (),
 'src.tbpcf_1.f': (99,),
 'src.tbabs_1.nh': (),
 'bkg.powerlaw_1.alpha': (),
 'bkg.powerlaw_1.norm': (99,)}
```
///

## One evaluation for all the pulses

The pulses and their backgrounds go through the same response, and they are grouped in the
same way. As a result, their spectra are folded in a single matrix product, in which each
spectrum keeps its own exposure. The spectral models are also evaluated for all the pulses
at once. An evaluation of the posterior of the 99 pulses and their backgrounds takes about
2.5 ms, and an evaluation of its gradient takes about 3.3 ms. This is respectively eight
and six times faster than with one model per pulse. In addition, this model compiles in
half a second, whereas one model per pulse takes a minute to compile.

## Fitting

The photon index is shared by the pulses, and it is correlated with the normalisation of
each pulse. Indeed, a steeper spectrum needs a higher normalisation at 1 keV to give the
same counts. To handle these correlations, we use a dense block of the mass matrix for
these two parameters. This allows NUTS to learn the correlations during its warm-up, and
to move along them. A dense matrix for all the 301 values would take much longer to learn.
With this setting, NUTS samples the 301 values in about 12 minutes on a laptop, with four
chains run in parallel. Finally, `result.converged` checks that the chains agree on each
of these values.

```python
from jaxspec.fit import MCMCFitter

dense = [("src.powerlaw_1.alpha", "src.powerlaw_1.norm")]  # one dense block for both
result = MCMCFitter(model).fit(
    num_chains=4, num_warmup=1000, num_samples=1000, kernel_kwargs={"dense_mass": dense}
)
result.converged
```

/// html | div.result.nb-output

<div class="nb-widget">
Running chain 0: 100% <progress value="2000.0" max="2000.0"></progress>  2000/2000 [08:54&lt;00:00,  6.78it/s]
</div>

<div class="nb-widget">
Running chain 1: 100% <progress value="2000.0" max="2000.0"></progress>  2000/2000 [08:53&lt;00:00,  6.76it/s]
</div>

<div class="nb-widget">
Running chain 2: 100% <progress value="2000.0" max="2000.0"></progress>  2000/2000 [09:33&lt;00:00,  9.62it/s]
</div>

<div class="nb-widget">
Running chain 3: 100% <progress value="2000.0" max="2000.0"></progress>  2000/2000 [09:11&lt;00:00,  7.91it/s]
</div>

```text
True
```
///

## Results

We first look at the two column densities and the photon index, which are shared by the
pulses.

```python
import arviz as az

shared = ["src.tbabs_1.nh", "src.tbpcf_1.nh", "src.powerlaw_1.alpha"]
az.summary(result.inference_data.posterior, var_names=shared)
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
      <td>1.562</td>
      <td>0.008</td>
      <td>1.547</td>
      <td>1.576</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>1232.0</td>
      <td>2552.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>src.tbpcf_1.nh</th>
      <td>3.376</td>
      <td>0.100</td>
      <td>3.190</td>
      <td>3.563</td>
      <td>0.002</td>
      <td>0.001</td>
      <td>2448.0</td>
      <td>3021.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>src.powerlaw_1.alpha</th>
      <td>1.205</td>
      <td>0.005</td>
      <td>1.195</td>
      <td>1.214</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>1097.0</td>
      <td>1810.0</td>
      <td>1.0</td>
    </tr>
  </tbody>
</table>
</div>
</div>
///

The column density of the fully covering absorber is 1.56 × 10²² cm⁻². This is twice the
interstellar column density towards the source (0.73 × 10²² cm⁻²), which means that this
absorber also includes absorption local to the binary. The partial absorber has a column
density of 3.4 × 10²² cm⁻².

We then look at the covering fraction, the normalisation and the background, pulse by
pulse. To do so, `result.posterior.of(f)` gives the values of `f` for each draw, with one
value per pulse. In the same way, `result.predictive.of(bkg)` gives the counts that the
fit predicts in every background.

```python
panels = {"Covering fraction": f, "Normalisation": norm}
fig, axes = plt.subplots(len(panels) + 1, 1, figsize=(7, 7), sharex=True)
for ax, (label, parameter) in zip(axes, panels.items()):
    draws = result.posterior.of(parameter)  # (chains, draws, pulses)
    low, median, high = np.percentile(draws, [16, 50, 84], axis=(0, 1))
    ax.fill_between(time, low, high, step="post", alpha=0.3)
    ax.step(time, median, where="post")
    ax.set_ylabel(label)

predicted = result.predictive.of(bkg).sum(-1)  # (chains, draws, pulses), summed over groups
low, high = np.percentile(predicted, [16, 84], axis=(0, 1))
axes[-1].fill_between(time, low, high, step="post", alpha=0.3, color="C1", label="Predicted")
axes[-1].step(time, bkg.grouped_counts.sum(-1), where="post", color="C1", label="Measured")
axes[-1].set_ylabel("Background [counts]")
axes[-1].set_xlabel("Time [ks]")
axes[-1].legend()
plt.show()
```

/// html | div.result.nb-output

![](pulse_by_pulse_files/pulse_by_pulse_2.png)
///

Until the flare, the covering fraction stays around 0.2. Right after the flare, while the
count rate drops, the covering fraction rises to about 0.85. It rises again twice, about
10 and 16 ks later. During these episodes, absorbing structures of the wind cover most of
the neutron star for a few pulses.
[Diez et al. (2026)](https://arxiv.org/abs/2608.14938) find the same three episodes as peaks
of the column density of the partial absorber, which they fit pulse by pulse with the full
model of the observation.

The background predicted for each pulse follows the counts measured in its region,
including the two flares.

Finally, we compare the spectra of three pulses, which show the absorption at low
energies. A pulse is selected by its position in the lot: `lot[66]` is the observation of
pulse 66, and `result.predictive.of(lot[66])` gives its posterior predictive counts. We
draw these counts with [`plot_model`](../references/plots.md#jaxspec.plot.plot_model),
which shows their mean and the band that contains 68 % of them.

```python
from jaxspec.plot import plot_counts, plot_model

chosen = {
    30: "pulse 30, before the flare",
    59: "pulse 59, top of the flare",
    66: "pulse 66, absorbed",
}
fig, ax = plt.subplots(figsize=(7, 4))
for color, (i, label) in zip(["C0", "C1", "C2"], chosen.items()):
    plot_counts(lot[i], ax=ax, color=color, alpha=0.4)
    plot_model(lot[i], result.predictive.of(lot[i]), ax=ax, color=color, label=label)
ax.loglog()
ax.legend()
plt.show()
```

/// html | div.result.nb-output

![](pulse_by_pulse_files/pulse_by_pulse_3.png)
///

We can also draw one pulse with its residuals using
[`plot_ppc`](../references/plots.md#jaxspec.plot.plot_ppc).

```python
from jaxspec.plot import plot_ppc

plot_ppc(result, lot[66])
plt.show()
```

/// html | div.result.nb-output

![](pulse_by_pulse_files/pulse_by_pulse_4.png)
///

## Grids of observations

A lot can also be a grid of observations, which is useful for spectral imaging. In this
case, the lot is built with `model.lot(pixels, name="map")`, where `pixels` is an array of
observations of shape `(ny, nx)`. `lot[3, 4]` is then the observation at this position of
the grid. The parameters created with `lot.each` have the shape of the image, and so does
their posterior.
