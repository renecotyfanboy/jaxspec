<!-- Written from calibration.ipynb by scripts/render_notebooks.py: edit the notebook. -->

[:material-download:](calibration.ipynb){ .md-content__button .md-icon title="Download this notebook" download }

# Instrument cross calibration

Most of the time, when dealing with multiple X-ray instruments, one would want to account for the differences in calibrations between all observatories. With `jaxspec`, this is done with instrument effects, which are nodes placed before the response of an observation. For instance, an [`AreaFactor`](../references/forward.md#jaxspec.forward.instrument.AreaFactor) multiplies the effective area by a constant, and an [`EnergyShift`](../references/forward.md#jaxspec.forward.instrument.EnergyShift) shifts the energy scale. Let's first load observations from PN, MOS1 and MOS2.

```python
%%capture
# Hide the output of this cell
import numpyro

numpyro.enable_x64()
numpyro.set_platform("cpu")
numpyro.set_host_device_count(4)

import numpyro.distributions as dist
from jaxspec.fit import VIFitter
from jaxspec.forward import Model, load_example_observations
from jaxspec.model import Blackbodyrad, Powerlaw, Tbabs

observations = load_example_observations("NGC7793_ULX4_ALL")

spectral_model = (
    Tbabs(nh=dist.Uniform(0, 1))
    * (
        Powerlaw(alpha=dist.Uniform(1, 3), norm=dist.LogUniform(1e-5, 1e-3))
        + Blackbodyrad(kT=dist.Uniform(0.05, 3), norm=dist.LogUniform(1e-2, 1))
    )
).named("src")
```

In the following example, we use PN as the reference, so its response is left as it is. For each MOS camera, we add an area factor and an energy shift before its response, each with its own prior. The parameter of each node is named after the node, e.g. `MOS1_area.factor`. The backgrounds are fitted as well, with one expected count per group.

```python
from jaxspec.forward import AreaFactor, EnergyShift

model = Model()
model.add(observations["PN"], spectral_model)

for name in ("MOS1", "MOS2"):
    obs = observations[name]
    shift = EnergyShift(f"{name}_shift", dist.Uniform(-0.05, 0.05))  # +/- 50 eV
    area = AreaFactor(f"{name}_area", dist.Uniform(0.8, 1.2))  # 80-120% of the nominal area
    model.add(obs, spectral_model, instrument=(shift, area, *obs.response))

for name, obs in observations.items():
    bkg = obs.background()
    model.add_background(obs, bkg, dist.Exponential(1 / (bkg.grouped_counts + 1)))

fitter = VIFitter(model)
```

When the model is displayed in the notebook, its graph is drawn.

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
        n0("powerlaw_1<br/><small>on 2067 bins, 2419 bins (+0.1 keV)</small>")
        n1("tbabs_1<br/><small>&nbsp;</small>")
        n7("blackbodyrad_1<br/><small>on 2067 bins, 2419 bins (+0.1 keV)</small>")
    end
    style frame0 fill:#3b82f61f,stroke:#c3d6ee
    n2("PN_arf<br/><small>2067 bins</small>")
    n3("PN_rmf<br/><small>2067 bins → 4096 channels</small>")
    n4("PN_exposure<br/><small>&nbsp;</small>")
    n5("PN_grouping<br/><small>4096 channels → 102 groups</small>")
    n6("PN<br/><small>102 groups</small>")
    n8("MOS1_shift<br/><small>&nbsp;</small>")
    n9("MOS1_area<br/><small>&nbsp;</small>")
    n10("MOS1_arf<br/><small>2394 bins</small>")
    n11("MOS1_rmf<br/><small>2394 bins → 2400 channels</small>")
    n12("MOS1_exposure<br/><small>&nbsp;</small>")
    n13("MOS1_grouping<br/><small>2400 channels → 99 groups</small>")
    n14("MOS1<br/><small>99 groups</small>")
    n15("MOS2_shift<br/><small>&nbsp;</small>")
    n16("MOS2_area<br/><small>&nbsp;</small>")
    n17("MOS2_arf<br/><small>2394 bins</small>")
    n18("MOS2_rmf<br/><small>2394 bins → 2400 channels</small>")
    n19("MOS2_exposure<br/><small>&nbsp;</small>")
    n20("MOS2_grouping<br/><small>2400 channels → 98 groups</small>")
    n21("MOS2<br/><small>98 groups</small>")
    n22("PN_bkg_counts<br/><small>on 102 groups</small>")
    n23("PN_bkg<br/><small>102 groups</small>")
    n24("PN_bkg_to_PN<br/><small>&nbsp;</small>")
    n25("MOS1_bkg_counts<br/><small>on 99 groups</small>")
    n26("MOS1_bkg<br/><small>99 groups</small>")
    n27("MOS1_bkg_to_MOS1<br/><small>&nbsp;</small>")
    n28("MOS2_bkg_counts<br/><small>on 98 groups</small>")
    n29("MOS2_bkg<br/><small>98 groups</small>")
    n30("MOS2_bkg_to_MOS2<br/><small>&nbsp;</small>")
    n0 --- n1
    n1 --- n2
    n2 --- n3
    n3 --- n4
    n4 --- n5
    n5 --- n6
    n1 --- n8
    n8 ---|"reprojected"| n9
    n9 --- n10
    n10 --- n11
    n11 --- n12
    n12 --- n13
    n13 --- n14
    n1 --- n15
    n15 ---|"reprojected"| n16
    n16 --- n17
    n17 --- n18
    n18 --- n19
    n19 --- n20
    n20 --- n21
    n7 --- n1
    n22 --- n23
    n22 --- n24
    n24 --- n6
    n25 --- n26
    n25 --- n27
    n27 --- n14
    n28 --- n29
    n28 --- n30
    n30 --- n21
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
    n21 ~~~ last
    n21 ~~~ last
    n21 ~~~ last
    n23 ~~~ last
    n23 ~~~ last
    n26 ~~~ last
    n26 ~~~ last
    n29 ~~~ last
    n29 ~~~ last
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
    class n22,n25,n28 source
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n6,n14,n21,n23,n26,n29 output
```
///

Now let's fit the data as usual

```python
result = fitter.fit(num_steps=30_000, num_samples=10_000)
```

```python
result.plot_ppc();
```

/// html | div.result.nb-output

![](calibration_files/calibration_1.png)

![](calibration_files/calibration_2.png)

![](calibration_files/calibration_3.png)

![](calibration_files/calibration_4.png)

![](calibration_files/calibration_5.png)

![](calibration_files/calibration_6.png)
///

```python
result.plot_corner()
```

/// html | div.result.nb-output

```text
Parameter MOS2_shift.offset in chain Results is not constrained
```

![](calibration_files/calibration_7.png)

![](calibration_files/calibration_8.png)
///

The associated calibrations can be found in the `result` object and accessed as follows

```python
import numpy as np
import matplotlib.pyplot as plt

posterior = result.inference_data.posterior

plt.close("all")
plt.subplot(121)
for name in ("MOS1", "MOS2"):
    plt.hist(
        np.ravel(posterior[f"{name}_area.factor"]),
        label=f"Area {name}",
        alpha=0.5,
        bins=50,
        density=True,
    )
plt.title("Fitted area factor")
plt.legend()

plt.subplot(122)
for name in ("MOS1", "MOS2"):
    plt.hist(
        np.ravel(posterior[f"{name}_shift.offset"]),
        label=f"Shift {name}",
        alpha=0.5,
        bins=50,
        density=True,
    )
plt.title("Fitted energy shift [keV]")
plt.legend()
plt.show()
```

/// html | div.result.nb-output

![](calibration_files/calibration_9.png)
///
