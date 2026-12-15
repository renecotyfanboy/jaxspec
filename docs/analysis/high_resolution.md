<!-- Written from high_resolution.ipynb by scripts/render_notebooks.py: edit the notebook. -->

[:material-download:](high_resolution.ipynb){ .md-content__button .md-icon title="Download this notebook" download }

# High-resolution spectroscopy of the Perseus cluster

The Perseus cluster is the brightest galaxy cluster of the X-ray sky, at a redshift of about
0.018. Its central galaxy, NGC 1275, hosts an active nucleus. In January 2024, during the
performance verification of XRISM, Resolve observed the core of the cluster, centred on
this nucleus (observation 000154000). Resolve is a microcalorimeter array with a resolution
of about 4.5 eV, which separates the lines of the Fe XXV and Fe XXVI ions. The centroids of
these lines give the velocity of the gas along the line of sight, and their widths give the
dispersion of its velocities.

In this example, we fit the spectrum of the whole array with a thermal plasma for the gas
of the cluster and a power law for the nucleus. We also model the non-X-ray background
(NXB) of the detector, which is described by the model of the XRISM team. We sample the
posterior with NUTS.

```python
%%capture
# Hide the output of this cell
import numpyro

numpyro.enable_x64()
numpyro.set_platform("cpu")
numpyro.set_host_device_count(4)
```

## The data

We made the example files from the
[public data of this observation](https://heasarc.gsfc.nasa.gov/FTP/xrism/data/obs/0/000154000/),
which has an exposure of 49 ks. We followed the
[XRISM ABC guide](https://heasarc.gsfc.nasa.gov/docs/xrism/analysis/abc_guide/Resolve_Data_Analysis.html):
we applied its additional screening to the cleaned events, and we kept the high-resolution
primary (Hp) events of 34 pixels. These pixels are the whole array without its calibration
pixel and without pixel 27, whose gain is unstable. The response was made by `rslmkrmf`, in
its large size. The ARF was made by `xaarfgen`, for a point source at the position of the
nucleus. This ARF is the right one for the nucleus. For the gas, it sets the normalisation,
but it changes neither the temperature nor the velocities, as
[XRISM Collaboration (2025a)](https://arxiv.org/abs/2501.05514) found for Abell 2029.

We then compressed these files to a few megabytes. We grouped the channels with the optimal
binning of [Kaastra & Bleeker (2016)](https://arxiv.org/abs/1601.05309), and we kept in the
responses the photon energies between 1.95 and 13 keV only, in bins of 1 eV. This bin size
is well below the resolution. Folded through these files and through the full response, a
plasma of 4 keV gives the same counts to within a tenth of their Poisson noise, in every
group.

We keep the spectrum between 2 and 12 keV. We also leave out the groups of the resonance
line w of Fe XXV, between 6.567 and 6.620 keV. In the core of Perseus, resonant scattering
weakens this line by a factor of about 1.3
([Hitomi Collaboration 2018a](https://arxiv.org/abs/1710.04648)), and the plasma model does
not include this effect. To do so, we build the observation from the counts of the file,
with a quality flag on the channels of this line.

```python
from jaxspec.data import OGIP_PHA, example_files
from jaxspec.forward import Observation, load_response

files = example_files("PERSEUS_RESOLVE")["Resolve"]
response = load_response(files["rmf"], files["arf"], name="perseus")
channels = response.rmf.channels
w_line = (channels.e_max > 6.567) & (channels.e_min < 6.620)
pha = OGIP_PHA.from_file(files["pha"])
obs = Observation(
    pha.counts,
    channels,
    exposure=pha.exposure,
    quality=w_line,
    band=(2.0, 12.0),
    response=response,
    name="perseus",
)
print(f"{obs.grouped_counts.sum()} counts in {obs.exposure_time / 1e3:.0f} ks")
```

/// html | div.result.nb-output

```text
102308 counts in 49 ks
```
///

The following figure shows the spectrum, with a closer view of the lines of iron. The gap
in the Fe XXV complex is the line w, which we leave out.

```python
import matplotlib.pyplot as plt
import numpy as np
from jaxspec.plot import plot_counts

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8), width_ratios=[3, 2])
for ax in (left, right):
    plot_counts(obs, ax=ax, step=True, linewidth=0.6)
left.set(yscale="log")
right.set(xlim=(6.25, 6.92), title="Lines of iron")
plt.show()
```

/// html | div.result.nb-output

![](high_resolution_files/high_resolution_1.png)
///

## The non-X-ray background

Charged particles that hit the detector produce a background that does not go through the
mirror. Its model is therefore folded through a dedicated response, without ARF. The XRISM
team describes this background with a power law and 25 Lorentzian lines
([Resolve NXB spectral model, version 3](https://heasarc.gsfc.nasa.gov/docs/xrism/analysis/nxb/resolve_nxb_spectral_model.html)).
These lines are the fluorescence of the aluminium, silicon, chromium, iron, nickel, copper
and gold around the detector, and the manganese lines of the Fe-55 calibration source. The
model is given for 34 pixels, which are the pixels of our spectrum. As recommended, we
leave three parameters free:

- a scale of the continuum and of all the lines except the manganese lines;
- a scale of the manganese lines, because the Fe-55 source decays;
- the photon index, within the ±1σ range of the model.

The energies, the widths and the relative norms of the lines are fixed. We gather the
lines in a small component, `Lines`, whose integral over each energy bin is exact (it is
an arctangent).

```python
import jax.numpy as jnp
import numpyro.distributions as dist
from jaxspec.graph import param
from jaxspec.model import AdditiveComponent, Param, Powerlaw


class Lines(AdditiveComponent):
    """Lorentzian lines of fixed energy, FWHM and norm (rows of ``lines``), times ``norm``."""

    norm: Param = param(1.0)
    _lines: np.ndarray = None

    def __init__(self, lines, *, norm=1.0, name=None):
        self._lines = np.asarray(lines, dtype=float)
        self.norm, self.name = norm, name

    def cumulative_continuum(self, energy, *, norm):
        e_l, fwhm, flux = self._lines.T
        x = 2 * (energy[..., None] - e_l) / fwhm
        return norm * jnp.sum(flux * jnp.arctan(x), axis=-1) / jnp.pi


# (energy [keV], FWHM [keV], norm [counts/s]) of the lines of the NXB model v3, for 34
# pixels. In each group, the norms of the lines after the first one are given relative to it.
nxb_lines = {
    "Cr Ka": [(5.4144, 0.00225792, 6.43959e-6), (5.4055, 0.0031955, 0.557436)],
    "Fe Ka": [(6.4034, 0.002816, 1.13031e-5), (6.3906, 0.0034592, 0.52959)],
    "Ni Ka": [(7.478, 0.00270892, 4.23756e-5), (7.4608, 0.00330813, 0.515579)],
    "Cu Ka": [(8.0477, 0.00268046, 2.11589e-5), (8.0277, 0.00308778, 0.514336)],
    "Al Ka": [(1.4866, 0.00043, 2.21739e-5)],
    "Si Ka": [(1.7398, 0.00049, 7.18322e-6)],
    "Au Ma": [(2.122, 0.00228, 1.22549e-5), (2.13, 0.012, 0.882), (2.126, 0.00173, 0.262)],
    "Au Mb": [(2.2039, 0.002432, 9.63787e-6), (2.208, 0.00382, 0.242), (2.212, 0.01105, 0.531)],
    "Au La2": [(9.628, 0.0094, 1.35555e-5)],
    "Au La1": [(9.7129, 0.0088, 1.66537e-4)],
    "Au Lb1": [(11.4424, 0.008, 1.23918e-4)],
    "Au Lb2": [(11.585, 0.0111, 4.1983e-5), (11.567, 0.00859, 0.0745), (11.61, 0.01971, 0.1634)],
    "Au Lg1": [(13.3815, 0.0109, 1.46179e-5)],
}
mn_lines = [(5.8983, 0.00262593, 3.68857e-5), (5.8876, 0.00351706, 0.556821)]


def table(groups):
    """The lines of ``groups``, with absolute norms."""
    rows = []
    for (energy, width, norm), *others in groups:
        rows += [(energy, width, norm)] + [(e, w, norm * ratio) for e, w, ratio in others]
    return np.array(rows)


continuum = Powerlaw(alpha=dist.Uniform(0.154882, 0.171201), norm=7.0489e-4)
nxb = (continuum + Lines(table(nxb_lines.values()))).named("nxb")
nxb_mn = Lines(table([mn_lines])).named("nxb_mn")
nxb_response = load_response(files["nxb_rmf"], name="nxb")  # an RMF without ARF
```

## The model

We describe the gas of the cluster as an optically thin plasma in collisional equilibrium
(APEC), absorbed by the Galactic column density of 1.36 × 10²¹ cm⁻²
([Willingale et al. 2013](https://arxiv.org/abs/1303.0843)). The plasma has a turbulent
velocity broadening, and its abundances are relative to the proto-solar abundances of
Lodders et al. (2009). The `energy_band` argument restricts the tables of AtomDB to the
lines that the responses can see, which makes the plasma about 20 times faster to evaluate.

We describe the nucleus as a power law, absorbed by the same column density.

The NXB goes through its own response. Each of its two parts then goes through a free
scale, which is a node of the path whose factor is a free parameter.

```python
from jaxspec.forward import Model
from jaxspec.graph import DiagonalNode
from jaxspec.model import APEC, Tbabs

nh = 0.136  # 10²² cm⁻²
grid = response.rmf.grid
band = (grid.e_low[0], grid.e_high[-1])  # the photon energies of the responses
gas = (
    Tbabs(nh=nh)
    * APEC(
        broadening=True,
        abundance_table="lgps",
        energy_band=band,
        z_max=0.03,
        kT=dist.Uniform(2, 8),
        abund=dist.Uniform(0, 2),
        redshift=dist.Uniform(0.016, 0.019),
        velocity=dist.Uniform(0, 500),
        norm=dist.LogUniform(1e-3, 1),
    )
).named("gas")
nucleus = (Tbabs(nh=nh) * Powerlaw(alpha=dist.Uniform(1, 3), norm=dist.LogUniform(1e-4, 1))).named(
    "nucleus"
)

model = Model()
model.add(obs, gas)
model.add(obs, nucleus)
for source, level in ((nxb, "nxb_level"), (nxb_mn, "nxb_mn_level")):
    scale = DiagonalNode(level, Param(1.0, prior=dist.Uniform(0, 2)))
    model.add(obs, source, scale, instrument=nxb_response)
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
    subgraph frame3 ["nxb_mn"]
        n13("lines_1<br/><small>on 10586 bins</small>")
    end
    style frame3 fill:#3b82f61f,stroke:#c3d6ee
    subgraph frame2 ["nxb"]
        n9("powerlaw_1<br/><small>on 10586 bins</small>")
        n12("lines_1<br/><small>on 10586 bins</small>")
    end
    style frame2 fill:#3b82f61f,stroke:#c3d6ee
    subgraph frame1 ["nucleus"]
        n7("powerlaw_1<br/><small>on 11050 bins</small>")
        n8("tbabs_1<br/><small>&nbsp;</small>")
    end
    style frame1 fill:#3b82f61f,stroke:#c3d6ee
    subgraph frame0 ["gas"]
        n0("apec_1<br/><small>on 11050 bins</small>")
        n1("tbabs_1<br/><small>&nbsp;</small>")
    end
    style frame0 fill:#3b82f61f,stroke:#c3d6ee
    n2("perseus_arf<br/><small>11050 bins</small>")
    n3("perseus_rmf<br/><small>11050 bins → 2959 channels</small>")
    n4("perseus_exposure<br/><small>&nbsp;</small>")
    n5("perseus_grouping<br/><small>2959 channels → 2835 groups</small>")
    n6("perseus<br/><small>2835 groups</small>")
    n10("nxb_rmf<br/><small>10586 bins → 2959 channels</small>")
    n11("nxb_level<br/><small>&nbsp;</small>")
    n14("nxb_mn_level<br/><small>&nbsp;</small>")
    n0 --- n1
    n1 --- n2
    n2 --- n3
    n2 --- n3
    n3 --- n4
    n3 --- n4
    n4 --- n5
    n4 --- n5
    n4 --- n5
    n4 --- n5
    n5 --- n6
    n5 --- n6
    n5 --- n6
    n5 --- n6
    n7 --- n8
    n8 --- n2
    n9 --- n10
    n10 --- n11
    n11 --- n4
    n12 --- n10
    n13 --- n10
    n10 --- n14
    n14 --- n4
    first[" "]
    last[" "]
    first ~~~ n0
    first ~~~ n0
    first ~~~ n7
    first ~~~ n7
    first ~~~ n9
    first ~~~ n9
    first ~~~ n12
    first ~~~ n12
    first ~~~ n13
    first ~~~ n13
    n6 ~~~ last
    n6 ~~~ last
    n6 ~~~ last
    n6 ~~~ last
    n6 ~~~ last
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#1f77b4,stroke-width:2px
    linkStyle 3 stroke:#ff7f0e,stroke-width:2px
    linkStyle 4 stroke:#1f77b4,stroke-width:2px
    linkStyle 5 stroke:#ff7f0e,stroke-width:2px
    linkStyle 6 stroke:#1f77b4,stroke-width:2px
    linkStyle 7 stroke:#ff7f0e,stroke-width:2px
    linkStyle 8 stroke:#2ca02c,stroke-width:2px
    linkStyle 9 stroke:#d62728,stroke-width:2px
    linkStyle 10 stroke:#1f77b4,stroke-width:2px
    linkStyle 11 stroke:#ff7f0e,stroke-width:2px
    linkStyle 12 stroke:#2ca02c,stroke-width:2px
    linkStyle 13 stroke:#d62728,stroke-width:2px
    linkStyle 14 stroke:#ff7f0e,stroke-width:2px
    linkStyle 15 stroke:#ff7f0e,stroke-width:2px
    linkStyle 16 stroke:#2ca02c,stroke-width:2px
    linkStyle 17 stroke:#2ca02c,stroke-width:2px
    linkStyle 18 stroke:#2ca02c,stroke-width:2px
    linkStyle 19 stroke:#2ca02c,stroke-width:2px
    linkStyle 20 stroke:#d62728,stroke-width:2px
    linkStyle 21 stroke:#d62728,stroke-width:2px
    linkStyle 22 stroke:#d62728,stroke-width:2px
    linkStyle 23,24,25,26,27,28,29,30,31,32,33,34,35,36,37 display:none
    classDef scaffold display:none
    class first,last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n6 output
```
///

In this graph, the gas and the nucleus go through the response of the source, and the two
parts of the NXB go through the response of the NXB. The contributions that go through the
same response are summed before this response. The scales of the NXB are single numbers,
and they are applied first. As a result, a step of the fit costs two matrix products,
whatever the number of sources.

## Fitting

The parameters have very different scales: the redshift is measured to a few 10⁻⁵, whereas
the levels of the NXB are barely measured. In addition, the parameters of the gas and those
of the nucleus are correlated. We therefore use a dense mass matrix, which allows NUTS to
learn both the scales and the correlations. We also start the chains from the median of the
priors. This puts them near the right redshift from the start, among the many redshifts
that would align one line of the model on another line of the data. At the start of the
warm-up, until the mass matrix is learnt, the trajectories of NUTS are long. We keep them
short by capping the depth of its trees at 6. With these settings, NUTS takes about ten
minutes on a laptop, with four chains run in parallel.

```python
from numpyro.infer import init_to_median
from jaxspec.fit import MCMCFitter

result = MCMCFitter(model).fit(
    num_chains=4,
    num_warmup=500,
    num_samples=500,
    kernel_kwargs={"dense_mass": True, "init_strategy": init_to_median, "max_tree_depth": 6},
)
```

/// html | div.result.nb-output

<div class="nb-widget">
Running chain 0: 100% <progress value="1000.0" max="1000.0"></progress>  1000/1000 [09:47&lt;00:00,  4.56it/s]
</div>

<div class="nb-widget">
Running chain 1: 100% <progress value="1000.0" max="1000.0"></progress>  1000/1000 [09:36&lt;00:00,  3.15it/s]
</div>

<div class="nb-widget">
Running chain 2: 100% <progress value="1000.0" max="1000.0"></progress>  1000/1000 [09:32&lt;00:00,  3.32it/s]
</div>

<div class="nb-widget">
Running chain 3: 100% <progress value="1000.0" max="1000.0"></progress>  1000/1000 [09:38&lt;00:00,  3.64it/s]
</div>
///

## Results

We first look at the parameters of the gas, of the nucleus and of the NXB.

```python
import arviz as az

posterior = result.inference_data.posterior
az.summary(posterior, var_names=model.parameter_names)
```

/// html | div.result.nb-output

<div class="nb-html">
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>mean</th>
      <th>sd</th>
      <th>eti89_lb</th>
      <th>eti89_ub</th>
      <th>ess_bulk</th>
      <th>ess_tail</th>
      <th>r_hat</th>
      <th>mcse_mean</th>
      <th>mcse_sd</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>gas.apec_1.abund</th>
      <td>1.084</td>
      <td>0.09</td>
      <td>0.95</td>
      <td>1.2</td>
      <td>694</td>
      <td>864</td>
      <td>1.01</td>
      <td>0.0035</td>
      <td>0.0025</td>
    </tr>
    <tr>
      <th>gas.apec_1.kT</th>
      <td>3.984</td>
      <td>0.054</td>
      <td>3.9</td>
      <td>4.1</td>
      <td>2670</td>
      <td>1644</td>
      <td>1.01</td>
      <td>0.001</td>
      <td>0.00077</td>
    </tr>
    <tr>
      <th>gas.apec_1.norm</th>
      <td>0.1063</td>
      <td>0.0085</td>
      <td>0.093</td>
      <td>0.12</td>
      <td>678</td>
      <td>948</td>
      <td>1.01</td>
      <td>0.00033</td>
      <td>0.00023</td>
    </tr>
    <tr>
      <th>gas.apec_1.redshift</th>
      <td>0.0176221</td>
      <td>2.24e-05</td>
      <td>0.018</td>
      <td>0.018</td>
      <td>2474</td>
      <td>1452</td>
      <td>1.00</td>
      <td>4.5e-07</td>
      <td>3.2e-07</td>
    </tr>
    <tr>
      <th>gas.apec_1.velocity</th>
      <td>143.1</td>
      <td>7.9</td>
      <td>130</td>
      <td>160</td>
      <td>1944</td>
      <td>1625</td>
      <td>1.00</td>
      <td>0.18</td>
      <td>0.13</td>
    </tr>
    <tr>
      <th>nucleus.powerlaw_1.alpha</th>
      <td>2.301</td>
      <td>0.033</td>
      <td>2.2</td>
      <td>2.3</td>
      <td>1440</td>
      <td>1035</td>
      <td>1.00</td>
      <td>0.00092</td>
      <td>0.00077</td>
    </tr>
    <tr>
      <th>nucleus.powerlaw_1.norm</th>
      <td>0.0439</td>
      <td>0.005</td>
      <td>0.036</td>
      <td>0.052</td>
      <td>736</td>
      <td>878</td>
      <td>1.00</td>
      <td>0.00018</td>
      <td>0.00013</td>
    </tr>
    <tr>
      <th>nxb.powerlaw_1.alpha</th>
      <td>0.1631</td>
      <td>0.0048</td>
      <td>0.16</td>
      <td>0.17</td>
      <td>2390</td>
      <td>1317</td>
      <td>1.01</td>
      <td>9.1e-05</td>
      <td>4e-05</td>
    </tr>
    <tr>
      <th>nxb_level.factor</th>
      <td>0.77</td>
      <td>0.42</td>
      <td>0.14</td>
      <td>1.5</td>
      <td>1535</td>
      <td>956</td>
      <td>1.01</td>
      <td>0.01</td>
      <td>0.0064</td>
    </tr>
    <tr>
      <th>nxb_mn_level.factor</th>
      <td>0.97</td>
      <td>0.56</td>
      <td>0.13</td>
      <td>1.9</td>
      <td>2273</td>
      <td>1557</td>
      <td>1.00</td>
      <td>0.011</td>
      <td>0.0051</td>
    </tr>
  </tbody>
</table>
</div>
///

The chains agree, with R̂ ≤ 1.01 for every parameter. The gas has a temperature of 4.0 keV
and an abundance of 1.08 ± 0.09 times the proto-solar abundance. The abundance is much less
precise than the temperature, because the continuum of the nucleus is hard to tell apart
from that of the gas. A brighter nucleus leaves less continuum to the gas, whose abundance
must then rise to keep the flux of its lines. The levels of the NXB stay close to their
priors, because the NXB is negligible here, as we will see.

### The motions of the gas

The redshift of the lines is measured in the frame of the observatory. We first correct it
for the motion of the Earth around the barycentre of the solar system. The corrected
redshift then gives the velocity of the gas relative to NGC 1275, whose stars have a
redshift of 0.017284
([Hitomi Collaboration 2018b](https://arxiv.org/abs/1711.00240)).

```python
import astropy.units as u
from astropy.coordinates import SkyCoord, get_body_barycentric_posvel
from astropy.time import Time

c = 299792.458  # km/s
z_bcg = 0.017284  # NGC 1275, from its stars
ngc1275 = SkyCoord(49.9507, 41.5117, unit="deg")
_, earth = get_body_barycentric_posvel("earth", Time("2024-01-21T15:20"))  # mid-observation
correction = earth.xyz.to_value(u.km / u.s) @ ngc1275.cartesian.xyz.value

z = np.ravel(posterior["gas.apec_1.redshift"])
z_barycentric = (1 + z) * (1 + correction / c) - 1
v_bulk = c * (z_barycentric - z_bcg) / (1 + z_bcg)
print(f"Redshift: {z.mean():.6f} ± {z.std():.6f}")
print(f"Barycentric correction: {correction:+.1f} km/s")
print(f"Velocity relative to NGC 1275: {v_bulk.mean():+.0f} ± {v_bulk.std():.0f} km/s")
```

/// html | div.result.nb-output

```text
Redshift: 0.017622 ± 0.000022
Barycentric correction: -24.7 km/s
Velocity relative to NGC 1275: +75 ± 7 km/s
```
///

The gas moves away from us at 75 ± 7 km/s relative to NGC 1275. The energy scale of
Resolve adds an uncertainty of about 18 km/s
([XRISM Collaboration 2025b](https://arxiv.org/abs/2509.04421)). With this observation and
the next one, XRISM Collaboration (2025b) measured 152 ± 10 km/s within 0.9′ of the
nucleus, and 53 ± 6 km/s between 0.9′ and 2.5′. Our spectrum covers the first region and
the inner part of the second, so its velocity lies between theirs.

```python
kT = np.ravel(posterior["gas.apec_1.kT"])
sigma_v = np.ravel(posterior["gas.apec_1.velocity"])
sound_speed = c * np.sqrt(5 / 3 * kT / (0.61 * 938272.0))  # kT and m_p c² in keV
mach = np.sqrt(3) * sigma_v / sound_speed
pressure = mach**2 / (mach**2 + 9 / 5)
print(f"Mach number: {mach.mean():.2f} ± {mach.std():.2f}")
print(f"Non-thermal pressure: {pressure.mean():.1%} ± {pressure.std():.1%} of the total")
```

/// html | div.result.nb-output

```text
Mach number: 0.24 ± 0.01
Non-thermal pressure: 3.2% ± 0.3% of the total
```
///

The velocity dispersion of the gas is 143 ± 8 km/s. XRISM Collaboration (2025b) measured
172 (+18, −16) km/s within 0.9′ of the nucleus and 135 ± 9 km/s between 0.9′ and 2.5′,
and Hitomi measured 164 ± 10 km/s between 30 and 60 kpc from the nucleus
([Hitomi Collaboration 2016](https://arxiv.org/abs/1607.04487)). This dispersion is far
below the sound speed of the gas, about 1020 km/s. If it comes from isotropic turbulence,
its three-dimensional Mach number is 0.24, and the turbulence holds about 3 % of the
pressure of the gas. The core of Perseus is therefore quiet, as Hitomi found.

### The nucleus and the background

We now compute the share of each source in the counts, with the model evaluated at the
median of the posterior.

```python
values = {name: posterior[name].median(("chain", "draw")).values for name in model.parameter_names}
parts = {}
for label, counts in model.forward(values, components=True)["perseus"].items():
    source = label.split("/")[1]  # <observation>/<model>/<component>
    parts[source] = parts.get(source, 0) + np.asarray(counts)
parts["nxb"] = parts["nxb"] + parts.pop("nxb_mn")
total = sum(parts.values())
high = obs.groups.e_min > 10.0
for name, counts in parts.items():
    share, above = counts.sum() / total.sum(), counts[high].sum() / total[high].sum()
    print(f"{name}: {share:6.1%} of the counts, {above:6.1%} above 10 keV")
```

/// html | div.result.nb-output

```text
gas:  56.3% of the counts,  37.7% above 10 keV
nucleus:  43.5% of the counts,  59.9% above 10 keV
nxb:   0.2% of the counts,   2.4% above 10 keV
```
///

The nucleus produces 44 % of the counts, and 60 % of the counts above 10 keV, where the
emission of the gas fades. The NXB produces only 0.2 % of the counts, and 2.4 % above
10 keV: the cluster and its nucleus are so bright that the NXB hardly matters.

### The spectrum

Finally, [`plot_ppc`](../references/plots.md#jaxspec.plot.plot_ppc) draws the posterior
predictive counts against the data. The left panels show the whole band with the nucleus
and the NXB, where the two parts of the NXB are summed under one label. The right panels
show the lines of iron.

```python
from jaxspec.plot import plot_ppc

parts = {"nucleus": "Nucleus", "nxb": "NXB", "nxb_mn": "NXB"}
fig, axes = plt.subplots(
    2,
    2,
    figsize=(11, 5.5),
    sharex="col",
    width_ratios=[3, 2],
    height_ratios=[3, 1],
    layout="constrained",
)
plot_ppc(result, obs, ax=axes[:, 0], components=parts, step=True, scale="semilogy")
plot_ppc(result, obs, ax=axes[:, 1], components=parts, step=True, scale="linear")
axes[0, 0].legend(ncols=2, loc="upper right")
axes[0, 1].set_xlim(6.25, 6.92)
plt.show()
```

/// html | div.result.nb-output

![](high_resolution_files/high_resolution_2.png)
///

The resolution of Resolve separates the lines of the Fe XXV complex (the forbidden line z,
then the intercombination lines y and x, before the gap of the line w) and the Lyα doublet
of Fe XXVI. The model follows these lines. The nucleus adds a smooth continuum under them.
