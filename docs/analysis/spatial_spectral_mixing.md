<!-- Written from spatial_spectral_mixing.ipynb by scripts/render_notebooks.py: edit the notebook. -->

[:material-download:](spatial_spectral_mixing.ipynb){ .md-content__button .md-icon title="Download this notebook" download }

# Spatial-spectral mixing in the core of Perseus

The Perseus cluster is the brightest galaxy cluster of the X-ray sky, at a redshift of
0.0173. In January 2024, during the performance verification of XRISM, the two instruments
of the observatory observed the centre of the cluster, where the active nucleus of
NGC 1275 shines (pointing C0, observations 000154000 and 000155000). The first instrument,
Resolve, is an array of 6 × 6 microcalorimeters of 30″. The second instrument, Xtend, is a
CCD camera with pixels of 1.77″. Each instrument is placed behind a mirror of the same
design.

Each mirror spreads the light of a point source over 1.3 arcmin (its half-power diameter).
This is almost half the width of the array of Resolve, which is 3 arcmin. As a result,
when we divide the array into regions, the spectrum of each region also contains photons
from the sky around it. This effect is the spatial-spectral mixing (SSM). To model it, we
fit the regions together. The spectrum of each detector region is the sum of the spectra
of the sky regions, and each sky region is seen through an ARF computed by ray tracing for
this pair of regions ([Hitomi Collaboration 2018](https://arxiv.org/abs/1711.00240)).

In the four central pixels, the continuum comes from both the nucleus and the gas of the
cool core, and the spectra of Resolve cannot separate the two contributions. Indeed, a
softer nucleus leaves a fainter gas, and the lines of this gas then need more iron. This
example follows the analysis of the abundances by
[XRISM Collaboration (2026)](https://arxiv.org/abs/2606.17141). They keep the photon index
of the nucleus between 1.6 and 1.9. With an index of 2.1, they find an iron abundance of
more than three times proto-solar in the cool core. Xtend sees the same blur as Resolve,
but in finer pixels. Around the nucleus, the light of the nucleus and the light of the gas
do not decrease in the same way with distance. The spectra of rings around the nucleus,
fitted together with the spectra of Resolve, can therefore separate the two contributions.

The analysis uses the following ingredients:

- **Five regions.** We divide the array of Resolve into the cool core (CC, its four
  central pixels) and four quadrants (NE, NW, SE, SW). Each region has one spectrum in
  each of the two observations.
- **Eight rings.** Xtend provides the spectra of eight rings around the nucleus, between 8
  and 60″, in the second observation.
- **One sky.** The gas of each sky region has one model, and the nucleus has one model
  too. Both instruments see these models through ARFs computed from the same images.
- **The extra-large response.** The response of Resolve contains the core of the line
  spread function, and also the electron-loss continuum. This continuum is a faint tail of
  events that are recorded far below the energy of their photon. It is stored in a
  separate matrix. In the model, each part of the response is a path of the graph.

We approximate the posterior with variational inference.

```python
%%capture
# Hide the output of this cell
import numpyro

numpyro.enable_x64()
numpyro.set_platform("cpu")
```

## The regions

The following figure shows the array of Resolve during the pointing C0, its five regions
and the rings of Xtend. The array is drawn as 6 × 6 pixels of 30″, which are placed and
oriented as in the headers of the spectra. They are drawn over an image of the core by
Chandra (observation 3209, from the
[Chandra Data Archive](https://cxc.cfa.harvard.edu/cda/)). This image shows the central
field of Chandra, with pixels of 0.5″, inside the whole field, with pixels of 3.9″. As in
the paper, two pixels are left out of the regions: pixel 12, which is the calibration
pixel, and pixel 27, whose gain is unstable.

```python
import json
import warnings
from pathlib import Path

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.utils.data import download_file
from astropy.visualization import AsinhStretch, ImageNormalize, PercentileInterval
from astropy.visualization.wcsaxes import SphericalCircle
from astropy.wcs import WCS, FITSFixedWarning
from scipy.ndimage import gaussian_filter

warnings.simplefilter("ignore", FITSFixedWarning)  # dates of the headers, fixed by astropy
folder = "../../spectres_simon2/products"  # the spectra and responses of Resolve
arf_folder = "../../spectres_simon2/arfs"  # its ARFs
xtend = "../../spectres_simon2/xtend"  # the spectra, ARFs and response of the rings
rings = json.loads(Path(f"{xtend}/rings.json").read_text())["rings"]  # radii in arcsec
archive = "https://cxc.cfa.harvard.edu/cdaftp/byobsid/9/3209/primary/acisf03209N004"
full, central = (
    fits.open(download_file(f"{archive}_{field}_img2.fits.gz", cache=True))[0]
    for field in ("full", "cntr")
)


def brightness(hdu):
    # Counts per square arcsecond, smoothed over 2".
    scale = WCS(hdu.header).proj_plane_pixel_scales()[0].to_value(u.arcsec)
    return gaussian_filter(hdu.data.astype(float), 2 / scale) / scale**2


def on_sky(header, x, y, pixel=0.5 * u.arcmin):
    # The position (x, y) pixels away from the centre of an array, along its axes.
    centre = SkyCoord(header["RA_NOM"], header["DEC_NOM"], unit="deg")
    angle = header["PA_NOM"] * u.deg + np.arctan2(x, y) * u.rad
    return centre.directional_offset_by(angle, np.hypot(x, y) * pixel)


# Lines between pixels, (x0, y0) to (x1, y1): those of all the pixels, and those of the
# regions: the square of the cool core, the half-axes between the quadrants, the edges.
grid_lines = [((k, -3), (k, 3)) for k in range(-3, 4)] + [((-3, k), (3, k)) for k in range(-3, 4)]
region_lines = [((-1, -1), (-1, 1)), ((-1, 1), (1, 1)), ((1, 1), (1, -1)), ((1, -1), (-1, -1))]
region_lines += [((0, 1), (0, 3)), ((0, -1), (0, -3)), ((1, 0), (3, 0)), ((-1, 0), (-3, 0))]
region_lines += [((-3, -3), (-3, 3)), ((-3, 3), (3, 3)), ((3, 3), (3, -3)), ((3, -3), (-3, -3))]

wcs = WCS(full.header)
ny, nx = central.data.shape
corners = WCS(central.header).pixel_to_world([-0.5, nx - 0.5], [-0.5, ny - 0.5])
(x0, x1), (y0, y1) = wcs.world_to_pixel(corners)  # both images share their projection

fig = plt.figure(figsize=(6.5, 5.6))
ax = fig.add_subplot(projection=wcs)
norm = ImageNormalize(brightness(central), PercentileInterval(99.9), stretch=AsinhStretch(0.05))
ax.imshow(brightness(full), origin="lower", cmap="magma", norm=norm)
ax.imshow(brightness(central), origin="lower", cmap="magma", norm=norm, extent=(x0, x1, y0, y1))
sky = ax.get_transform("icrs")


def draw(header, lines, **style):
    for start, end in lines:
        a, b = on_sky(header, *start), on_sky(header, *end)
        ax.plot([a.ra.deg, b.ra.deg], [a.dec.deg, b.dec.deg], transform=sky, **style)


c0 = fits.getheader(f"{folder}/perseus_cc_obs1.pha", "SPECTRUM")
draw(c0, grid_lines, color="w", lw=0.3, alpha=0.6)
draw(c0, region_lines, color="w", lw=1.4)
centre = SkyCoord(c0["RA_NOM"], c0["DEC_NOM"], unit="deg")
for x, y in ((2, 2), (2, -2), (-2, 2), (-2, -2)):  # each quadrant named by its direction
    where = on_sky(c0, x, y)
    direction = round(centre.position_angle(where).deg / 90 - 0.5) % 4
    name = ("NE", "SE", "SW", "NW")[direction]
    ax.text(where.ra.deg, where.dec.deg, name, color="w", ha="center", va="center", transform=sky)
where = on_sky(c0, 0, 0.55)
ax.text(where.ra.deg, where.dec.deg, "CC", color="w", ha="center", va="bottom", transform=sky)
nucleus_position = (49.9507 * u.deg, 41.5117 * u.deg)
for k, radius in enumerate(sorted({r for ring in rings.values() for r in ring})):
    label = "Rings of Xtend" if k == 0 else "_nolegend_"
    ax.add_patch(
        SphericalCircle(
            nucleus_position,
            radius * u.arcsec,
            edgecolor="cyan",
            lw=0.5,
            facecolor="none",
            transform=sky,
            label=label,
        )
    )
ax.scatter(49.9507, 41.5117, marker="+", s=60, color="cyan", transform=sky, label="NGC 1275")
(east, west), (south, north) = wcs.world_to_pixel(
    SkyCoord([50.005, 49.896], [41.479, 41.545], unit="deg")
)
ax.set(xlim=(east, west), ylim=(south, north), xlabel="Right ascension", ylabel="Declination")
ax.legend(loc="lower left")
plt.show()
```

/// html | div.result.nb-output

![](spatial_spectral_mixing_files/spatial_spectral_mixing_1.png)
///

The pointing C0 is centred on NGC 1275 and on the bubbles inflated by its jets. The cool
core is made of the four pixels around the nucleus. It is one arcminute wide, which is
less than the spread of the mirror. The quadrants are named after their direction on the
sky. Each sky region is the gas located over the pixels of its region. The gas outside the
array is therefore left out (see the limits below). The rings of Xtend go from 8 to 60″
around the nucleus. They cut the square of the cool core and the inner part of the
quadrants into annuli.

## The data

### Resolve

For each observation, each detector region has a spectrum, a response, and one ARF per sky
region: one for its own sky region, one for each of the four other regions, and one for
the nucleus. An ARF is the effective area for the photons of a sky region, multiplied by
the fraction of these photons that the mirror sends onto the detector region. These ARFs
were computed with `xaxmaarfgen`, the ray-tracing tool of XRISM. For the gas, the tool
used the image of each sky region by Chandra (2 to 7 keV, pixels of 1″). For the nucleus,
it used a point source.

The original files of Resolve have 60 000 channels and photon energy bins of 0.5 eV. The
files used here keep the channels between 1.9 and 12 keV, grouped with the optimal binning
of [Kaastra & Bleeker (2016)](https://arxiv.org/abs/1601.05309). They keep the photon
energies between 1.89 and 13 keV, in bins of 1 eV for the core of the response and in bins
of 16 eV for its electron-loss continuum (see below). In every group, these files predict
the counts of the full responses to better than a fifth of their Poisson noise.

As in the paper, we leave out the groups of the resonance line w of Fe XXV, between 6.567
and 6.620 keV. In the core of Perseus, resonant scattering weakens this line by a factor
of about 1.3 ([Hitomi Collaboration 2018](https://arxiv.org/abs/1710.04648)), and the
plasma model does not include this effect.

Each response file contains the two matrices of the response, like the response files of
XRISM. [`load_responses`](../references/forward.md#jaxspec.forward.response.load_responses)
reads one response per matrix. It can also read the original files. However, the core of
an original response alone, with 60 000 × 60 000 energies, would take 29 GB as a dense
matrix.

The following cell loads the matrices, the ARFs and the spectra of Resolve, and it lists
the ten spectra.

```python
import pandas as pd
from jaxspec.data import OGIP_ARF, OGIP_PHA
from jaxspec.forward import ARF, Observation, Response, load_responses

regions = ("cc", "ne", "nw", "se", "sw")
names = [f"{region}_{obs}" for obs in ("obs1", "obs2") for region in regions]


def matrices(name):
    # The two matrices of the response file: its core, and the electron-loss continuum.
    core, elc = load_responses(f"{folder}/perseus_{name}.rmf", name=name)
    return core.rmf, elc.rmf


def areas(name, grid):
    # The ARF of each sky region whose photons reach `name`, by sky region.
    found = {}
    for path in sorted(Path(arf_folder).glob(f"perseus_{name}_from_*.arf")):
        sky = path.stem.removeprefix(f"perseus_{name}_from_")
        found[sky] = ARF(grid, OGIP_ARF.from_file(path).specresp, name=f"{sky}_to_{name}")
    return found


def observation(name, response):
    # The spectrum of a detector region, without the groups of the w line.
    pha = OGIP_PHA.from_file(f"{folder}/perseus_{name}.pha")
    channels = response.rmf.channels
    w_line = (channels.e_max > 6.567) & (channels.e_min < 6.620)
    return Observation(
        pha.counts, channels, exposure=pha.exposure, quality=w_line, response=response, name=name
    )


rmfs = {name: matrices(name) for name in names}
arfs = {name: areas(name, rmfs[name][0].grid) for name in names}
skies = {name: name.partition("_")[0] for name in names}  # the sky region of each array
observations = {
    name: observation(name, Response(arfs[name][skies[name]], rmfs[name][0])) for name in names
}
pd.DataFrame(
    {
        name: {
            "counts": int(obs.grouped_counts.sum()),
            "exposure [ks]": round(obs.exposure_time / 1e3, 1),
            "groups": len(obs.groups),
            "sky regions seen": ", ".join(arfs[name]),
        }
        for name, obs in observations.items()
    }
).T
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
      <th>counts</th>
      <th>exposure [ks]</th>
      <th>groups</th>
      <th>sky regions seen</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>cc_obs1</th>
      <td>25750</td>
      <td>48.3</td>
      <td>2488</td>
      <td>agn, cc, ne, nw, se, sw</td>
    </tr>
    <tr>
      <th>ne_obs1</th>
      <td>18012</td>
      <td>48.3</td>
      <td>2363</td>
      <td>agn, cc, ne, nw, se, sw</td>
    </tr>
    <tr>
      <th>nw_obs1</th>
      <td>19312</td>
      <td>48.3</td>
      <td>2436</td>
      <td>agn, cc, ne, nw, se, sw</td>
    </tr>
    <tr>
      <th>se_obs1</th>
      <td>20443</td>
      <td>48.3</td>
      <td>2386</td>
      <td>agn, cc, ne, nw, se, sw</td>
    </tr>
    <tr>
      <th>sw_obs1</th>
      <td>18463</td>
      <td>48.3</td>
      <td>2446</td>
      <td>agn, cc, ne, nw, se, sw</td>
    </tr>
    <tr>
      <th>cc_obs2</th>
      <td>26890</td>
      <td>50.0</td>
      <td>2503</td>
      <td>agn, cc, ne, nw, se, sw</td>
    </tr>
    <tr>
      <th>ne_obs2</th>
      <td>19043</td>
      <td>50.0</td>
      <td>2372</td>
      <td>agn, cc, ne, nw, se, sw</td>
    </tr>
    <tr>
      <th>nw_obs2</th>
      <td>20026</td>
      <td>50.0</td>
      <td>2445</td>
      <td>agn, cc, ne, nw, se, sw</td>
    </tr>
    <tr>
      <th>se_obs2</th>
      <td>21385</td>
      <td>50.0</td>
      <td>2395</td>
      <td>agn, cc, ne, nw, se, sw</td>
    </tr>
    <tr>
      <th>sw_obs2</th>
      <td>18704</td>
      <td>50.0</td>
      <td>2450</td>
      <td>agn, cc, ne, nw, se, sw</td>
    </tr>
  </tbody>
</table>
</div>
</div>
///

### The extra-large response

The response of Resolve exists in several sizes. The large size (L) describes the line
spread function: a Gaussian core of about 4.5 eV, an exponential
tail on its low-energy side, and the escape peaks. An escape peak appears when a
fluorescence photon of the absorber leaves the absorber. The extra-large size (X) adds the
electron-loss continuum. This continuum is made of events that lose part of their energy
on their way. These events are recorded anywhere between the energy of their photon and
zero. The continuum is flat and faint, but it spreads over every lower channel. For this
reason, the XRISM tool stores it separately, in a second matrix of the response file, on
bins 32 times wider. The following figure shows the two matrices for photons of 6 keV, in
the cool core.

```python
core, elc = rmfs["cc_obs1"]
groups = core.channels
widths = groups.e_max - groups.e_min
fig, ax = plt.subplots(figsize=(8, 3.6))
for matrix, label in ((core, "core"), (elc, "electron-loss continuum")):
    column = np.searchsorted(matrix.grid.e_high, 6.0)
    share = matrix.redistribution[:, [column]].toarray().ravel()
    ax.stairs(share / widths, np.append(groups.e_min, groups.e_max[-1]), label=label)
ax.set(yscale="log", xlim=(1.9, 7), ylim=(1e-4, 500), xlabel="Channel energy [keV]")
ax.set(ylabel="Events per photon per keV")
ax.legend()
plt.show()
for matrix, label in ((core, "core"), (elc, "electron-loss continuum")):
    column = np.searchsorted(matrix.grid.e_high, 6.0)
    print(f"{label}: {matrix.redistribution[:, [column]].sum():.4f} events per photon in the band")
```

/// html | div.result.nb-output

![](spatial_spectral_mixing_files/spatial_spectral_mixing_2.png)

```text
core: 0.9675 events per photon in the band
electron-loss continuum: 0.0084 events per photon in the band
```
///

Through the core of the response, photons of 6 keV leave 96.8 % of their events in the
band. These events are in the peak of the response and in the escape peaks, where a
fluorescence photon of the absorber (mercury, tellurium) leaves the absorber with part of
the energy. The electron-loss continuum takes 0.8 % of the events, which are spread evenly
over every channel below 6 keV. Per keV, this continuum is a hundred thousand times
fainter than the peak. Its matrix therefore does not need fine bins, and bins 32 times
wider divide its size by 32. However, the photons between 3 and 10 keV are numerous, and
their continua add up in the soft channels. In these channels, the closed gate valve of
Resolve lets few photons through. As a result, the electron-loss continuum makes several
percent of the counts there (see below).

### The mixing

The following table gives the ARFs of each detector region at 6 keV, for the first
observation of C0. It has one row per sky region and one column per detector region.

```python
def at_6_kev(arf):
    return np.mean(arf.area[(arf.grid.e_low > 5.5) & (arf.grid.e_high < 6.5)])


seen = [f"{region}_obs1" for region in regions]
table = pd.DataFrame(
    {skies[name]: {sky: at_6_kev(arf) for sky, arf in arfs[name].items()} for name in seen}
)
table.loc[[*regions, "agn"]].round(1).fillna("")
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
      <th>cc</th>
      <th>ne</th>
      <th>nw</th>
      <th>se</th>
      <th>sw</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>cc</th>
      <td>79.6</td>
      <td>31.2</td>
      <td>20.5</td>
      <td>33.4</td>
      <td>16.8</td>
    </tr>
    <tr>
      <th>ne</th>
      <td>12.5</td>
      <td>90.6</td>
      <td>11.5</td>
      <td>15.0</td>
      <td>1.6</td>
    </tr>
    <tr>
      <th>nw</th>
      <td>18.1</td>
      <td>16.2</td>
      <td>95.2</td>
      <td>2.7</td>
      <td>13.1</td>
    </tr>
    <tr>
      <th>se</th>
      <td>14.1</td>
      <td>15.0</td>
      <td>1.5</td>
      <td>101.8</td>
      <td>8.0</td>
    </tr>
    <tr>
      <th>sw</th>
      <td>18.2</td>
      <td>3.2</td>
      <td>13.7</td>
      <td>16.0</td>
      <td>88.0</td>
    </tr>
    <tr>
      <th>agn</th>
      <td>95.6</td>
      <td>24.6</td>
      <td>16.0</td>
      <td>24.1</td>
      <td>12.8</td>
    </tr>
  </tbody>
</table>
</div>
</div>
///

The cool core keeps 80 cm² for the photons of its sky region, and it sends 102 cm² to the
quadrants. More than half of these photons therefore fall outside the cool core. The
nucleus is a point source at the centre of the cool core. The cool core keeps more of the
photons of the nucleus, with 96 cm², and 78 cm² go to the quadrants. Each quadrant keeps 88 to 102 cm²
for the photons of its own sky region. It sends 8 to 18 cm² to each of its neighbours,
including the cool core, and 1.5 to 3 cm² to the opposite quadrant.

### Xtend

In the first observation, Xtend read its whole field every 3.96 s. With this frame time,
the nucleus suffers from pile-up: several photons fall on the same pixels within a frame,
and they are counted as one event. In the second observation, 000155000 (45 ks), a pair of
the CCDs of Xtend read a window of one eighth of their rows every 0.46 s. This window
contains the nucleus and the whole disc of 60″ around it. In this mode, the pile-up stays
under 5 % at the centre. We use the spectra of eight rings around the nucleus, between 8
and 60″. They are extracted from the cleaned events of this second observation, between 2
and 10 keV. Inside 8″, the counts are 7 to 18 % below the counts predicted by the other
spectra, and this deficit is larger between 2 and 5 keV. The pile-up alone does not
explain it, so we leave the rings inside 8″ out.

The rings share one response. Each ring has one ARF per sky region and one ARF for the
nucleus. These ARFs were computed with `xaarfgen` from the same images as the ARFs of
Resolve. The pipeline has one trap here. Its list of flickering pixels flags the pixels
under the nucleus for the whole observation, whereas the cleaned events keep the events of
these pixels. `xaexpmap` is the tool that makes the exposure map of the ARFs. When it is
given this list, it sets the exposure to zero under the nucleus. The exposure map used
here was therefore made without this list.

The following cell loads the response, the ARFs and the spectra of the rings.

```python
from jaxspec.forward import load_response

xtd_rmf = load_response(f"{xtend}/xtd.rmf", name="xtd").rmf
xtd_names = [f"xtd_{ring}" for ring in rings]


def ring_areas(name):
    # The ARF of each sky region and of the nucleus in a ring, on the energies of the RMF.
    return {
        sky: ARF(
            xtd_rmf.grid,
            OGIP_ARF.from_file(f"{xtend}/{name}_{sky}.arf").specresp,
            name=f"{sky}_to_{name}",
        )  # fmt: skip
        for sky in (*regions, "agn")
    }


def ring(name, areas):
    # The spectrum of a ring, between 2 and 10 keV.
    pha = OGIP_PHA.from_file(f"{xtend}/{name}.pha")
    response = Response(areas["agn"], xtd_rmf)
    return Observation(
        pha.counts, xtd_rmf.channels, exposure=pha.exposure, band=(2.0, 10.0),
        response=response, name=name,
    )  # fmt: skip


xtd_arfs = {name: ring_areas(name) for name in xtd_names}
xtd_observations = {name: ring(name, xtd_arfs[name]) for name in xtd_names}
pd.DataFrame(
    {
        name: {
            "radii [arcsec]": "{} to {}".format(*rings[name.removeprefix("xtd_")]),
            "counts": int(obs.grouped_counts.sum()),
            "exposure [ks]": round(obs.exposure_time / 1e3, 1),
            "channels": len(obs.groups),
        }
        for name, obs in xtd_observations.items()
    }
).T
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
      <th>radii [arcsec]</th>
      <th>counts</th>
      <th>exposure [ks]</th>
      <th>channels</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>xtd_f08_12</th>
      <td>8 to 12</td>
      <td>6757</td>
      <td>45.2</td>
      <td>1332</td>
    </tr>
    <tr>
      <th>xtd_f12_16</th>
      <td>12 to 16</td>
      <td>7845</td>
      <td>45.2</td>
      <td>1332</td>
    </tr>
    <tr>
      <th>xtd_f16_20</th>
      <td>16 to 20</td>
      <td>8771</td>
      <td>45.2</td>
      <td>1332</td>
    </tr>
    <tr>
      <th>xtd_f20_25</th>
      <td>20 to 25</td>
      <td>11874</td>
      <td>45.2</td>
      <td>1332</td>
    </tr>
    <tr>
      <th>xtd_f25_30</th>
      <td>25 to 30</td>
      <td>13571</td>
      <td>45.2</td>
      <td>1332</td>
    </tr>
    <tr>
      <th>xtd_f30_37</th>
      <td>30 to 37</td>
      <td>20868</td>
      <td>45.2</td>
      <td>1332</td>
    </tr>
    <tr>
      <th>xtd_f37_45</th>
      <td>37 to 45</td>
      <td>26266</td>
      <td>45.2</td>
      <td>1332</td>
    </tr>
    <tr>
      <th>xtd_f45_60</th>
      <td>45 to 60</td>
      <td>54187</td>
      <td>45.2</td>
      <td>1332</td>
    </tr>
  </tbody>
</table>
</div>
</div>
///

The eight rings contain 150 000 counts in total, from 6 800 counts between 8 and 12″ to
54 000 counts between 45 and 60″. For comparison, the ten spectra of Resolve contain
208 000 counts. We fit each ring channel by channel, on 1332 channels of 6 eV, with a
Poisson likelihood.

## The model

The spectrum <i>S<sub>i</sub></i> of the detector region <i>i</i> is a sum over the sky
regions <i>J</i> (eq. 1 of the paper). Each sky region contributes its model
<i>M<sub>J</sub></i>, seen through the ARF <i>A<sub>J→i</sub></i> of the pair of regions
and through the response of the array. Here, this response is the sum of its core
<i>R<sub>i</sub></i> and of its electron-loss continuum <i>C<sub>i</sub></i>:

<p align="center"><i>S<sub>i</sub></i> = ∑<sub><i>J</i></sub> (<i>R<sub>i</sub></i> + <i>C<sub>i</sub></i>) <i>A<sub>J→i</sub></i> <i>M<sub>J</sub></i></p>

Each term of this sum is a path of the graph.

The rings of Xtend sum the same models <i>M<sub>J</sub></i>, through their own ARFs and
their own response.

### The sky

As in the paper, we describe the gas of each sky region with a plasma in collisional
equilibrium. This plasma has a velocity broadening and the abundances of all the elements
up to zinc (it is the `bvvapec` model of XSPEC). It is absorbed by the Galactic column
density, 1.36 × 10²¹ cm⁻² ([Willingale et al. 2013](https://arxiv.org/abs/1303.0843)), and
its abundances are relative to the proto-solar abundances of Lodders et al. (2009). In
each region, the temperature, the redshift, the velocity dispersion, the normalisation and
the iron abundance are free. The iron abundance is free between 0 and 2 times the
proto-solar value.

The other elements with lines in the band are Si, S, Ar, Ca, Cr, Mn and Ni. For these
elements, we follow the "tied ratios" of the paper (its Sect. 5.3). The ratio of each
element to iron is one free parameter, which is the same in all the regions. The abundance
of an element in a region is then this ratio multiplied by the iron abundance of the
region. This way, the error of a ratio comes from the ratio between the lines of the
element and the lines of iron, and it does not include the error of the continuum under
these lines. In the code, `Plasma` is an APEC model in which these elements are given by
their ratio to iron, and all the plasmas share the same ratios. The other metals follow
iron. They have no lines in the band, but the elements from C to Al produce a few percent
of the continuum. Hydrogen and helium have solar abundances. Lithium, beryllium and boron
also have solar abundances, and they emit nothing here.

The paper describes the gas of each region with a Gaussian distribution of temperatures,
which is 1 to 2 keV wide in the quadrants. Here, we give each quadrant a second, cooler
plasma instead. This cool plasma has the redshift and the abundances of the first plasma,
and its own normalisation. Its temperature and its velocity dispersion are shared by the
four quadrants. The cool core keeps a single plasma.

We describe the nucleus of NGC 1275 with a power law and the fluorescent line of neutral
iron at 6.4 keV, which is placed at the redshift of the galaxy. Both are under the same
absorption as the gas. The photon index is free between 1 and 3. The normalisations of the
power law and of the line are also free, as well as the width of the line.

```python
import numpyro.distributions as dist
from jaxspec.model import APEC, Gauss, Param, Powerlaw, Tbabs

nh = 0.136  # 10²² cm⁻²
z_bcg = 0.017284  # NGC 1275
grid = rmfs["cc_obs1"][0].grid
band = (grid.e_low[0], grid.e_high[-1])  # the photon energies of the responses of Resolve
ratios = ("Si", "S", "Ar", "Ca", "Cr", "Mn", "Ni")  # given by their ratio to iron
tied = ("C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "P", "Cl", "K", "Sc", "Ti", "V", "Co", "Cu",
        "Zn")  # fmt: skip


class Plasma(APEC):
    """APEC whose abundances of the elements in `ratios` are their ratios to iron."""

    def integrated_continuum(self, e_low, e_high, **values):
        values |= {x: values[x] * values["Fe"] for x in ratios}
        return super().integrated_continuum(e_low, e_high, **values)


# The ratios to iron, one per element, shared by all the plasmas
to_iron = {x: Param(1.0, prior=dist.Uniform(0, 3)) for x in ratios}
# The temperature and velocity dispersion of the cool plasma, shared by the four quadrants
cool_kT = Param(2.0, prior=dist.Uniform(1, 3))
cool_velocity = Param(300.0, prior=dist.Uniform(0, 1000))


def plasma(kT, redshift, velocity, norm, iron):
    solar = dict.fromkeys(("H", "He", "Li", "Be", "B"), 1.0)
    return Plasma(
        broadening=True,
        abundances="all",
        abundance_table="lgps",
        energy_band=band,
        z_max=0.03,
        kT=kT,
        redshift=redshift,
        velocity=velocity,
        norm=norm,
        Fe=iron,
        **dict.fromkeys(tied, iron),
        **to_iron,
        **solar,
    )


def gas(name):
    iron = Param(1.0, prior=dist.Uniform(0, 2))  # shared by the metals in `tied`
    redshift = Param(0.0175, prior=dist.Uniform(0.016, 0.019))  # shared by its two plasmas
    hot = plasma(dist.Uniform(2.5, 10), redshift, dist.Uniform(0, 500),
                 dist.LogUniform(1e-3, 1), iron)  # fmt: skip
    if name == "cc":
        return (Tbabs(nh=nh) * hot).named(name)
    cool = plasma(cool_kT, redshift, cool_velocity, dist.LogUniform(1e-4, 1), iron)
    return (Tbabs(nh=nh) * (hot + cool)).named(name)


continuum = Powerlaw(alpha=dist.Uniform(1, 3), norm=dist.LogUniform(1e-4, 1))
fluorescence = Gauss(
    El=6.4, sigma=dist.Uniform(1e-3, 0.05), redshift=z_bcg, norm=dist.LogUniform(1e-6, 1e-2)
)
nucleus = (Tbabs(nh=nh) * (continuum + fluorescence)).named("agn")
sky_models = {sky: gas(sky) for sky in regions} | {"agn": nucleus}
```

### The non-X-ray background

Charged particles that hit the detector add a background that does not go through the
mirror. Each spectrum therefore receives this background through its response, without
ARF. The XRISM team describes it with a power law and Lorentzian lines, which are the
fluorescence of the materials around the detector
([Resolve NXB spectral model, version 3](https://heasarc.gsfc.nasa.gov/docs/xrism/analysis/nxb/resolve_nxb_spectral_model.html)).
This model is given for 34 pixels, which is the array without its calibration pixel and
without pixel 27. As in the [high-resolution example](high_resolution.md), the model has
three free parameters:

- a level of the continuum and of all the lines except the manganese lines;
- a level of the manganese lines, which come from the decaying Fe-55 calibration source;
- the photon index, within the ±1σ range of the model.

`ResolveNXB` gathers this model in one component. Its lines are integrated exactly over
each energy bin (the integral is an arctangent).

We scale the model to the number of pixels of each region: 4 for the cool core, 7 for NE
and SW, which lose the calibration pixel and pixel 27, and 8 for NW and SE. The three
parameters are shared by all the spectra. Indeed, the NXB makes less than one percent of
the counts, which is too little to measure it region by region.

```python
import jax.numpy as jnp
from jaxspec.graph import DiagonalNode, param
from jaxspec.model import AdditiveComponent

# (energy [keV], FWHM [keV], norm [counts/s]) of the lines of the NXB model v3, for 34 pixels.
# In each group, the norms of the lines after the first one are given relative to it.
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
    # The lines of `groups`, with absolute norms.
    rows = []
    for (energy, width, norm), *others in groups:
        rows += [(energy, width, norm)] + [(e, w, norm * ratio) for e, w, ratio in others]
    return np.array(rows)


class ResolveNXB(AdditiveComponent):
    """The NXB model v3 of Resolve, in counts/s/keV for 34 pixels: a power law of index
    ``alpha`` and Lorentzian lines. ``level`` scales the power law and the lines but those of
    manganese, ``mn_level`` the lines of manganese."""

    alpha: Param = param(0.163)
    level: Param = param(1.0)
    mn_level: Param = param(1.0)
    _lines: np.ndarray = None
    _mn_lines: np.ndarray = None

    def __init__(self, *, alpha=None, level=None, mn_level=None, name=None):
        self._lines, self._mn_lines = table(nxb_lines.values()), table([mn_lines])
        self.alpha, self.level, self.mn_level, self.name = alpha, level, mn_level, name

    def cumulative_continuum(self, energy, *, alpha, level, mn_level):
        def lines(table):
            e_l, fwhm, norm = table.T
            x = 2 * (energy[..., None] - e_l) / fwhm
            return jnp.sum(norm * jnp.arctan(x), axis=-1) / jnp.pi

        power_law = 7.0489e-4 * energy ** (1 - alpha) / (1 - alpha)
        return level * (power_law + lines(self._lines)) + mn_level * lines(self._mn_lines)


nxb = ResolveNXB(
    alpha=dist.Uniform(0.154882, 0.171201), level=dist.Uniform(0, 2), mn_level=dist.Uniform(0, 2)
).named("nxb")
pixels = {"cc": 4, "ne": 7, "nw": 8, "se": 8, "sw": 7}


def nxb_share(name):
    # The NXB of 34 pixels scaled to those of a region: a fixed factor on its paths.
    return DiagonalNode(f"{name}_pixels", pixels[skies[name]] / 34)
```

### The calibration of Xtend

The effective areas of the two instruments are calibrated separately. To account for this,
the rings see the sky through two effects. The first effect is an `AreaFactor`, which
multiplies their effective area by a free factor. The second effect is an `AreaTilt`,
which multiplies their effective area by (E / 1 keV)<sup>slope</sup>, with a free slope.
Both effects are shared by the eight rings. This way, they cannot mimic a share of the
nucleus that changes from ring to ring. This change from ring to ring is the signal that
separates the nucleus from the gas. Finally, the non-X-ray background of Xtend makes less
than 0.1 % of the counts of these rings below 10 keV, so we leave it out.

```python
from jaxspec.forward import AreaFactor, AreaTilt

xtd_area = AreaFactor("xtd_area", dist.Uniform(0.3, 1.5))
xtd_tilt = AreaTilt("xtd_tilt", dist.Uniform(-0.5, 0.5))
```

### The graph

Each source reaches each spectrum of Resolve through two paths. The first path goes
through the core of the response, and the second path goes through its electron-loss
continuum. The second path gets a label of its own with `label=`. The matrix of the
continuum reads bins of 16 eV, while the ARF is on bins of 1 eV. `resolve` therefore
places a reprojection between the ARF and this matrix. The NXB has no ARF, so it reaches
each of the two matrices as it is. Finally, each source reaches the rings of Xtend through
the calibration of Xtend, its ARF and the response of the rings.

The following cell builds the model of the eighteen spectra. It then draws the graph of a
smaller model, which only has the spectrum of NW in the first observation and one ring.

```python
from jaxspec.forward import Model


def add(model, obs, source, *nodes, area=None):
    # `source` into a spectrum of Resolve, through the core and the electron-loss continuum.
    core, elc = rmfs[obs.name]
    model.add(obs, source, *nodes, instrument=(area, core))
    model.add(obs, source, *nodes, instrument=(area, elc), label=f"{obs.name}/{source.name}/elc")


def build(names, xtd_names=()):
    model = Model()
    for name in names:
        obs = observations[name]
        for sky, area in arfs[name].items():
            add(model, obs, sky_models[sky], area=area)
        add(model, obs, nxb, nxb_share(name))
    for name in xtd_names:
        for sky, area in xtd_arfs[name].items():
            instrument = (xtd_tilt, xtd_area, area, xtd_rmf)
            model.add(xtd_observations[name], sky_models[sky], instrument=instrument)
    return model


model = build(names, xtd_names)
build(["nw_obs1"], ["xtd_f08_12"])  # the spectrum of NW in the first observation, one ring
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
    subgraph frame6 ["nxb"]
        n28("resolvenxb_1<br/><small>on 11117 bins, 694 bins</small>")
    end
    style frame6 fill:#3b82f61f,stroke:#c3d6ee
    subgraph frame5 ["sw"]
        n24("plasma_1<br/><small>on 11117 bins, 6400 bins</small>")
        n25("tbabs_1<br/><small>&nbsp;</small>")
        n27("plasma_2<br/><small>on 11117 bins, 6400 bins</small>")
    end
    style frame5 fill:#3b82f61f,stroke:#c3d6ee
    subgraph frame4 ["se"]
        n20("plasma_1<br/><small>on 11117 bins, 6400 bins</small>")
        n21("tbabs_1<br/><small>&nbsp;</small>")
        n23("plasma_2<br/><small>on 11117 bins, 6400 bins</small>")
    end
    style frame4 fill:#3b82f61f,stroke:#c3d6ee
    subgraph frame3 ["nw"]
        n16("plasma_1<br/><small>on 11117 bins, 6400 bins</small>")
        n17("tbabs_1<br/><small>&nbsp;</small>")
        n19("plasma_2<br/><small>on 11117 bins, 6400 bins</small>")
    end
    style frame3 fill:#3b82f61f,stroke:#c3d6ee
    subgraph frame2 ["ne"]
        n12("plasma_1<br/><small>on 11117 bins, 6400 bins</small>")
        n13("tbabs_1<br/><small>&nbsp;</small>")
        n15("plasma_2<br/><small>on 11117 bins, 6400 bins</small>")
    end
    style frame2 fill:#3b82f61f,stroke:#c3d6ee
    subgraph frame1 ["cc"]
        n9("plasma_1<br/><small>on 11117 bins, 6400 bins</small>")
        n10("tbabs_1<br/><small>&nbsp;</small>")
    end
    style frame1 fill:#3b82f61f,stroke:#c3d6ee
    subgraph frame0 ["agn"]
        n0("powerlaw_1<br/><small>on 11117 bins, 6400 bins</small>")
        n1("tbabs_1<br/><small>&nbsp;</small>")
        n7("gauss_1<br/><small>on 11117 bins, 6400 bins</small>")
    end
    style frame0 fill:#3b82f61f,stroke:#c3d6ee
    n2("agn_to_nw_obs1<br/><small>11117 bins</small>")
    n3("nw_obs1_rmf_0<br/><small>11117 bins → 2453 channels</small>")
    n4("nw_obs1_exposure<br/><small>&nbsp;</small>")
    n5("nw_obs1_grouping<br/><small>2453 channels → 2436 groups</small>")
    n6("nw_obs1<br/><small>2436 groups</small>")
    n8("nw_obs1_rmf_1<br/><small>694 bins → 2453 channels</small>")
    n11("cc_to_nw_obs1<br/><small>11117 bins</small>")
    n14("ne_to_nw_obs1<br/><small>11117 bins</small>")
    n18("nw_to_nw_obs1<br/><small>11117 bins</small>")
    n22("se_to_nw_obs1<br/><small>11117 bins</small>")
    n26("sw_to_nw_obs1<br/><small>11117 bins</small>")
    n29("nw_obs1_pixels<br/><small>&nbsp;</small>")
    n30("xtd_tilt<br/><small>&nbsp;</small>")
    n31("xtd_area<br/><small>&nbsp;</small>")
    n32("cc_to_xtd_f08_12<br/><small>6400 bins</small>")
    n33("xtd_rmf<br/><small>6400 bins → 4096 channels</small>")
    n34("xtd_f08_12_exposure<br/><small>&nbsp;</small>")
    n35("xtd_f08_12_grouping<br/><small>4096 channels → 1332 groups</small>")
    n36("xtd_f08_12<br/><small>1332 groups</small>")
    n37("ne_to_xtd_f08_12<br/><small>6400 bins</small>")
    n38("nw_to_xtd_f08_12<br/><small>6400 bins</small>")
    n39("se_to_xtd_f08_12<br/><small>6400 bins</small>")
    n40("sw_to_xtd_f08_12<br/><small>6400 bins</small>")
    n41("agn_to_xtd_f08_12<br/><small>6400 bins</small>")
    n0 --- n1
    n1 --- n2
    n2 --- n3
    n3 --- n4
    n3 --- n4
    n3 --- n4
    n3 --- n4
    n3 --- n4
    n3 --- n4
    n4 --- n5
    n4 --- n5
    n4 --- n5
    n4 --- n5
    n4 --- n5
    n4 --- n5
    n4 --- n5
    n5 --- n6
    n5 --- n6
    n5 --- n6
    n5 --- n6
    n5 --- n6
    n5 --- n6
    n5 --- n6
    n2 ---|"reprojected"| n8
    n8 --- n4
    n8 --- n4
    n8 --- n4
    n8 --- n4
    n8 --- n4
    n8 --- n4
    n1 --- n30
    n30 --- n31
    n30 --- n31
    n30 --- n31
    n30 --- n31
    n30 --- n31
    n30 --- n31
    n31 --- n41
    n41 --- n33
    n33 --- n34
    n33 --- n34
    n33 --- n34
    n33 --- n34
    n33 --- n34
    n33 --- n34
    n34 --- n35
    n34 --- n35
    n34 --- n35
    n34 --- n35
    n34 --- n35
    n34 --- n35
    n35 --- n36
    n35 --- n36
    n35 --- n36
    n35 --- n36
    n35 --- n36
    n35 --- n36
    n7 --- n1
    n9 --- n10
    n10 --- n11
    n11 --- n3
    n12 --- n13
    n13 --- n14
    n14 --- n3
    n15 --- n13
    n16 --- n17
    n17 --- n18
    n18 --- n3
    n19 --- n17
    n20 --- n21
    n21 --- n22
    n22 --- n3
    n23 --- n21
    n24 --- n25
    n25 --- n26
    n26 --- n3
    n27 --- n25
    n28 --- n3
    n3 --- n29
    n29 --- n4
    n11 ---|"reprojected"| n8
    n14 ---|"reprojected"| n8
    n18 ---|"reprojected"| n8
    n22 ---|"reprojected"| n8
    n26 ---|"reprojected"| n8
    n28 --- n8
    n8 --- n29
    n10 --- n30
    n31 --- n32
    n32 --- n33
    n13 --- n30
    n31 --- n37
    n37 --- n33
    n17 --- n30
    n31 --- n38
    n38 --- n33
    n21 --- n30
    n31 --- n39
    n39 --- n33
    n25 --- n30
    n31 --- n40
    n40 --- n33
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
    first ~~~ n15
    first ~~~ n15
    first ~~~ n16
    first ~~~ n16
    first ~~~ n19
    first ~~~ n19
    first ~~~ n20
    first ~~~ n20
    first ~~~ n23
    first ~~~ n23
    first ~~~ n24
    first ~~~ n24
    first ~~~ n27
    first ~~~ n27
    first ~~~ n28
    first ~~~ n28
    first ~~~ n28
    n6 ~~~ last
    n6 ~~~ last
    n6 ~~~ last
    n6 ~~~ last
    n6 ~~~ last
    n6 ~~~ last
    n6 ~~~ last
    n6 ~~~ last
    n36 ~~~ last
    n36 ~~~ last
    n36 ~~~ last
    n36 ~~~ last
    n36 ~~~ last
    n36 ~~~ last
    n36 ~~~ last
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#1f77b4,stroke-width:2px
    linkStyle 3 stroke:#1f77b4,stroke-width:2px
    linkStyle 4 stroke:#ff7f0e,stroke-width:2px
    linkStyle 5 stroke:#2ca02c,stroke-width:2px
    linkStyle 6 stroke:#d62728,stroke-width:2px
    linkStyle 7 stroke:#9467bd,stroke-width:2px
    linkStyle 8 stroke:#8c564b,stroke-width:2px
    linkStyle 9 stroke:#1f77b4,stroke-width:2px
    linkStyle 10 stroke:#ff7f0e,stroke-width:2px
    linkStyle 11 stroke:#2ca02c,stroke-width:2px
    linkStyle 12 stroke:#d62728,stroke-width:2px
    linkStyle 13 stroke:#9467bd,stroke-width:2px
    linkStyle 14 stroke:#8c564b,stroke-width:2px
    linkStyle 15 stroke:#e377c2,stroke-width:2px
    linkStyle 16 stroke:#1f77b4,stroke-width:2px
    linkStyle 17 stroke:#ff7f0e,stroke-width:2px
    linkStyle 18 stroke:#2ca02c,stroke-width:2px
    linkStyle 19 stroke:#d62728,stroke-width:2px
    linkStyle 20 stroke:#9467bd,stroke-width:2px
    linkStyle 21 stroke:#8c564b,stroke-width:2px
    linkStyle 22 stroke:#e377c2,stroke-width:2px
    linkStyle 23 stroke:#1f77b4,stroke-width:2px
    linkStyle 24 stroke:#1f77b4,stroke-width:2px
    linkStyle 25 stroke:#ff7f0e,stroke-width:2px
    linkStyle 26 stroke:#2ca02c,stroke-width:2px
    linkStyle 27 stroke:#d62728,stroke-width:2px
    linkStyle 28 stroke:#9467bd,stroke-width:2px
    linkStyle 29 stroke:#8c564b,stroke-width:2px
    linkStyle 30 stroke:#1f77b4,stroke-width:2px
    linkStyle 31 stroke:#1f77b4,stroke-width:2px
    linkStyle 32 stroke:#ff7f0e,stroke-width:2px
    linkStyle 33 stroke:#2ca02c,stroke-width:2px
    linkStyle 34 stroke:#d62728,stroke-width:2px
    linkStyle 35 stroke:#9467bd,stroke-width:2px
    linkStyle 36 stroke:#8c564b,stroke-width:2px
    linkStyle 37 stroke:#1f77b4,stroke-width:2px
    linkStyle 38 stroke:#1f77b4,stroke-width:2px
    linkStyle 39 stroke:#1f77b4,stroke-width:2px
    linkStyle 40 stroke:#ff7f0e,stroke-width:2px
    linkStyle 41 stroke:#2ca02c,stroke-width:2px
    linkStyle 42 stroke:#d62728,stroke-width:2px
    linkStyle 43 stroke:#9467bd,stroke-width:2px
    linkStyle 44 stroke:#8c564b,stroke-width:2px
    linkStyle 45 stroke:#1f77b4,stroke-width:2px
    linkStyle 46 stroke:#ff7f0e,stroke-width:2px
    linkStyle 47 stroke:#2ca02c,stroke-width:2px
    linkStyle 48 stroke:#d62728,stroke-width:2px
    linkStyle 49 stroke:#9467bd,stroke-width:2px
    linkStyle 50 stroke:#8c564b,stroke-width:2px
    linkStyle 51 stroke:#1f77b4,stroke-width:2px
    linkStyle 52 stroke:#ff7f0e,stroke-width:2px
    linkStyle 53 stroke:#2ca02c,stroke-width:2px
    linkStyle 54 stroke:#d62728,stroke-width:2px
    linkStyle 55 stroke:#9467bd,stroke-width:2px
    linkStyle 56 stroke:#8c564b,stroke-width:2px
    linkStyle 57 stroke:#1f77b4,stroke-width:2px
    linkStyle 58 stroke:#ff7f0e,stroke-width:2px
    linkStyle 59 stroke:#ff7f0e,stroke-width:2px
    linkStyle 60 stroke:#ff7f0e,stroke-width:2px
    linkStyle 61 stroke:#2ca02c,stroke-width:2px
    linkStyle 62 stroke:#2ca02c,stroke-width:2px
    linkStyle 63 stroke:#2ca02c,stroke-width:2px
    linkStyle 64 stroke:#2ca02c,stroke-width:2px
    linkStyle 65 stroke:#d62728,stroke-width:2px
    linkStyle 66 stroke:#d62728,stroke-width:2px
    linkStyle 67 stroke:#d62728,stroke-width:2px
    linkStyle 68 stroke:#d62728,stroke-width:2px
    linkStyle 69 stroke:#9467bd,stroke-width:2px
    linkStyle 70 stroke:#9467bd,stroke-width:2px
    linkStyle 71 stroke:#9467bd,stroke-width:2px
    linkStyle 72 stroke:#9467bd,stroke-width:2px
    linkStyle 73 stroke:#8c564b,stroke-width:2px
    linkStyle 74 stroke:#8c564b,stroke-width:2px
    linkStyle 75 stroke:#8c564b,stroke-width:2px
    linkStyle 76 stroke:#8c564b,stroke-width:2px
    linkStyle 77 stroke:#e377c2,stroke-width:2px
    linkStyle 78 stroke:#e377c2,stroke-width:2px
    linkStyle 79 stroke:#e377c2,stroke-width:2px
    linkStyle 80 stroke:#ff7f0e,stroke-width:2px
    linkStyle 81 stroke:#2ca02c,stroke-width:2px
    linkStyle 82 stroke:#d62728,stroke-width:2px
    linkStyle 83 stroke:#9467bd,stroke-width:2px
    linkStyle 84 stroke:#8c564b,stroke-width:2px
    linkStyle 85 stroke:#e377c2,stroke-width:2px
    linkStyle 86 stroke:#e377c2,stroke-width:2px
    linkStyle 87 stroke:#ff7f0e,stroke-width:2px
    linkStyle 88 stroke:#ff7f0e,stroke-width:2px
    linkStyle 89 stroke:#ff7f0e,stroke-width:2px
    linkStyle 90 stroke:#2ca02c,stroke-width:2px
    linkStyle 91 stroke:#2ca02c,stroke-width:2px
    linkStyle 92 stroke:#2ca02c,stroke-width:2px
    linkStyle 93 stroke:#d62728,stroke-width:2px
    linkStyle 94 stroke:#d62728,stroke-width:2px
    linkStyle 95 stroke:#d62728,stroke-width:2px
    linkStyle 96 stroke:#9467bd,stroke-width:2px
    linkStyle 97 stroke:#9467bd,stroke-width:2px
    linkStyle 98 stroke:#9467bd,stroke-width:2px
    linkStyle 99 stroke:#8c564b,stroke-width:2px
    linkStyle 100 stroke:#8c564b,stroke-width:2px
    linkStyle 101 stroke:#8c564b,stroke-width:2px
    linkStyle 102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127,128,129,130,131,132,133,134,135,136,137,138,139,140,141 display:none
    classDef scaffold display:none
    class first,last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n6,n36 output
```
///

In this graph, each sky region reaches the spectrum of NW twice: through the core
(`nw_obs1_rmf_0`) and through the continuum (`nw_obs1_rmf_1`). The links from the ARFs to
the continuum are marked "reprojected". Each sky region also reaches the ring, through the
calibration of Xtend, its ARF and `xtd_rmf`. Each plasma is therefore computed on two
grids: the 11 117 bins of 1 eV of Resolve, and the 6400 bins of Xtend. When the model is
evaluated, the fixed steps after the ARFs are merged into matrix products. Each spectrum
of Resolve needs two products: one for the core, which reads the bins of 1 eV, and one for
the continuum, which reads 694 bins of 16 eV. Each ring needs one product. The
reprojection is kept apart from the product of the continuum. Otherwise, this product
would read the 11 117 bins too. The contributions of all the sky regions are summed before
each product. A step of the fit then costs about 55 ms for the eighteen spectra.

A parameter shared by several arguments is named after the first of these arguments. For
instance, `cc.plasma_1.C` is the iron abundance of the cool core, which is shared with the
other metals. The ratios are shared by all the plasmas, so they are named after the first
plasma: `cc.plasma_1.Si` is the Si/Fe ratio. In the same way, the temperature and the
velocity dispersion of the cool plasma are shared by the quadrants. They are named after
the cool plasma of NE: `ne.plasma_2.kT` and `ne.plasma_2.velocity`.

## Fitting

Variational inference does not sample the posterior. Instead, it fits an approximation of
the posterior. Here, this approximation is a multivariate normal distribution of the
parameters, once they are mapped onto an unbounded space. Its mean and its covariance are
chosen to maximise the evidence lower bound (ELBO). We use the Adam optimiser. It takes
steps of 10⁻², then steps of 10⁻³ and 10⁻⁴ over the last 3000 steps, which lets the
solution settle. The redshifts are measured to a few 10⁻⁵. However, the fit has many local
optima, in which a line of the model falls on another line of the data. To avoid them, we
start from the median of the priors, which puts the redshifts near the right value.

```python
import optax
from numpyro.infer import init_to_median
from numpyro.infer.autoguide import AutoMultivariateNormal
from jaxspec.fit import VIFitter

# Steps of 1e-2, then of 1e-3 from step 5000 and 1e-4 from step 7000
step_size = optax.piecewise_constant_schedule(1e-2, {5000: 0.1, 7000: 0.1})


def fit(model, plot=False):
    fitter = VIFitter(model)
    guide = AutoMultivariateNormal(fitter.numpyro_model, init_loc_fn=init_to_median)
    optimizer = numpyro.optim.Adam(step_size)
    return fitter.fit(num_steps=8000, optimizer=optimizer, guide=guide, plot_diagnostics=plot)


result = fit(model, plot=True)
loss = plt.gca().lines[0].get_ydata()
plt.yscale("linear")
plt.ylim(loss.min() - 50, loss.min() + 1000)  # the end of the descent
plt.show()
```

/// html | div.result.nb-output

![](spatial_spectral_mixing_files/spatial_spectral_mixing_3.png)
///

The loss reaches its floor after about 2000 steps. It settles after 5000 steps, when the
step size is reduced. The 8000 steps take about seven minutes on a laptop, which is 55 ms
per step. A fit with fewer steps would stop before the end. Indeed, the continua of the
gas, of the nucleus and of the NXB can be exchanged for one another along narrow valleys,
and the optimiser follows these valleys slowly. A fit that is stopped too early gives
other temperatures and abundances, without any warning. If the loss still decreases, the
fit is not finished.

## Results

In the following tables, we give the mean and the standard deviation of the posterior of
each value. We compare them with the values of the paper when the paper gives them.

### The nucleus and the cool core

```python
posterior = result.inference_data.posterior
result.flux(2.0, 10.0, model="agn", register=True)


def mean_std(samples):
    samples = np.ravel(samples)
    return f"{samples.mean():.3g} ± {samples.std():.2g}"


# (posterior samples, value of XRISM Collaboration 2026)
nucleus_and_core = {
    "photon index": (posterior["agn.powerlaw_1.alpha"], "1.9 (its bound)"),
    "F(2-10 keV) [10⁻¹² erg/cm²/s]": (1e12 * posterior["derived.agn.energy_flux_2_10"],
                                      "41.1 ± 1.3"),
    "line flux [10⁻⁵ ph/cm²/s]": (1e5 * posterior["agn.gauss_1.norm"], ""),
    "line width [eV]": (1e3 * posterior["agn.gauss_1.sigma"], ""),
    "kT (CC) [keV]": (posterior["cc.plasma_1.kT"], "3.89 ± 0.13"),
    "Fe (CC)": (posterior["cc.plasma_1.C"], "1.16 ± 0.19"),
    "norm (CC) [10⁻²]": (100 * posterior["cc.plasma_1.norm"], "1.80 ± 0.24"),
    "area factor of Xtend": (posterior["xtd_area.factor"], ""),
    "slope of its area": (posterior["xtd_tilt.slope"], ""),
}  # fmt: skip
pd.DataFrame(
    {
        "here": {row: mean_std(samples) for row, (samples, _) in nucleus_and_core.items()},
        "paper": {row: paper for row, (_, paper) in nucleus_and_core.items()},
    }
)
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
      <th>here</th>
      <th>paper</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>photon index</th>
      <td>1.75 ± 0.015</td>
      <td>1.9 (its bound)</td>
    </tr>
    <tr>
      <th>F(2-10 keV) [10⁻¹² erg/cm²/s]</th>
      <td>36.4 ± 0.73</td>
      <td>41.1 ± 1.3</td>
    </tr>
    <tr>
      <th>line flux [10⁻⁵ ph/cm²/s]</th>
      <td>1.27 ± 0.27</td>
      <td></td>
    </tr>
    <tr>
      <th>line width [eV]</th>
      <td>26.5 ± 6.3</td>
      <td></td>
    </tr>
    <tr>
      <th>kT (CC) [keV]</th>
      <td>3.05 ± 0.1</td>
      <td>3.89 ± 0.13</td>
    </tr>
    <tr>
      <th>Fe (CC)</th>
      <td>0.692 ± 0.058</td>
      <td>1.16 ± 0.19</td>
    </tr>
    <tr>
      <th>norm (CC) [10⁻²]</th>
      <td>3.32 ± 0.12</td>
      <td>1.80 ± 0.24</td>
    </tr>
    <tr>
      <th>area factor of Xtend</th>
      <td>0.854 ± 0.0054</td>
      <td></td>
    </tr>
    <tr>
      <th>slope of its area</th>
      <td>0.07 ± 0.0045</td>
      <td></td>
    </tr>
  </tbody>
</table>
</div>
</div>
///

The photon index of the nucleus is 1.75 ± 0.02, which is well inside its prior. The iron
abundance of the cool core is 0.69 ± 0.06 times proto-solar, as in the quadrants (0.68 to
0.77, see below). In the paper, the photon index is at its bound of 1.9, and the iron
abundance of the cool core is 1.16 ± 0.19. The paper also finds a temperature of 3.89 keV
for the cool core, whereas we find 3.05 ± 0.10 keV here. The nucleus is fainter than in
the paper: its flux between 2 and 10 keV is 36.4 ± 0.7 against
41.1 ± 1.3 × 10⁻¹² erg/cm²/s. In contrast, the gas of the cool core is brighter. The
continuum that the nucleus loses goes to the gas of the cool core. Finally, the
fluorescent line of the nucleus is 26 ± 6 eV wide.

The effective area of Xtend is 10 % below the effective area of Resolve at 2 keV, and
equal to it at 10 keV (see the limits below).

### Who sends what

We now compute where the counts of each spectrum come from, with the model evaluated at
the median of the posterior. The following table gives the share of each source, in
percent. Its last column is the ratio between the counts of the nucleus and the counts of
the gas of the cool core. The figure after the table shows this ratio against the distance
from the nucleus.

```python
values = {name: posterior[name].median(("chain", "draw")).values for name in model.parameter_names}
counts = {}
for name, contributions in model.forward(values, components=True).items():
    by_source = {}
    for label, expected in contributions.items():
        source = label.split("/")[1]  # <obs>/<model>/<branch>
        by_source[source] = by_source.get(source, 0.0) + float(np.sum(expected))
    counts[name] = by_source
parts = pd.DataFrame(counts).T[[*regions, "agn", "nxb"]]  # NaN where a source sends nothing
table = (100 * parts.div(parts.sum(axis=1), axis=0)).round(1)
table.columns = [source.upper() for source in table.columns]
table["AGN / CC"] = (parts["agn"] / parts["cc"]).round(2)
table.fillna("")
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
      <th>CC</th>
      <th>NE</th>
      <th>NW</th>
      <th>SE</th>
      <th>SW</th>
      <th>AGN</th>
      <th>NXB</th>
      <th>AGN / CC</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>cc_obs1</th>
      <td>21.3</td>
      <td>4.4</td>
      <td>8.8</td>
      <td>5.6</td>
      <td>9.7</td>
      <td>50.0</td>
      <td>0.1</td>
      <td>2.34</td>
    </tr>
    <tr>
      <th>ne_obs1</th>
      <td>12.1</td>
      <td>46.1</td>
      <td>11.5</td>
      <td>8.8</td>
      <td>2.5</td>
      <td>18.6</td>
      <td>0.3</td>
      <td>1.53</td>
    </tr>
    <tr>
      <th>nw_obs1</th>
      <td>7.7</td>
      <td>5.4</td>
      <td>64.2</td>
      <td>0.8</td>
      <td>10.1</td>
      <td>11.4</td>
      <td>0.4</td>
      <td>1.48</td>
    </tr>
    <tr>
      <th>se_obs1</th>
      <td>11.6</td>
      <td>6.7</td>
      <td>1.6</td>
      <td>52.8</td>
      <td>10.9</td>
      <td>16.0</td>
      <td>0.3</td>
      <td>1.37</td>
    </tr>
    <tr>
      <th>sw_obs1</th>
      <td>6.5</td>
      <td>0.8</td>
      <td>9.3</td>
      <td>4.7</td>
      <td>68.7</td>
      <td>9.6</td>
      <td>0.3</td>
      <td>1.48</td>
    </tr>
    <tr>
      <th>cc_obs2</th>
      <td>21.3</td>
      <td>4.4</td>
      <td>8.8</td>
      <td>5.6</td>
      <td>9.7</td>
      <td>50.0</td>
      <td>0.1</td>
      <td>2.34</td>
    </tr>
    <tr>
      <th>ne_obs2</th>
      <td>12.1</td>
      <td>46.2</td>
      <td>11.5</td>
      <td>8.8</td>
      <td>2.5</td>
      <td>18.5</td>
      <td>0.3</td>
      <td>1.53</td>
    </tr>
    <tr>
      <th>nw_obs2</th>
      <td>7.7</td>
      <td>5.4</td>
      <td>64.2</td>
      <td>0.8</td>
      <td>10.1</td>
      <td>11.3</td>
      <td>0.4</td>
      <td>1.48</td>
    </tr>
    <tr>
      <th>se_obs2</th>
      <td>11.6</td>
      <td>6.7</td>
      <td>1.6</td>
      <td>52.8</td>
      <td>10.9</td>
      <td>16.0</td>
      <td>0.3</td>
      <td>1.37</td>
    </tr>
    <tr>
      <th>sw_obs2</th>
      <td>6.5</td>
      <td>0.8</td>
      <td>9.3</td>
      <td>4.7</td>
      <td>68.7</td>
      <td>9.6</td>
      <td>0.3</td>
      <td>1.48</td>
    </tr>
    <tr>
      <th>xtd_f08_12</th>
      <td>20.9</td>
      <td>3.6</td>
      <td>5.5</td>
      <td>4.7</td>
      <td>6.4</td>
      <td>58.9</td>
      <td></td>
      <td>2.82</td>
    </tr>
    <tr>
      <th>xtd_f12_16</th>
      <td>25.0</td>
      <td>4.6</td>
      <td>6.6</td>
      <td>5.9</td>
      <td>7.5</td>
      <td>50.4</td>
      <td></td>
      <td>2.02</td>
    </tr>
    <tr>
      <th>xtd_f16_20</th>
      <td>27.4</td>
      <td>5.6</td>
      <td>8.1</td>
      <td>7.0</td>
      <td>9.0</td>
      <td>42.8</td>
      <td></td>
      <td>1.56</td>
    </tr>
    <tr>
      <th>xtd_f20_25</th>
      <td>28.4</td>
      <td>6.6</td>
      <td>9.3</td>
      <td>8.3</td>
      <td>10.4</td>
      <td>37.0</td>
      <td></td>
      <td>1.30</td>
    </tr>
    <tr>
      <th>xtd_f25_30</th>
      <td>27.2</td>
      <td>8.0</td>
      <td>11.2</td>
      <td>10.0</td>
      <td>12.1</td>
      <td>31.5</td>
      <td></td>
      <td>1.16</td>
    </tr>
    <tr>
      <th>xtd_f30_37</th>
      <td>23.8</td>
      <td>10.0</td>
      <td>13.3</td>
      <td>12.2</td>
      <td>14.4</td>
      <td>26.3</td>
      <td></td>
      <td>1.10</td>
    </tr>
    <tr>
      <th>xtd_f37_45</th>
      <td>18.5</td>
      <td>11.9</td>
      <td>16.1</td>
      <td>14.7</td>
      <td>17.6</td>
      <td>21.3</td>
      <td></td>
      <td>1.15</td>
    </tr>
    <tr>
      <th>xtd_f45_60</th>
      <td>12.9</td>
      <td>13.8</td>
      <td>18.7</td>
      <td>16.9</td>
      <td>21.4</td>
      <td>16.3</td>
      <td></td>
      <td>1.26</td>
    </tr>
  </tbody>
</table>
</div>
</div>
///

```python
ratio = parts["agn"] / parts["cc"]
radii = np.array([rings[name.removeprefix("xtd_")] for name in xtd_names], dtype=float)
middle, half = radii.mean(axis=1), np.diff(radii, axis=1)[:, 0] / 2
quadrants = [f"{sky}_{obs}" for sky in regions[1:] for obs in ("obs1", "obs2")]
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.errorbar(middle, ratio[xtd_names], xerr=half, fmt="o", ms=5, color="#2a78d6",
            label="Xtend, rings")  # fmt: skip
ax.hlines(ratio[["cc_obs1", "cc_obs2"]].mean(), 0, 30, color="#eb6834", lw=2,
          label="Resolve, cool core")  # fmt: skip
ax.hlines(ratio[quadrants].mean(), 30, 90, color="#eb6834", lw=2, ls="--",
          label="Resolve, quadrants")  # fmt: skip
ax.set(xlim=(0, 90), ylim=(0, None), xlabel="Distance from the nucleus [arcsec]")
ax.set(ylabel="Nucleus / gas of the cool core")
ax.grid(alpha=0.3)
ax.legend()
plt.show()
```

/// html | div.result.nb-output

![](spatial_spectral_mixing_files/spatial_spectral_mixing_4.png)
///

In the spectra of Resolve, the nucleus makes half of the counts of the cool core, and 10
to 19 % of the counts of the quadrants. In the rings of Xtend, the share of the nucleus
decreases from 59 % between 8 and 12″ to 16 % between 45 and 60″. Its ratio to the gas of
the cool core decreases from 2.8 to 1.1 at 30–37″, and then it rises slightly, to 1.3 in the last ring.
This ratio therefore changes by a factor of 2.6 from ring to ring. In comparison, it changes by a
factor of 1.6 between the cool core and the quadrants of Resolve.

Both instruments see the same blur, but Xtend sees it in pixels of 1.77″. A point source
spread by the mirror takes the profile of the spread itself, which has a narrow peak. In
contrast, the gas of the cool core is already one arcminute wide, so it takes a wider
profile. The two profiles differ within about 25″ of the nucleus. In this area, the rings
follow the two profiles, whereas the four central pixels of Resolve only see their mean.
The rings are mixtures of the same sources in other proportions, and the spectra of these
sources are already set by the spectra of Resolve. The rings therefore add no gas to fit.
They only add the two parameters of the calibration of Xtend. In addition, the nucleus is
a continuum without lines, so the resolution of a CCD is enough to measure its slope. In
each ring, the lines of iron are only emitted by the gas. These lines weaken towards the
centre, as the nucleus takes over the continuum.

### The gas

The following table gives the parameters of the gas of each sky region, next to the values
of Table 3 of the paper. In the paper, each region has its own ratios to iron, and a
distribution of temperatures. For the quadrants, the temperature given here is the mean of
the temperatures of the two plasmas, weighted by their normalisations. The normalisation
is the sum of the two normalisations.

```python
def gas_summary(posterior, sky):
    kT, norm = posterior[f"{sky}.plasma_1.kT"], posterior[f"{sky}.plasma_1.norm"]
    rows = {"kT [keV]": kT}
    if sky != "cc":  # the quadrants have a cool plasma too
        cool_norm = posterior[f"{sky}.plasma_2.norm"]
        total = norm + cool_norm
        mean_kT = (norm * kT + cool_norm * posterior["ne.plasma_2.kT"]) / total
        rows = {"kT [keV]": mean_kT, "hot kT [keV]": kT, "cool share": cool_norm / total}
        norm = total
    rows |= {
        "Fe": posterior[f"{sky}.plasma_1.C"],  # shared with the other metals
        "σ_v [km/s]": posterior[f"{sky}.plasma_1.velocity"],
        "norm [10⁻²]": 100 * norm,
    }
    return {name: mean_std(samples) for name, samples in rows.items()}


# Table 3 of XRISM Collaboration (2026): a Gaussian distribution of temperatures, its mean.
paper = {
    "kT [keV]": ("3.89 ± 0.13", "3.54 ± 0.20", "3.30 ± 0.27", "3.42 ± 0.21", "3.41 ± 0.08"),
    "Fe": ("1.16 ± 0.19", "0.73 ± 0.05", "0.77 ± 0.07", "0.71 ± 0.04", "0.70 ± 0.04"),
    "norm [10⁻²]": ("1.80 ± 0.24", "6.7 ± 0.5", "4.5 ± 0.4", "6.7 ± 0.4", "8.2 ± 0.3"),
}  # fmt: skip
columns = {}
for i, sky in enumerate(regions):
    columns[(sky.upper(), "here")] = gas_summary(posterior, sky)
    columns[(sky.upper(), "paper")] = {row: values[i] for row, values in paper.items()}
cool = {"kT": posterior["ne.plasma_2.kT"], "σ_v": posterior["ne.plasma_2.velocity"]}
print(f"Cool plasma of the quadrants: kT = {mean_std(cool['kT'])} keV, "
      f"σ_v = {mean_std(cool['σ_v'])} km/s")  # fmt: skip
pd.DataFrame(columns).fillna("")
```

/// html | div.result.nb-output

```text
Cool plasma of the quadrants: kT = 2.46 ± 0.058 keV, σ_v = 306 ± 40 km/s
```

<div class="nb-html">
<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead tr th {
        text-align: left;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr>
      <th></th>
      <th colspan="2" halign="left">CC</th>
      <th colspan="2" halign="left">NE</th>
      <th colspan="2" halign="left">NW</th>
      <th colspan="2" halign="left">SE</th>
      <th colspan="2" halign="left">SW</th>
    </tr>
    <tr>
      <th></th>
      <th>here</th>
      <th>paper</th>
      <th>here</th>
      <th>paper</th>
      <th>here</th>
      <th>paper</th>
      <th>here</th>
      <th>paper</th>
      <th>here</th>
      <th>paper</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>kT [keV]</th>
      <td>3.05 ± 0.1</td>
      <td>3.89 ± 0.13</td>
      <td>3.78 ± 0.091</td>
      <td>3.54 ± 0.20</td>
      <td>3.81 ± 0.061</td>
      <td>3.30 ± 0.27</td>
      <td>3.66 ± 0.068</td>
      <td>3.42 ± 0.21</td>
      <td>3.49 ± 0.055</td>
      <td>3.41 ± 0.08</td>
    </tr>
    <tr>
      <th>Fe</th>
      <td>0.692 ± 0.058</td>
      <td>1.16 ± 0.19</td>
      <td>0.768 ± 0.046</td>
      <td>0.73 ± 0.05</td>
      <td>0.683 ± 0.03</td>
      <td>0.77 ± 0.07</td>
      <td>0.711 ± 0.037</td>
      <td>0.71 ± 0.04</td>
      <td>0.68 ± 0.03</td>
      <td>0.70 ± 0.04</td>
    </tr>
    <tr>
      <th>σ_v [km/s]</th>
      <td>151 ± 37</td>
      <td></td>
      <td>64.7 ± 25</td>
      <td></td>
      <td>147 ± 19</td>
      <td></td>
      <td>118 ± 28</td>
      <td></td>
      <td>120 ± 20</td>
      <td></td>
    </tr>
    <tr>
      <th>norm [10⁻²]</th>
      <td>3.32 ± 0.12</td>
      <td>1.80 ± 0.24</td>
      <td>3.51 ± 0.1</td>
      <td>6.7 ± 0.5</td>
      <td>4.99 ± 0.1</td>
      <td>4.5 ± 0.4</td>
      <td>4.3 ± 0.1</td>
      <td>6.7 ± 0.4</td>
      <td>5.84 ± 0.11</td>
      <td>8.2 ± 0.3</td>
    </tr>
    <tr>
      <th>hot kT [keV]</th>
      <td></td>
      <td></td>
      <td>4.63 ± 0.12</td>
      <td></td>
      <td>4.51 ± 0.084</td>
      <td></td>
      <td>4.98 ± 0.13</td>
      <td></td>
      <td>3.85 ± 0.058</td>
      <td></td>
    </tr>
    <tr>
      <th>cool share</th>
      <td></td>
      <td></td>
      <td>0.393 ± 0.033</td>
      <td></td>
      <td>0.339 ± 0.024</td>
      <td></td>
      <td>0.524 ± 0.023</td>
      <td></td>
      <td>0.26 ± 0.028</td>
      <td></td>
    </tr>
  </tbody>
</table>
</div>
</div>
///

In the four quadrants, the iron abundance agrees with the paper: we find 0.68 to 0.77
times proto-solar, against 0.70 to 0.77 in the paper. The cool plasma has a temperature of
2.46 ± 0.06 keV, and it makes 26 to 52 % of the normalisation of each quadrant. The mean
temperature of the quadrants is 3.5 to 3.8 keV, which is 0.1 to 0.5 keV above the mean
temperature of the paper. The normalisations of the quadrants are smaller than in the
paper. Indeed, the sky regions of the paper extend beyond the array, whereas the sky
regions used here stop at its edge. NW is the exception, because here it takes the photons
of the gas of the pointing C1 for its own.

The cool core is cooler than in the paper (3.05 keV instead of 3.89), poorer in iron
(0.69 instead of 1.16) and brighter. Its gas takes the continuum that the nucleus loses.

The following table gives the ratios to iron, which are the same in all the regions. We
compare them with two sets of ratios from Table 4 of the paper. The first set is for the
whole pointing C0, fitted as one region. The second set is for all the regions of the four
pointings of the paper, with one ratio per element as here.

```python
def ratio_summary(posterior):
    # The ratios, shared by the five plasmas, are named after the first one.
    return {f"{x}/Fe": mean_std(posterior[f"cc.plasma_1.{x}"]) for x in ratios}


# Table 4 of XRISM Collaboration (2026), for Si, S, Ar, Ca, Cr, Mn and Ni.
paper_ratios = {
    "C0 (paper)": ("1.01 ± 0.08", "0.92 ± 0.05", "0.80 ± 0.06", "0.83 ± 0.06", "1.03 ± 0.19",
                   "0.50 ± 0.27", "1.04 ± 0.10"),
    "all regions (paper)": ("0.96 ± 0.07", "0.93 ± 0.04", "0.83 ± 0.05", "0.86 ± 0.05",
                            "0.95 ± 0.15", "0.67 ± 0.22", "1.02 ± 0.08"),
}  # fmt: skip
here = ratio_summary(posterior)
pd.DataFrame({"here": here} | {name: dict(zip(here, row)) for name, row in paper_ratios.items()})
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
      <th>here</th>
      <th>C0 (paper)</th>
      <th>all regions (paper)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Si/Fe</th>
      <td>1 ± 0.075</td>
      <td>1.01 ± 0.08</td>
      <td>0.96 ± 0.07</td>
    </tr>
    <tr>
      <th>S/Fe</th>
      <td>0.976 ± 0.044</td>
      <td>0.92 ± 0.05</td>
      <td>0.93 ± 0.04</td>
    </tr>
    <tr>
      <th>Ar/Fe</th>
      <td>0.877 ± 0.058</td>
      <td>0.80 ± 0.06</td>
      <td>0.83 ± 0.05</td>
    </tr>
    <tr>
      <th>Ca/Fe</th>
      <td>0.897 ± 0.057</td>
      <td>0.83 ± 0.06</td>
      <td>0.86 ± 0.05</td>
    </tr>
    <tr>
      <th>Cr/Fe</th>
      <td>1.16 ± 0.18</td>
      <td>1.03 ± 0.19</td>
      <td>0.95 ± 0.15</td>
    </tr>
    <tr>
      <th>Mn/Fe</th>
      <td>0.605 ± 0.26</td>
      <td>0.50 ± 0.27</td>
      <td>0.67 ± 0.22</td>
    </tr>
    <tr>
      <th>Ni/Fe</th>
      <td>1.04 ± 0.095</td>
      <td>1.04 ± 0.10</td>
      <td>1.02 ± 0.08</td>
    </tr>
  </tbody>
</table>
</div>
</div>
///

With one ratio per element for the five regions, the ratios of Si, S, Ar, Ca and Ni are
measured to 4 to 9 %. In comparison, Table 3 of the paper, which gives ratios region by
region, has errors of 20 to 50 %. All the ratios agree with the ratios of the paper within
their errors. With a single temperature, the paper finds higher ratios for the elements of
the soft band. The lines of these elements stand on a soft continuum, and a single
temperature underestimates this continuum. Here, the cool plasma of the quadrants provides
it.

### The spectra

[`plot_ppc`](../references/plots.md#jaxspec.plot.plot_ppc) draws the posterior predictive
counts against the data, together with the parts of the model. We draw two spectra of
Resolve, over the whole band and around the lines of iron. We also draw two rings of
Xtend, which are grouped to at least 100 counts for the drawing.

```python
from jaxspec.plot import plot_ppc


def curves(name):
    # The parts of a spectrum: for Resolve, the gas of its region, the gas around, the nucleus
    # and the NXB; for a ring, the gas of the cool core, of the quadrants, and the nucleus.
    if name in xtd_observations:
        quadrants = dict.fromkeys(regions[1:], "Gas of the quadrants")
        return {"cc": "Gas of the cool core"} | quadrants | {"agn": "Nucleus"}
    own = skies[name]
    around = dict.fromkeys([sky for sky in regions if sky != own], "Gas around")
    return {own: "Gas of the region"} | around | {"agn": "Nucleus", "nxb": "NXB"}


for name in ("cc_obs1", "nw_obs1"):
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11, 5.5),
        sharex="col",
        width_ratios=[3, 2],
        height_ratios=[3, 1],
        layout="constrained",
    )
    obs = observations[name]
    plot_ppc(result, obs, ax=axes[:, 0], components=curves(name), step=True, scale="semilogy")
    plot_ppc(result, obs, ax=axes[:, 1], components=curves(name), step=True, scale="linear")
    axes[0, 0].legend(ncols=2, loc="upper right")
    axes[0, 1].set_xlim(6.25, 6.90)
    fig.suptitle(f"Spectrum of {name}")
    plt.show()

for name in ("xtd_f08_12", "xtd_f45_60"):
    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True, height_ratios=[3, 1],
                             layout="constrained")  # fmt: skip
    obs = xtd_observations[name]
    plot_ppc(result, obs, ax=axes, components=curves(name), min_counts=100)
    axes[1].set(xticks=[2, 3, 5, 10], xticklabels=["2", "3", "5", "10"])
    axes[1].tick_params(axis="x", which="minor", labelbottom=False)
    axes[0].legend(loc="lower left")
    fig.suptitle("Ring of Xtend between {} and {}″".format(*rings[name.removeprefix("xtd_")]))
    plt.show()
```

/// html | div.result.nb-output

![](spatial_spectral_mixing_files/spatial_spectral_mixing_5.png)

![](spatial_spectral_mixing_files/spatial_spectral_mixing_6.png)

![](spatial_spectral_mixing_files/spatial_spectral_mixing_7.png)

![](spatial_spectral_mixing_files/spatial_spectral_mixing_8.png)
///

In the spectrum of the cool core, the nucleus makes half of the counts, as a
continuum. The gas around the
region contributes more to the lines of iron than the gas of the region itself. In the
spectrum of NW, the gas of the region makes most of the counts. In the ring between 8 and
12″, the nucleus makes three fifths of the counts. In the ring between 45 and 60″, the gas
of the quadrants makes most of the counts, and the model is slightly too bright below
2.5 keV. In the spectra of Resolve, the NXB is visible above 9 keV, in its lines of gold.

The Fe XXV complex of Resolve shows a gap between 6.567 and 6.620 keV. This gap is the
resonance line w, which is left out of the fit: `plot_ppc` only draws the groups that are
fitted. Fitting this line would require a model of the resonant scattering, as in
[XRISM Collaboration (2025)](https://arxiv.org/abs/2509.04421). They remove the line w from
the plasma and fit it with a separate Gaussian.

### The motions of the gas

The redshifts are measured in the frame of the observatory. We first correct them for the
motion of the Earth around the Sun. The corrected redshifts then give the velocity of the
gas relative to NGC 1275, which is at z = 0.017284
([Hitomi Collaboration 2018](https://arxiv.org/abs/1711.00240)).

```python
from astropy.coordinates import get_body_barycentric_posvel
from astropy.time import Time

c = 299792.458  # km/s
perseus = SkyCoord(49.9507, 41.5117, unit="deg")
_, earth = get_body_barycentric_posvel("earth", Time("2024-01-22T05:00"))  # middle of C0
correction = earth.xyz.to_value(u.km / u.s) @ perseus.cartesian.xyz.value
print(f"{correction:+.1f} km/s of correction")
motions = {}
for sky in regions:
    z = np.ravel(posterior[f"{sky}.plasma_1.redshift"])
    v_bulk = c * ((1 + z) * (1 + correction / c) - 1 - z_bcg) / (1 + z_bcg)
    motions[sky.upper()] = {
        "v_bulk [km/s]": f"{v_bulk.mean():+.0f} ± {v_bulk.std():.0f}",
        "σ_v [km/s]": mean_std(posterior[f"{sky}.plasma_1.velocity"]),
    }
pd.DataFrame(motions)
```

/// html | div.result.nb-output

```text
-24.8 km/s of correction
```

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
      <th>CC</th>
      <th>NE</th>
      <th>NW</th>
      <th>SE</th>
      <th>SW</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>v_bulk [km/s]</th>
      <td>+132 ± 33</td>
      <td>+78 ± 16</td>
      <td>+54 ± 16</td>
      <td>+75 ± 17</td>
      <td>+102 ± 14</td>
    </tr>
    <tr>
      <th>σ_v [km/s]</th>
      <td>151 ± 37</td>
      <td>64.7 ± 25</td>
      <td>147 ± 19</td>
      <td>118 ± 28</td>
      <td>120 ± 20</td>
    </tr>
  </tbody>
</table>
</div>
</div>
///

The gas of the five regions recedes faster than NGC 1275, by 54 to 132 km/s. The velocity
dispersion of the hot plasma is the largest in the cool core, where the jets and the
bubbles of the nucleus stir the gas, and in NW. In these two regions, it is about
150 km/s. In the other quadrants, it is between 65 and 120 km/s. The velocity dispersion
of the cool plasma of the quadrants is larger, with 306 ± 40 km/s. All these values are
far below the sound speed of the gas, which is about 1000 km/s. For comparison, over the
regions of these pointings, [XRISM Collaboration (2025)](https://arxiv.org/abs/2509.04421)
find bulk velocities from +152 km/s at the centre to −147 km/s, and velocity dispersions
from 71 to 186 km/s.

## What the electron-loss continuum changes

The following figure shows the share of the counts that comes from the electron-loss
continuum in the spectrum of the cool core, with the model evaluated at the median of the
posterior.

```python
contributions = model.forward(values, components=True)["cc_obs1"]
through_elc = sum(v for label, v in contributions.items() if "/elc" in label)
total = sum(contributions.values())
groups = observations["cc_obs1"].groups
middle = 0.5 * (groups.e_min + groups.e_max)
edges = np.arange(1.9, 12.01, 0.1)
elc_counts, counts = (np.histogram(middle, edges, weights=w)[0] for w in (through_elc, total))
fig, ax = plt.subplots(figsize=(8, 3))
ax.stairs(100 * elc_counts / np.where(counts > 0, counts, np.nan), edges)
ax.set(xscale="log", xlabel="Energy [keV]", ylabel="Share of the counts [%]")
ax.set(xticks=[2, 3, 5, 10], xticklabels=["2", "3", "5", "10"])
ax.tick_params(axis="x", which="minor", labelbottom=False)
plt.show()
```

/// html | div.result.nb-output

![](spatial_spectral_mixing_files/spatial_spectral_mixing_9.png)
///

In the band of silicon, around 2 keV, the electron-loss continuum makes 7 % of the counts
of the cool core. It still makes 1 % of the counts at 3 keV. Indeed, the photons between 3
and 10 keV are far more numerous than the photons that cross the gate valve at 2 keV, and
each of them leaves a small part of its continuum there. If the electron-loss continuum
were left out, these counts would be attributed to the gas. This error would be larger
where a hard source shines next to soft lines, as the nucleus does in the cool core.

## What is not settled

- **The spread of the mirror.** The rings separate the nucleus from the gas thanks to the
  rate at which the share of the nucleus decreases between 8 and 25″. This relies on the
  spread of the mirror computed by ray tracing, and on the images of the gas by Chandra.
  An error in one of them would move the photon index, and the error bar of the photon
  index does not include it.
- **The centre.** Inside 8″, the counts of Xtend are 7 to 18 % below the model, and this
  deficit is larger in the soft band. It could come from pile-up, from a peak of the
  spread that is sharper than in the ray tracing, or from a harder nucleus. These rings
  are left out.
- **The gas outside the array.** For both instruments, the sky regions stop at the edge of
  the array. However, the gas beyond the edge sends photons to the pixels of the edge, and
  the model attributes these photons to the gas of the quadrants. The ARFs of the paper
  include this gas.
- **The calibration of Xtend.** The effective area of Xtend is 10 % below the effective
  area of Resolve at 2 keV, and equal to it at 10 keV. The free factor and the free slope
  absorb this difference, but nothing in this analysis explains it.
- **The resonance line.** The line w of Fe XXV is left out of the spectra of Resolve, but
  it stays in the rings of Xtend, because Xtend cannot separate it from the rest of the
  complex. The plasma model has no resonant scattering, so it predicts
  slightly too much of this line in the rings.
- **The approximation.** Variational inference approximates the posterior with a normal
  distribution, and its errors may be too small. For instance, a profile of the likelihood
  in the photon index, which was computed separately, is twice as wide (±0.03).

## Going further

- **Sampling the posterior.** Sampling with NUTS, or computing a profile of the likelihood
  in the photon index, would check the errors of variational inference on the nucleus and
  on the cool core.
- **The centre of Xtend.** A model of the pile-up would allow us to include the rings
  inside 8″. In addition, the spread of Xtend could be measured on a point source observed
  in the same mode, which would check the ray tracing in this area.
- **Beyond the array.** To take the gas outside the array into account, the ARFs of both
  instruments could be computed from images of the gas that extend beyond the array. The
  pointing C1, which the paper fits together with C0, could also be added.
- **The temperature structure.** The paper describes each region with a Gaussian
  distribution of temperatures. The second plasma of each quadrant is a coarse version of
  this distribution.
- **Ratios region by region.** Table 3 of the paper gives each region its own ratios to
  iron. To do the same, `gas` would give each plasma its own ratios,
  `{x: dist.Uniform(0, 3) for x in ratios}`, instead of `to_iron`.
