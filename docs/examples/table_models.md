# Table models (`atable`, `mtable`, `etable`)

Some models are too expensive to evaluate on the fly and ship as a grid of
precomputed spectra. XSPEC reads those through `atable{file}`, `mtable{file}`
and `etable{file}`, and `jaxspec` reads the same [OGIP 92-009](https://heasarc.gsfc.nasa.gov/docs/heasarc/ofwg/docs/general/ogip_92_009/ogip_92_009.html)
FITS files with [`ATable`][jaxspec.model.tabulated.ATable],
[`MTable`][jaxspec.model.tabulated.MTable] and
[`ETable`][jaxspec.model.tabulated.ETable]. The interpolation is written in
JAX, so a table model is differentiable and vmappable like any other component.

## Loading a table

A table model takes the path of its file, and is imported from `jaxspec.model.tabulated`:

```python
from jaxspec.model.tabulated import ATable

reflionx = ATable("/path/to/reflionx.mod")
```

The fittable parameters come from the file's `PARAMETERS` extension. FITS names
are free-form (`Fe/solar`, `log T`) while parameter names are dotted paths, so names
are normalised to valid names:

```python
reflionx.table_parameters
# {'Fe_solar': 'Fe/solar', 'Gamma': 'Gamma', 'Xi': 'Xi'}
```

The keys are the parameter names, and the values are the original FITS names. `ATable`
also adds a `norm` parameter. The `z` and `escale` parameters are added when the header
declares `REDSHIFT` or `ESCALE`.

## Fitting with a table model

A table component can be combined with `*` and `+` like any other component. Its
parameters, including the ones read from the file, are set as keyword arguments. Every
free parameter needs a prior.

```python
import numpyro.distributions as dist
from jaxspec.fit import MCMCFitter
from jaxspec.forward import Model
from jaxspec.model import Powerlaw, Tbabs

reflionx = ATable(
    "/path/to/reflionx.mod",
    Fe_solar=dist.Uniform(0.5, 5.0),
    Gamma=dist.Uniform(1.5, 3.0),
    Xi=dist.LogUniform(30.0, 5000.0),
    z=0.032,  # a fixed value freezes it
    norm=dist.LogUniform(1e-8, 1e-4),
)
src = (
    Tbabs(nh=dist.Uniform(0, 1))
    * (Powerlaw(alpha=dist.Uniform(1, 3), norm=dist.LogUniform(1e-5, 1e-2)) + reflionx)
).named("src")

model = Model()
model.add(obs, src)
result = MCMCFitter(model).fit()
```

The parameters of the table are then `src.atable_1.Fe_solar`, `src.atable_1.Gamma`, and
so on.

!!! tip "Keep priors inside the tabulated grid"
    Values outside the grid are clipped to the nearest node, which flattens the
    likelihood there. Bound each prior by the parameter's own grid, as above
    for reflionx's $\xi \in [10, 10^4]$ and $\Gamma \in [1.4, 3.3]$.

!!! tip "Give the component a meaningful name"
    Components are named after their class, so every table shows up as
    `atable_1`, `mtable_1`, ... unless you give it a name:

    ```python
    from jaxspec.model.tabulated import MTable

    reflection = MTable("/path/to/reflection.mod", name="reflection")
    src = (reflection * Powerlaw()).named("src")
    # parameters live under "src.reflection.<name>"
    ```

## Redshift and energy scale

With `REDSHIFT`, the `z` parameter reads the table at $E(1+z)$ and an additive
table also carries the $1/(1+z)$ time-dilation factor. With `ESCALE`, the
`escale` parameter stretches the tabulated energies as $E/E_\text{scale}$, with
no flux factor. Both compose as $E(1+z)/E_\text{scale}$, matching XSPEC.

## Trimming a table to your band

Tables often span far more energy than an analysis uses (reflionx covers 0.1 to
1000 keV). `energy_band` crops the tabulated bins at load time, which shrinks
the arrays the fit carries:

```python
atable = ATable("/path/to/reflionx.mod", energy_band=(0.01, 20.0))
```

The band must cover the whole energy grid of the response, and not only the band
used for the fit. The model is indeed evaluated on every energy that the response folds into channels
(0.05 to 16 keV for EPIC-pn). If a cropped table is evaluated outside its band, an
error is raised.
Cropped copies are cached and shared between instances. Leave margin when `z` or
`escale` are free: bins falling outside the retained range contribute zero flux.

## Multiplicative tables

`MTable` reads a table of dimensionless factors. `ETable` reads the same thing
as an optical depth and applies $e^{-\tau}$.

```python
from jaxspec.model.tabulated import ETable

src = (ETable("/path/to/absorption.mod") * Powerlaw()).named("src")
```

Neither of them takes a `norm`. The bins of an additive table are redistributed
proportionally to their overlap with the energy bins of the model, while the bins of a
multiplicative table are averaged over the bin width. Bins outside the tabulated energies use the file's `LOELIMIT` /
`HIELIMIT` when present, 1.0 otherwise.

## Differences from XSPEC

Two behaviours deliberately depart from XSPEC 12.15.1 to keep a sampler alive:

- **Out-of-grid parameters are clipped** to the nearest node, where XSPEC
  raises a hard error.
- **Bins partially covering the low edge** of the table keep their covered
  fraction, where XSPEC discards them entirely (but keeps the high-edge part).

Both are only visible at the edges of a table's coverage.
