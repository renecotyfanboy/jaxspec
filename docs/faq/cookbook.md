# Cookbook : how do I ...

## Fit observations with MCMC

This is the example we use in the `jaxspec` paper.

```python
import numpyro

numpyro.enable_x64()
numpyro.set_host_device_count(4)
numpyro.set_platform("cpu")

import numpyro.distributions as dist
from jaxspec.fit import MCMCFitter
from jaxspec.forward import Model, load_example_observations
from jaxspec.model import Blackbodyrad, Param, Powerlaw, Tbabs

ulx_observations = load_example_observations("NGC7793_ULX4_ALL")

# One model per observation, sharing every parameter but the powerlaw normalisation.
# See [Setting the parameters](../examples/parameters.md).
tbabs = Tbabs(nh=0.2)
alpha = Param(1.7, prior=dist.Uniform(0, 5))
bbody = Blackbodyrad(kT=dist.Uniform(0.3, 3), norm=dist.LogUniform(1e-2, 1e3))

model = Model()
for name, obs in ulx_observations.items():
    powerlaw = Powerlaw(alpha=alpha, norm=dist.LogUniform(1e-6, 1e-3))
    model.add(obs, (tbabs * (powerlaw + bbody)).named(f"src_{name}"))

result = MCMCFitter(model).fit(num_samples=1_000)
```

## Evaluate a spectral model

[`SpectralModel.photon_flux`][jaxspec.model.spectral.SpectralModel.photon_flux] returns
the photon flux in each energy bin.
[`SpectralModel.integrated_flux`][jaxspec.model.spectral.SpectralModel.integrated_flux]
returns the flux integrated over a band, either in photons or in energy.

```python
import numpy as np
from jaxspec.model import Blackbodyrad, Tbabs

spectral_model = Tbabs() * Blackbodyrad()

energies = np.geomspace(1, 50, 100)

params = {
    "blackbodyrad_1.kT": 1.0,
    "blackbodyrad_1.norm": 1.0,
    "tbabs_1.nh": 1.0,
}

photon_flux = spectral_model.photon_flux(energies[:-1], energies[1:], params=params)
energy_flux = spectral_model.integrated_flux(1, 50, params=params, energy=True)
```

## Compute the flux and the luminosity of a fit

[`FitResult.flux`][jaxspec.result.FitResult.flux] and
[`FitResult.luminosity`][jaxspec.result.FitResult.luminosity] return one value for each
draw of the posterior. The unit you ask for defines whether the flux is computed in energy
or in photons. The fit above uses one spectral model per observation, so we use the
`model` argument to choose the one that is integrated.

```python
import astropy.units as u

result.flux(0.5, 2, model="src_PN")  # erg / cm² / s
result.flux(0.5, 2, u.photon / u.cm**2 / u.s, model="src_PN")
result.luminosity(0.5, 2, redshift=0.01, model="src_PN")
```

## Compute the unabsorbed flux of some components

The `model` argument also accepts any model built with the components of the fit. To get
an unabsorbed flux, build a model with the components you want and without the absorption.

```python
from jaxspec.model import Diskbb, Powerlaw, Tbabs

disk_1, disk_2 = Diskbb(...), Diskbb(...)
source = (Tbabs(...) * (disk_1 + disk_2 + Powerlaw(...))).named("src")
# ... fit ...
result.luminosity(0.3, 10, redshift=0.01, model=disk_1 + disk_2)
result.flux(0.3, 10, model=Tbabs(nh=0.02) * disk_1)   # behind another absorption
```

If the result was loaded from a file, you can find its components in
`result.model.spectral_models["src"].components`.

## Save and load inference results

You can save and load a result with `pickle`.

```python
import pickle

with open("result.pickle", "wb") as file:
    pickle.dump(result, file)

with open("result.pickle", "rb") as file:
    result = pickle.load(file)
```

A result loaded from a file contains its own copies of the observations. To read such a
result, use the observations stored in `result.observations`, for instance
`result.predictive.of(result.observations["PN"])`.
