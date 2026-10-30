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

# One model per observation, sharing every parameter but the powerlaw normalisation;
# see [Setting the parameters](../examples/parameters.md).
tbabs = Tbabs(nh=0.2)
alpha = Param(1.7, prior=dist.Uniform(0, 5))
bbody = Blackbodyrad(kT=dist.Uniform(0.3, 3), norm=dist.LogUniform(1e-2, 1e3))

model = Model()
for name, obs in ulx_observations.items():
    powerlaw = Powerlaw(alpha=alpha, norm=dist.LogUniform(1e-6, 1e-3))
    model.add(obs, (tbabs * (powerlaw + bbody)).named(f"src_{name}"))

result = MCMCFitter(model).fit(num_samples=1_000)
```

## Evaluate the true model

You should look at [`SpectralModel.photon_flux`][jaxspec.model.abc.SpectralModel.photon_flux] and
[`SpectralModel.energy_flux`][jaxspec.model.abc.SpectralModel.energy_flux] methods.

```python
import jax.numpy as jnp
from jaxspec.model import Blackbodyrad, Tbabs

spectral_model = Tbabs() * Blackbodyrad()

energies = jnp.geomspace(1, 50, 100)

params = {
    "blackbodyrad_1.kT": 1.0,
    "blackbodyrad_1.norm": 1.0,
    "tbabs_1.nh": 1.0,
}

photon_flux = spectral_model.photon_flux(energies[:-1], energies[1:], params=params, n_points=30)
energy_flux = spectral_model.energy_flux(energies[:-1], energies[1:], params=params, n_points=30)
```

## Compute model photon flux, energy flux and luminosity

You should look at [`FitResult.photon_flux`][jaxspec.result.FitResult.photon_flux],
[`FitResult.energy_flux`][jaxspec.result.FitResult.energy_flux], and
[`FitResult.luminosity`][jaxspec.result.FitResult.luminosity]

## Save and load inference results

You can use the `dill` package to serialise and un-serialise such objects. First you should install it using `pip`

```bash
pip install dill
```

Then use the following lines to save and load the files:

```python
import dill

# Save the results
with open(r"result.pickle", "wb") as output_file:
    dill.dump(result, output_file)

# Load the results
with open(r"result.pickle", "rb") as input_file:
    result_pickled = dill.load(input_file)
```
