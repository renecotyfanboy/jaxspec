# Generate mock data

## Basic usage

This tutorial illustrates how to make generate mock observed spectra using `fakeit` - like interface
as proposed by XSPEC.

```python
import numpyro

numpyro.enable_x64()
numpyro.set_platform("cpu")
```

Let's build a model we want to fake and load an observation with the instrumental setup which should be applied

```python
from jaxspec.forward import Model, Observation
from jaxspec.model import Blackbodyrad, Powerlaw, Tbabs

obs = Observation.from_file("obs_1.pha", name="obs")
src = (Tbabs() * (Powerlaw() + Blackbodyrad())).named("src")

model = Model()
model.add(obs, src)
```

Let's do fakeit for a bunch of parameters

```python
from numpy.random import default_rng

rng = default_rng(42)

num_params = 10000

parameters = {
    "src.tbabs_1.nh": rng.uniform(0.1, 0.4, size=num_params),
    "src.powerlaw_1.alpha": rng.uniform(1, 3, size=num_params),
    "src.powerlaw_1.norm": rng.exponential(10 ** (-0.5), size=num_params),
    "src.blackbodyrad_1.kT": rng.uniform(0.1, 3.0, size=num_params),
    "src.blackbodyrad_1.norm": rng.exponential(10 ** (-3), size=num_params)
}
```

And now we can fakeit! The result holds the simulated counts of each observation of the
model, here `spectra["obs"]`, with one spectrum per set of parameters. A parameter left
out keeps its initial value.

```python
from jaxspec.forward import fakeit

spectra = fakeit(model, parameters)["obs"]
```

Let's plot some of the resulting spectra

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(5,4))

for i in range(10):
    plt.step(obs.groups.e_min, spectra[i, :], where="post")

plt.xlabel("Energy [keV]")
plt.ylabel("Counts")
plt.loglog()
```

![Some spectra](statics/fakeits.png)

## Using only the instrument

If you don't have any observation you can use as a reference, you can still build a mock
[`Observation`][jaxspec.forward.observation.Observation] from the response of the instrument
you want to use.

```python
from jaxspec.forward import load_response

response = load_response("instrument.rmf", arf="instrument.arf")
mock = Observation.mock(response, exposure=1e5, name="mock")

model = Model()
model.add(mock, src)
```

Then you can use this model within `fakeit` as before.

```python
spectra = fakeit(model, parameters)["mock"]
```


## Computing in parallel

Thanks to the amazing [PositionalSharding](https://jax.readthedocs.io/en/latest/jax.sharding.html#jax.sharding.PositionalSharding)
interface, it is fairly easy to do this computation in parallel using a sharding on the input parameters. To do so, one
must first declare multiple devices using one of the following codes.

=== "With numpyro"

    ```python
    import numpyro

    n_devices = 8

    numpyro.set_platform("cpu")
    numpyro.set_host_device_count(n_devices)
    numpyro.enable_x64()
    ```

=== "With JAX"

    ```python
    import os
    import jax

    n_devices = 8

    os.environ["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={n_devices}"
    jax.config.update("jax_platform_name", "cpu")
    jax.config.update("jax_enable_x64", True)
    ```

This must be run **before any `JAX` code is run in the process** otherwise the extra cores won't be accessible. To
double-check, you can ensure that the available number of devices is consistent with `n_devices`

```python
import jax

assert len(jax.local_devices()) == n_devices
```

Once it is certain that all the devices are visible, the array can be split using a [PositionalSharding](https://jax.readthedocs.io/en/latest/jax.sharding.html#jax.sharding.PositionalSharding)
and distributed to all the devices.

```python
import jax
from jax.sharding import NamedSharding, PartitionSpec as P

n_devices = jax.device_count()

# Create a Sharding object to distribute a value across devices:
mesh = jax.make_mesh((n_devices,), ('x',))
sharding = NamedSharding(mesh, P('x'))

# Split the parameters on every device
sharded_parameters = jax.device_put(parameters, sharding)
```

Then we can use these sharded parameters to compute the fakeits in parallel

```python
fakeit(model, sharded_parameters, apply_stat=False)
```

!!! info

    Since JAX is pretty well optimized at getting the best from your physical CPU, the gain by enforcing parallel
    execution might not be gigantic. However, doing so on several GPUs or TPUs will greatly improve the execution time.
