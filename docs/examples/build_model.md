# Model building made easy

## Nesting components

With `jaxspec`, you can easily build a model in the same fashion as you would do using
your favorite spectral fitting library. The following example shows how to build simple
models using additive and multiplicative components.

```python
from jaxspec.model import Powerlaw, Tbabs

model_simple = Tbabs() * Powerlaw()
```

These lines will build a simple absorbed powerlaw model. It can be
represented with the following graph.

```mermaid
flowchart LR
    n0("Tbabs (1)")
    n1{"×"}
    n2("Powerlaw (1)")
    n0 --> n1
    n2 --> n1
    out("Output")
    n1 --> out
```

Using the Additive and Multiplicative components defined in `jaxspec`, you can
build arbitrary complex models, in the same fashion as you would do in other
spectral fitting libraries.

```python
from jaxspec.model import Blackbody, Phabs, Powerlaw, Tbabs

model_complex = Tbabs() * (Powerlaw() + Phabs() * Blackbody()) + Blackbody()
```

This build the following model

```mermaid
flowchart LR
    n0("Tbabs (1)")
    n1{"×"}
    n2("Powerlaw (1)")
    n3{"+"}
    n4("Phabs (1)")
    n5{"×"}
    n6("Blackbody (1)")
    n7{"+"}
    n8("Blackbody (2)")
    n0 --> n1
    n1 --> n7
    n2 --> n3
    n3 --> n1
    n4 --> n5
    n5 --> n3
    n6 --> n5
    n8 --> n7
    out("Output")
    n7 --> out
```

## Setting the parameters

Each parameter can be set when its component is created:

- a distribution makes it free, with this prior;
- a number fixes it;
- the parameter of another component shares it.

```python
import numpyro.distributions as dist

src = (
    Tbabs(nh=dist.Uniform(0, 1))
    * (Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-5, 1e-2)) + Blackbody(kT=0.5))
).named("src")
```

The name given with `named` prefixes the names of the parameters: `src.tbabs_1.nh`,
`src.powerlaw_1.alpha`, and so on. Components are numbered by type, in the order they
appear in the model, unless they are given a name: `Powerlaw(name="hard")` gives
`src.hard.alpha`.

## From the model to the observations

A spectral model gives a spectrum. What is fitted is the number of counts that each
observation should record: the spectrum goes through the response of the instrument
and is multiplied by the exposure. The [`Model`][jaxspec.forward.model.Model] is the
graph of these steps, built path by path.

```python
from jaxspec.forward import Model, load_example_observations

observations = load_example_observations("NGC7793_ULX4_ALL")

model = Model()
for obs in observations.values():
    model.add(obs, src)
```

[`add`][jaxspec.forward.model.Model.add] adds the path from `src` to `obs` through the
response named in the header of the observation, `obs.response`. The same path can be
written node by node with [`add_path`][jaxspec.forward.model.Model.add_path]:
`model.add_path(src, obs.response, obs.exposure, obs)`.

In JupyterLab, displaying `model` draws its graph, and `model.to_mermaid()` gives its
[mermaid](https://mermaid.js.org) code:

```mermaid
flowchart LR
    subgraph n0 ["src"]
        n0_0("Tbabs (1)")
        n0_1{"×"}
        n0_2("Powerlaw (1)")
        n0_3{"+"}
        n0_4("Blackbody (1)")
        n0_0 --> n0_1
        n0_2 --> n0_3
        n0_3 --> n0_1
        n0_4 --> n0_3
    end
    n1[["PN_response"]]
    n2[/"PN_exposure"/]
    n3[("PN")]
    n4[["MOS1_response"]]
    n5[/"MOS1_exposure"/]
    n6[("MOS1")]
    n7[["MOS2_response"]]
    n8[/"MOS2_exposure"/]
    n9[("MOS2")]
    n0_1 --> n1
    n0_1 --> n4
    n0_1 --> n7
    n1 --> n2
    n2 --> n3
    n4 --> n5
    n5 --> n6
    n7 --> n8
    n8 --> n9
```

## Instrument effects

The response of an observation is an [`Instrument`][jaxspec.forward.response.Instrument].
To fit how an instrument departs from its nominal calibration, build another instrument
from it with effects, e.g. a constant factor and a shift of the energy scale on one
camera:

```python
from jaxspec.forward import Instrument
from jaxspec.model import ConstantGain, ConstantShift

mos1 = observations["MOS1"]
calibrated = Instrument(
    mos1.response,
    ConstantGain(factor=dist.Uniform(0.8, 1.2)),
    ConstantShift(offset=dist.Uniform(-0.05, 0.05)),
    name="MOS1_cal",
)

model = Model()
model.add(observations["PN"], src)
model.add(mos1, src, calibrated)
```

The calibrated instrument is drawn with its effects:

```mermaid
flowchart LR
    subgraph n0 ["src"]
        n0_0("Tbabs (1)")
        n0_1{"×"}
        n0_2("Powerlaw (1)")
        n0_3{"+"}
        n0_4("Blackbody (1)")
        n0_0 --> n0_1
        n0_2 --> n0_3
        n0_3 --> n0_1
        n0_4 --> n0_3
    end
    n1[["PN_response"]]
    n2[/"PN_exposure"/]
    n3[("PN")]
    subgraph n4 ["MOS1_cal"]
        n4_0("ConstantGain (1)")
        n4_1("ConstantShift (1)")
    end
    n5[/"MOS1_exposure"/]
    n6[("MOS1")]
    n0_1 --> n1
    n0_1 --> n4
    n1 --> n2
    n2 --> n3
    n4 --> n5
    n5 --> n6
```

The parameters are named after the instrument, like the components of a spectral model:
`MOS1_cal.constantgain_1.factor` and `MOS1_cal.constantshift_1.offset`. The same effect
in two instruments shares its parameters. [`Pileup`][jaxspec.model.instrument.Pileup]
is an effect too; it applies to everything entering its instrument.

An effect of your own is written like a component. It redefines the step of the
response it acts on: [`shift`][jaxspec.model.instrument.InstrumentEffect.shift] (the
energies the model is evaluated at),
[`gain`][jaxspec.model.instrument.InstrumentEffect.gain] (a factor per energy bin),
[`rate`][jaxspec.model.instrument.InstrumentEffect.rate] (what the detector records),
[`redistribution`][jaxspec.model.instrument.InstrumentEffect.redistribution] or
[`channels`][jaxspec.model.instrument.InstrumentEffect.channels]. For instance, an
effective area tilted with energy:

```python
from jaxspec.model import InstrumentEffect
from jaxspec.model.node import Param, param

class Tilt(InstrumentEffect):
    dgamma: Param = param(0.0)

    def gain(self, energy, *, dgamma):
        return energy**-dgamma

tilted = Instrument(mos1.response, Tilt(dgamma=dist.Uniform(-0.1, 0.1)), name="MOS1_tilt")
```

`model.parameters` lists every parameter of the graph, with its prior or its value.

## Build a custom component

`jaxspec` enables the build of custom components. This is useful if you want to build a model with a component that is not implemented in `jaxspec`.

### Additive component

In this example, we will first build a component with a known analytical expression. Let's assume we want to model the following function:

$$
\begin{align}
\mathcal{M}_\text{add}( E ) &= K \sin (E/E_0) \exp (-E/E_1)
\end{align}
$$

Using `jaxspec`, this is fairly easy. The only thing required is that every function should be computable using `JAX` primitives. Since `JAX` implements
most of the `numpy` functions and a lot of `scipy` functions (see [here](https://jax.readthedocs.io/en/latest/jax.html)), this should not be a problem in the simplest cases.

```python
import jax.numpy as jnp
from jaxspec.model.abc import AdditiveComponent
from jaxspec.model.node import Param, param

class MyComponent(AdditiveComponent):
    K: Param = param(0.5)
    E0: Param = param(1.0)
    E1: Param = param(1.0)

    def continuum(self, energy, *, K, E0, E1):
        return K * jnp.sin(energy / E0) * jnp.exp(-energy / E1)
```

Let's understand in depth this code snippet. First, we define a class that inherits from [`AdditiveComponent`][jaxspec.model.abc.AdditiveComponent].
Each parameter is declared with its default value, and its value is given to the
methods of the component as a keyword argument of the same name.
A component describes its spectrum with one of three methods:

- [`continuum`][jaxspec.model.abc.AdditiveComponent.continuum] gives the spectrum at given energies. The model integrates it numerically over each energy bin.
- [`integrated_continuum`][jaxspec.model.abc.AdditiveComponent.integrated_continuum] gives the flux in each energy bin directly.
- [`cumulative_continuum`][jaxspec.model.abc.AdditiveComponent.cumulative_continuum] gives a primitive of the spectrum. The model computes it once at each bin edge and takes the differences, which is exact and faster than integrating the continuum.

If you know the primitive of your spectrum, prefer `cumulative_continuum`. For our example it is known, so the component can also be written as:

```python
class MyComponent(AdditiveComponent):
    K: Param = param(0.5)
    E0: Param = param(1.0)
    E1: Param = param(1.0)

    def cumulative_continuum(self, energy, *, K, E0, E1):
        a, b = 1 / E1, 1 / E0
        wave = a * jnp.sin(b * energy) + b * jnp.cos(b * energy)
        return -K * jnp.exp(-a * energy) * wave / (a**2 + b**2)
```

You can also define `continuum` together with one of the other two, for instance a smooth continuum plus lines computed bin by bin: the model adds them. Just describe each part of the spectrum only once.

To do a quick summary of what is required to build a custom component, we need to:

 1. Inherit from [`AdditiveComponent`][jaxspec.model.abc.AdditiveComponent]
 2. Implement [`continuum`][jaxspec.model.abc.AdditiveComponent.continuum], [`integrated_continuum`][jaxspec.model.abc.AdditiveComponent.integrated_continuum] or [`cumulative_continuum`][jaxspec.model.abc.AdditiveComponent.cumulative_continuum]
 3. Declare the parameters with [`param`][jaxspec.model.node.param], and take their values as keyword arguments

And that's all. The newly created component is directly combinable with other components, and can be used to build more complex spectral model.

```python
from jaxspec.model import Powerlaw, Tbabs

model = Tbabs() * (Powerlaw() + MyComponent())
```

```mermaid
flowchart LR
    n0("Tbabs (1)")
    n1{"×"}
    n2("Powerlaw (1)")
    n3{"+"}
    n4("MyComponent (1)")
    n0 --> n1
    n2 --> n3
    n3 --> n1
    n4 --> n3
    out("Output")
    n1 --> out
```

### Multiplicative component
Let's do the same implementation for a multiplicative component. In this example, we will use the following analytical expression:

$$
\begin{align}
\mathcal{M}_\text{mul}( E ) &= | \cos(E/E_0) |
\end{align}
$$

The same logic applies, you must inherit from the [`MultiplicativeComponent`][jaxspec.model.abc.MultiplicativeComponent] and implement the [`factor`][jaxspec.model.abc.MultiplicativeComponent.factor] method.

```python
from jaxspec.model.abc import MultiplicativeComponent

class MyFactor(MultiplicativeComponent):
    E0: Param = param(1.0)

    def factor(self, energy, *, E0):
        return jnp.abs(jnp.cos(energy / E0))
```