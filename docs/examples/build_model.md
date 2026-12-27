# Model building made easy

## Nesting components

With `jaxspec`, you can easily build a model in the same fashion as you would do using
your favorite spectral fitting library. The following example shows how to build a simple
model using additive and multiplicative components.

```python
from jaxspec.model import Powerlaw, Tbabs

model_simple = Tbabs() * Powerlaw()
```

These lines build a simple absorbed power law model. In `jaxspec`, a spectral model is
described as a set of paths. Each path starts from an additive component and goes through
the multiplicative components and the operators that are applied to it. This model has a single path, which
starts from the power law and goes through the absorption to give the spectrum. It can be
represented with the following graph.

```mermaid
---
config:
  layout: elk
  flowchart:
    defaultRenderer: elk
    wrappingWidth: 400
---
flowchart LR
    subgraph frame0 ["model_simple"]
        n0("powerlaw_1<br/><small>&nbsp;</small>")
        n1("tbabs_1<br/><small>&nbsp;</small>")
    end
    style frame0 fill:#3b82f61f,stroke:#c3d6ee
    n2("spectrum<br/><small>&nbsp;</small>")
    n0 --- n1
    n1 --- n2
    first[" "]
    last[" "]
    first ~~~ n0
    first ~~~ n0
    n2 ~~~ last
    n2 ~~~ last
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2,3,4,5 display:none
    classDef scaffold display:none
    class first,last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n2 output
```

Using the additive and multiplicative components defined in `jaxspec`, you can build
arbitrarily complex models.

```python
from jaxspec.model import Blackbody, Phabs, Powerlaw, Tbabs

model_complex = Tbabs() * (Powerlaw() + Phabs() * Blackbody()) + Blackbody()
```

This model has three paths, one for each additive component. The spectrum of the model is
the sum of these three paths.

```mermaid
---
config:
  layout: elk
  flowchart:
    defaultRenderer: elk
    wrappingWidth: 400
---
flowchart LR
    subgraph frame0 ["model_complex"]
        n0("powerlaw_1<br/><small>&nbsp;</small>")
        n1("tbabs_1<br/><small>&nbsp;</small>")
        n3("blackbody_1<br/><small>&nbsp;</small>")
        n4("phabs_1<br/><small>&nbsp;</small>")
        n5("blackbody_2<br/><small>&nbsp;</small>")
    end
    style frame0 fill:#3b82f61f,stroke:#c3d6ee
    n2("spectrum<br/><small>&nbsp;</small>")
    n0 --- n1
    n1 --- n2
    n3 --- n4
    n4 --- n1
    n5 --- n2
    first[" "]
    last[" "]
    first ~~~ n0
    first ~~~ n0
    first ~~~ n3
    first ~~~ n3
    first ~~~ n5
    first ~~~ n5
    n2 ~~~ last
    n2 ~~~ last
    n2 ~~~ last
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#1f77b4,stroke-width:2px
    linkStyle 3 stroke:#1f77b4,stroke-width:2px
    linkStyle 4 stroke:#1f77b4,stroke-width:2px
    linkStyle 5,6,7,8,9,10,11,12,13 display:none
    classDef scaffold display:none
    class first,last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n2 output
```

## Setting the parameters

You can set each parameter when you create its component. There are three options:

- If you give a distribution, the parameter is free and this distribution is its prior.
- If you give a number, the parameter is fixed to this value.
- If you give the parameter of another component, the two components share this parameter.

```python
import numpyro.distributions as dist

src = (
    Tbabs(nh=dist.Uniform(0, 1))
    * (Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-5, 1e-2)) + Blackbody(kT=0.5))
).named("src")
```

The name given with `named` is used as a prefix for the names of the parameters, such as
`src.tbabs_1.nh` or `src.powerlaw_1.alpha`. By default, the components are numbered by
type, in the order they appear in the model. You can also name a component yourself. For
instance, with `Powerlaw(name="hard")`, the photon index is named `src.hard.alpha`.

## Redshift and lines

Every additive and multiplicative component accepts a `redshift` argument. When a redshift
is given, the parameters of the component are defined in the rest frame of the source, and
the spectrum is evaluated at $E(1+z)$. This is the convention used by the redshifted
models of XSPEC (`zpowerlw`, `zgauss`). If you want several components to share one
redshift, give them the same [`Param`][jaxspec.graph.param.Param].

```python
import numpyro.distributions as dist

from jaxspec.model import Gauss, Param, Powerlaw, Tbabs

z = Param(0.05, prior=dist.Uniform(0.0, 0.1))
source = Tbabs(nh=0.1) * Tbabs(nh=1.0, redshift=z) * (
    Powerlaw(redshift=z) + Gauss(El=6.4, sigma=0.05, redshift=z)
)
```

The flux of a redshifted source is also divided by $1+z$, because the photons emitted
during one second at the source are received over $1+z$ seconds. For instance, the `norm`
of a line is the number of photons per $\text{cm}^2$ and per second at the source. The
observed line therefore contains `norm` divided by $1+z$ photons per $\text{cm}^2$ and per
second.

The position of a line ([`Gauss`][jaxspec.model.additive.Gauss] or
[`Lorentz`][jaxspec.model.additive.Lorentz]) can be given as an energy, a wavelength or a
frequency. Its width can be given in the same unit as the position, or as a velocity.

```python
from jaxspec.model import Gauss, Lorentz

Gauss(El=6.4, sigma=0.05)  # an energy and a width in keV
Gauss(lambdal=12.13, sigma=0.01)  # a wavelength and a width in Å
Gauss(nul=1.55e18, sigma=1e16)  # a frequency and a width in Hz
Lorentz(lambdal=12.13, velocity=300.0)  # a width in km/s
```

The profile is Gaussian (or Lorentzian) in the variable used for the position. For
instance, a line defined with `lambdal` is Gaussian in wavelength. In every case, `norm`
is the total number of photons in the line. For a Lorentzian line, the width is the full
width at half maximum.

## From the model to the observations

A spectral model only gives a spectrum. To fit data, we need the number of counts expected
in each observation. To compute them, the spectrum is folded through the response of the
instrument and multiplied by the exposure. In `jaxspec`, these steps are described by a
[`Model`][jaxspec.forward.model.Model], which is a graph that you build path by path.

```python
from jaxspec.forward import Model, load_example_observations

observations = load_example_observations("NGC7793_ULX4_ALL")

model = Model()
for obs in observations.values():
    model.add(obs, src)
```

The [`add`][jaxspec.forward.model.Model.add] method adds the path that goes from `src` to
`obs`. By default, this path goes through `obs.response`, which is the response named in
the header of the observation. You can also write the same path node by node with
[`add_path`][jaxspec.forward.model.Model.add_path]:
`model.add_path(src, *obs.response, obs.exposure, obs.grouping, obs)`.

In JupyterLab, the graph is drawn when you display `model`. You can also get its
[mermaid](https://mermaid.js.org) code with `model.to_mermaid()`. In this drawing, the
spectral model is shown in a frame, and a single coloured line follows all its components
through the graph.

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
        n0("powerlaw_1<br/><small>on 2067 bins, 2394 bins</small>")
        n1("tbabs_1<br/><small>&nbsp;</small>")
        n7("blackbody_1<br/><small>on 2067 bins, 2394 bins</small>")
    end
    style frame0 fill:#3b82f61f,stroke:#c3d6ee
    n2("PN_arf<br/><small>2067 bins</small>")
    n3("PN_rmf<br/><small>2067 bins → 4096 channels</small>")
    n4("PN_exposure<br/><small>&nbsp;</small>")
    n5("PN_grouping<br/><small>4096 channels → 102 groups</small>")
    n6("PN<br/><small>102 groups</small>")
    n8("MOS1_arf<br/><small>2394 bins</small>")
    n9("MOS1_rmf<br/><small>2394 bins → 2400 channels</small>")
    n10("MOS1_exposure<br/><small>&nbsp;</small>")
    n11("MOS1_grouping<br/><small>2400 channels → 99 groups</small>")
    n12("MOS1<br/><small>99 groups</small>")
    n13("MOS2_arf<br/><small>2394 bins</small>")
    n14("MOS2_rmf<br/><small>2394 bins → 2400 channels</small>")
    n15("MOS2_exposure<br/><small>&nbsp;</small>")
    n16("MOS2_grouping<br/><small>2400 channels → 97 groups</small>")
    n17("MOS2<br/><small>97 groups</small>")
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
    n1 --- n13
    n13 --- n14
    n14 --- n15
    n15 --- n16
    n16 --- n17
    n7 --- n1
    first[" "]
    last[" "]
    first ~~~ n0
    first ~~~ n0
    first ~~~ n7
    first ~~~ n7
    n6 ~~~ last
    n6 ~~~ last
    n12 ~~~ last
    n12 ~~~ last
    n17 ~~~ last
    n17 ~~~ last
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
    linkStyle 17,18,19,20,21,22,23,24,25,26 display:none
    classDef scaffold display:none
    class first,last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n6,n12,n17 output
```

## Instrument effects

The calibration of an instrument is never perfect. To account for this in a fit, you can
add instrument effects in front of the response of an observation. These effects are
nodes of the graph that correct the effective area or the energy scale of the instrument:

- [`AreaFactor`][jaxspec.forward.instrument.AreaFactor] multiplies the effective area by a
  constant.
- [`AreaTilt`][jaxspec.forward.instrument.AreaTilt] multiplies the effective area by
  $(E / 1\,\mathrm{keV})^{\mathrm{slope}}$.
- [`EnergyShift`][jaxspec.forward.instrument.EnergyShift] shifts the energy scale.

The instrument of an observation is then given as a tuple, with the effects first and the
response last. The following example adds a constant factor and a shift of the energy
scale to one camera.

```python
from jaxspec.forward import AreaFactor, EnergyShift

mos1 = observations["MOS1"]
instrument = (
    EnergyShift("MOS1_shift", dist.Uniform(-0.05, 0.05)),
    AreaFactor("MOS1_area", dist.Uniform(0.8, 1.2)),
    *mos1.response,
)

model = Model()
model.add(observations["PN"], src)
model.add(mos1, src, instrument=instrument)
```

In the graph, the effects are drawn in front of the response of the camera.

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
        n7("blackbody_1<br/><small>on 2067 bins, 2419 bins (+0.1 keV)</small>")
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
    n7 --- n1
    first[" "]
    last[" "]
    first ~~~ n0
    first ~~~ n0
    first ~~~ n7
    first ~~~ n7
    n6 ~~~ last
    n6 ~~~ last
    n14 ~~~ last
    n14 ~~~ last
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
    linkStyle 14,15,16,17,18,19,20,21 display:none
    classDef scaffold display:none
    class first,last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n6,n14 output
```

The parameters of an effect are named after its node, here `MOS1_area.factor` and
`MOS1_shift.offset`. If you use the same node in two instruments, its parameters are
shared. For instance, two twin cameras can share a single `AreaTilt`.

Photon pile-up is an instrument effect too. [`Pileup`][jaxspec.forward.instrument.Pileup]
applies the model of Davis (2001), as the `pileup` model of XSPEC does. This node needs
the count rate in each energy bin. You therefore place it between the effective area and
the redistribution matrix: `instrument=(arf, Pileup(...), rmf)`, with
`arf, rmf = obs.response`. Each observation needs its own `Pileup` node.

Finally, `model.parameters` lists every parameter of the graph, with its prior or its
value.

## Build a custom component

`jaxspec` enables you to build custom components. This is useful if you want to build a
model with a component that is not implemented in `jaxspec`.

### Additive component

In this example, we will first build a component with a known analytical expression. Let's
assume we want to model the following function:

$$
\begin{align}
\mathcal{M}_\text{add}( E ) &= K \sin (E/E_0) \exp (-E/E_1)
\end{align}
$$

Using `jaxspec`, this is fairly easy. The only thing required is that every function should
be computable using `JAX` primitives. Since `JAX` implements most of the `numpy` functions
and a lot of `scipy` functions (see [here](https://jax.readthedocs.io/en/latest/jax.html)),
this should not be a problem in the simplest cases.

```python
import jax.numpy as jnp
from jaxspec.graph import param
from jaxspec.model import Param
from jaxspec.model.abc import AdditiveComponent

class MyComponent(AdditiveComponent):
    K: Param = param(0.5)
    E0: Param = param(1.0)
    E1: Param = param(1.0)

    def continuum(self, energy, *, K, E0, E1):
        return K * jnp.sin(energy / E0) * jnp.exp(-energy / E1)
```

Let's understand in depth this code snippet. First, we define a class that inherits from
[`AdditiveComponent`][jaxspec.model.abc.AdditiveComponent]. Then, we declare each parameter
with its default value using [`param`][jaxspec.graph.param.param]. The value of each
parameter is passed to the methods of the component as a keyword argument with the same
name. Finally, a component describes its spectrum with one of three methods:

- [`continuum`][jaxspec.model.abc.AdditiveComponent.continuum] gives the spectrum at given energies. The model integrates it numerically over each energy bin.
- [`integrated_continuum`][jaxspec.model.abc.AdditiveComponent.integrated_continuum] gives the flux in each energy bin directly.
- [`cumulative_continuum`][jaxspec.model.abc.AdditiveComponent.cumulative_continuum] gives a primitive of the spectrum. The model computes it once at each bin edge and takes the differences, which is exact and faster than integrating the continuum.

If you know the primitive of your spectrum, prefer `cumulative_continuum`. For our example
it is known, so the component can also be written as:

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

You can also define `continuum` together with one of the other two, for instance a smooth
continuum plus lines computed bin by bin: the model adds them. Just describe each part of
the spectrum only once.

To do a quick summary of what is required to build a custom component, we need to:

 1. Inherit from [`AdditiveComponent`][jaxspec.model.abc.AdditiveComponent]
 2. Declare the parameters to fit using [`param`][jaxspec.graph.param.param]
 3. Implement [`continuum`][jaxspec.model.abc.AdditiveComponent.continuum], [`integrated_continuum`][jaxspec.model.abc.AdditiveComponent.integrated_continuum] or [`cumulative_continuum`][jaxspec.model.abc.AdditiveComponent.cumulative_continuum]

And that's all. The newly created component is directly combinable with other components,
and can be used to build more complex spectral models.

```python
from jaxspec.model import Powerlaw, Tbabs

model = Tbabs() * (Powerlaw() + MyComponent())
```

```mermaid
---
config:
  layout: elk
  flowchart:
    defaultRenderer: elk
    wrappingWidth: 400
---
flowchart LR
    subgraph frame0 ["model"]
        n0("powerlaw_1<br/><small>&nbsp;</small>")
        n1("tbabs_1<br/><small>&nbsp;</small>")
        n3("mycomponent_1<br/><small>&nbsp;</small>")
    end
    style frame0 fill:#3b82f61f,stroke:#c3d6ee
    n2("spectrum<br/><small>&nbsp;</small>")
    n0 --- n1
    n1 --- n2
    n3 --- n1
    first[" "]
    last[" "]
    first ~~~ n0
    first ~~~ n0
    first ~~~ n3
    first ~~~ n3
    n2 ~~~ last
    n2 ~~~ last
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#1f77b4,stroke-width:2px
    linkStyle 3,4,5,6,7,8 display:none
    classDef scaffold display:none
    class first,last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n2 output
```

### Multiplicative component

Let's do the same implementation for a multiplicative component. In this example, we will
use the following analytical expression:

$$
\begin{align}
\mathcal{M}_\text{mul}( E ) &= | \cos(E/E_0) |
\end{align}
$$

The same logic applies: you must inherit from
[`MultiplicativeComponent`][jaxspec.model.abc.MultiplicativeComponent] and implement the
[`factor`][jaxspec.model.abc.MultiplicativeComponent.factor] method.

```python
from jaxspec.model.abc import MultiplicativeComponent

class MyFactor(MultiplicativeComponent):
    E0: Param = param(1.0)

    def factor(self, energy, *, E0):
        return jnp.abs(jnp.cos(energy / E0))
```

### Operator

An operator is a component that transforms a whole spectrum. A multiplicative component
can only rescale the flux at each energy, whereas an operator can also move flux from one
energy to another. These components are called convolution models in XSPEC. In this
example, we will write a Gaussian smoothing, which spreads the flux of each bin around
its centre with a Gaussian of width $\sigma$:

$$
\begin{align}
F_i^\text{out} &= \sum_j \left[ \Phi\left(\frac{E_{i+1} - \bar{E}_j}{\sigma}\right) - \Phi\left(\frac{E_i - \bar{E}_j}{\sigma}\right) \right] F_j^\text{in}
\end{align}
$$

where $F_j$ is the flux in bin $j$, $\bar{E}_j$ is the centre of this bin, $E_i$ and
$E_{i+1}$ are the bounds of bin $i$, and $\Phi$ is the cumulative distribution function
of the standard normal distribution. The term in brackets is the fraction of the flux of
bin $j$ that ends up in bin $i$.

```python
import equinox as eqx
import jax.numpy as jnp
import jax.scipy.stats as stats
from jaxspec.graph import extended, param
from jaxspec.model import Param
from jaxspec.model.abc import OperatorComponent

class MyGsmooth(OperatorComponent):
    sigma: Param = param(0.1)
    margin: float = eqx.field(static=True, default=0.5, kw_only=True)

    def input_grid(self, grid):
        return extended(grid, self.margin)

    def transform(self, flux, grid, *, sigma):
        edges = jnp.append(grid.e_low, grid.e_high[-1])
        middle = (grid.e_low + grid.e_high) / 2
        # share[i, j]: the part of the flux of bin j that lands in bin i
        share = jnp.diff(stats.norm.cdf(edges[:, None], loc=middle, scale=sigma), axis=0)
        return share @ flux
```

An operator inherits from [`OperatorComponent`][jaxspec.model.abc.OperatorComponent]
and defines two methods:

- [`transform`][jaxspec.model.abc.OperatorComponent.transform] computes the transformed
  spectrum. It receives the flux in each bin of an energy grid, the grid itself
  (`grid.e_low` and `grid.e_high` are the bounds of its bins), and the values of the
  parameters as keyword arguments. It returns the flux in each bin of the same grid.
- [`input_grid`][jaxspec.model.abc.OperatorComponent.input_grid] returns the energy grid
  on which the input flux must be computed to get a correct result on a given grid. By
  default, it returns the same grid. This method is needed because some flux can come from
  outside the grid. For instance, a line located just above the last bin is spread into
  this bin by the smoothing. In our example, the grid is extended by `margin` keV on both
  sides using [`extended`][jaxspec.graph.space.extended]. `jaxspec` then computes the flux
  on the extended grid, applies the operator, and reprojects the result onto the requested
  grid.

Note that `margin` is not a parameter of the model. It defines the energy grid, which is
built before the fit. It is therefore declared as a static field: its value is set when
the operator is created (`MyGsmooth(margin=1.0)`) and it cannot be fitted.

The following example shows why this margin is needed. A line at 8.1 keV smoothed by
0.1 keV should put 16 % of its flux below 8 keV. Without the margin, no flux reaches this
band.

```python
import numpy as np
from jaxspec.model import Gauss

edges = np.linspace(5.0, 8.0, 301)
line = Gauss(El=8.1, sigma=0.01, norm=1.0)

for margin in (0.5, 0.0):
    flux = (MyGsmooth(sigma=0.1, margin=margin) @ line).photon_flux(edges[:-1], edges[1:])
    print(f"margin {margin}: {flux.sum():.2f} photons/cm²/s between 5 and 8 keV")
# margin 0.5: 0.16 photons/cm²/s between 5 and 8 keV
# margin 0.0: 0.00 photons/cm²/s between 5 and 8 keV
```

An operator is applied with `@` to the expression written on its right, in the same way as
a multiplicative component is applied with `*`. For instance,
`Tbabs() * MyGsmooth() @ Gauss()` smooths the line and then absorbs it, while
`MyGsmooth() @ Tbabs() * Gauss()` absorbs the line and then smooths it. In the following
model, the operator only smooths the line, and the absorption is applied to both
components.

```python
from jaxspec.model import Powerlaw, Tbabs

src = (
    Tbabs(nh=dist.Uniform(0, 1))
    * (
        Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-5, 1e-2))
        + MyGsmooth(sigma=dist.Uniform(0, 0.5))
        @ Gauss(El=6.4, sigma=0.0, norm=dist.LogUniform(1e-7, 1e-4))  # a narrow line
    )
).named("src")

model = Model()
model.add(observations["PN"], src)
```

The graph of this model shows the energy grid used by each additive component. The power
law is computed on the 2067 bins of the response. The line is computed on 2150 bins, which
correspond to the same grid extended by 0.5 keV. After the operator, the
smoothed line is reprojected onto the bins of the response. You can get the same
information as text with `model.plan()`.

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
        n0("powerlaw_1<br/><small>on 2067 bins</small>")
        n1("tbabs_1<br/><small>&nbsp;</small>")
        n7("gauss_1<br/><small>on 2150 bins (+0.5 keV)</small>")
        n8("mygsmooth_1<br/><small>&nbsp;</small>")
    end
    style frame0 fill:#3b82f61f,stroke:#c3d6ee
    n2("PN_arf<br/><small>2067 bins</small>")
    n3("PN_rmf<br/><small>2067 bins → 4096 channels</small>")
    n4("PN_exposure<br/><small>&nbsp;</small>")
    n5("PN_grouping<br/><small>4096 channels → 102 groups</small>")
    n6("PN<br/><small>102 groups</small>")
    n0 --- n1
    n1 --- n2
    n2 --- n3
    n3 --- n4
    n4 --- n5
    n5 --- n6
    n7 --- n8
    n8 ---|"reprojected"| n1
    first[" "]
    last[" "]
    first ~~~ n0
    first ~~~ n0
    first ~~~ n7
    first ~~~ n7
    n6 ~~~ last
    n6 ~~~ last
    linkStyle 0 stroke:#1f77b4,stroke-width:2px
    linkStyle 1 stroke:#1f77b4,stroke-width:2px
    linkStyle 2 stroke:#1f77b4,stroke-width:2px
    linkStyle 3 stroke:#1f77b4,stroke-width:2px
    linkStyle 4 stroke:#1f77b4,stroke-width:2px
    linkStyle 5 stroke:#1f77b4,stroke-width:2px
    linkStyle 6 stroke:#1f77b4,stroke-width:2px
    linkStyle 7 stroke:#1f77b4,stroke-width:2px
    linkStyle 8,9,10,11,12,13 display:none
    classDef scaffold display:none
    class first,last scaffold
    classDef default fill:transparent,stroke:#9aa5b1
    classDef output fill:#c9a2274d,stroke:#c9a227,stroke-width:2px
    class n6 output
```

`jaxspec` already provides three operators:

- [`Gsmooth`][jaxspec.model.operators.Gsmooth] is the Gaussian smoothing of this example,
  with a width that can vary with energy as in XSPEC.
- [`Vbroad`][jaxspec.model.operators.Vbroad] is a velocity broadening.
- [`Zashift`][jaxspec.model.operators.Zashift] applies a redshift to a whole expression.

The last two operators multiply the energy of each photon by a factor. In a grid that is
uniform in $\ln E$ ([`log_grid`][jaxspec.graph.space.log_grid]), this transformation is
the same shift at every energy, so these operators use such a grid as their `input_grid`.
