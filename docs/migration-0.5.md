# Migrating to 0.5

`jaxspec` 0.5 changes the way a fit is described. In 0.4, you gave a spectral model, a
prior dictionary and observations to a fitter, and the fitter assembled everything. In
0.5, you build the forward model yourself as a graph. Each component, response and
observation is a node of this graph, and you add the paths from the spectral models to
the observations. The priors are given when the parameters are created, or later with
`set_parameters`.

There is no compatibility layer between the two versions. This page shows the main
changes to make in your code. Note that `jaxspec` 0.5 needs Python 3.12 or later, and
ArviZ 1.

## A fit, before and after

=== "0.4"

    ```python
    import numpyro.distributions as dist

    from jaxspec.data import ObsConfiguration
    from jaxspec.fit import MCMCFitter
    from jaxspec.model.additive import Powerlaw
    from jaxspec.model.multiplicative import Tbabs

    obs = ObsConfiguration.from_pha_file("pn.pha", low_energy=0.5, high_energy=8)
    prior = {
        "spectrum.tbabs_1.nh": dist.Uniform(0, 1),
        "spectrum.powerlaw_1.alpha": dist.Uniform(0, 5),
        "spectrum.powerlaw_1.norm": dist.LogUniform(1e-5, 1e-2),
    }
    result = MCMCFitter(Tbabs() * Powerlaw(), prior, obs).fit()
    ```

=== "0.5"

    ```python
    import numpyro.distributions as dist

    from jaxspec.fit import MCMCFitter
    from jaxspec.forward import Model, Observation
    from jaxspec.model import Powerlaw, Tbabs

    obs = Observation.from_file("pn.pha", band=(0.5, 8), name="PN")
    src = (
        Tbabs(nh=dist.Uniform(0, 1))
        * Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-5, 1e-2))
    ).named("src")

    model = Model()
    model.add(obs, src)  # the response is read from the header of the file
    result = MCMCFitter(model).fit()
    ```

## Parameters

A parameter is set when its component is created:

- If you give a distribution, the parameter is free and this distribution is its prior.
- If you give a number, the parameter is fixed to this value.
- If you give the parameter of another component, both components share this parameter,
  e.g. `Tbabs(nh=src.tbabs_1.nh)`.
- If you give nothing, the parameter keeps its default value. A fit does not accept a
  parameter left at its default value: you must first give it a prior or a value.

You can also set the parameters afterwards. On the model, use their names or patterns
with `*`. On a component, use the names of its own parameters.

```python
model.set_parameters({"src.powerlaw_*.norm": dist.LogUniform(1e-5, 1e-2)})
model.set_parameters({"src.tbabs_1.nh": 0.1})
src.powerlaw_1.set_parameters({"alpha": dist.Uniform(0, 5)})
```

The parameter itself is modified. As a result, the change applies to every model built
with this component.

## Your own components

Components are no longer Flax NNX modules. You declare each parameter as a field of the
class with [`param`][jaxspec.graph.param.param], and the methods of the component receive
the value of each parameter as a keyword argument with the same name.

=== "0.4"

    ```python
    import flax.nnx as nnx
    import jax.numpy as jnp

    from jaxspec.model.abc import AdditiveComponent

    class MyComponent(AdditiveComponent):
        def __init__(self):
            self.K = nnx.Param(0.5)
            self.E0 = nnx.Param(1.0)

        def continuum(self, energy):
            return self.K * jnp.exp(-energy / self.E0)
    ```

=== "0.5"

    ```python
    import jax.numpy as jnp

    from jaxspec.graph import param
    from jaxspec.model import Param
    from jaxspec.model.abc import AdditiveComponent

    class MyComponent(AdditiveComponent):
        K: Param = param(0.5)
        E0: Param = param(1.0)

        def continuum(self, energy, *, K, E0):
            return K * jnp.exp(-energy / E0)
    ```

The same applies to `integrated_continuum` and to the `factor` of a multiplicative
component. An additive component can also give a primitive of its spectrum with
`cumulative_continuum`. See [Model building made easy](examples/build_model.md) for the
details.

## Names

The names come from the objects, and are set with `.named("src")` or `name="..."`.
Without a name, a spectral model is called `model_1`, `model_2`, and so on, and an
observation is called `obs`.

| 0.4 | 0.5 |
|---|---|
| `spectrum.powerlaw_1.alpha` | `src.powerlaw_1.alpha`, where `src` is the name of the spectral model |
| `forward.spectrum.MOS1.powerlaw_1.norm` (from `[*]`) | the parameter of the model added to MOS1, e.g. `src_MOS1.powerlaw_1.norm` |
| `forward.instrument.MOS1.gain.factor` | named after the node, e.g. `MOS1_area.factor` |
| `observed.PN`, `observed_background.PN` | `observed.PN`, and `observed.<name of the background observation>`, e.g. `observed.PN_bkg` for the background given by `obs.background()` |
| `derived.photon_flux_0.5_2.0` | `derived.src.photon_flux_0.5_2` |
| `data_0`, `data_1`, ... | the name of the observation |

The parameters no longer have an observation axis. A parameter used by three
observations is a single parameter.

## Behaviour changes

1. **One object, one set of parameters.** If you use the same component or model on
   several observations, these observations share its parameters. In 0.4, each
   observation had its own copy.
2. **One use, one contribution.** A component used twice is counted twice: `p + p` gives
   two contributions, and `c * c * p` applies `c` twice.
3. **Backgrounds are observations.** A background spectrum has its own response, exposure
   and grouping. `model.add_background(obs, bkg)` fixes its counts,
   `add_background(obs, bkg, prior)` frees them, and `add_background(obs, bkg, model)`
   fits a model to both regions. The normalisations of a 0.4 background model do not have
   the same meaning in 0.5.
4. **Composition.** `+` adds spectra only: `(Tbabs() + c) * Powerlaw()` raises an error.
   An operator applies with `@` to the expression on its right, as in `Vbroad() @ line`.
5. **Fluxes and luminosity.** `FitResult.flux(e_min, e_max, unit)` replaces `photon_flux`
   and `energy_flux`. `FitResult.luminosity` takes its band in the source frame, as XSPEC
   `lumin` does, and `frame="observer"` integrates the band as given.
6. **Plots.** The plots are in `jaxspec.plot`, and they return their figures without
   showing them. By default, the posterior predictive plots show counts per second and per
   keV. The residuals are given in units of the standard deviation of the posterior
   predictive counts, which is half the 16–84 % width used in 0.4.
7. **Models that give other numbers than 0.4.** Every additive and multiplicative
   component takes a `redshift` argument, which follows the convention of XSPEC:
   `Zgauss`, `zTbabs` and `Zedge` become `Gauss(redshift=z)`, `Tbabs(redshift=z)` and
   `Edge(redshift=z)`. A redshifted line contains $\text{norm}/(1+z)$ photons, instead of
   $\text{norm}/(1+z)^2$ in 0.4. The
   [changelog](https://github.com/renecotyfanboy/jaxspec/blob/main/CHANGELOG.md) lists
   the other models whose numbers changed.
8. **Data.** jaxspec reads a `RATE` column and a NET spectrum. A spectrum that is not made
   of counts is fitted with a Gaussian likelihood:
   `Observation.from_file(path, likelihood="gaussian")`. A file that departs from the OGIP
   standards but can still be read raises an
   [`OGIPWarning`][jaxspec.data.ogip.OGIPWarning], which says what was assumed.
9. **Nested sampling.** [`NSFitter`][jaxspec.fit.NSFitter] uses `blackjax`, through `blackro`,
   instead of `jaxns`. Install it with `pip install blackro`. The options of the sampler are
   given with `nss_kwargs`, which replaces `termination_kwargs` and `constructor_kwargs`.

## Not yet in 0.5

- Parameters computed from others (links).
- The comparisons of every model against XSPEC.
- Default priors: every free parameter needs one.
