# Migrating to 0.5

`jaxspec` 0.5 changes how a fit is described. In 0.4 you gave a fitter a spectral
model, a prior dictionary and observations, and the fitter assembled everything. In 0.5
you assemble it yourself, as a graph: each component, response and observation is a
node, and you add the paths from the spectral models to the observations. Priors are
given with the parameters, or later with `set_parameters`.

There is no compatibility layer: this page lists what to change.

## A fit, before and after

=== "0.4"

    ```python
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

## Where things are

| 0.4 | 0.5 |
|---|---|
| `jaxspec.model.additive`, `jaxspec.model.multiplicative` | the same, and every component is also in `jaxspec.model` |
| `ObsConfiguration`, `Observation`, `Instrument` (`jaxspec.data`) | [`Observation`][jaxspec.forward.observation.Observation] and [`load_response`][jaxspec.forward.response.load_response], which gives a [`Response`][jaxspec.forward.response.Response]: the ARF and the RMF (`jaxspec.forward`) |
| `load_example_obsconf` | [`load_example_observations`][jaxspec.forward.observation.load_example_observations] |
| `BayesianModel`, `ForwardModel` | [`Model`][jaxspec.forward.model.Model] |
| `fakeit_for_multiple_parameters` | [`fakeit`][jaxspec.forward.model.fakeit], which returns one array per observation |
| `InstrumentModel(gain=ConstantGain())` | [`AreaFactor`][jaxspec.forward.instrument.AreaFactor], a node of the instrument: `model.add(obs, src, instrument=(AreaFactor("MOS1_area", prior), *obs.response))` |
| `InstrumentModel(shift=ConstantShift())` | [`EnergyShift`][jaxspec.forward.instrument.EnergyShift], a node of the instrument, before the response |
| an energy-dependent normalisation (the 0.5 `Tilt` effect) | [`AreaTilt`][jaxspec.forward.instrument.AreaTilt], a factor (E / 1 keV)^slope, a node of the instrument |
| `energy_grid=...` | a node with a grid of its own in the path, `Node(name="fine", space=EnergyGrid.from_edges(...))`, from `jaxspec.graph` |
| `SpectralModelBackground` | [`model.add_background(obs, bkg, bkg_model)`][jaxspec.forward.model.Model.add_background]: two contributions of the background model, `model.add(bkg, bkg_model)` and `model.add(obs, bkg_model, obs.background_scale(bkg))` |
| `SubtractedBackground` | `model.add_background(obs, bkg)`, with `bkg` grouped like `obs` (`Observation.from_file(..., grouping=obs.grouping)`) |
| `BackgroundWithError` | `model.add_background(obs, bkg, prior)`: one free count per group, with the prior you give (0.4 used `Gamma(counts + 1, 1)`) |
| prior dictionary | priors given to the parameters, or [`model.set_parameters`][jaxspec.forward.model.Model.set_parameters] |
| `TiedParameter` (equal values) | the same parameter in both components, e.g. `Tbabs(nh=src.tbabs_1.nh)` |
| `"...[*]"` and `"...[obs]"` keys | one model per observation, sharing what they have in common |
| callable priors, `joint_prior_factory` | your own NumPyro model: `MCMCFitter(model, numpyro_model=...)` |
| `jaxspec.analysis.results.FitResult` | [`FitResult`][jaxspec.result.FitResult], from `jaxspec.result` |
| `jaxspec.analysis.compare.plot_corner_comparison` | [`plot_corner_comparison`][jaxspec.plot.plot_corner_comparison], from `jaxspec.plot` with the other plots |
| `bayesian_model.prior_predictive_coverage()` | `jaxspec.plot.prior_predictive_coverage(model)` |
| `result.plot_ppc(plot_components=True, plot_background=False)` | `result.plot_ppc(components=True)`, with `background=` the names of the sources drawn summed as the background, or [`plot_ppc(result, name, ax=...)`][jaxspec.plot.plot_ppc] for one observation in your own axes |
| `plot_ppc(alpha_envelope=, style=, title=, figsize=, x_lims=)` | set them on the figure it returns, or draw into your own axes |
| `obs.plot_counts()` | [`plot_counts(obs)`][jaxspec.plot.plot_counts], from `jaxspec.plot` |
| `jaxspec.model.list` | `jaxspec.model.additive.__all__` and `jaxspec.model.multiplicative.__all__` |
| `jaxspec.util.integrate`, `jaxspec.util.misc`, `jaxspec.util.abundance.element_data` | removed |
| `NSatmos.interp_flux_func`, `build_inference_data(consolidate_samples=)`, `find_file_or_compressed_in_dir` | removed |
| `DataPHA(..., flags=)`, `DataPHA.channel`, `.backfile`, `.respfile`, `.ancrfile` | `DataPHA(counts, exposure, grouping, quality, backscal, areascal, net)`; `data_path_finder(path)` gives the files named in the header |

What an `ObsConfiguration` held is now on the observation and its response:

| 0.4 | 0.5 |
|---|---|
| `obsconf.in_energies` | `obs.in_energies`, the bounds of the energy bins of `obs.response.grid` |
| `obsconf.out_energies` | `obs.out_energies`, the bounds of the kept groups `obs.groups` |
| `obsconf.folded_counts` | `obs.grouped_counts` |
| `obsconf.exposure` | `obs.exposure_time` |
| `obsconf.area` | `obs.response.arf.area` |
| `obsconf.redistribution` | `obs.response.rmf.redistribution` |
| `obsconf.grouping` | `obs.grouping`, a node; `obs.grouping.sparse` is its matrix, one row per kept group |
| `obsconf.transfer_matrix` | built by the `Model` for each path, from the grouping, the response and the exposure |
| `obsconf.folded_background` | `obs.grouping.sparse @ bkg.counts`, with `bkg` the background observation |
| `obsconf.folded_backratio` | `obs.background_scale(bkg)`, the ratio of their `BACKSCAL`; the exposure and `AREASCAL` of each observation apply on its own side |
| `ObsConfiguration.mock_from_instrument` | [`Observation.mock`][jaxspec.forward.observation.Observation.mock] |

## Parameters

A parameter is set when the component is created:

- a distribution makes it free, with that prior;
- a number fixes it;
- the parameter of another component shares it, e.g. `Tbabs(nh=src.tbabs_1.nh)`;
- nothing leaves it at its default value, which a fit refuses until you give it a
  prior or a value.

Afterwards, set them on the model, by name or with `*` patterns, or on a component, by
their local names:

```python
model.set_parameters({"src.powerlaw_*.norm": dist.LogUniform(1e-5, 1e-2)})
model.set_parameters({"src.tbabs_1.nh": 0.1})
src.powerlaw_1.set_parameters({"alpha": dist.Uniform(0, 5)})
```

The change is made on the parameter itself: every model built on the component sees it.

## Names

Names come from the objects: `.named("src")` or `name="..."`. Without a name, a
spectral model is called `model_1`, `model_2`, and so on, and an observation `obs`.

| 0.4 | 0.5 |
|---|---|
| `spectrum.powerlaw_1.alpha` | `src.powerlaw_1.alpha` (the name of the spectral model) |
| `forward.spectrum.MOS1.powerlaw_1.norm` (from `[*]`) | the parameter of the model added to MOS1, e.g. `src_MOS1.powerlaw_1.norm` |
| `forward.instrument.MOS1.gain.factor` | after the node, e.g. `MOS1_area.factor` |
| `observed.PN`, `observed_background.PN` | `observed.PN`, `observed.<name of the background observation>` |
| `derived.photon_flux_0.5_2.0` | `derived.src.photon_flux_0.5_2` |
| `data_0`, `data_1`, ... | the name of the observation |

Parameters no longer carry an observation axis: a parameter used by three observations
is one parameter.

## Behaviour changes

1. **One object, one set of parameters.** Using the same component or model on several
   observations shares its parameters. In 0.4, each observation had its own copy.
2. **One use, one contribution.** A spectral model is the set of its paths, one per
   additive component: `model.forward(components=True)` gives one entry per contribution,
   `<observation>/<model>/<component>`. `p + p` is counted twice, as `powerlaw_1` and
   `powerlaw_1#2`, and `c * c * p` applies `c` twice.
3. **Backgrounds are observations.** A background spectrum has its own response,
   exposure and grouping, and a model of the background is fitted to its counts and to
   those of the source, scaled by the ratio of their `BACKSCAL`. The normalisations of a
   0.4 `SpectralModelBackground` therefore mean something else.
4. **Values.** `photon_flux(params=...)`, `forward` and `fakeit` refuse unknown names,
   accept incomplete values and use the value of the missing parameters, and take a
   value for a fixed parameter too.
5. **Variational inference** draws from the fitted posterior of the guide, which fixes
   the Laplace approximation (its draws were all at the maximum).
6. **APEC** refuses an energy grid known only inside a compiled function: build the model
   on the grid first, as the forward model does.
7. **Plots.** The posterior predictive plots show counts per second and per keV by default
   (`y_type="countrate_density"`; 0.4 divided by the effective area too). The residuals
   are $(D - \mu)/\sigma$, with $\mu$ and $\sigma$ the mean and the standard deviation
   of the posterior predictive counts (0.4 divided by the 16-84 % width, twice
   $\sigma$), and the components show the posterior of their expected counts, without
   Poisson noise. The plotting functions return their figures without showing them.
8. **Table models.** `energy_band` must cover the energy grid of the response, not only
    the fit band, and `z` or `escale` are refused when the file does not declare them.
    APEC's `velocity` needs `broadening=True`.
9. **Composition.** `+` refuses a term without an additive component
    (`Tbabs() + Powerlaw()`; use `*`), a convolution applies to what is written on its
    right (`Gsmooth() * line`; `line * Gsmooth()` is refused), and `name=` names a
    component: `Powerlaw(name="hard")` gives `src.hard.alpha`.
10. **Luminosity.** `FitResult.luminosity` integrates an observer-frame band as given
    (0.4 shifted it by 1+z). With `observer_frame=False`, the band is in the source frame,
    as in XSPEC `lumin`.
11. **Results.** `input_parameters` raises for a free parameter missing from the
    posterior. With your own NumPyro model, record every value you give to
    `model.forward` under its parameter's name (sampled, or `numpyro.deterministic`).
12. **Data.** `AREASCAL` multiplies the expected counts, counts computed from a `RATE`
    column or a NET spectrum are rounded instead of truncated, a NET spectrum needs its
    background file, and `GROUPING = 0` makes a group of its own channel. `F_CHAN` numbers
    channels as `EBOUNDS` does, and a response that includes the area (an RSP) refuses an
    ARF on top of it.
13. **Models that give other numbers than 0.4.** `Zedge` follows the XSPEC formula,
    `Lorentz` and `Zgauss` are integrated exactly in each bin, `NSatmos` interpolates its
    table like XSPEC and gives zero outside it, and `Phabs` and `Wabs` extrapolate their
    cross-sections outside 0.1-20 keV.
14. **Energy shifts.** An [`EnergyShift`][jaxspec.forward.instrument.EnergyShift] moves the
    flux computed on the grid of the source: a feature narrower than one of its bins, such
    as an absorption edge, moves by whole bins (0.4 integrated the model on the shifted
    bins). To move it finely, give the source a finer grid, a node with a grid of its own
    before the instrument.

## Not yet in 0.5

- Pile-up.
- Parameters computed from others (links).
- The comparisons of every model against XSPEC.
- Default priors: every free parameter needs one.
