# Migrating to 0.5

`jaxspec` 0.5 changes how a fit is described. In 0.4 you gave a fitter a spectral
model, a prior dictionary and observations, and the fitter assembled everything. In 0.5
you assemble it yourself, as a graph: each spectral model, response, calibration
constant and observation is a node, and you add the paths from the models to the
observations. Priors are given with the parameters, or later in a parameter table.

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
| `ObsConfiguration`, `Observation`, `Instrument` (`jaxspec.data`) | [`Observation`][jaxspec.forward.observation.Observation] and [`load_response`][jaxspec.forward.response.load_response], which gives an [`Instrument`][jaxspec.forward.response.Instrument] (`jaxspec.forward`) |
| `load_example_obsconf` | [`load_example_observations`][jaxspec.forward.observation.load_example_observations] |
| `BayesianModel`, `ForwardModel` | [`Model`][jaxspec.forward.model.Model] |
| `fakeit_for_multiple_parameters` | [`fakeit`][jaxspec.forward.model.fakeit], which returns one array per observation |
| `InstrumentModel(gain=ConstantGain(), shift=ConstantShift())` | [`Instrument(obs.response, ConstantGain(...), ConstantShift(...))`][jaxspec.forward.response.Instrument], given to `model.add` |
| `energy_grid=...` | an [`EnergyGrid`][jaxspec.forward.grid.EnergyGrid] added to a path |
| `SubtractedBackground`, `BackgroundWithError`, `SpectralModelBackground` | [`model.add_background`][jaxspec.forward.model.Model.add_background] with `"fixed"`, `None` or `"own"` |
| prior dictionary | priors given to the parameters, or [`model.parameters`][jaxspec.model.parameters.Parameters] |
| `TiedParameter` | `model.parameters.link(...)` |
| `"...[*]"` and `"...[obs]"` keys | one model per observation, sharing what they have in common |
| callable priors, `joint_prior_factory` | your own NumPyro model: `MCMCFitter(model, numpyro_model=...)` |
| `jaxspec.analysis.results.FitResult` | [`FitResult`][jaxspec.result.FitResult], from `jaxspec.result` |
| `jaxspec.analysis.compare.plot_corner_comparison` | [`plot_corner_comparison`][jaxspec.plot.plot_corner_comparison], from `jaxspec.plot` with the other plots |
| `bayesian_model.prior_predictive_coverage()` | `jaxspec.plot.prior_predictive_coverage(model)` |
| `result.plot_ppc(plot_components=True, plot_background=False)` | `result.plot_ppc(components=True, background=False)`, or [`plot_ppc(result, name, ax=...)`][jaxspec.plot.plot_ppc] for one observation in your own axes |
| `plot_ppc(alpha_envelope=, style=, title=, figsize=, x_lims=)` | set them on the figure it returns, or draw into your own axes |
| `obs.plot_counts()` | [`plot_counts(obs)`][jaxspec.plot.plot_counts], from `jaxspec.plot` |
| `PileupModel` | the effect [`Pileup`][jaxspec.model.instrument.Pileup] of an `Instrument` |
| `GainModel`, `ShiftModel` | an [`InstrumentEffect`][jaxspec.model.instrument.InstrumentEffect] redefining `gain` or `shift` |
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
| `obsconf.grouping` | `obs.grouping`, one row per kept group |
| `obsconf.transfer_matrix` | built by the `Model` for each path, from the grouping, the response and the exposure |
| `obsconf.folded_background` | `obs.grouping @ bkg.counts`, with `bkg` the background observation |
| `obsconf.folded_backratio` | `obs.background_ratio(bkg)`, per channel |
| `ObsConfiguration.mock_from_instrument` | [`Observation.mock`][jaxspec.forward.observation.Observation.mock] |

## Parameters

A parameter is set when the component is created:

- a distribution makes it free, with that prior;
- a number fixes it;
- the parameter of another component shares it, e.g. `Tbabs(nh=src.tbabs_1.nh)`;
- nothing leaves it at its default value, which a fit refuses until you give it a
  prior or a value.

Afterwards, use the parameter table of the model:

```python
model.parameters.set_priors({"src.powerlaw_*.norm": dist.LogUniform(1e-5, 1e-2)})
model.parameters.fix("src.tbabs_1.nh", value=0.1)
model.parameters.link("src.powerlaw_2.alpha", lambda a: 0.5 * a, "src.powerlaw_1.alpha")
```

## Names

Names come from the objects: `.named("src")` or `name="..."`. Without a name, a
spectral model is called `model_1`, an observation `obs_1`, and so on.

| 0.4 | 0.5 |
|---|---|
| `spectrum.powerlaw_1.alpha` | `src.powerlaw_1.alpha` (the name of the spectral model) |
| `forward.spectrum.MOS1.powerlaw_1.norm` (from `[*]`) | the parameter of the model added to MOS1, e.g. `src_MOS1.powerlaw_1.norm` |
| `forward.instrument.MOS1.gain.factor` | after the instrument, e.g. `MOS1_cal.constantgain_1.factor` |
| `forward.background.PN.countrate` | `PN_background.counts` |
| `observed.PN`, `observed_background.PN` | `observed.PN`, `observed.<name of the background observation>` |
| `derived.photon_flux_0.5_2.0` | `derived.src.photon_flux_0.5_2` |
| `data_0`, `data_1`, ... | the name of the observation |

Parameters no longer carry an observation axis: a parameter used by three observations
is one parameter.

## Behaviour changes

1. **One object, one set of parameters.** Using the same component or model on several
   observations shares its parameters. In 0.4, each observation had its own copy.
2. **One object, one name.** `p + p` is counted twice and has a single branch,
   `powerlaw_1`.
3. **Backgrounds are observations.** A background with its own model (`"own"`) has its
   own response, exposure and grouping, and its model is fitted to its own counts. The
   normalisations of a 0.4 `SpectralModelBackground` therefore mean something else.
4. **Shifts act on the model.** With a custom energy grid, a `ConstantShift` now shifts
   the model before it is resampled on the response grid, which changes the result by
   up to a few 0.1 %.
5. **Pile-up** acts on everything entering its instrument. Shown per branch (e.g. the
   components of `plot_ppc`), each branch receives its share of the piled-up spectrum;
   0.4 piled up each branch alone. A gain applies before the pile-up; 0.4 applied it
   after. Events piled up above the top of the response grid are lost; 0.4 wrapped them
   around to the lowest energies.
6. **Values.** `photon_flux(params=...)` refuses unknown names; `forward` and `fakeit`
   accept incomplete values and use the initial value of the missing parameters. A fixed
   parameter can only be given its own value: change it in `model.parameters`. Only a
   spectral model on its own (`photon_flux`, `energy_flux`, `integrated_flux`) takes any
   value for its fixed parameters.
7. **Variational inference** draws from the fitted posterior of the guide, which fixes
   the Laplace approximation (its draws were all at the maximum).
8. **APEC** refuses an energy grid known only inside a compiled function: build the model
   on the grid first, as the forward model does.
9. **Plots.** The posterior predictive plots show counts per second and per keV by default
   (`y_type="countrate_density"`; 0.4 divided by the effective area too). The residuals
   are $(D - \mu)/\sigma$, with $\mu$ and $\sigma$ the mean and the standard deviation
   of the posterior predictive counts (0.4 divided by the 16-84 % width, twice
   $\sigma$), and the components show the posterior of their expected counts, without
   Poisson noise. The plotting functions return their figures without showing them.
10. **Table models.** `energy_band` must cover the energy grid of the response, not only
    the fit band, and `z` or `escale` are refused when the file does not declare them.
    APEC's `velocity` needs `broadening=True`.
11. **Composition.** `+` refuses a term without an additive component
    (`Tbabs() + Powerlaw()`; use `*`), the same factor used twice applies twice
    (`c * c * p`), and `name=` names a component: `Powerlaw(name="hard")` gives
    `src.hard.alpha`.
12. **Latent background** (`add_background(obs, bkg, None)`). The fitted counts get a weak
    prior: an exponential of mean counts + 1. 0.4 used `Gamma(counts + 1, 1)`, which counted
    the measured background twice: the background uncertainties are about √2 wider.
13. **Luminosity.** `FitResult.luminosity` integrates an observer-frame band as given
    (0.4 shifted it by 1+z). With `observer_frame=False`, the band is in the source frame,
    as in XSPEC `lumin`.
14. **Results.** `input_parameters` raises for a free parameter missing from the
    posterior. With your own NumPyro model, record every value you give to
    `model.forward` under its parameter's name (sampled, or `numpyro.deterministic`).
15. **Data.** `AREASCAL` multiplies the expected counts, counts computed from a `RATE`
    column or a NET spectrum are rounded instead of truncated, a NET spectrum needs its
    background file, and `GROUPING = 0` makes a group of its own channel. `F_CHAN` numbers
    channels as `EBOUNDS` does, and a response that includes the area (an RSP) refuses an
    ARF on top of it.
16. **Models that give other numbers than 0.4.** `Zedge` follows the XSPEC formula,
    `Lorentz` and `Zgauss` are integrated exactly in each bin, `NSatmos` interpolates its
    table like XSPEC and gives zero outside it, and `Phabs` and `Wabs` extrapolate their
    cross-sections outside 0.1-20 keV.

## Not yet in 0.5

- The comparisons of every model against XSPEC.
- Default priors: every free parameter needs one.
