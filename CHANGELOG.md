# Changelog

All notable changes to jaxspec are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.5.0] — unreleased

This is another **breaking** release. The forward model is now an explicit graph of nodes,
and the components are Equinox modules instead of Flax NNX modules. There is no
compatibility layer: [Migrating to 0.5](docs/migration-0.5.md) shows the main changes to
make in your code.

### Added

- Every additive and multiplicative component takes a `redshift` argument, e.g.
  `Powerlaw(redshift=z)` or `Tbabs(redshift=z)`, with the convention of the redshifted
  models of XSPEC. A `Param` given to several components is a single redshift.
- `Gauss` and `Lorentz` describe a line in energy (`El`, in keV), in wavelength (`lambdal`,
  in Å) or in frequency (`nul`, in Hz). The width of the line is `sigma`, in the unit of the
  position, or `velocity`, in km/s.
- Operators, which move flux from one energy to another: `Gsmooth` and `Zashift`, as the
  XSPEC models `gsmooth` and `zashift`, and `Vbroad`, a velocity broadening. An operator
  applies with `@` to the expression on its right, e.g. `Tbabs() * Vbroad() @ Gauss()`. Your
  own operators inherit from `OperatorComponent`.
- Lots. `model.lot(observations, name=...)` fits with a single model several observations
  that share a grouping and a redistribution matrix, such as a time series or an image.
  `lot.each(prior)` gives a parameter one value per observation, and `lot[7]` returns an
  observation of the lot. The backgrounds of a lot are a lot along it (`along=lot`) or a
  single observation.
- A Gaussian likelihood, for spectra that are not counts, such as pulsed spectra.
  `Observation.from_file(path, likelihood="gaussian")` uses the `STAT_ERR` column of the
  file. Counts and spectra with errors can be fitted together.
- `obs.background()` reads the background file named in the header of an observation, or the
  file you give, and gives it the response and the groups of the observation.
- `load_responses(rmf, arf)` reads a response file with several matrices, such as the
  extra-large response of XRISM/Resolve. With `model.add(..., label=...)`, a source reaches
  an observation through each matrix.
- `Observation.from_file(grouping=...)` groups a spectrum like another one.
- `OGIPWarning`, in `jaxspec.data`. A file that departs from the OGIP standards but can
  still be read raises this warning, which states the assumption. [Reading OGIP
  files](docs/dev/ogip-input-validation.md) lists every case next to the behaviour of XSPEC.
- Results are read by giving the object they concern: `result.predictive.of(obs)`,
  `result.predictive.of(lot[7])` or `result.posterior.of(param)`. `.total()` sums them over
  the observations.
- `FitResult.flux` and `FitResult.luminosity` take a `model=` argument, which is any
  expression of the components of the fit. For instance, `result.luminosity(0.3, 10,
  redshift=z, model=disk_1 + disk_2)` gives the unabsorbed luminosity of two components.
  `luminosity` also accepts a parameter of the fit as `redshift=`.
- Plot functions in `jaxspec.plot`, which draw into the axes you give them: `plot_counts`,
  `plot_model`, `plot_residuals` and `plot_ppc`.
- `Model.to_mermaid()` draws the graph of the model. In JupyterLab, a `Model` displays its
  graph.
- Objects are displayed with treescope. The counts, the effective area and the
  redistribution matrix are interactive figures.
- Example analyses in the documentation: the pulse-by-pulse spectroscopy of 4U 1538-52, the
  three EPIC cameras on NGC 7793 ULX-4, and the XRISM/Resolve spectrum of the Perseus
  cluster. Pages for developers describe the graph engine.

### Changed

- The fit is described as a graph. A `jaxspec.forward.Model` holds the paths from the
  spectral models to the observations, which you add with `model.add(obs, src)`.
  `BayesianModel`, `ForwardModel`, `ObsConfiguration` and the 0.4 `Instrument` are removed.
- A response is a `Response(arf, rmf)` (`obs.response`, `load_response`). The effects of an
  instrument are nodes placed before its response: `AreaFactor` (cross-normalisation),
  `AreaTilt` and `EnergyShift`. You give them with `model.add(obs, src, instrument=(...))`.
  They replace `InstrumentModel`, `GainModel` and `ShiftModel`. The pile-up is a node too,
  between the effective area and the redistribution matrix:
  `instrument=(arf, Pileup("ACIS_pileup", frame_time=3.2, frac_expo=1.0), rmf)`. It replaces
  `PileupModel`, and an event piled up above the top of the energy grid is now lost, where
  0.4 recorded it at the bottom of the grid.
- Components are Equinox modules instead of Flax NNX modules. A component declares each
  parameter as a field with `param(default)`, and its methods receive the values of the
  parameters as keyword arguments. jaxspec depends on Equinox and treescope instead of Flax.
- Parameters are set on the components: a distribution makes a parameter free, a number
  fixes it, and the parameter of another component shares it. `set_parameters` sets them
  later, by name or with a `*` pattern. The prior dictionary, `TiedParameter` and
  `joint_prior_factory` are removed. Your own NumPyro model replaces them:
  `MCMCFitter(model, numpyro_model=...)`.
- Names come from the objects: `spectrum.powerlaw_1.alpha` becomes
  `<model>.powerlaw_1.alpha`. Parameters no longer have an observation axis, and a component
  used on several observations shares its parameters.
- Backgrounds are observations, with their own response, exposure and grouping.
  `add_background(obs, bkg)` replaces `SubtractedBackground`, `add_background(obs, bkg,
  prior)` replaces `BackgroundWithError`, and `add_background(obs, bkg, model)` fits a model
  to both regions. Free background counts take the prior you give, while 0.4 used
  `Gamma(counts + 1, 1)`.
- ArviZ 1 and Python 3.12 to 3.14. `FitResult.inference_data` is an xarray `DataTree`, with
  the same groups and variables as before.
- `FitResult` moves to `jaxspec.result`, and the plots move to `jaxspec.plot`.
  `FitResult.c_stat` becomes `FitResult.statistic`, which gives the C-statistic for counts
  and the $\chi^2$ for a spectrum with errors.
- `FitResult.flux(e_min, e_max, unit)` replaces `photon_flux` and `energy_flux`.
  `FitResult.luminosity` takes a band in the source frame, as the `lumin` command of XSPEC,
  and `frame="observer"` integrates the band as given. A `distance` is the luminosity
  distance of a nearby source. Registered quantities are named after their model, e.g.
  `derived.src.photon_flux_0.5_2`.
- With your own NumPyro model, every value given to `model.forward` must be a site named
  after its parameter.
- `NSFitter` uses the nested slice sampling of
  [blackjax](https://github.com/blackjax-devs/blackjax), through
  [blackro](https://github.com/juanitorduz/blackro), instead of jaxns. Install it with
  `pip install blackro`. The `nss_kwargs` argument of `fit` replaces `termination_kwargs` and
  `constructor_kwargs`, and `verbose` and `plot_diagnostics` are removed. In
  `inference_data.attrs`, `num_iterations` replaces `H_mean`, `total_num_samples` and
  `total_num_likelihood_evaluations`. The fit of the pn spectrum of NGC 7793 ULX-4 with five
  free parameters takes 40 s instead of 150 s on a laptop.
- `FitResult.converged` uses the criterion of each fitter: $\hat{R}$ for MCMC and a flat
  loss for VI. A nested sampling run that stops before it converges raises an error.
- `FitResult.plot_ppc`: `plot_components` and `plot_background` become `components` and
  `background`, and the style arguments are removed: set them on the returned figures. The y
  axis shows counts per second and per keV by default. The residuals are in $\sigma$ of the
  posterior predictive counts, or a ratio. The plots no longer call `plt.show()`.
- `fakeit(model, values)` replaces `fakeit_for_multiple_parameters`.
- `DataPHA`, `DataARF` and `DataRMF` become `OGIP_PHA`, `OGIP_ARF` and `OGIP_RMF`. The
  readers accept a `RATE` column and a NET spectrum. A background takes the quality of its
  source, as in XSPEC.
- Numbers that differ from 0.4 on purpose:
    - A multiplicative factor is averaged over a bin by its mean in energy. 0.4 gave 1.04
      for a constant factor of 1 on a bin from 1 to 2 keV, so every absorbed flux changes
      slightly.
    - `Edge` follows the formula of XSPEC.
    - Lines are integrated exactly in each bin, and `Lorentz` is normalised over $E \gt 0$,
      as `Gauss`. A redshifted line contains $\text{norm}/(1+z)$ photons, as the `zgauss`
      of XSPEC 12.14.1, instead of $\text{norm}/(1+z)^2$.
    - `Phabs` and `Wabs` extrapolate their cross-sections outside 0.1–20 keV, as `Tbabs`
      does.
    - `NSatmos` interpolates its table as XSPEC does. 0.4 differed by up to 8 %.
    - An `EnergyShift` moves the flux computed on the grid of the source, so a feature
      narrower than one bin of this grid moves by whole bins.
- Evaluations are faster. The fixed steps of each path are fused into one matrix built once,
  and the sources that reach one observation through the same response are summed before it.
- The documentation is built with [Zensical](https://zensical.org).

### Fixed

- `sampler="aies"` and `sampler="ess"` run without `num_chains`.
- `VIFitter`: a Laplace guide keeps its covariance instead of collapsing onto the maximum a
  posteriori, and the default guide starts at the median of the priors.
- `plot_ppc`: the residuals in $\sigma$ were half their size, and the error bars of the
  data were $\sqrt{2}$ too large. `min_counts` and `grouping` no longer merge groups across
  a gap.
- A table model cropped by `energy_band` to less than the energy grid of the response raises
  an error, instead of leaving the bins outside unabsorbed or empty.
- `APEC` in single precision no longer loses the continuum far above its peak.
- `Powerlaw` stays accurate near alpha = 1 in single precision. `Blackbody`, `Blackbodyrad`,
  `FDcut`, `Highecut` and `NSatmos` no longer give NaN gradients.
- `log_likelihood` and `log_posterior_prob` raise an error for an unknown name or a missing
  free parameter.
- A pha3 file of the Chandra Source Catalog gives its background spectrum, instead of the
  source spectrum.
- `converged`, `to_chain` and `plot_corner` leave out the variables derived from fixed
  parameters only, which made `converged` always False.
- Importing `jaxspec.fit` no longer initialises the JAX backend, so
  `numpyro.set_host_device_count` still works afterwards.
- Fluxes and luminosities are computed in batches of draws, which bounds their memory with
  APEC.

### Removed

- `Zgauss`, `Agauss`, `Zagauss`, `zTbabs` and `Zedge`. Use `Gauss(redshift=z)`,
  `Gauss(lambdal=...)`, `Tbabs(redshift=z)` and `Edge(redshift=z)` instead. The `E_l`
  parameter of `Lorentz` is renamed `El`.
- Sums of multiplicative components, such as `(Tbabs() + c) * Powerlaw()`. `+` adds spectra
  only.
- `SpectralModel.parameters`, `graph`, `branches`, `to_mermaid` and `energy_flux`. Use
  `Model.parameters`, `paths`, `Model.to_mermaid()` and `integrated_flux(..., energy=True)`.
  `photon_flux(split_branches=True)` becomes `photon_flux(components=True)`.
- `Observation.plot_counts()`. Use `jaxspec.plot.plot_counts(obs)`.
- `jaxspec.model.list`, `jaxspec.util.integrate`, `jaxspec.util.misc`,
  `jaxspec.util.abundance.element_data`, `NSatmos.interp_flux_func`, the
  `consolidate_samples` argument of `build_inference_data` and
  `find_file_or_compressed_in_dir`.
- The dependencies `flax`, `sparse`, `mendeleev`, `seaborn`, `cmasher` and `interpax`.

## [0.4.1] — 2026-10-26

### Changed

- The OGIP readers check their inputs (#296). They refuse masked values, fractional or
  negative counts, a non-positive exposure, invalid energy bins, and negative or non-finite
  areas and matrix elements. A `RATE` column must give whole counts. Energies in eV, areas
  in $\text{m}^2$ and exposures in other units than seconds are converted. NET spectra are
  refused: give the TOTAL and BKG spectra instead. 0.4.0 rebuilt the total counts of a NET
  spectrum and truncated them.
- Channels are matched by their numbers (#296): the channels of a spectrum with those of
  `EBOUNDS`, and the channels of the groups of an RMF with those of `EBOUNDS` too. An RMF
  row reads only its `N_GRP` groups, and a channel absent from `EBOUNDS` raises an error.
- A response that includes the effective area (`HDUCLAS3 = 'FULL'`, or a matrix in units of
  area) raises an error when an ARF is given with it, and an ARF must have the energy bins
  of its RMF (#296). A file with several `MATRIX` extensions raises an error. The unit `au`
  of the CXC ACIS responses is read as dimensionless.
- The channels of a group must share their source and background scaling. A group that
  mixes them is split, with a warning (#296).
- A spectral model is evaluated as it is written (#307). Adding a multiplicative component
  to an additive one, or multiplying two additive models, raises an error. A component
  instance can appear only once in a model. `SpectralModel` gains the `graph` and
  `parameters` properties.
- `energy_grid` must be finite, positive and strictly increasing (#307).

### Fixed

- The `GROUPING` and `QUALITY` columns take precedence over a keyword, as in Sherpa and
  XSPEC (#296). The bad channels of the example spectra of NGC 7793 ULX-4, flagged in the
  column only, were read as good. `GROUPING = 0` makes the channel a group of its own, as
  in XSPEC and Sherpa: it was merged into the previous group, and a column of zeros
  crashed.
- The bad channels of the background are added to the quality of the source, and the
  grouping filtered by quality also applies to the background counts (#296).
- `AREASCAL` multiplies the expected counts of the source. It only entered the background
  ratio (#296).
- A sum of multiplicative components applies, and `Tbabs() + Powerlaw()` raises an error
  instead of dropping the multiplicative component (#307).
- The flux is moved between energy grids by the overlap of their bins, so a grid with gaps
  no longer spreads flux into them (#307).
- The files named in the header of a spectrum (`RESPFILE`, `ANCRFILE`, `BACKFILE`) are found
  by their exact name or this name followed by `.gz`, and never by a file that shares their
  prefix (#285). An absolute name is kept as it is. A missing file raises a
  `FileNotFoundError` that lists the paths tried.
- `load_example_pha`, `load_example_instruments` and `load_example_obsconf` return their
  observations in the same order and with matching types (#285).

## [0.4.0] — 2026-09-04

This is a large, **breaking** release. The prior specification, the forward model and the
result object were all reworked; almost every fitting script written against 0.3.x needs
edits. The migration notes below cover the changes you are most likely to hit.

### Migration at a glance

| 0.3.x | 0.4.0 |
|---|---|
| `prior_distributions={...}` (3rd arg) | `prior={...}` (2nd positional, before `observations`) |
| `{"powerlaw_1_alpha": ...}` | `{"spectrum.powerlaw_1.alpha": ...}` |
| one prior per model, shared everywhere | `key` shared · `key[*]` per-obs · `key[obs]` for one obs |
| `model.photon_flux(params, e_low, e_high)` | `model.photon_flux(e_low, e_high, params=params)` |
| `model.components["powerlaw_1"]` | `model.powerlaw_1` |
| `model.turbo_flux(...)` | `model.photon_flux` / `energy_flux` / `integrated_flux` |
| `InstrumentModel(obs_name, gain_model=…, shift_model=…)` | `InstrumentModel(gain=…, shift=…)` |
| `ConstantGain(prior_distribution=…)` | `ConstantGain()` + `"instrument.gain.factor"` in the prior dict |
| `SpectralModelBackground(model, prior_distributions)` | `SpectralModelBackground(model)` + `background.*` prior keys |
| `idata.posterior["mod/~/powerlaw_1_alpha"]` | `idata.posterior["spectrum.powerlaw_1.alpha"]` |
| `idata.posterior_predictive["obs/~/PN"]` | `idata.posterior_predictive["observed.PN"]` |
| `Diskbb().norm` = $\cos i~(r_{\rm in}/d)^2$ | `Diskbb().norm` = photon flux over `flux_band` (0.5–10 keV by default); the XSPEC value is the derived site `norm_xspec` |

A missing prior is now a hard error rather than a silent fall back to the parameter
default, so an incomplete migration fails loudly instead of quietly fitting the wrong
model.

### Added

**Priors**

- Prior dictionaries use dotted nnx paths with optional observation scoping. A bare key
  (`"spectrum.powerlaw_1.alpha"`) is shared across every applicable observation, `[*]`
  (`"spectrum.powerlaw_1.norm[*]"`) draws independently per observation, and `[obs]`
  (`"spectrum.tbabs_1.nh[MOS1]"`) scopes a draw to one observation. This replaces the
  single flat namespace and makes heterogeneous multi-instrument fits expressible.
- `TiedParameter` ties one parameter to another through a transform, accepts `[obs]` /
  `[*]` scopes in `tied_to`, and registers each derived value as a numpyro
  `deterministic` site.
- Callable priors: `prior=` also accepts a leaf callable `(path, shape) -> Distribution`,
  or a zero-argument factory `() -> leaf_callable` that runs inside the numpyro trace —
  the entry point for hierarchical and jointly-distributed priors.
- New public helpers `jaxspec.fit.dict_prior` and `jaxspec.fit.joint_prior_factory` for
  hybrid dict+callable priors and correlated multivariate draws.
- `BackgroundModel` and `InstrumentModel` subclasses can inject data-dependent,
  `[obs]`-scoped defaults via `default_prior(observation, obs_name)`; user entries win on
  collision. `BackgroundWithError` uses this to supply its conjugate per-bin
  `Gamma(counts + 1, rate=1)` prior automatically.
- Strict build-time validation with actionable messages: unknown module prefixes, keys
  with no prefix, typo'd parameter paths (with a `difflib` "did you mean" suggestion),
  scopes naming an unknown observation, overlapping scopes claiming one parameter, and
  prefixes with no attached model all raise at construction.

**Inference**

- `NSFitter` — nested sampling via `jaxns` — joins `MCMCFitter` and `VIFitter` as a
  supported backend. It sanitises dotted site names for jaxns, raises a clear
  `ImportError` at construction when `jaxns` is missing, and exposes
  `fit(constructor_kwargs=...)` to override any `DefaultNestedSampler` setting.
- Nested-sampling runs record the evidence and run statistics on
  `result.inference_data.attrs`: `log_Z_mean`, `log_Z_uncert`, `ESS`, `H_mean`,
  `total_num_samples`, `total_num_likelihood_evaluations`.
- `VIFitter.fit(svi_kwargs=...)` forwards run-time keyword arguments to `SVI.run`.
- `jaxspec.fit.ForwardModel` is now public: a deterministic `evaluate(inputs)` pass over
  a flat `{leaf_path: value}` dict, shared by fitting, `fakeit` and posterior-predictive
  checks so they cannot drift apart.
- New `energy_grid=` argument on `BayesianModel` and every fitter: evaluate the spectral
  model once on a shared grid of keV bin edges and redistribute onto each observation's
  native grid, instead of once per observation.

**Models**

- Model objects can publish **derived quantities** into the posterior by overriding
  `derived_quantities() -> dict[str, value]`. Every fit records each one per draw as a
  `numpyro.deterministic` site, so a quantity that is a function of the fitted
  parameters — a normalization in another convention, a physical radius — carries the
  full posterior and appears in `to_chain`, `plot_corner` and `table` without being
  recomputed by hand. A spectral component whose parameters are all shared publishes a
  single site, `derived.spectrum.<path>.<name>`; a split spectral component, and every
  instrument or background quantity, publishes one site per observation,
  `derived.forward.<prefix>.<obs>.<path>.<name>`. Available on `ModelComponent`,
  `InstrumentModel`, `BackgroundModel`, `GainModel` and `ShiftModel`, and duck-typed so
  any nested module can opt in; a name that is empty or contains a dot raises
  `ValueError`. `ForwardModel.derived_quantities(inputs)` returns the collected values
  outside any trace.
- `Diskpbb` — the multicolour disk with a free radial temperature exponent `p` — is
  back as a working component; in 0.3.x it only existed as commented-out haiku-era code.
  Both disk models are reimplemented in log space: `Diskbb` interpolates a cubic Hermite
  table of the $p = 0.75$ disk shape (about twice as fast as the quadrature inside a full
  fit), `Diskpbb` integrates by tanh-sinh quadrature with an exact derivative in `p`, and
  both stay finite for cold disks and extreme normalizations. They publish `norm_xspec`,
  the XSPEC normalization $\cos i~(r_{\rm in}/d)^2$ that their band-flux `norm` replaces
  (see *Breaking — models*), so the apparent inner disk radius stays directly readable
  from the posterior.
- `APEC` in `jaxspec.model.additive`: the whole XSPEC APEC family (`apec`, `bapec`,
  `vapec`, `bvapec`, `vvapec`, `bvvapec`) as one component, selected via
  `broadening` and `abundances`, evaluating an AtomDB v3.1.3 table (0.1–15 keV,
  $kT \in [0.08, 38.5]$ keV) with exact per-bin erf line integrals and an FFT-broadened
  continuum (XSPEC `APECTHERMAL yes` / `APECBROADPSEUDO yes` conventions). Validated
  live against XSPEC to ~0.01% median / 0.2% p99 on flux-carrying bins; fully
  differentiable and vmappable. `energy_band=(e_min, e_max)` restricts the table for
  large speedups on a fixed analysis band. The line deposition window defaults to
  `k_window="auto"`, sized from the energy grid at the first evaluation (`_suggest_k_window`
  remains available for an explicit value); the tables live on the device, shared by every
  replica, and are passed as arguments of the component's compiled evaluation instead of
  being embedded as constants. The ~88 MB table does not ship in the wheel: it is
  downloaded from the `jaxspec-database` repository through the existing pooch registry
  on first use and cached next to the cross-section tables in the OS cache directory, so
  the first `APEC` evaluation needs network access (`table_is_available()` in
  `jaxspec.model._additive.apec` reports whether it is cached or reachable).
- `PileupModel` in `jaxspec.model.instrument`: a JAX counterpart of the XSPEC `pileup`
  convolution model (Davis 2001) for CCD photon pile-up, applied to the ARF-weighted
  spectrum before RMF and grouping. Requires an explicit **uniform** `energy_grid`.
  `frame_time` and `frac_expo` are mandatory constructor constants (`g0`, `npiled` and
  `num_regions` are optional ones), while the grade-migration `alpha` and the PSF
  fraction `psf_frac` are fitted parameters that need `instrument.alpha` /
  `instrument.psf_frac` priors. Validated live against XSPEC's `pileup` on the bundled
  XMM/PN response (HEASOFT 6.35): median in-band relative difference ~0.6 %, p99 ~3 %.
- `ATable`, `MTable` and `ETable` in `jaxspec.model.tabulated`: XSPEC-style OGIP 92-009
  table models (`atable{file}` / `mtable{file}` / `etable{file}`). Fittable parameters
  are read from the file's `PARAMETERS` extension (linear or logarithmic multilinear
  interpolation per the `METHOD` flags, `ADDSPnnn` additional spectra, `REDSHIFT` and
  `ESCALE` extra parameters, `LOELIMIT`/`HIELIMIT` out-of-range factors). The tabulated
  spectra are redistributed onto the requested bins through the same cumsum+interp
  primitive as the `energy_grid` fold path — O(n_table + n_bins) with near-zero
  reverse-mode residuals — and the table arrays stay off the nnx tree, shared by
  identity across per-observation replicas. Validated live against XSPEC 12.15.1,
  including on HEASOFT's `reflionx.mod`. Not registered in `jaxspec.model.list` (they
  need a file to exist): import them from `jaxspec.model.tabulated` explicitly. Out-of-
  grid parameter values clip to the grid edge where XSPEC raises a hard error.
- Additive components can be defined by a **primitive** of their spectrum:
  `AdditiveComponent.cumulative_continuum(energy)`. The model evaluates it once per bin
  bound and takes the differences, which is exact and cheaper than integrating
  `continuum`. `Powerlaw`, `Gauss` and `ATable` are now defined this way (same formulas,
  so results change only by rounding), and `integrated_continuum` defaults to the
  difference of the primitive, so direct calls keep working.
- `SpectralModel.integrated_flux(e_min, e_max, *, params=None, energy=False)` returns the
  photon or energy flux integrated over an energy band.

**Analysis**

- `FitResult.spectrum_parameters` returns the `spectrum.`-prefixed subset of
  `input_parameters`.
- `FitResult.plot_ppc` gained `min_counts` (adaptive merging of adjacent bins until a
  count threshold is met) and `grouping` (fixed-size bin groups). They are mutually
  exclusive. `prior_predictive_coverage()` accepts the same two arguments.
- `FitResult.c_stat` returns an `xarray.Dataset` with one entry per likelihood term plus
  `full`, `observed.all` and `observed_background.all` aggregates.
- `ObsConfiguration` stores the un-merged response components `redistribution` (RMF) and
  `grouping` as data variables, trimmed to the same ranges as `transfer_matrix`.

**Documentation**

- New "Flexible prior setting" page covering per-observation scoping, tied parameters,
  joint and hierarchical priors, site naming, and the strict-validation failure modes.
- New "Table models" page covering loading and fitting `atable` / `mtable` / `etable`
  files, parameter-name normalisation, redshift and energy-scale parameters, band
  trimming, writing an OGIP table from your own model grid, and the measured accuracy
  and performance against XSPEC. Its table-writing snippet is executed by
  `tests/test_tabulated.py` so it cannot rot silently.
- The API reference now covers `ForwardModel`, `NSFitter`, `TiedParameter`,
  `joint_prior_factory`, `dict_prior`, `HasDerivedQuantities`,
  `SpectralModel.integrated_flux`, the `FitResult` accessors (`input_parameters`,
  `spectrum_parameters`, `to_chain`, `log_likelihood`, `c_stat`) and
  `plot_corner_comparison`. The stale `theory/` pages are excluded from the build.

### Changed

**Breaking — prior specification**

- `prior_distributions=` is renamed to `prior` and is now the **second positional**
  argument, before `observations`.
- Parameter keys are dotted paths carrying a module prefix: `"powerlaw_1_alpha"` becomes
  `"spectrum.powerlaw_1.alpha"`. Direct model calls (`photon_flux`) use model-relative
  paths without the prefix (`"powerlaw_1.alpha"`).
- A missing prior for any model leaf raises `KeyError` at sample time instead of silently
  using the parameter's default value.
- **Overlapping prior keys are rejected.** A shared key and an `[obs]` key that both
  claim the same parameter now raise `ValueError` naming both keys as soon as the
  `BayesianModel` or fitter is constructed. Previously one draw silently won on dict
  insertion order while the loser stayed in the trace as an unidentifiable free
  parameter, corrupting R-hat/ESS and appearing in corner plots as if it had been
  fitted. There is no precedence rule for a prior dict — scopes must be disjoint. The
  `dict_prior` helper used inside callable priors is the one exception: it does not
  validate and resolves `[obs]`, then `[*]`, then the bare key.
- A shared `TiedParameter` destination whose source is `[*]`-scoped now raises. It
  previously used `sorted(observations)[0]`'s draw, so **renaming an observation silently
  changed the fit**.
- Site naming: shared parameters keep their bare prior key as the site name;
  per-observation parameters become `forward.<prefix>.<obs>.<path>` (was `mod/~/<param>`).
- Likelihood and posterior-predictive variables renamed: `obs/~/<obs>` → `observed.<obs>`,
  `bkg/~/<obs>` → `observed_background.<obs>`, `obs/~/all` → `observed.all`.

**Breaking — models**

- `SpectralModel.photon_flux` / `energy_flux` (and the same methods on
  `AdditiveComponent`) take energies first, with `params` an optional keyword-only
  argument: `photon_flux(e_low, e_high, params=...)`.
- `SpectralModel.components` is gone — components are plain attributes:
  `model.powerlaw_1`, not `model.components["powerlaw_1"]`.
- `SpectralModel.compose(other, operation)` lost its `operation_func` argument.
- `SpectralModel.turbo_flux` is renamed to `flux_func` and is internal. Use
  `photon_flux`, `energy_flux` or `integrated_flux`.
- `InstrumentModel` no longer takes a reference observation:
  `InstrumentModel(gain=..., shift=...)`. `ConstantGain` / `ConstantShift` no longer take
  `prior_distribution`; their priors come from the unified prior dict under
  `instrument.gain.factor` and `instrument.shift.offset`.
- The `GainModel` / `ShiftModel` protocol changed from
  `numpyro_model(observation_name) -> callable` to `__call__(energies)`, with parameters
  held as `nnx.Param`. Custom gain/shift models must be rewritten.
- The `BackgroundModel` protocol changed from `numpyro_model(observation, name, observed)`
  to `__call__(observation)` plus the `is_stochastic` flag and the optional
  `default_prior` hook. `SpectralModelBackground(model, prior_distributions, sparse)`
  becomes `SpectralModelBackground(model, sparse)`. Its prior keys are relative to the
  inner model: `SpectralModelBackground(Tbabs() * Powerlaw())` exposes
  `background.tbabs_1.nh` and `background.powerlaw_1.alpha`, while a bare component has
  no component segment, so `SpectralModelBackground(Powerlaw())` exposes
  `background.alpha` and `background.norm`.
- `instrument_model=` and `background_model=` accept `{obs_name: model | None}` dicts;
  omitted or `None` entries get the identity fold / no background. `background_model=`
  additionally accepts a single model cloned onto every observation.
- **`zTbabs` now defaults to `z = 0.0`** (was `1.0`), matching XSPEC's `zTBabs` and every
  other redshift parameter in the library. `zTbabs() * Powerlaw()` previously differed
  from `Tbabs() * Powerlaw()` out of the box by a factor-of-two energy shift.
- **`Diskbb.norm` changed meaning.** It was XSPEC's $\cos i~(r_{\rm in}/d)^2$; it is now
  the unabsorbed photon flux of the disk, in $\mathrm{photons~cm^{-2}~s^{-1}}$, over
  `flux_band` — a new constructor argument defaulting to 0.5–10 keV. `Diskpbb` follows the
  same convention. Priors written for the XSPEC normalization must be rescaled. The band
  flux is a much less degenerate coordinate than the XSPEC norm — its posterior correlation
  with $T_{\rm in}$ drops from $\approx -1$ to $\approx -0.4$ in a typical XMM band, for
  roughly three times the effective samples per second — which is why the convention
  changed. The XSPEC value is still recorded per draw as the derived site `norm_xspec`.
- Branch names (`flux_func(return_branches=True)`, PPC legend labels) are now
  **deterministic**. They were built with `list(set(...))` over uuid4 strings under
  salted hashing, so the emitted key strings varied between processes.
- **`additive * additive` now raises.** It is meaningless in the XSPEC model algebra and
  previously evaluated identically to `additive + additive`, so a one-character typo in
  the most common expression in the library silently fitted a different model.
- **A model with no additive component now raises** when evaluated. `flux_func` returned
  the Python `int` `0`, which broadcast through folding into an all-zero spectrum.
- **`ObsConfiguration.from_instrument` now raises when the requested energy band selects
  no channel**, reporting the observation's actual coverage. It previously built a
  zero-row transfer matrix and went on to fit, sample and report a posterior computed
  from no data at all.
- **`Tbpcf` transmission changes at the ~3e-5 level.** It read the same Wilms
  cross-section table as `Tbabs` and `zTbabs` but interpolated it against *linear* energy
  where they use log-log. At full covering fraction (`f = 1`) it now matches `Tbabs`
  exactly, which is the physical requirement and is now pinned by a test.
- **`jaxspec.experimental.*` is no longer part of the package.** The five modules had zero
  inbound references from `src/`, `tests/`, `docs/` or `mkdocs.yml`; `nested_sampler.py`
  was superseded by `NSFitter` and `intrument_models.py` (sic) implemented the pre-0.4.0
  protocol. They have moved out of `src/` and no longer ship in the wheel.
- `ForwardModel.settings` no longer carries a `"sparse"` key. It was written but never
  read — sparsity is consumed at construction time.

**Breaking — results and simulation**

- `FitResult.input_parameters` is keyed by prior-dict dotted paths with a trailing
  observation axis, instead of the old flat `"<component>_<param>"` form.
- `FitResult.to_chain()` no longer accepts `parameter_kind`; chain columns are selected
  by the new site prefixes.
- Registered flux/luminosity quantities are stored as
  `derived.<quantity>_<e_min>_<e_max>` (was `mod/~/<quantity>_...`).
- `fakeit_for_multiple_parameters` takes dotted parameter keys and now **requires** a
  value for every model parameter; a missing one raises `ValueError` naming it.
- `BayesianModel.parameter_names` and `observation_names` are sorted, changing element
  order for `dict_to_array` / `array_to_dict` with external samplers.
- `BayesianModel` is no longer an `nnx.Module`; the parametric tree lives on
  `BayesianModel.forward_model`.

**Other**

- Contiguous energy bins share their bounds during evaluation: continuum quadratures and
  the bin averages of multiplicative factors (`Tbabs` and co.) evaluate each distinct
  energy once — $N+1$ points instead of $2N$ at `n_points=2` — and `MTable`/`ETable` read
  their running integrals once per bound. On the NGC 7793 example (3 observations,
  float32) the likelihood of absorbed models gets 1.3 to 1.5 times faster, value and
  gradient alike, for a single call, and 1.0 to 1.8 times with 4 chains running in
  parallel. Results are unchanged up to rounding. Grids with gaps, unsorted bins or traced
  bounds keep the former per-bin evaluation; a fitted `ConstantShift` keeps the shared
  bounds.
- `n_points < 2` now raises, and so does an additive component that defines none of
  `continuum`, `integrated_continuum` or `cumulative_continuum` (its flux was silently
  zero).
- Minimum Python is 3.11 (supported range `>=3.11,<3.13`).
- Nested sampling defaults to a single device and `gradient_guided=False`; the previous
  experimental implementation used all devices and failed with `IndivisibleError`.
- `VIFitter.fit`'s `optimizer` and `loss` default to `None` and are constructed per call
  (still `Adam(step_size=0.0005)` and `Trace_ELBO()`), instead of being import-time
  instances shared across fits.
- `prior_predictive_coverage()` no longer shards prior sampling across devices, and no
  longer silently rounds `num_samples` up to a multiple of the device count.
- `jaxspec.model.additive` declares `__all__`, so `from jaxspec.model.additive import *`
  yields the components only — not `AdditiveComponent` or the module's own imports.
- VI posteriors carry the deterministic sites — tied parameters, `derived.*` and
  `observed_background.<obs>` — like MCMC and nested-sampling ones. The guide samples
  only latent sites, so they are recomputed from those samples in the predictive pass
  before `to_chain`, `plot_corner` and `table` see the posterior.

### Internal

No user-visible effect, but worth knowing if you import private names:

- `analysis/results.py` was split (1152 → 509 lines). Posterior-to-prior-key assembly moved
  to `analysis/_posterior_params.py`, and everything behind `plot_ppc` to `analysis/_ppc.py`.
  Every public `FitResult` member keeps its name, signature and docstring; `plot_ppc` retains
  its full 15-parameter signature and forwards. `_compute_denominator` / `_resolve_y_units`
  now live in `_ppc`, and `_resolve_per_obs_entry` in `_posterior_params`.
- `BayesianModel` caches its model relations, leaf map and applicable-observation table
  instead of recomputing them — three `get_model_relations` calls (each a full
  `jax.eval_shape` trace) collapsed into one, and `_enumerate_leaves` no longer re-runs
  inside every numpyro trace. The full inference suite went from ~23 min to ~9 min.
- Cross-section tables are loaded once and shared by identity across components rather than
  re-parsed from FITS per instantiation.
- Static lookup tables on `Tbabs`, `zTbabs`, `Tbpcf`, `Phabs`, `Wabs` and `NSatmos` are
  plain numpy arrays under private names rather than `nnx.Variable` state. They no longer
  appear in a model's repr, and `nnx.clone` shares them by identity instead of deep
  copying per MCMC trace.
- The `Composable` operator mixin, the `HideUnderscore` repr mixin and the new
  `HasDerivedQuantities` hook live in `jaxspec.model._mixin`; `jaxspec.model.abc`
  re-exports all three, so existing imports keep working.
- The private evaluation hooks take the model's shared bins
  (`jaxspec.model._energy_bins.EnergyBins`): `AdditiveComponent._photon_flux(bins,
  n_points)`, `_energy_flux(bins, n_points)` and `MultiplicativeComponent._factor(bins,
  n_points)`. `SpectralModel.flux_func` gained a keyword-only `contiguous=`. Components
  overriding these private methods, as `MTable` does, must follow.
- `tests/test_apec.py`, the live XSPEC comparison of the APEC family, is excluded from CI
  because XSPEC's side needs the 1.2 GB `apec` model-data files; run it locally.

### Removed

- `GaussianProcessBackground` — `tinygp` is no longer used by the background module.
- `jaxspec.fit.build_prior` and `jaxspec.fit.forward_model` (the `_build_model` module);
  use the prior dict and `ForwardModel.evaluate`.
- `jaxspec.model.abc.set_parameters` — pass values through the prior dict or the
  `params=` argument of `photon_flux` / `energy_flux` / `integrated_flux` instead.
- `numpyro_model` on every `BackgroundModel`, `InstrumentModel`, `GainModel` and
  `ShiftModel`, and `InstrumentModel.get_gain_and_shift_model` (replaced by `fold`,
  `apply_gain`, `apply_shift` and `default_prior`).
- Public attributes `Phabs.energy` / `Phabs.sigma`, `Wabs.energy` / `Wabs.sigma` and
  `NSatmos.tab_*` — now private lookup tables.
- Runtime dependencies `tinygp`, `watermark` and `catppuccin`. The plot palette is
  inlined, which unblocks matplotlib >= 3.11 where catppuccin's import-time style
  registration fails.

### Fixed

**Wrong numbers**

- `PileupModel.fold` applied the energy shift with the **opposite sign** to
  `InstrumentModel.fold` — it shifted the source grid where the base class shifts the
  target grid. `PileupModel(offset=+x)` was equivalent to `InstrumentModel(offset=-x)`, so
  any pileup + `ConstantShift` fit recovered a negated offset, and a joint fit with a
  shared offset prior shifted two detectors in opposite directions. Both folds now share
  one `_redistribute_to_native` helper.
- `Lorentz` exposed **no fittable parameters**. `jnp.asarray(nnx.Param(x))` unwraps via
  `__jax_array__` to a bare array, so the component had zero `nnx.Param` leaves: it could
  not be fitted, and `params=` overrides were silently ignored. A guard test now asserts
  every registered component exposes at least one parameter.
- The energy flux of components integrated analytically weighted each whole bin by its
  mid energy, whatever `n_points`: `Powerlaw().energy_flux(0.5, 1.5, n_points=10_000)`
  came out 21 % high. Components defined by their primitive now split each bin into
  `n_points - 1` sub-bins (no change at the default `n_points=2`).
- `Additiveconstant` built an object array of parameters from numpy bounds (as
  `SpectralModelBackground` passes them), which then failed inside JAX.
- `Powerlaw` returned `NaN` at exactly `alpha == 1.0` — an unhandled removable
  singularity, surfacing as a NaN log-likelihood rather than an error. It now returns the
  analytic limit `norm · ln(E_high/E_low)` with finite gradients.
- `photon_flux` / `energy_flux` / `integrated_flux` returned **stale results** when called
  with `params=None` after mutating a parameter in place. `self` was a `jax.jit` static
  argument, so the compiled trace kept the parameter values it was first traced with.
  These convenience entry points are no longer jitted; the hot path (`flux_func`) is
  unaffected, since it is traced by the caller's enclosing jit.
- Composing a model mutated the **right-hand operand in place**. `compose_with_rename`
  wrote renamed component names into the operand's own graph, desynchronising it from its
  nnx attribute names, so reusing a sub-model in a second composition produced wrong
  component names. The graph is now copied first.
- **Reusing one `InstrumentModel` / `BackgroundModel` instance across observations
  silently shared its parameters.** Passing the same object under two keys
  (`{"PN": m, "MOS1": m}`) left both observations pointing at one parameter subtree, so a
  `[*]` prior sampled two sites and discarded one — the second observation's posterior was
  exactly its prior. Both are now cloned per observation. Passing a bare
  `InstrumentModel` instead of a dict raises a clear `TypeError` rather than
  `AttributeError: 'InstrumentModel' object has no attribute 'items'`.
- **`Observation.from_pha_file` never resolved `BACKFILE` / `RESPFILE` / `ANCRFILE`.** The
  `raise_err` flag gated whether the lookup ran at all rather than whether a miss raised,
  and `from_pha_file` passes `False` for all three — so it always got `(None, None, None)`
  and produced an all-zero background even with the background file sitting next to the
  PHA. `ObsConfiguration.from_pha_file` did auto-discover, so the two entry points
  disagreed.
- `find_file_or_compressed_in_dir` returned `None` instead of raising when an unrelated
  neighbour (e.g. `PN.rmf.bak`) sorted ahead of the real `.gz` sibling, surfacing far from
  the cause as `Instrument.from_ogip_file(None, ...)`. Only an exact `.gz` sibling now
  counts.
- **`fakeit_for_multiple_parameters` gave every observation identical Poisson noise.** The
  seed handler was entered inside the per-observation loop, so each observation restarted
  from the same PRNG key — perfectly correlated counts across instruments in a joint
  simulation. Measured noise-residual correlation between two identical observations:
  1.0 before, ~0 after. Single-observation results are unchanged.
- **`FitResult.input_parameters` raised `KeyError` for a `[*]` prior on a parameter that
  only some observations carry** — for example `instrument.shift.offset[*]` with a shift
  on one instrument and a gain on another, a documented configuration. The lookup expanded
  `[*]` over every observation in the prefix while the sampler only targets observations
  that own the leaf. Both now resolve through the same `_resolve_targets` call, so they
  cannot disagree. This took down `spectrum_parameters`, `photon_flux`, `luminosity`,
  `plot_ppc` and `to_chain` along with it.
- Multiplicative components no longer produce NaNs on zero- or negative-width energy bins,
  which an `InstrumentModel` energy shift can create by clipping both bin edges to the
  same floor.
- `fakeit_for_multiple_parameters(..., sparsify_matrix=True)` returned results transposed
  relative to the dense path.
- `FitResult.c_stat` no longer evaluates `log(0)` for empty bins.
- `photon_flux` / `energy_flux` / `luminosity` with `register=True` did not handle fits
  with per-observation parameters; the registered quantity now carries one value per
  observation along an extra axis.
- `log_posterior_prob` enables distribution validation inside its own trace, so
  out-of-support values return `-inf` instead of a bogus finite value — external samplers
  (AIES / ESS) no longer wander outside the prior support.

- **`parameter_names` listed derived quantities as free parameters.** numpyro's
  `sample_dist` covers both `sample` and `deterministic` sites, so `TiedParameter`
  destinations — and the per-bin `observed_background.<obs>` vector that every
  non-stochastic background registers — were reported as free coordinates. A
  `SubtractedBackground` fit on three observations advertised 8 parameters instead of 5,
  giving `dict_to_array` / `array_to_dict` the wrong arity and making external samplers
  sample derived quantities. `prior_samples` still returns the deterministic sites, since
  a prior predictive check legitimately wants them.
- **Shared `instrument.*` / `background.*` priors were silently dropped from every
  chain.** `to_chain`'s keep-list named `forward.instrument.` but not the bare
  `instrument.` form, so a shared prior such as `"instrument.gain.factor"` was sampled and
  fitted, then vanished from `to_chain`, `plot_corner` and `table` — while its `spectrum.`
  equivalent was kept. The list is now derived from the prefix constants.

**Correctness of plots and results**

- `plot_ppc(plot_components=True)` folds each component through the same forward model
  used for inference, so per-observation gain and shift calibration is applied to the
  component overlays. The previous in-`results` reimplementation ignored it.
- `plot_ppc` now actually raises on an `x_unit` with an unsupported physical type;
  previously the error object was constructed but never raised, producing a silently
  mislabelled axis. It raises `ValueError` up front rather than `RuntimeError` after the
  figure is drawn.

**Infrastructure**

- **`import jaxspec.analysis.results` failed in a fresh interpreter.** `results` imports
  from `fit` at runtime while all four fitter modules imported `FitResult` at module
  level, closing a cycle — so `from jaxspec.analysis.compare import
  plot_corner_comparison` (as used in the docs) raised `ImportError`. A regression test
  now imports every public entry point in a subprocess.
- **`import jaxspec.util.abundance` raised `KeyError`** with current mendeleev releases
  (1.1 in the lock file), which no longer expose `atomic_volume` as a column of the
  elements table; every `APEC(abundance_table=...)` other than `"angr"` failed with it.
  `element_data` drops that column. A second guard test imports every module of the
  package, not only the entry points.
- **The wheel shipped an 80 MB lookup table.** `pyproject.toml` declared no build
  configuration, so hatchling's src-layout inference swept a locally generated `.npz`
  into the distribution. Wheel and sdist contents are now declared explicitly and every
  `*.npz` is excluded; the built wheel is about 110 KB. Large tables reach users through
  the pooch registry instead.
- **`.gitignore` silently ignored `src/jaxspec/fit/_fitter/`** — the package this release
  introduces — via an unanchored `_*/` pattern, so newly added modules there would be
  dropped from commits. Scratch-directory patterns are now anchored to the repo root, and
  the tracked documentation notebooks are un-ignored.
- **`pytest tests/` aborted during collection**, so CI reported an error instead of
  running the suite. Test modules written against unlanded components now skip cleanly.
- **`jaxspec-debug-info` raised `ModuleNotFoundError`** on a clean install: it imported
  `watermark`, which was dropped from the dependencies this cycle. It is now
  standard-library only.
- **CI reported green having run nothing** for any pull request that touched only
  `tests/**` or `.github/workflows/**`, because the paths filter watched only `src/**` and
  `pyproject.toml`. Both are now covered, jobs have timeouts, and a ruff gate runs pinned
  to the same version as the pre-commit hook (which had drifted to v0.4.6 against a
  toolchain running 0.8.4).
- **Live XSPEC comparison tests.** `tests/xspec_utils.py` holds one comparison case per
  model — XSPEC expression, parameter map, tolerances, and a mandatory `notes=` on any
  case looser than the defaults. Tests marked `xspec` run against PyXSPEC and skip cleanly
  without HEASOFT; CI's full-suite job installs XSPEC from the HEASARC conda channel
  (`environment-xspec.yml`) and runs them.
- **`flax` and `numpyro` are now tightly bounded**: `flax>=0.12.4,<0.13` (it had no upper
  bound) and `numpyro>=0.21,<0.22` (was `>=0.17,<0.21`), while `jax` widens to
  `>=0.5,<0.10` and `sparse` requires `>=0.18`. jaxspec depends on flax nnx internals
  that are not public API, so an unbounded minor release could break every installed
  copy retroactively. `jaxns` is not a runtime dependency — install it separately to use
  `NSFitter`. `uv.lock` is now tracked and CI installs with `--frozen`,
  so a green branch cannot be reddened by an upstream release with no local change.
- Posterior samples are gathered onto a single device before the predictive and
  log-likelihood passes, fixing out-of-memory failures on multi-device multi-chain runs.
- `num_chains` / `num_samples` passed through `mcmc_kwargs` overrode the sampler but not
  the post-fit reshape, which refolded the posterior into fabricated chains — usually
  succeeding silently, so `az.rhat` saw chains that never existed.
- Docstring parameter lists on `Instrument.plot_redistribution`, `Instrument.plot_area`,
  `Observation.from_pha_file` and `Observation.plot_counts` render as parameter tables in
  the API documentation again.
- Read the Docs builds again: the config no longer requires the mkdocs-material Insiders
  `typeset` plugin, and the dead polyfill.io script tag was removed.

[0.4.0]: https://github.com/renecotyfanboy/jaxspec/compare/v0.3.4...main
