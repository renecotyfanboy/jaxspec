# Changelog

All notable changes to jaxspec are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.5.0] — unreleased

Another **breaking** release: the forward model becomes an explicit graph of nodes, and
Flax NNX, xarray (outside ArviZ) and `sparse` are gone. There is no compatibility layer;
[`docs/migration-0.5.md`](docs/migration-0.5.md) maps every 0.4 name to its replacement.

### Added

- `Observation.in_energies` and `Observation.out_energies`, the bounds of the energy bins
  of the response and of the kept groups, as the 0.4 `ObsConfiguration` gave them.
- `Model.to_mermaid()` draws the spectral models with their components and the
  instruments with their effects, and a model displayed in JupyterLab draws its graph.
- The evaluation shares work across paths. Spectral models of the same structure are
  evaluated in one vectorised call, and observations grouped alike through the same
  response are folded in a single matrix product. On 99 pulses of 4U 1538-52, a gradient
  of the posterior is about 6 times faster and the response is stored once. The sources
  that reach one observation through the same response (a source and its backgrounds)
  are summed before it, in one matrix-vector product: on the XRISM/Resolve spectrum of
  Abell 85, with its two backgrounds, a gradient is 3 times faster.
- `Observation.from_file(grouping=...)` groups a spectrum like another one, and
  `example_files("4U1538_52_PULSES")` gives the 99 EPIC-pn pulse spectra of 4U 1538-52.
- An "Example analysis" section in the documentation: the pulse by pulse spectroscopy of
  4U 1538-52, the joint fit of the three EPIC cameras on NGC 7793 ULX-4, with a
  calibration of the MOS cameras against the pn that changes with energy and a choice
  between four continua by their expected log predictive density (NUTS) and their
  evidence (nested sampling), and the XRISM/Resolve spectrum of Abell 85, with the
  non-X-ray background model of the XRISM team and the astrophysical background.
  `example_files("A85_RESOLVE")` gives its spectrum and responses, compressed to a few
  megabytes.
- Plots in `jaxspec.plot` that draw into the axes you give them:
  `plot_counts(obs)` for the data, `plot_model(obs, counts)` for the counts of a model,
  one spectrum or draws of them (their mean and credible bands), `plot_residuals(obs,
  counts)` in σ or as a ratio, and `plot_ppc(result, name, ax=...)`, the posterior
  predictive of one observation, with the components and backgrounds named as you ask
  (`components={"src.diskbb_1": "Cool disk"}`, same labels summed). The example
  analyses use them.

### Changed

- The fit is described as a graph: `jaxspec.forward.Model` holds the paths from the
  spectral models to the observations (`model.add(obs, src)`, or node by node with
  `model.add_path`). Energy grids, responses, exposures and observations are all nodes.
  `BayesianModel`, `ForwardModel`, `ObsConfiguration`, the 0.4 `Instrument` and the
  xarray datasets are removed.
- A response is an `Instrument` node (`obs.response`, `load_response`): an energy grid,
  an ARF, an RMF and the effects that alter them. `InstrumentModel`, `GainModel` and
  `ShiftModel` become effects of an instrument, `Instrument(obs.response, ConstantGain(...),
  ConstantShift(...))`; an `InstrumentEffect` of your own redefines one or more steps of
  the response (`shift`, `gain`, `rate`, `redistribution`, `channels`).
- Parameters are set on the components (a distribution makes a parameter free, a number
  fixes it, another component's parameter shares it) or later in `model.parameters`
  (`set_priors`, `fix`, `link`, `share`). The prior dictionary, its `[*]` / `[obs]`
  scopes, `TiedParameter`, callable priors, `dict_prior` and `joint_prior_factory` are
  removed; `link`, shared parameters, one model per observation and a user NumPyro model
  (`MCMCFitter(model, numpyro_model=...)`) replace them.
- Names come from the objects: `spectrum.powerlaw_1.alpha` becomes
  `<model>.powerlaw_1.alpha`, the parameters of an instrument's effects are named after
  the instrument, and parameters no longer carry an observation axis.
- `jaxspec.analysis` is split in two: `FitResult` moves to `jaxspec.result`, and the
  plots to `jaxspec.plot`, `plot_corner_comparison` (from `jaxspec.analysis.compare`)
  included. `plot_corner(result)` there draws what `FitResult.plot_corner()` does.
- Backgrounds are observations: `model.add_background(obs, bkg, mode)` with `"fixed"`
  (was `SubtractedBackground`), `None` (was `BackgroundWithError`) or `"own"`, where the
  background has its own model, response, exposure and grouping.
- One object is one set of parameters: a component used on several observations shares
  its parameters (0.4 cloned it per observation).
- `fakeit(model, values)` replaces `fakeit_for_multiple_parameters` and returns one array
  per observation; missing parameters take their initial value.
- A fixed parameter is fixed everywhere: `forward`, `fakeit`, `log_likelihood` and
  `log_posterior_prob` raise when given another value for it (change it with
  `model.parameters.fix(name, value=...)`, or give it a prior). A spectral model on its
  own still takes any value in `photon_flux`, `energy_flux` and
  `integrated_flux(params=...)` (e.g. for `Tbabs(nh=0.1)`).
- `add_background(obs, bkg, None)` gives the latent counts a weak exponential prior of
  mean counts + 1, instead of `Gamma(counts + 1, 1)`, which used the measured background
  counts twice: background uncertainties are about √2 wider than in 0.4.
- `FitResult.luminosity` integrates an observer-frame band as given (0.4 shifted it by
  1+z); `observer_frame=False` takes a band in the source frame, divided by 1+z, as
  XSPEC `lumin`.
- Registered fluxes and luminosities are named after their band edges written with `:g`
  (`derived.src.photon_flux_0.5_2`, was `..._0.5_2.0`); registering a different quantity
  (band, unit, and for a luminosity frame, redshift or cosmology) under a name already
  taken raises.
- `FitResult.input_parameters` is recomputed at each access, raises for a free parameter
  missing from the posterior, and computes linked parameters from the draws. With
  `numpyro_model=...`, every value given to `model.forward` must be a site named after its
  parameter (sampled or `numpyro.deterministic`), and the fitter fits the model as it is
  when `fit()` runs.
- `NSFitter` without jaxns raises numpyro's `ImportError` when `fit()` starts rather than
  at construction.
- A model on its own energy grid shares the response product with the other paths into
  its observation; the 1e-6 floor on expected counts applies to their sum.
- `DataPHA` takes `(counts, exposure, grouping, quality, backscal, areascal, net)` and
  keeps its counts as floats; `net` replaces `flags`. `DataARF` keeps only `specresp`.
- Numbers that differ from 0.4 on purpose:
    - `Zedge` follows XSPEC (xszedg.f), $\exp(-D\,(E(1+z)/E_c)^{-3})$ from the redshifted
      edge up; 0.4 absorbed more and more above the edge and ignored z in the threshold.
    - `Lorentz` and `Zgauss` are integrated exactly in each bin, so a line narrower than
      the bins no longer loses its flux.
    - `Pileup` loses the events piled up above the top of the response grid; 0.4 wrapped
      them around to the lowest energies (up to 1e-3 of the counts, more for hard
      sources). A grid whose start is a rounded multiple of the bin width (EPIC-MOS) no
      longer puts piled events one bin too low.
    - `Phabs` and `Wabs` extrapolate their cross-sections in log-log outside 0.1-20 keV,
      like `Tbabs`, instead of no absorption above 20 keV and total absorption below
      0.1 keV.
    - `NSatmos` interpolates its table in log T and log g as XSPEC does (0.4 differed by
      up to 8 %), and gives zero flux outside the energies of its table instead of NaN.
- A spectral model is computed as it is written: each component once, then one operation
  per `+` and `*` (`Tbabs() * (a + b)` is one sum and one product; each branch was
  multiplied on its own). Fluxes of models with a factor on a sum, or several factors in
  a row, change by rounding (a few units in the last place).
  `SpectralModel.flux(..., without=("tbabs_1",))` leaves multiplicative components out,
  for the flux before absorption.
- The fixed steps of each path are fused into one matrix, built once on the host; the
  arrays of the model are passed to compiled functions as arguments (`model.arrays`).
- `prior_predictive_coverage` moves to `jaxspec.plot.prior_predictive_coverage(model)`.
- With a user energy grid, a `ConstantShift` shifts the model before it is resampled
  (changes the expected counts by up to a few 0.1 %).
- `PileupModel` becomes the effect `Pileup`, which acts on everything entering its
  instrument. Per branch, each branch receives its share of the piled-up spectrum (0.4
  piled up each branch alone), and a gain applies before the pile-up (0.4 applied it
  after).
- `FitResult.plot_ppc` draws each observation with `plot_ppc`: `plot_components` and
  `plot_background` become `components` and `background`; `alpha_envelope`, `style`,
  `title`, `figsize` and `x_lims` are gone (set them on the returned figures). The y axis
  shows counts per second and per keV by default (`y_type="countrate_density"`, new), the
  residuals are in σ of the posterior predictive counts or a ratio (`residuals="ratio"`),
  `step=True` draws the data as a step line for spectra of thousands of channels, and
  the components show the posterior of their expected counts rather than Poisson draws.
  The plots no longer call `plt.show()`, and `prior_predictive_coverage` returns its
  figures.
- Objects are displayed with treescope; the graph is a networkx `MultiDiGraph`. The
  counts of an observation, the effective area and the redistribution matrix are drawn
  under their field as interactive treescope figures: zoom in, and hover or click a cell
  for its value and its energies.

### Fixed

- `VIFitter` draws the posterior of the guide with `sample_posterior`, so a Laplace guide
  keeps its covariance instead of collapsing onto the MAP.
- The quality-filtered grouping is used everywhere (it was not for the background).
- `DataPHA.from_file` reads the `GROUPING` and `QUALITY` columns even when the file also
  has a `= 0` keyword, as Sherpa and XSPEC do: the bad channels of the NGC 7793 ULX-4
  example spectra, flagged in the column only, were read as good.
- The OGIP readers follow the standard more closely (the fixes of #285 and #296 to the 0.4
  readers, ported): `F_CHAN` numbers channels as `EBOUNDS` does (channels not starting at
  0, or not contiguous, were shifted; `TLMIN` is no longer needed), a group naming a
  channel absent from `EBOUNDS` and a file with several `MATRIX` extensions are refused,
  energies in eV and areas in m² are converted, a response that includes the area
  (`HDUCLAS3 = 'FULL'`, or a matrix in units of area) refuses an ARF on top of it, the ARF
  must have the energy bins of the RMF, a spectrum with `STAT_ERR` or `POISSERR = F` is
  read with a warning (the likelihood ignores the errors), the exposure must be positive,
  and the files a header names are found by their exact name or its `.gz`, not by a backup
  sharing their prefix, an absolute name kept as is.
- `SpectralModel.to_mermaid()` draws `+` and `×` instead of `**+**` and `**x**`, with
  stable node ids.
- The mermaid diagrams of the documentation render on the notebook pages, and on every
  page after one (require.js, loaded for the notebooks, stopped mermaid from starting).
- The documentation typesets its equations once MathJax is ready, without the
  `MathJax.typesetPromise is not a function` error of the first page.

- The residuals of `plot_ppc` were divided by the 16-84 % width of the posterior
  predictive counts, twice their standard deviation: they showed half their size. The
  error bars of the data were √2 too large (quantiles of a negative binomial); they are
  the 1σ Poisson interval of Garwood (1936). With `min_counts` or `grouping`, a photon
  flux divided merged groups by the sum of their areas rather than by their mean.
- A table model cropped by `energy_band` to less than the energy grid of the response
  left the bins outside unabsorbed (`MTable`, `ETable`) or empty (`ATable`); it raises,
  as it does in `photon_flux` and `energy_flux` on a wider grid.
- `APEC` in single precision lost the continuum of the bins far above its peak (percent
  errors, negative bins).
- `APEC` components built alike (one per pulse) are evaluated in one batch again.
- `APEC(velocity=...)` without `broadening=True`, and `z` or `escale` on a table whose
  file does not declare them, raise instead of being ignored.
- A shared parameter is named after the first path added, so a later `add` never renames
  a row, and a table kept in a variable stays the table of its model after an `add`.
- `log_likelihood` and `log_posterior_prob` accept aliases, and raise on an unknown name
  or a missing free parameter instead of ignoring it or failing without a message.
  `log_likelihood` returns -inf at an impossible point, as `log_posterior_prob` does (it
  returned the most negative float).
- `set_priors` with a vector prior gives the parameter a vector value, as at
  construction, instead of breaking every evaluation.
- A path refused by `Model.add_path`, `add` or `add_background` leaves the model
  unchanged: none of its nodes or parameters stay behind to be sampled.
- A bare component added to a `Model` is wrapped once: added twice to the same
  observation it is refused like a named model, and on several observations it is one
  source.
- `add_background` names its nodes after the observation (`obs_1_background`, ...) when
  the observation has no name, and an `"own"` background may get its paths before or
  after it. A background observation placed on a path without paths of its own raises
  instead of silently contributing nothing.
- Changing `model.n_points` or `model.sparse` after an evaluation takes effect.
- A `Model` first evaluated inside `jax.jit` keeps working outside it, and a `Model` (so a
  saved `FitResult`) survives `copy.deepcopy`, pickle and dill.
- A multivariate prior (e.g. `MultivariateNormal`) on a vector parameter samples one value
  of the parameter's shape, and a free vector built from a distribution alone works with
  `array_to_dict` and `fakeit`.
- `fakeit(model, model.prior_samples(...))` works with linked parameters and derived
  quantities, which it ignores.
- An `"own"` background seen through the same instrument as its source no longer raises
  "must continue alike" when that instrument has an effect on the rate (e.g. `Pileup`).
- Spectral models of the same structure that tie their parameters differently (one
  parameter in two slots of one model only) are no longer evaluated together with wrong
  values.
- `forward(components=True)` through an effect on the rate: the counts recorded in energy
  bins that no source reaches are shared by each source's whole rate, so the components
  add up to the total.
- Latent and fixed background recipes, and ungrouped spectra, no longer build a dense
  n × n identity grouping matrix.
- `+` refuses an operand without an additive component (e.g. `Tbabs() + Powerlaw()`),
  which silently dropped the multiplicative component; use `*`.
- The same multiplicative component used twice applies twice: `c * c * p` is `c²·p` (it
  applied once).
- `name=` given to a component is used: `(Powerlaw(name="hard") +
  Blackbodyrad(name="soft")).named("src")` has parameters `src.hard.*` and `src.soft.*`.
- `SpectralModel.integrated_flux` passes the model's tables to the compiled function
  instead of embedding them, and prepares the model on its grid like fits do (0.9 s to
  0.2 s per call with APEC).
- `Powerlaw` stays accurate near alpha = 1 in single precision and has the right gradient
  there (it was 0 within 1e-8 of alpha = 1, and float32 bins were off by up to 20 % at
  alpha = 1.001).
- `Blackbody`, `Blackbodyrad`, `FDcut` and `Highecut` no longer give NaN gradients where
  an exponential overflows (small kT or Ef, especially in float32).
- `NSatmos` has finite gradients inside 1.125 R_S, and shares its table between
  instances, so models of the same structure are evaluated together.
- `Agauss`, `Zagauss` and `Zgauss` no longer warn about float64 in single precision.
- A Chandra Source Catalog pha3 file, whose `BACKFILE` names the file itself, gives its
  background spectrum (`HDUCLAS2 = 'BKG'`): `obs.background_file` is `<file>[BKG]`, which
  `Observation.from_file` reads. The source spectrum was loaded as its own background. A
  file holding several spectra of one kind raises.
- Counts are no longer truncated: a `RATE` column and the total counts rebuilt from a
  NET spectrum are rounded (a NET spectrum lost about 4 % of its counts, and a `RATE`
  column one count in a third of its channels). A `RATE` column that holds no whole
  number of counts, to the precision of the column, raises.
- A NET spectrum whose background file is `none` or missing raises instead of being
  fitted as total counts.
- `GROUPING = 0` (no grouping, written by CIAO) makes the channel a group of its own, as
  in XSPEC and Sherpa. It was merged into the previous group, and a column of zeros
  crashed.
- `AREASCAL` multiplies the expected counts of the sources of its observation; it only
  entered the background ratio.
- A user energy grid with gaps, resampled onto another grid, no longer spreads flux into
  its gaps.
- An RMF row reads only its `N_GRP` groups, and a channel past the last one raises
  instead of being dropped. RMFs are read up to 9 times faster.
- `DataPHA(counts, exposure)` works with its default `quality`.
- `min_counts` and `grouping` in the plots (`plot_counts`, `plot_model`,
  `plot_residuals`, `plot_ppc`) no longer merge groups across a gap (bad channels, chip
  gaps): the gap stays empty and the plotted density matches the counts.
- Residuals in σ against predictive draws show the groups where every draw is 0 (with
  the variance of a single count among the draws, a lower bound) instead of dropping them.
- The treescope figures of grating spectra and responses (channels in decreasing energy,
  e.g. RGS) no longer fail.
- Each `FitResult` keeps its own copy of the model: editing `result.model` no longer
  changes the fitter, its next fits or other results.
- `FitResult.converged`, `to_chain`, `table` and `plot_corner` leave out posterior
  variables that cannot vary (derived from fixed parameters only), which made `converged`
  always False and the corner plot crash; `to_chain` works with a single free parameter.
- `FitResult.plot_ppc(components=...)` draws on each observation the names that reach it,
  instead of raising on a background spectrum.
- Extra observed sites of your own NumPyro model (`numpyro.factor`, a measurement) no
  longer crash the fit after sampling; they stay out of the log-likelihood and posterior
  groups.
- Importing `jaxspec.fit` no longer initialises the JAX backend, so
  `numpyro.set_host_device_count` still works afterwards.
- `photon_flux`, `energy_flux` and `luminosity` of a `FitResult` evaluate the posterior
  draws in batches, which bounds their memory (APEC models).

### Removed

- `jaxspec.data._validation` (#296): its checks guarded the 0.4 `from_matrix` boundaries
  and needed `sparse`; what applies to the readers is in `jaxspec.data.ogip`.

- `Observation.plot_counts()`, replaced by `jaxspec.plot.plot_counts(obs)`.
- The live comparisons against XSPEC (`tests/_deferred`), to be ported later.
- The `flax` and `sparse` dependencies.
- `jaxspec.model.list`, `jaxspec.util.integrate`, `jaxspec.util.misc.catchtime` and
  `jaxspec.util.abundance.element_data`, all unused, and the `mendeleev` and `seaborn`
  dependencies.
- `NSatmos.interp_flux_func`, the `consolidate_samples` argument of
  `Fitter.build_inference_data` (the samples are always gathered on one device), and
  `jaxspec.data.util.find_file_or_compressed_in_dir`.
- `DataPHA.channel`, `backfile`, `respfile`, `ancrfile` and `flags`; the raw columns of
  `DataARF`; `DataRMF.low_threshold`, `matrix` and its raw columns.

## [0.4.0] — unreleased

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
| `Diskbb().norm` = $\cos i\,(r_{\rm in}/d)^2$ | `Diskbb().norm` = photon flux over `flux_band` (0.5–10 keV by default); the XSPEC value is the derived site `norm_xspec` |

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
  the XSPEC normalization $\cos i\,(r_{\rm in}/d)^2$ that their band-flux `norm` replaces
  (see *Breaking — models*), so the apparent inner disk radius stays directly readable
  from the posterior.
- `APEC` in `jaxspec.model.additive`: the whole XSPEC APEC family (`apec`, `bapec`,
  `vapec`, `bvapec`, `vvapec`, `bvvapec`) as one component, selected via
  `broadening` and `abundances`, evaluating an AtomDB v3.1.3 table (0.1–15 keV,
  kT ∈ [0.08, 38.5] keV) with exact per-bin erf line integrals and an FFT-broadened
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
- **`Diskbb.norm` changed meaning.** It was XSPEC's $\cos i\,(r_{\rm in}/d)^2$; it is now
  the unabsorbed photon flux of the disk, in photons cm⁻² s⁻¹, over `flux_band` — a new
  constructor argument defaulting to 0.5–10 keV. `Diskpbb` follows the same convention.
  Priors written for the XSPEC normalization must be rescaled. The band flux is a much
  less degenerate coordinate than the XSPEC norm — its posterior correlation with
  $T_{\rm in}$ drops from ≈ −1 to ≈ −0.4 in a typical XMM band, for roughly three times
  the effective samples per second — which is why the convention changed. The XSPEC value
  is still recorded per draw as the derived site `norm_xspec`.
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
  energy once — N+1 points instead of 2N at `n_points=2` — and `MTable`/`ETable` read
  their running integrals once per bound. On the NGC 7793 example (3 observations,
  float32) the likelihood of absorbed models gets ×1.3–1.5 faster, value and gradient
  alike, for a single call, and ×1.0–1.8 with 4 chains running in parallel. Results are
  unchanged up to rounding. Grids with gaps, unsorted bins or traced bounds keep the
  former per-bin evaluation; a fitted `ConstantShift` keeps the shared bounds.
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
