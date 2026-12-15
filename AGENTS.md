# Contributing to jaxspec with a coding agent

jaxspec is a Bayesian spectral fitting library for X-ray astronomy, built on JAX, Equinox,
networkx and NumPyro. Spectral models are connected to observations through instrument
responses in an explicit graph, and fitted by MCMC, nested sampling or variational
inference.

This file says what an agent cannot guess from the code. `docs/contribute/index.md` is the
guide of contributors, and `docs/contribute/internal.md` explains how a model is evaluated:
read it before changing `jaxspec.graph` or `jaxspec.forward`.

## Commands

```bash
uv sync --frozen                             # every group, from the tracked uv.lock
uv run pytest -m "not slow"                  # the fast subset, a few minutes
uv run pytest tests/test_results_smoke.py    # all a FitResult gives, on tiny fits (~30 s)
uv run pytest tests/test_imports.py          # every module imports, the layering holds (~30 s)
uvx ruff@0.8.4 check src tests               # the version CI and pre-commit pin
uvx ruff@0.8.4 format --check src tests
uv run python scripts/render_notebooks.py    # after a change to a notebook: its page, to commit
uv run zensical build --strict               # after a change to a page or to a docstring
```

- Python 3.12.
- Before handing a change over: the fast subset and both ruff commands. After a refactor,
  the smoke test, and after moving code, the import test.
- The slow tests (`-m slow`) fit for real and take more than an hour. Run those the change
  concerns (`-k`), and say which were not run.
- The first run fetches example spectra and tables from `renecotyfanboy/jaxspec-database`
  (pooch, into the cache of the OS). Without network the tests that need them fail: say so,
  do not skip or mock them.
- CI leaves `tests/test_apec.py` out (it skips by itself when its 88 MB table cannot be
  fetched): run it when a change touches APEC.
- The tests enable float64 (`tests/conftest.py`). jaxspec does not: users compute in
  float32 unless they ask.

## Where things are

- `src/jaxspec/graph`: the engine. Parameters (`Param`), spaces (energy grids, channels),
  nodes, and the walk that evaluates them. It knows nothing of spectra or files.
- `src/jaxspec/data`: the OGIP readers. They read, the observation decides.
- `src/jaxspec/model`: the components (additive, multiplicative), the operators and
  `SpectralModel`.
- `src/jaxspec/forward`: responses, observations, lots, instrument effects, and `Model`,
  the graph from spectral models to observations.
- `src/jaxspec/fit`, `result`, `plot`: the fitters, `FitResult`, the plots.
- `tests/`: one file per subject.
  `tests/_deferred/` is not collected (its README says what each file waits for).
- `docs/`: the site, pages and notebooks, built by Zensical from `zensical.toml`.

Imports go one way: `graph` and `data` import none of the other packages, `model` only
`graph`, `forward` neither `fit`, `result` nor `plot`, and `result` and `plot` never `fit`
(`jaxspec.util`, the downloads, stands apart). `tests/test_imports.py` enforces it: a change
that needs an import the other way belongs in another package.

## How the code is written

**The graph is generic.** It knows sources, linear nodes (a number, a vector, a matrix),
other operators and outputs. A feature is a node, a component, or a helper that composes
them, as `Model.add_background` composes `add` and `add_path`. It is never a rule of the
engine for one use, nor a marker class.

**Refuse only what cannot be computed.** No defensive check, warning or fallback for what
might go wrong. A refusal is raised once, on the host, before anything is traced, and its
message names the object, says what is, then what to write:

```python
raise ValueError(
    f"{name} is an operator, applied with `@`: write {name}() @ model, not {name}() * model."
)
```

Unknown parameter names all go through `check_known` (`graph/param.py`).

The readers of OGIP files (`src/jaxspec/data`) are the one place that warns. They follow
the standards first. A file that departs from them and can still be read is read with an
`OGIPWarning`, raised through `_tolerate(file, message)`, which says what was assumed. A
file that follows the standard raises none: in `tests/test_ogip.py` a warning that is not
expected is an error. `docs/dev/ogip-input-validation.md` lists every case, next to what
XSPEC does of it.

**No compatibility layer.** Until 0.5.0 is released, an old form is removed, with its line
in `CHANGELOG.md`. No alias, no deprecation, no error that redirects.

**A docstring says what the thing is**, in a sentence that starts with it: "A factor on the
effective area, the same at all energies", "The space of the input, when the output is
needed on `space`". Then what a user must know, and `Parameters:` (Google style, rendered
by mkdocstrings). A cross-reference takes the path where the object is defined:
``[`Param`][jaxspec.graph.param.Param]``. A component gives its formula and its parameters
with symbol, argument and unit, as `Powerlaw` does. A helper whose name says it all has
none.

**A comment gives the reason the code cannot show**: the physics, the numerical trap, the
measured cost.

```python
# A safe width keeps the unused branch, and so the gradients, finite.
# exp(-x) / (1 - exp(-x)) = 1 / expm1(x), without overflow (and NaN gradients).
```

None that repeats the line under it, tells the history of a change, or keeps dead code.

**Names are plain words for what a value is**: `needs`, `moved`, `shares`, `lead`, `own`.
The words of the domain keep one meaning: an *operator* acts on a flux (not a
"convolution"), `Area*` corrects a normalisation and `Energy*` an energy scale (no "gain"),
a *lot* is an array of observations, a *contribution* is a path from a source to an
output. Keep the spelling that is there (`Parametrised`, normalisation): no spelling pass.

**Small code.** Short functions, no layer for a single use, no option nobody asked for.
`from __future__ import annotations` first, relative imports inside the package, type
hints on what a user calls, and what a module exports in its `__all__`.

### JAX and Equinox

- Nodes and components are Equinox modules that compare by identity (`Parametrised`). A
  parameter is a `Param` in a static field declared with `param(default)`, and the methods
  receive the values as keyword arguments:
  `def cumulative_continuum(self, energy, *, alpha, norm)`.
- What does not depend on the parameters is decided once, on the host, in numpy: grids,
  windows, tables (`__init__`, `needs`, `prepare`). `apply`, `continuum`, `factor` and
  `transform` are traced: `jax.numpy`, and no Python branch on a value.
- Arrays are leaves, never constants. A lookup table is a plain `np.ndarray` field with a
  leading underscore, read by a cached function so that instances share it (`Tbabs`), and
  compiled code receives it as an argument. Code that compiles around `model.forward`
  passes `model.arrays`. `tests/helpers.no_captured_constants` makes an embedded array an
  error.
- Never cache what may hold a tracer (an `EnergyBins`, a value). Caches are static and
  keyed by grid (`GridCache`).
- Values may carry leading axes, those of a lot, before the spectral axis: act on the last
  axis and keep the others.
- Values and gradients stay finite over the whole support of a prior, in float32 too: a
  safe value in the branch `where` does not take, `expm1` or `arctan2` rather than the
  difference of two large numbers. Where a form loses precision, the comment says how much.
- A claim about speed is a measurement of the compiled model and of its gradient
  (`model.forward`, the potential of a fit), not of a function alone, which XLA optimises
  differently. The number goes in the comment or in the changelog.

### Adding a component, an operator, a node

- An additive component (`model/additive.py`) subclasses `AdditiveComponent` and defines
  `cumulative_continuum` (a primitive: exact, evaluated once per bin bound, to prefer),
  `integrated_continuum` (the integral over each bin) or `continuum` (integrated by
  trapezoid). A multiplicative one (`model/multiplicative.py`) defines `factor`. Both are
  written in the frame of the source: the base classes apply the `redshift` every
  component takes (`ModelComponent._rest_frame`), with the convention of XSPEC. A
  parameter a component has only when it is given is `param(default, optional=True)`.
- Add the class to the `__all__` of its module: the tests (`test_models.py`,
  `test_energy_bins.py`) and the API reference take the components from it.
- An operator (`model/operators.py`) subclasses `OperatorComponent`: `transform`, and
  `input_grid` when it moves flux across the bounds of the grid. It applies with `@`.
- An instrument effect (`forward/instrument.py`) is a `Node` of the chain of an
  observation, never a component. `linear = True` only when the node gives the sum of two
  values for their sum: contributions are then summed before it.
- The pages of `docs/references/` list their members, except `additive.md` and
  `multiplicative.md`, which render their module: add a new public class or method there.
- Formulas, units and default values come from a reference cited in the docstring or in
  the test (the XSPEC manual or routine, a paper), not from memory.

## Tests

- A test is named after the fact it checks: `test_a_shift_of_nothing_changes_nothing`,
  `test_a_tilt_shared_by_two_cameras_is_one_parameter`.
- It compares with an independent reference: a closed form, scipy, numbers from XSPEC or
  from a paper, the same computation written directly in numpy. Not with an output of the
  code saved earlier.
- The tolerance is explicit, and as tight as the computation allows (1e-12 for the same
  formula in float64). What must hold in float32 is tested under
  `with jax.enable_x64(False)`.
- A test that fits for real is marked `@pytest.mark.slow`. A fast test that needs a result
  takes a `quick_*` fixture of `tests/conftest.py` (20 warm-up steps, 20 samples).
- A failing test is reported, with its output. It is not skipped, marked `xfail` or deleted.

## Docs and changelog

- A page says what a user writes and what they get, shortly, without the internals (those
  are in `docs/contribute/internal.md`).
- CI does not run the code blocks of the pages: run the ones you touch. A mermaid diagram
  is the output of `model.to_mermaid()`, not written by hand.
- Notebooks live under `docs/` (others are gitignored) and the build does not execute
  them: their outputs are committed. Run again the cells you change, and leave the rest of
  the file byte for byte.
- Zensical reads Markdown only: `scripts/render_notebooks.py` writes each notebook as a
  page next to it (`load_data.md` and `load_data_files/` for `load_data.ipynb`). The pages
  are committed: Read the Docs builds the site and nothing else. Edit the notebook, never
  the page, then run the script and hand over the notebook, its page and its figures
  together. The script runs no notebook, and refuses one with a cell that was not run.
  Links in a notebook are those of a page:
  `[plot_ppc](../references/plots.md#jaxspec.plot.plot_ppc)`. A new notebook takes a line
  in the `nav` of `zensical.toml`.
- `tests/test_docs.py` checks that every page is the one its notebook gives, in the fast
  subset (and the `pages` job of CI on every change). `--notebooks` also runs the
  notebooks, from seconds to more than an hour each: run those you changed (`-k`).
- A change a user can see gets an entry in `CHANGELOG.md`, under `## [0.5.0] — unreleased`.

## Scope of a change

- A change that is more than a small fix (a typo, a broken link, a bug fixed in a few
  lines) starts from an issue or a discussion where a maintainer agreed (`AI_POLICY.md`).
  Without one, stop and offer the contributor a draft of the issue.
- One subject. No renaming, reformatting or refactoring of code the task does not touch.
- No new dependency, no change to a dependency bound or to `uv.lock` unless it is the task
  (`pyproject.toml` says why numpyro has an upper bound).
- No large file: pre-commit refuses more than 5 MB. Tables and example spectra live in
  `renecotyfanboy/jaxspec-database`, registered with their hash in
  `src/jaxspec/util/online_storage.py`.
- Nothing that silences a check: no `# noqa`, no broad `except`, no skipped test.
- No plan, summary or report file in the repository: what was done goes in the pull
  request.
- Stop and ask the contributor rather than choose when the change needs a rule in
  `jaxspec.graph`, when a public name changes, or when a result
  differs from XSPEC.

## Handing over

- A commit message is an imperative sentence, capitalised, without prefix:
  `Add instrument effects as nodes of an observation's chain`. It credits the agent with
  an `Assisted-by: <tool>:<model>` trailer, never with `Co-authored-by`.
- The pull request follows `.github/pull_request_template.md`, which `gh pr create --body`
  does not apply: where the change was agreed, the tool and model, what changes and why,
  the commands that were run with their result, and what was not run or not checked (the
  slow tests, a comparison with XSPEC).
- The contributor decides to open it, has read the diff and answers for it and for the
  review. An agent opens no issue or pull request on its own.
