# Contributing to jaxspec

Before writing more than a small fix, open an issue or a discussion and wait for a maintainer
to agree. This rule and the use of AI tools are covered by the
[AI policy](https://github.com/renecotyfanboy/jaxspec/blob/main/AI_POLICY.md).

## Install `jaxspec` repository locally

Adding content to the `jaxspec`'s source code requires you to clone the repository locally. This is done by running the
following command in your terminal:

```bash
git clone https://github.com/renecotyfanboy/jaxspec
cd jaxspec
```

## Set up a clean environment

`jaxspec` uses [uv](https://docs.astral.sh/uv/) to manage its dependencies and lock file,
and supports Python 3.12 to 3.14. First,
[install uv](https://docs.astral.sh/uv/getting-started/installation/). Then, run the
following command from the directory where you cloned the repository. It installs
`jaxspec` and every dependency group in a dedicated environment (`.venv`).

```bash
uv sync --frozen
```

`--frozen` installs exactly the versions recorded in the tracked `uv.lock`, which is what
CI does — so your environment reproduces CI's. Drop the flag (and commit the updated lock)
only when you intend to change a dependency.

## Running the tests

```bash
uv run pytest -m "not slow"     # fast subset, a few minutes
uv run pytest                   # everything, including the fits: more than an hour
```

## Code quality

We use [ruff](https://docs.astral.sh/ruff/) to enforce code quality standards, which proposes both a linter and a
formatter. They are set up with the pre-commit hooks (see below).

### Pre-commit hooks

We use [pre-commit](https://pre-commit.com/) to run the linter and formatter automatically before each commit.
All the hooks are defined in `.pre-commit-config.yaml` and can be run manually with

```bash
uv run pre-commit run --all-files
```

If you want to install the pre-commit hooks so they run automatically, use

```bash
uv run pre-commit install
```

## Building the documentation

The documentation site is built by [Zensical](https://zensical.org) from the Markdown
pages and the notebooks of `docs/`. You can build and serve it locally with the following
command.

```bash
uv run zensical serve
```

Each notebook is a page of the site, which shows the outputs saved in the notebook. The
build of the site does not run any notebook, neither on Read the Docs nor on your machine.
Indeed, some notebooks take more than an hour to run, and some of them need data that are
only available locally. For this reason, each notebook is committed with its outputs.
After a change to a notebook, run it in place and commit it.

```bash
uv run jupyter nbconvert --to notebook --execute --inplace docs/examples/load_data.ipynb
```

The tests check that every cell of every notebook was run without error. They can also
run the notebooks when you ask for it, which takes from a few seconds to more than an hour
for each notebook.

```bash
uv run pytest tests/test_docs.py --notebooks -k load_data
```

To add a new notebook to the site, add a line for it in the `nav` section of
`zensical.toml`.
