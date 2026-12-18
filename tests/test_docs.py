"""The notebooks of the documentation.

Zensical shows each notebook of ``docs/`` as a page, with the outputs it was saved with:
Read the Docs runs no notebook. Two things can go wrong, and each has its test:

* **A notebook saved without its outputs**: a cell that was not run, or that ended in an
  error. Its page would show nothing, or a traceback. This test reads the files, and runs
  with the fast subset.
* **A notebook that no longer runs.** Each one runs in a fresh kernel, from its first cell
  to its last, and nothing is written back. They fit for real, from a few seconds to more
  than an hour each, so they only run when asked for::

      pytest tests/test_docs.py --notebooks -k load_data

  To renew the outputs a page shows, run the notebook in place instead::

      jupyter nbconvert --to notebook --execute --inplace docs/examples/load_data.ipynb
"""

import json

from pathlib import Path

import pytest

DOCS = Path(__file__).parent.parent / "docs"
# The notebooks of the documentation, without the checkpoints Jupyter leaves.
NOTEBOOKS = sorted(p for p in DOCS.rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts)
each_notebook = pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda path: path.stem)


@each_notebook
def test_notebook_was_run(notebook):
    """Each code cell of the notebook was run, without error."""
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    code = [c for c in cells if c["cell_type"] == "code" and "".join(c["source"]).strip()]
    not_run = ["".join(c["source"]).splitlines()[0] for c in code if c["execution_count"] is None]
    errors = [o["ename"] for c in code for o in c["outputs"] if o["output_type"] == "error"]

    assert not not_run, f"{notebook.name} has cells that were not run: {not_run}"
    assert not errors, f"{notebook.name} was saved with an error: {errors}"


@pytest.mark.slow
@each_notebook
def test_notebook_runs(notebook, request, tmp_path, monkeypatch):
    """A notebook runs from its first cell to its last."""
    if not request.config.getoption("--notebooks"):
        pytest.skip("takes from seconds to more than an hour: ask for it with --notebooks")

    import nbformat

    from ipykernel.kernelspec import install
    from nbclient import NotebookClient

    # The kernel named `python3` may be of another environment. This one is of the
    # interpreter running the tests: the notebook runs the jaxspec they test.
    install(prefix=str(tmp_path), kernel_name="jaxspec-tests")
    monkeypatch.setenv("JUPYTER_PATH", str(tmp_path / "share" / "jupyter"))

    NotebookClient(
        nbformat.read(notebook, as_version=4),
        kernel_name="jaxspec-tests",
        timeout=None,
        resources={"metadata": {"path": str(notebook.parent)}},  # its paths start there
    ).execute()
