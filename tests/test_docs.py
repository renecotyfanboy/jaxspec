"""The notebooks of the documentation.

Zensical builds pages from Markdown: ``scripts/render_notebooks.py`` writes each notebook
of ``docs/`` as a page, with the outputs it was saved with, and the page is committed with
its notebook. Read the Docs builds the site from what is committed: it runs no notebook
and writes no page. Three things can go wrong, and each has its test. The first two read
the files, and run with the fast subset:

* **A notebook that cannot be written as a page**: saved with a cell that was not run,
  with an error, or with an output the script cannot show.
* **A page that is not the one its notebook gives**: the notebook changed, and the script
  was not run again, or what it wrote was not committed.
* **A notebook that no longer runs.** Each one runs in a fresh kernel, from its first
  cell to its last, and nothing is written back. They fit for real, from a few seconds to
  more than an hour each, so they only run when asked for::

      pytest tests/test_docs.py --notebooks -k load_data

  To renew the outputs a page shows, run the notebook in place instead::

      jupyter nbconvert --to notebook --execute --inplace docs/examples/load_data.ipynb
"""

import json
import runpy

from pathlib import Path

import pytest

renderer = runpy.run_path(str(Path(__file__).parent.parent / "scripts" / "render_notebooks.py"))
each_notebook = pytest.mark.parametrize(
    "notebook", renderer["notebooks"](), ids=lambda path: path.stem
)


@each_notebook
def test_notebook_renders(notebook):
    """A notebook was run, without error, and its page holds its code and its figures."""
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    code = [cell for cell in cells if cell["cell_type"] == "code"]
    errors = [
        output["ename"]
        for cell in code
        for output in cell["outputs"]
        if output["output_type"] == "error"
    ]
    assert not errors, f"{notebook.name} was saved with an error: {errors}"

    page, figures = renderer["render"](notebook)

    for cell in code:
        assert "".join(cell["source"]).rstrip() in page
    assert page.count(f"]({notebook.stem}_files/") == len(figures)


@each_notebook
def test_the_page_of_a_notebook_is_the_one_the_script_writes(notebook):
    """The page and the figures next to a notebook are those it gives now."""
    page = notebook.with_suffix(".md")
    folder = notebook.with_name(f"{notebook.stem}_files")
    there = (
        page.read_text(encoding="utf-8") if page.is_file() else None,
        {path.name: path.read_bytes() for path in folder.glob("[!.]*")},
    )

    # Compared before the assertion: pytest would print megabytes of figures to report it.
    up_to_date = there == renderer["render"](notebook)

    assert up_to_date, (
        f"{page.name} is not the page {notebook.name} gives: run "
        "`python scripts/render_notebooks.py` and commit what it writes."
    )


def test_a_notebook_with_a_cell_that_was_not_run_is_refused(tmp_path):
    """Building the documentation runs nothing: what an unrun cell gives cannot be shown."""
    cell = {
        "cell_type": "code",
        "source": ["result = fitter.fit()"],
        "outputs": [],
        "metadata": {},
        "execution_count": None,
    }
    notebook = tmp_path / "unrun.ipynb"
    notebook.write_text(json.dumps({"cells": [cell], "metadata": {}, "nbformat": 4}))

    with pytest.raises(ValueError, match=r"unrun\.ipynb.*was not run"):
        renderer["render"](notebook)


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
