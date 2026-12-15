"""Write the notebooks of the documentation as Markdown pages, for Zensical to build.

Zensical reads Markdown only. Each notebook of `docs/` gives a page next to it, with the
outputs it was saved with.

    python scripts/render_notebooks.py

Nothing is executed here: a notebook is run beforehand, where its data are and for as long
as its fits take, and saved with its outputs. One that was not run is refused.

`docs/examples/load_data.ipynb` gives `docs/examples/load_data.md` and its figures in
`docs/examples/load_data_files/`. Both are committed with the notebook, so that Read the
Docs has only the site to build: edit the notebook, never the page, then run this script
and commit the three together.
"""

import base64
import json
import re
import shutil

from pathlib import Path

DOCS = Path(__file__).parent.parent / "docs"

# The colours a terminal would show, in the text of a stream or of a traceback.
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# A widget, and where the notebook saved what the widgets showed: the progress of a fit.
WIDGET = "application/vnd.jupyter.widget-view+json"
WIDGETS = "application/vnd.jupyter.widget-state+json"
# The figures a page takes as files, the sharpest first.
FIGURES = {"image/svg+xml": "svg", "image/png": "png", "image/jpeg": "jpg"}


def _text(value) -> str:
    """A text of a notebook: one string, or its lines."""
    return value if isinstance(value, str) else "".join(value)


def _fence(body: str, info: str, mark: str = "`") -> str:
    """A fenced block, its fence longer than any the body holds."""
    fence = 3 * mark
    while fence in body:
        fence += mark
    return f"{fence}{info}\n{body.rstrip()}\n{fence}"


def _printed(body: str) -> str:
    """What a cell printed, as a block of text."""
    return _fence(ANSI.sub("", body), "text")


def _widget(model: str, widgets: dict) -> str:
    """A widget as HTML, as the notebook saved it: a progress bar between its two texts."""
    name, state = widgets[model]["model_name"], widgets[model]["state"]
    if name in ("HBoxModel", "VBoxModel"):
        children = (child.removeprefix("IPY_MODEL_") for child in state["children"])
        return " ".join(_widget(child, widgets) for child in children)
    if name == "HTMLModel":
        return state["value"]
    if name in ("FloatProgressModel", "IntProgressModel"):
        return f'<progress value="{state["value"]}" max="{state["max"]}"></progress>'
    raise ValueError(f"No rendering for a widget {name}.")


def _output(output: dict, figures: dict[str, bytes], stem: str, widgets: dict) -> str | None:
    """An output as Markdown, its figure added to `figures`; None when it shows nothing.

    Of the forms a notebook saved, the page takes the richest, in the order of JupyterLab.
    """
    if output["output_type"] == "stream":
        return _printed(_text(output["text"]))
    if output["output_type"] == "error":
        return _printed("\n".join(output["traceback"]))
    data = output["data"]
    if WIDGET in data:
        model = data[WIDGET]["model_id"]
        if model not in widgets:
            return None  # a notebook saved without the state of its widgets
        return f'<div class="nb-widget">\n{_widget(model, widgets)}\n</div>'
    if "text/html" in data:
        # Markdown leaves what a block of HTML holds as it is.
        return f'<div class="nb-html">\n{_text(data["text/html"])}\n</div>'
    if "text/markdown" in data:
        return _text(data["text/markdown"])
    for form, extension in FIGURES.items():
        if form in data:
            name = f"{stem}_{len(figures) + 1}.{extension}"
            content = _text(data[form])
            figures[name] = content.encode() if extension == "svg" else base64.b64decode(content)
            return f"![]({stem}_files/{name})"
    if set(data) == {"text/plain"}:
        return _printed(_text(data["text/plain"]))
    raise ValueError(f"No rendering for an output of forms {sorted(data)}.")


def render(notebook: Path) -> tuple[str, dict[str, bytes]]:
    """The page of a notebook, and its figures {file name: content}."""
    content = json.loads(notebook.read_text(encoding="utf-8"))
    widgets = content["metadata"].get("widgets", {}).get(WIDGETS, {}).get("state", {})
    figures: dict[str, bytes] = {}
    parts = [
        f"<!-- Written from {notebook.name} by scripts/render_notebooks.py: "
        "edit the notebook. -->",
        # A button of the theme, next to the title.
        f"[:material-download:]({notebook.name})"
        '{ .md-content__button .md-icon title="Download this notebook" download }',
    ]
    for cell in content["cells"]:
        source = _text(cell["source"])
        if cell["cell_type"] == "markdown":
            parts.append(source)
        elif cell["cell_type"] == "code" and source.strip():
            if cell.get("execution_count") is None:
                raise ValueError(
                    f"{notebook.name}: the cell starting with {source.splitlines()[0]!r} was "
                    "not run. Building the documentation runs nothing: run the notebook and "
                    "save it with its outputs first."
                )
            parts.append(_fence(source, "python"))
            try:
                shown = [_output(out, figures, notebook.stem, widgets) for out in cell["outputs"]]
            except ValueError as error:
                raise ValueError(f"{notebook.name}: {error}") from None
            shown = [output for output in shown if output is not None]
            if shown:
                # The block the theme draws under a code block, for what the code gives.
                parts.append(_fence("\n\n".join(shown), " html | div.result.nb-output\n", "/"))
    # The page is committed, and pre-commit removes the spaces that end a line (those of
    # an HTML output): written without them, it stays the page this script gives.
    lines = "\n\n".join(parts).split("\n")
    return "\n".join(line.rstrip() for line in lines) + "\n", figures


def write(notebook: Path) -> Path:
    """Write the page of a notebook and its figures next to it; the path of the page."""
    page, figures = render(notebook)
    folder = notebook.with_name(f"{notebook.stem}_files")
    shutil.rmtree(folder, ignore_errors=True)  # the figures of an earlier rendering
    if figures:
        folder.mkdir()
    for name, content in figures.items():
        (folder / name).write_bytes(content)
    page_path = notebook.with_suffix(".md")
    page_path.write_text(page, encoding="utf-8")
    return page_path


def notebooks(docs: Path = DOCS) -> list[Path]:
    """The notebooks of the documentation, without the checkpoints Jupyter leaves."""
    return sorted(path for path in docs.rglob("*.ipynb") if ".ipynb_checkpoints" not in path.parts)


if __name__ == "__main__":
    for notebook in notebooks():
        page_path = write(notebook)
        print(f"{notebook.relative_to(DOCS.parent)} -> {page_path.relative_to(DOCS.parent)}")
