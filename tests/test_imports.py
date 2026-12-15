"""Guard that every module imports, and that import *order* never matters.

Three distinct failures live here:

* **Import cycles.** The fitters return a ``FitResult`` and ``FitResult`` holds the
  forward model. If any fitter imports ``FitResult`` eagerly a cycle can close and
  importing ``jaxspec.result`` *first* raises ``ImportError``. Catching that
  needs a fresh interpreter per entry point — once another test module has imported
  jaxspec in a working order, ``sys.modules`` hides it.
* **Modules that simply do not import.** A leaf module nothing else imports can break
  (an upstream dropping a column, say) and no test notices, while it is still public and
  rendered in the API docs. One subprocess importing everything is enough, and is cheap.
* **Imports against the package layering.** ``data`` reads files and knows nothing of
  models; ``model`` holds what has parameters and knows nothing of data or of the
  forward graph; ``forward`` composes both and knows nothing of fitting; ``plot`` and
  ``result`` read fits but know nothing of how they are made.
"""

import ast
import os
import pkgutil
import subprocess
import sys

from pathlib import Path

import pytest

# Entry points a user might reach for *first*. Order matters here, so each gets its own
# interpreter; keep the list to genuine entry points to bound the runtime.
# (`jaxspec.fit._fitter` and `jaxspec.model.abc` import their package first: no entry of
# their own.)
ENTRY_POINTS = [
    "jaxspec.result",
    "jaxspec.plot",
    "jaxspec.fit",
    "jaxspec.data",
    "jaxspec.forward",
    "jaxspec.model",
]


@pytest.mark.parametrize("module", ENTRY_POINTS)
def test_module_imports_first_in_a_fresh_interpreter(module):
    result = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        capture_output=True,
        text=True,
        env={**os.environ, "MPLBACKEND": "Agg"},
    )
    assert (
        result.returncode == 0
    ), f"`import {module}` failed as the first jaxspec import:\n{result.stderr}"


def test_debug_info_script_runs():
    """`jaxspec-debug-info` is the command users run when their install is broken: it
    depends on nothing beyond the standard library and the packages it reports on. Run out
    of process, so that a module already imported cannot hide a missing dependency."""
    result = subprocess.run(
        [sys.executable, "-c", "from jaxspec.scripts.debug import debug_info; debug_info()"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "jaxspec" in result.stdout
    assert "not installed" not in result.stdout.split("JAX")[0].split("Packages")[1]


def _all_jaxspec_modules() -> list[str]:
    """Every importable module in the installed package, discovered — never listed.

    A hand-maintained list silently misses every module added after it.
    """
    import jaxspec

    return sorted(name for _, name, _ in pkgutil.walk_packages(jaxspec.__path__, prefix="jaxspec."))


def test_every_module_imports():
    """Import every module in one subprocess.

    Order-independence is covered by the per-entry-point tests above; this only asks
    whether each module imports *at all*.
    """
    modules = _all_jaxspec_modules()
    assert len(modules) > 20, f"module discovery looks broken: {modules}"

    script = (
        "import importlib, sys\n"
        f"mods = {modules!r}\n"
        "failed = []\n"
        "for m in mods:\n"
        "    try:\n"
        "        importlib.import_module(m)\n"
        "    except Exception as exc:\n"
        "        failed.append(f'{m}: {type(exc).__name__}: {exc}')\n"
        "print('\\n'.join(failed))\n"
        "sys.exit(1 if failed else 0)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={**os.environ, "MPLBACKEND": "Agg"},
    )

    assert result.returncode == 0, f"modules failed to import:\n{result.stdout}{result.stderr}"


# The subpackages each one may not import.
FORBIDDEN = {
    "graph": {"data", "model", "forward", "fit", "result", "plot", "util"},
    "data": {"model", "forward", "fit", "result", "plot"},
    "model": {"data", "forward", "fit", "result", "plot"},
    "forward": {"fit", "result", "plot"},
    "result": {"fit"},
    "plot": {"fit"},
}


def _imported_subpackages(path: Path, package: str) -> set[str]:
    """The ``jaxspec.<subpackage>`` names imported by a module, relative imports resolved."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            targets = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            parts = package.split(".")
            prefix = ".".join(parts[: len(parts) - node.level + 1]) if node.level else ""
            targets = [".".join(filter(None, [prefix, node.module]))]
        else:
            continue
        found |= {t.split(".")[1] for t in targets if t.startswith("jaxspec.")}
    return found


@pytest.mark.parametrize("subpackage", FORBIDDEN)
def test_import_directions(subpackage):
    import jaxspec

    root = Path(jaxspec.__path__[0])
    offenders = {}
    for path in (root / subpackage).rglob("*.py"):
        parts = path.relative_to(root.parent).with_suffix("").parts
        package = ".".join(parts if path.name == "__init__.py" else parts[:-1])
        if bad := _imported_subpackages(path, package) & FORBIDDEN[subpackage]:
            offenders[str(path.relative_to(root))] = sorted(bad)

    assert not offenders, f"jaxspec.{subpackage} imports what it must not: {offenders}"
