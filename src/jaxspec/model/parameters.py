"""The parameter table of a model: one row per parameter, addressed by name."""

from __future__ import annotations

import difflib
import fnmatch
import graphlib

from collections.abc import Iterable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from numpyro.distributions import Distribution

from .node import Link, Node, Param, name_params, to_param


class Parameters:
    """The parameters of a set of nodes.

    Each parameter is a row named after the first path found to it; the other paths
    that reach the same Param are aliases, accepted wherever a name is. Rows
    start as the Params of the nodes and can be changed here (``set_priors``, ``fix``,
    ``link``, ``share``); the nodes themselves never change.

    Parameters:
        owners: ``(prefix, node)`` pairs whose parameters are collected, e.g.
            ``("src.powerlaw_1", powerlaw)``.
    """

    def __init__(self, owners: Iterable[tuple[str, Node]]):
        names = name_params(owners)
        #: Canonical name -> the Param found on the nodes. Its key set never changes.
        self._params: dict[str, Param] = {ns[0]: p for p, ns in names.items()}
        self._names: dict[Param, str] = {p: ns[0] for p, ns in names.items()}
        self._aliases: dict[str, str] = {n: ns[0] for ns in names.values() for n in ns}
        self._rows: dict[str, Param] = dict(self._params)
        #: Incremented by every edit, so that cached compilations can tell they are stale.
        self.version = 0

    # --- reading ---------------------------------------------------------------

    def __getitem__(self, name: str) -> Param:
        return self._rows[self._canonical(name)]

    @property
    def names(self) -> list[str]:
        """Canonical names, in table order."""
        return list(self._rows)

    @property
    def aliases(self) -> dict[str, str]:
        """Every accepted name, mapped to its canonical name."""
        return dict(self._aliases)

    @property
    def free(self) -> list[str]:
        """Rows with a prior, in table order."""
        return [n for n, p in self._rows.items() if p.prior is not None]

    @property
    def fixed(self) -> list[str]:
        """Rows fixed at their value, in table order."""
        return [n for n, p in self._rows.items() if p.fixed]

    @property
    def linked(self) -> list[str]:
        """Rows computed from other rows (``link``, ``share``), in table order."""
        return [n for n, p in self._rows.items() if isinstance(p, Link)]

    @property
    def constant(self) -> list[str]:
        """Rows that cannot vary: fixed, or linked to such rows only, in table order."""

        def constant(name):
            row = self._rows[name]
            if isinstance(row, Link):
                return all(constant(self._source_name(s)) for s in row.sources)
            return row.fixed

        return [n for n in self._rows if constant(n)]

    @property
    def unset(self) -> list[str]:
        """Rows with neither a prior, a fixed value nor a link."""
        return [
            n
            for n, p in self._rows.items()
            if p.prior is None and not p.fixed and not isinstance(p, Link)
        ]

    def select(self, *patterns: str) -> list[str]:
        """Canonical names matching any of the names, aliases or glob patterns."""
        found = []
        for pattern in patterns:
            matches = [c for n, c in self._aliases.items() if fnmatch.fnmatchcase(n, pattern)]
            if not matches:
                raise KeyError(self._unknown(pattern))
            found += [c for c in dict.fromkeys(matches) if c not in found]
        return found

    def check_inference(self):
        """Raise if a parameter has neither a prior, a fixed value nor a link."""
        if self.unset:
            raise ValueError(
                f"No prior or value for {self.unset}. Give each a prior or a fixed value, "
                "at construction or with model.parameters.set_priors / fix."
            )

    # --- editing ---------------------------------------------------------------

    def set_priors(self, priors: Mapping[str, Distribution], *, strict: bool = True):
        """Make the matching rows free with these priors; later entries win.

        Keys are names, aliases or glob patterns. A key matching no row raises
        ``KeyError``, unless ``strict=False``. A linked row is unlinked and starts from
        its initial value, if it has one. As at construction, the value takes the shape of
        a sample of the prior.
        """
        rows = {}
        for pattern, prior in priors.items():
            if not isinstance(prior, Distribution):
                raise TypeError(
                    f"{pattern!r}: set_priors takes distributions; use fix(..., value=...) "
                    "for a value."
                )
            for name in self._select(pattern, strict):
                rows[name] = to_param(prior, self._current(name))
        self._rows.update(rows)
        self.version += 1

    def fix(self, *patterns: str, value: Any = None):
        """Fix the matching rows, at ``value`` or at their current value.

        A linked row is unlinked; its current value is its initial value. A row with no
        value (e.g. linked at construction) needs ``value``.
        """
        rows = {}
        for name in self.select(*patterns):
            current = self._current(name) if value is None else value
            if current is None:
                raise ValueError(f"{name!r} has no value of its own: fix it with value=...")
            rows[name] = Param(current, fixed=True)
        self._rows.update(rows)
        self.version += 1

    def link(self, name: str, fn, *sources: str):
        """Compute row ``name`` as ``fn(*sources)``, sources given by name."""
        self._rows[self._canonical(name)] = Link(
            fn, *(self._params[self._canonical(s)] for s in sources)
        )
        self.version += 1

    def share(self, *patterns: str):
        """Make every matching row equal to the first one, in table order."""
        selected = self.select(*patterns)
        first, *others = [n for n in self._rows if n in selected]
        for name in others:
            self._rows[name] = Link(_identity, self._params[first])
        self.version += 1

    # --- values ----------------------------------------------------------------

    def normalise(
        self, given: Mapping[str, Any] | None, *, strict: bool = True, override_fixed: bool = False
    ):
        """The given values by canonical name, fixed rows left out.

        Unknown names raise (unless ``strict=False``). A linked row cannot be given, and a
        fixed row only at its own value, possibly repeated along leading axes (draws), or
        at any value with ``override_fixed``, and then kept.
        """
        values = {}
        for key, value in (given or {}).items():
            if not strict and key not in self._aliases:
                continue
            name = self._canonical(key)
            row = self._rows[name]
            if isinstance(row, Link):
                raise ValueError(f"{key!r} is linked; set its sources instead.")
            if name in values:
                raise ValueError(f"{key!r} and another name both set {name!r}.")
            if row.fixed and not override_fixed and not _is_value_of(value, row):
                raise ValueError(
                    f"{key!r} is fixed: change its value in the parameter table with "
                    "fix(..., value=...), or give it a prior."
                )
            values[name] = value
        return {
            name: value
            for name, value in values.items()
            if override_fixed or not self._rows[name].fixed
        }

    def values(
        self,
        given: Mapping[str, Any] | None = None,
        *,
        strict: bool = True,
        override_fixed: bool = False,
    ):
        """Complete values of every row, ``{canonical name: array}``, links computed.

        ``given`` is checked by ``normalise``; the other rows take their fixed or initial
        value.
        """
        values = self.normalise(given, strict=strict, override_fixed=override_fixed)
        for name, row in self._rows.items():
            if name not in values and not isinstance(row, Link):
                if row.value is None:
                    raise ValueError(f"{name!r} has no value of its own: give it one.")
                values[name] = row.value
        return self.resolve_links({k: jnp.asarray(v) for k, v in values.items()})

    def resolve_links(self, values: dict[str, Any]) -> dict[str, Any]:
        """Add the linked rows to ``values``, in dependency order (traceable)."""
        links = {n: p for n, p in self._rows.items() if isinstance(p, Link)}
        order = graphlib.TopologicalSorter(
            {n: [self._source_name(s) for s in p.sources] for n, p in links.items()}
        )
        try:
            for name in order.static_order():
                if name in links:
                    link = links[name]
                    values[name] = link.fn(*(values[self._source_name(s)] for s in link.sources))
        except graphlib.CycleError as error:
            raise ValueError(f"Links form a cycle: {error.args[1]}") from None
        return values

    def fixed_values(self) -> dict[Param, Any]:
        """The node Params whose row is fixed, with the row value."""
        return {
            p: self._rows[name].value for name, p in self._params.items() if self._rows[name].fixed
        }

    def carry_over(self, other: Parameters):
        """Keep the edits made to ``other`` for the Params both tables hold, whatever
        their names."""
        for name, row in other._rows.items():
            param = other._params[name]
            if row is not param and param in self._names:
                self._rows[self._names[param]] = row

    def rebuild(self, owners: Iterable[tuple[str, Node]]):
        """Collect the rows of ``owners`` again, in place, keeping the edits of the Params
        still found: the table of a model stays one object as the model grows."""
        table = Parameters(owners)
        table.carry_over(self)
        vars(self).update(vars(table), version=self.version + 1)

    def by_param(self, values: Mapping[str, Any]) -> dict[Param, Any]:
        """Map the node Params to their row values, for evaluation."""
        return {p: values[name] for name, p in self._params.items()}

    # --- helpers ---------------------------------------------------------------

    def _canonical(self, name: str) -> str:
        if name not in self._aliases:
            raise KeyError(self._unknown(name))
        return self._aliases[name]

    def _current(self, name: str) -> Any:
        """The value of a row, or the initial value of its node Param if it is linked
        (``None`` for a Link given at construction)."""
        row = self._rows[name]
        return self._params[name].value if isinstance(row, Link) else row.value

    def _select(self, pattern: str, strict: bool) -> list[str]:
        try:
            return self.select(pattern)
        except KeyError:
            if strict:
                raise
            return []

    def _source_name(self, source: Param) -> str:
        if source not in self._names:
            raise ValueError(f"A link depends on {source!r}, which is not in this model.")
        return self._names[source]

    def _unknown(self, name: str) -> str:
        close = difflib.get_close_matches(name, self._aliases, n=1)
        return f"Unknown parameter {name!r}." + (f" Did you mean {close[0]!r}?" if close else "")

    def __repr__(self):
        import treescope

        return treescope.render_to_text(self._rows)

    def _repr_mimebundle_(self, include=None, exclude=None):
        import treescope

        return {"text/html": treescope.render_to_html(self._rows), "text/plain": repr(self)}


def _identity(x):
    return x


def _is_value_of(value, row: Param) -> bool:
    """Whether ``value`` is the value of ``row``, possibly repeated along leading axes.

    A traced value never is: it could take any value.
    """
    if isinstance(value, jax.core.Tracer):
        return False
    value, own = np.asarray(value), np.asarray(row.value)
    return value.shape[value.ndim - own.ndim :] == own.shape and bool(np.all(value == own))
