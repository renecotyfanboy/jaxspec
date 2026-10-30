"""Parameters and the base class of every node of a jaxspec graph.

A [`Param`][jaxspec.model.node.Param] describes one parameter: its initial value and how
inference treats it. Nodes hold Params as static fields; the values used by an evaluation
are passed separately, so neither nodes nor Params ever change. The same Param object in
two places is one shared parameter.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, fields
from functools import cache, partial
from typing import Any

import equinox as eqx
import numpy as np

from numpyro.distributions import Distribution

#: Space of a spectral model bound to its values, before integration on a grid.
MODEL = "MODEL"


@dataclass(frozen=True, eq=False, repr=False)
class Param:
    """A model parameter.

    It is free when it has a prior, fixed at ``value`` when ``fixed`` is set, and must
    be given a prior or a value before inference otherwise. ``value`` is also the value
    an evaluation uses when none is given.

    Parameters:
        value: The initial (or fixed) value.
        prior: The prior distribution of a free parameter.
        fixed: Whether the parameter is fixed at ``value``.
    """

    value: Any
    prior: Distribution | None = None
    fixed: bool = False

    def __repr__(self):
        if self.prior is not None:
            return f"Param({self.value!r}, {_repr_distribution(self.prior)})"
        return f"Param({self.value!r}{', fixed' if self.fixed else ''})"

    def __treescope_repr__(self, path, subtree_renderer):
        _treescope_setup()
        from treescope import rendering_parts

        if isinstance(self, Link):
            return rendering_parts.text(repr(self))
        # The value and the prior go through the renderer, so that arrays are summarised.
        args = [subtree_renderer(self.value, path=_child(path, "value"))]
        if self.prior is not None:
            args.append(subtree_renderer(self.prior, path=_child(path, "prior")))
        elif self.fixed:
            args.append("fixed")
        return rendering_parts.build_foldable_tree_node_from_children(
            prefix="Param(", children=args, suffix=")", comma_separated=True, path=path
        )


@dataclass(frozen=True, eq=False, repr=False)
class Link(Param):
    """A parameter computed from others, ``fn(*sources)``; never sampled.

    Parameters:
        fn: The function of the source values.
        sources: The parameters it depends on.
    """

    fn: Callable | None = None
    sources: tuple[Param, ...] = ()

    def __init__(self, fn: Callable, *sources: Param):
        super().__init__(None)
        object.__setattr__(self, "fn", fn)
        object.__setattr__(self, "sources", sources)

    def __repr__(self):
        return f"Link({getattr(self.fn, '__name__', self.fn)}, {len(self.sources)} sources)"


def to_param(x: Any, init: Any) -> Param:
    """Turn what a user passes for a parameter into a Param.

    ``None`` keeps the initial value, a Distribution makes the parameter free (its
    initial value broadcast to the shape of a sample), a Param (or Link) is used as is,
    so it is shared, and anything else fixes the value.
    """
    if x is None:
        return Param(init)
    if isinstance(x, Param):
        return x
    if isinstance(x, Distribution):
        shape = x.batch_shape + x.event_shape
        if shape and init is not None:
            init = np.full(shape, init, dtype=float)
        return Param(init, prior=x)
    return Param(x, fixed=True)


def param(init: Any):
    """Declare a parameter field of a node, with ``init`` as its initial value."""
    return eqx.field(
        static=True, default=None, kw_only=True, converter=partial(to_param, init=init)
    )


def param_set():
    """Declare a field holding a variable number of parameters, ``((name, Param), ...)``."""
    return eqx.field(static=True, default=(), kw_only=True, metadata={"param_set": True})


class Node(eqx.Module):
    """Base class of every node of a jaxspec graph.

    Nodes compare and hash by identity: one object is one node, whatever its values.
    """

    name: str | None = eqx.field(static=True, default=None, kw_only=True)

    __eq__ = object.__eq__
    __hash__ = object.__hash__

    def params(self) -> dict[str, Param]:
        """The parameters of this node, by local name, in declaration order."""
        found = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, Param):
                found[f.name] = value
            elif f.metadata.get("param_set"):
                found.update(value)
        return found

    def output_space(self, space):
        """What this node produces from an input in ``space`` (``None`` for a source).

        Raises ``TypeError`` when the node cannot take that input.
        """
        raise TypeError(f"{type(self).__name__} cannot be placed in a forward graph.")

    def matrix(self):
        """The fixed linear map of this node, if it is one (``None`` otherwise)."""
        return None

    def _treescope_figures(self) -> dict[str, Callable]:
        """Figures shown by treescope under some fields, ``{field: figure}``, where
        ``figure()`` renders one (see ``jaxspec.model._display``).

        These fields are shown even when they are left out of the repr.
        """
        return {}

    def __treescope_repr__(self, path, subtree_renderer):
        _treescope_setup()
        from treescope import repr_lib

        figures = self._treescope_figures()
        shown = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name in figures:
                shown[f.name] = _WithFigure(value, figures[f.name])
            elif f.repr and not f.name.startswith("_") and value is not None:
                shown[f.name] = value
        return repr_lib.render_object_constructor(
            type(self), shown, path=path, subtree_renderer=subtree_renderer
        )

    def _repr_mimebundle_(self, include=None, exclude=None):
        import treescope

        return {"text/html": treescope.render_to_html(self), "text/plain": repr(self)}


def name_params(owners: Iterable[tuple[str, Node]]) -> dict[Param, list[str]]:
    """Every name of every Param found in ``owners``, the canonical name first.

    ``owners`` pairs a prefix with a node. A Param reached from several nodes, or from one
    node under several prefixes, is named after the first pair it is found in.
    """
    found: dict[Param, list[str]] = {}
    for prefix, node in owners:
        for local, p in node.params().items():
            found.setdefault(p, []).append(f"{prefix}.{local}")
    return found


def _distribution_args(d: Distribution) -> dict[str, Any]:
    return {k: getattr(d, k) for k in d.arg_constraints if k in vars(d)}


def _repr_distribution(d: Distribution) -> str:
    args = ", ".join(f"{k}={v!r}" for k, v in _distribution_args(d).items())
    return f"{type(d).__name__}({args})"


@dataclass(frozen=True)
class _WithFigure:
    """A field value that treescope shows with a figure under it.

    ``figure()`` returns the rendering of the figure, or ``None`` if there is nothing
    to draw.
    """

    value: Any
    figure: Callable

    def __treescope_repr__(self, path, subtree_renderer):
        from treescope import rendering_parts

        rendering = subtree_renderer(self.value, path=path)
        try:
            figure = self.figure()
        except Exception as error:  # a figure that fails must not hide the value
            figure = rendering_parts.error_color(rendering_parts.text(f"<figure: {error!r}>"))
        if figure is None:
            return rendering
        return rendering_parts.siblings_with_annotations(
            rendering,
            rendering_parts.fold_condition(expanded=rendering_parts.indented_children([figure])),
        )


def _child(path: str | None, attribute: str) -> str | None:
    return None if path is None else f"{path}.{attribute}"


@cache
def _treescope_setup():
    """Teach treescope to render priors and sparse matrices, once, when a Param or a node
    is first rendered: importing treescope (and IPython with it) is left to the display."""
    import scipy.sparse

    from treescope import rendering_parts, repr_lib, type_registries

    def render_distribution(node, path, subtree_renderer):
        return repr_lib.render_object_constructor(
            type(node), _distribution_args(node), path=path, subtree_renderer=subtree_renderer
        )

    def render_sparse(matrix, path, subtree_renderer):
        shape = ", ".join(map(str, matrix.shape))
        summary = f"<{type(matrix).__name__} {matrix.dtype}({shape}) nnz:{matrix.nnz:_d}>"
        return rendering_parts.build_one_line_tree_node(
            rendering_parts.abbreviation_color(rendering_parts.text(summary)), path=path
        )

    type_registries.TREESCOPE_HANDLER_REGISTRY[Distribution] = render_distribution
    type_registries.IMMUTABLE_TYPES_REGISTRY[Distribution] = True
    type_registries.TREESCOPE_HANDLER_REGISTRY[scipy.sparse.sparray] = render_sparse
