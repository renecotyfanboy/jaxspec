"""Parameters, and the base of everything that holds them.

A [`Param`][jaxspec.graph.param.Param] is one parameter: its value, and its prior when it
is free. Components and nodes declare theirs as static fields (`param(init)`), and
`set_parameters` changes them in place. The same Param object in several places is one
parameter: a change made through one of them is seen by all.
"""

from __future__ import annotations

import difflib

from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from functools import cache, partial
from typing import Any

import equinox as eqx
import numpy as np

from numpyro.distributions import Distribution


class Param:
    """A parameter.

    It is free when it has a prior, fixed at its value when it was given one, and at its
    default value otherwise: an evaluation uses that value, inference refuses it.

    Parameters:
        value: The default value, the fixed value, or where a free parameter starts.
        prior: The prior of a free parameter.
        fixed: Whether the parameter is fixed at its value.
    """

    #: The number of changes made to any parameter, so that compiled code knows when the
    #: priors or the fixed values it was built with are no longer current.
    edits = 0

    def __init__(self, value: Any = None, prior: Distribution | None = None, fixed: bool = False):
        self.value, self.prior, self.fixed = value, prior, fixed

    @property
    def shape(self) -> tuple:
        """The shape of the parameter: of its value, or of its prior when it has none."""
        if self.value is None and self.prior is not None:
            return tuple(self.prior.shape())
        return np.shape(self.value)

    def set(self, x: Any) -> None:
        """Free the parameter with the prior ``x``, a distribution, or fix it at ``x``, a
        number or an array."""
        if isinstance(x, Param):
            raise TypeError(
                "A parameter is shared by passing the same Param to the objects that use it "
                "when they are built, not by setting it."
            )
        if isinstance(x, Distribution):
            self.value, self.prior, self.fixed = _broadcast(self.value, x), x, False
        else:
            self.value, self.prior, self.fixed = x, None, True
        Param.edits += 1

    def __repr__(self):
        if self.prior is not None:
            return f"Param({self.value!r}, {_repr_distribution(self.prior)})"
        return f"Param({self.value!r}{', fixed' if self.fixed else ''})"

    def __treescope_repr__(self, path, subtree_renderer):
        _treescope_setup()
        from treescope import rendering_parts

        # The value and the prior go through the renderer, so that arrays are summarised.
        args = [subtree_renderer(self.value, path=_child(path, "value"))]
        if self.prior is not None:
            args.append(subtree_renderer(self.prior, path=_child(path, "prior")))
        elif self.fixed:
            args.append("fixed")
        return rendering_parts.build_foldable_tree_node_from_children(
            prefix="Param(", children=args, suffix=")", comma_separated=True, path=path
        )


def _broadcast(value: Any, prior: Distribution) -> Any:
    """The starting value of a parameter given ``prior``, with the shape of its samples."""
    shape = prior.batch_shape + prior.event_shape
    if shape and value is not None and np.shape(value) != shape:
        return np.full(shape, value, dtype=float)
    return value


def to_param(x: Any, init: Any) -> Param:
    """Turn what a user passes for a parameter into a Param.

    ``None`` leaves it at its default value ``init``, a Distribution makes it free, a
    Param is used as is, so it is shared, and anything else fixes it.
    """
    if x is None:
        return Param(init)
    if isinstance(x, Param):
        return x
    if isinstance(x, Distribution):
        return Param(_broadcast(init, x), prior=x)
    return Param(x, fixed=True)


def param(init: Any):
    """Declare a parameter field, with ``init`` as its default value."""
    return eqx.field(
        static=True, default=None, kw_only=True, converter=partial(to_param, init=init)
    )


def param_set():
    """Declare a field holding a variable number of parameters, ``((name, Param), ...)``."""
    return eqx.field(static=True, default=(), kw_only=True, metadata={"param_set": True})


class Parametrised(eqx.Module):
    """Something that holds parameters, a component or a node of a graph.

    It is one object: it compares and hashes by identity, whatever its values. Its
    parameters are its static fields declared with `param` or `param_set`.
    """

    name: str | None = eqx.field(static=True, default=None, kw_only=True)

    __eq__ = object.__eq__
    __hash__ = object.__hash__

    def parameters(self) -> dict[str, Param]:
        """The parameters, by the name of the argument they feed, in declaration order."""
        found = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, Param):
                found[f.name] = value
            elif f.metadata.get("param_set"):
                found.update(value)
        return found

    def set_parameters(self, values: Mapping[str, Any]):
        """Free (a distribution) or fix (a number, an array) parameters, by name, in place.

        Returns the object itself, so that it can be set where it is built.
        """
        own = self.parameters()
        for name in values:
            if name not in own:
                raise KeyError(_unknown(name, own, f"{type(self).__name__} {self.name or ''}"))
        for name, value in values.items():
            own[name].set(value)
        return self

    def _treescope_figures(self) -> dict[str, Callable]:
        """Figures shown by treescope under some fields, ``{field: figure}``, where
        ``figure()`` renders one (see ``jaxspec.graph._display``).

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


def _unknown(name: str, known, owner: str) -> str:
    """The message for a parameter name that ``owner`` does not have."""
    close = difflib.get_close_matches(name, list(known), n=1)
    hint = f" Did you mean {close[0]!r}?" if close else ""
    return f"{owner.strip()} has no parameter {name!r}.{hint}"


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
