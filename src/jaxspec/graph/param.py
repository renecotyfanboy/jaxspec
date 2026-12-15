"""Parameters, and the base class of the objects that hold them.

A [`Param`][jaxspec.graph.param.Param] is one parameter. It holds a value, and a prior
when the parameter is free. Components and nodes declare their parameters as static fields
with `param(init)`, and `set_parameters` changes them in place. When the same Param object
is used in several places, it is a single parameter: a change made through one of these
places is seen by all the others.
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
    """A parameter of a model. A parameter is in one of three states:

    - free: the parameter has a prior, and its value is where the inference starts.
    - fixed: the parameter keeps its value.
    - default: the parameter is neither free nor fixed. An evaluation uses its value, and
      an inference refuses it.

    A parameter of a lot takes one value for each observation of the lot. These values lie
    along the leading axes named in ``dims``, and the prior is the prior of each value.

    Parameters:
        value: The default value, the fixed value, or the starting value of a free
            parameter.
        prior: The prior of a free parameter.
        fixed: Whether the parameter is fixed at its value.
        dims: The names of the leading axes along which the parameter takes one value per
            element (the axes of a lot). It is empty for an ordinary parameter.
    """

    #: Counts the changes made to any parameter, so compiled code knows when it is stale.
    edits = 0

    def __init__(
        self,
        value: Any = None,
        prior: Distribution | None = None,
        fixed: bool = False,
        dims: tuple[str, ...] = (),
    ):
        self.value, self.prior, self.fixed, self.dims = value, prior, fixed, tuple(dims)

    @property
    def shape(self) -> tuple:
        """The shape of the parameter. It is the shape of its value, or the shape of its prior
        when the parameter has no value."""
        if self.value is None and self.prior is not None:
            return tuple(self.prior.shape())
        return np.shape(self.value)

    def set(self, x: Any) -> None:
        """Set the parameter. If ``x`` is a distribution, the parameter becomes free with ``x``
        as its prior. If ``x`` is a number or an array, the parameter is fixed at this value."""
        if isinstance(x, Param):
            raise TypeError(
                "A parameter is shared by passing the same Param to the objects that use it "
                "when they are built, not by setting it."
            )
        if isinstance(x, Distribution):
            self.value, self.prior, self.fixed = _broadcast(self.value, x), x, False
        else:
            # A parameter of a lot keeps a value per element: a number is repeated.
            lead = np.shape(self.value)[: len(self.dims)]
            if np.shape(x)[: len(lead)] != lead:
                x = np.broadcast_to(np.asarray(x, dtype=float), lead + np.shape(x)).copy()
            self.value, self.prior, self.fixed = x, None, True
        Param.edits += 1

    def __repr__(self):
        dims = f", dims={self.dims!r}" if self.dims else ""
        if self.prior is not None:
            return f"Param({self.value!r}, {_repr_distribution(self.prior)}{dims})"
        return f"Param({self.value!r}{', fixed' if self.fixed else ''}{dims})"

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
    """The starting value of a parameter, broadcast to the shape of the samples of ``prior``."""
    shape = prior.batch_shape + prior.event_shape
    if shape and value is not None and np.shape(value) != shape:
        return np.full(shape, value, dtype=float)
    return value


def to_param(x: Any, init: Any) -> Param:
    """Convert the value that a user gives for a parameter into a Param:

    - ``None`` gives a Param at its default value ``init``.
    - A Distribution gives a free Param, with this distribution as its prior.
    - A Param is returned as it is, so that it is shared.
    - Any other value gives a Param fixed at this value.
    """
    if x is None:
        return Param(init)
    if isinstance(x, Param):
        return x
    if isinstance(x, Distribution):
        # Starts at `init`, the default of the component: what an evaluation without the
        # parameter uses, as for a parameter left unset.
        return Param(_broadcast(init, x), prior=x)
    return Param(x, fixed=True)


def _optional(x: Any, init: Any) -> Param | None:
    return None if x is None else to_param(x, init)


def param(init: Any, optional: bool = False):
    """Declare a parameter field, with ``init`` as its default value.

    An ``optional`` parameter only exists when a value is given for it. When it is left
    unset, the field is None.
    """
    converter = partial(_optional if optional else to_param, init=init)
    return eqx.field(static=True, default=None, kw_only=True, converter=converter)


def param_set():
    """Declare a field that holds a variable number of parameters, ``((name, Param), ...)``."""
    return eqx.field(static=True, default=(), kw_only=True, metadata={"param_set": True})


class Parametrised(eqx.Module):
    """The base class of components and nodes. It holds parameters, which are its fields
    declared with `param` or `param_set`. Two objects are equal only when they are the same
    object."""

    name: str | None = eqx.field(static=True, default=None, kw_only=True)

    __eq__ = object.__eq__
    __hash__ = object.__hash__

    def parameters(self) -> dict[str, Param]:
        """The parameters of the object, in the order of their declaration. Each parameter is
        stored under the name of the argument that it feeds."""
        found = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, Param):
                found[f.name] = value
            elif f.metadata.get("param_set"):
                found.update(value)
        return found

    def set_parameters(self, values: Mapping[str, Any]):
        """Set parameters by name, in place. A distribution makes a parameter free, with this
        distribution as its prior. A number or an array fixes the parameter at this value.
        The method returns the object itself."""
        own = self.parameters()
        check_known(values, own, f"{type(self).__name__} {self.name or ''}".strip())
        for name, value in values.items():
            own[name].set(value)
        return self

    def _treescope_figures(self) -> dict[str, Callable]:
        """The figures of the object, as ``{field: figure}``. Treescope shows ``figure()`` under
        the field, even when this field is left out of the repr."""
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


def did_you_mean(name: str, known) -> str:
    """The hint ``" Did you mean 'x'?"`` with the closest of the ``known`` names, or ``""``
    when no name is close."""
    close = difflib.get_close_matches(name, list(known), n=1)
    return f" Did you mean {close[0]!r}?" if close else ""


def check_known(names, known, owner: str) -> None:
    """Raise a KeyError for the first of ``names`` not in ``known``."""
    for name in names:
        if name not in known:
            raise KeyError(f"{owner} has no parameter {name!r}.{did_you_mean(name, known)}")


def _distribution_args(d: Distribution) -> dict[str, Any]:
    return {k: getattr(d, k) for k in d.arg_constraints if k in vars(d)}


def _repr_distribution(d: Distribution) -> str:
    args = ", ".join(f"{k}={v!r}" for k, v in _distribution_args(d).items())
    return f"{type(d).__name__}({args})"


@dataclass(frozen=True)
class _WithFigure:
    """A field value that treescope shows with ``figure()`` under it. When ``figure()``
    returns None, no figure is shown."""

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
    """Teach treescope to render priors and sparse matrices. This is done at the first display
    and not at import, because treescope imports IPython."""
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
