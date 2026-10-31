"""Spectral models: the paths of their additive components.

A model written with ``+`` and ``*`` is the set of its paths: each additive component,
then what applies to it, in the order it applies. ``Tbabs() * (Powerlaw() + Gauss())``
has two paths, powerlaw then tbabs, and gauss then tbabs, through one use of tbabs. Each
use of a component becomes a node of the graph (`SourceNode`, `FactorNode`,
`ConvolutionNode`) and the paths meet where they arrive: a sum is no operation.
"""

from __future__ import annotations

import difflib
import functools
import re

from collections.abc import Mapping
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np

from numpy.typing import ArrayLike

from ..graph.node import DataNode, Node
from ..graph.param import Param
from ..graph.space import EnergyGrid, GridCache
from ..graph.walk import arrays, connect, describe, evaluate, parameter_nodes
from .abc import ModelComponent


class ComponentNode(Node):
    """One use of a component in a model, named ``<model>.<component>``: its parameters
    are those of the component. It works on any grid and computes what depends on the
    grid once per grid among its contributions.

    On each grid it is given, the component is prepared on the host (`prepare`), when
    `resolve` asks the node what it needs: APEC sizes its line window there.
    """

    component: ModelComponent
    prepared: Any = eqx.field(static=True)  # {grid: the component prepared on it}

    framed = False
    style = ("box", "#dbe8f7")

    def __init__(self, name: str, component: ModelComponent):
        self.name, self.component, self.space = name, component, None
        self.prepared = GridCache()

    def parameters(self) -> dict[str, Param]:
        return self.component.parameters()

    def needs(self, space):
        if not isinstance(space, EnergyGrid):
            raise TypeError(
                f"{self.name} works on an energy grid, not on {describe(space) or space}."
            )
        if space not in self.prepared:
            prepared = self.component.prepare(space.e_low, space.e_high)
            if len(jax.tree.leaves(prepared)) != len(jax.tree.leaves(self.component)):
                raise TypeError(f"{type(self.component).__name__}.prepare changed its arrays.")
            self.prepared[space] = prepared
        return space

    def on(self, grid: EnergyGrid) -> ModelComponent:
        """The component ready for `grid`: what `prepare` decided on the host, with the
        arrays this node holds (those compiled code passes in)."""
        structure = jax.tree.structure(self.prepared[grid])
        return jax.tree.unflatten(structure, jax.tree.leaves(self.component))

    @staticmethod
    def per_grid(spaces: dict, compute) -> dict:
        """``{label: compute(grid)}``, computed once per grid."""
        done = {}
        for grid in spaces.values():
            if grid not in done:
                done[grid] = compute(grid)
        return {label: done[grid] for label, grid in spaces.items()}


class SourceNode(ComponentNode):
    """An additive component: it starts a contribution on every path leaving it, its flux
    integrated on the grid of that contribution."""

    source = True

    def apply(self, values, spaces, **params):
        return self.per_grid(spaces, lambda grid: self.on(grid)._photon_flux(grid.bins(), params))


class FactorNode(ComponentNode):
    """A multiplicative component: each contribution is multiplied by its factor, averaged
    over each bin of its grid."""

    style = ("hexagon", "#fbe3d0")
    brackets = ("{{", "}}")

    def apply(self, values, spaces, **params):
        factors = self.per_grid(spaces, lambda grid: self.on(grid)._factor(grid.bins(), params))
        return {label: factors[label] * x for label, x in values.items()}


class ConvolutionNode(ComponentNode):
    """A convolution component, an operator on the flux (see `ConvolutionComponent`).

    When what it gives is needed on a grid, it takes its input on
    ``component.input_grid(grid)``, and `resolve` places the reprojection back. It keeps
    one input grid per grid asked, so that the sources it transforms share it. The
    contributions on one grid go through it at once.
    """

    grids: Any = eqx.field(static=True)  # {grid asked: input grid}

    style = ("octagon", "#d9f0ee")
    brackets = ("[[", "]]")

    def __init__(self, name: str, component: ModelComponent):
        super().__init__(name, component)
        self.grids = GridCache()

    def needs(self, space):
        if space not in self.grids:
            self.grids[space] = self.component.input_grid(space)
        return super().needs(self.grids[space])

    def apply(self, values, spaces, **params):
        result = {}
        for grid in dict.fromkeys(spaces.values()):
            on_grid = [label for label in values if spaces[label] is grid]
            stacked = jnp.stack([values[label] for label in on_grid])
            component = self.on(grid)
            convolved = jax.vmap(lambda x: component.convolve(x, grid, **params))(stacked)
            result.update(zip(on_grid, jnp.unstack(convolved)))
        return result


#: The node of each kind of component.
KINDS = {"additive": SourceNode, "multiplicative": FactorNode, "convolution": ConvolutionNode}


class Use:
    """One use of a component in a model: ``c * c * p`` uses ``c`` twice."""

    __slots__ = ("component",)

    def __init__(self, component: ModelComponent):
        self.component = component


class SpectralModel:
    """A spectral model: the paths of its additive components.

    A path is the additive component, then what applies to it, in the order it applies:
    in ``a * b``, ``b`` applies first. ``+`` puts the paths of two models together, and
    ``op * m`` adds ``op`` to every path of ``m``. A model without additive component
    is a product of factors waiting for something to apply to.

    Each use of a component is one node of the graph: ``c * c * p`` goes through two
    nodes of ``c``, ``p + p`` gives two paths, and ``t * (a + b)`` one node of ``t`` for
    both. One object has one name, ``<class>_<n>`` in the order written, and its
    parameters are named ``<model>.<component>.<parameter>``.
    """

    def __init__(self, paths=(), factors=(), components=(), *, name: str | None = None):
        if name is not None and (not name or "." in name):
            raise ValueError(f"Model names must be non-empty and dot-free: {name!r}.")
        self._paths = tuple(paths)  # tuples of uses, the additive use first
        self._factors = tuple(factors)  # the uses of a model without additive component
        self._components = tuple(components)  # in the order written
        self.name = name

    @classmethod
    def from_component(cls, component: ModelComponent) -> SpectralModel:
        """A model of ``component`` alone."""
        use = Use(component)
        if component.type == "additive":
            return cls(paths=((use,),), components=(component,))
        return cls(factors=(use,), components=(component,))

    def named(self, name: str) -> SpectralModel:
        """This model under the name ``name``, which prefixes its parameter names."""
        return SpectralModel(self._paths, self._factors, self._components, name=name)

    def __add__(self, other) -> SpectralModel:
        other = _as_model(other)
        if not (self._paths and other._paths):
            raise ValueError(
                "Cannot add a model without an additive component: `+` sums spectra; use `*` "
                "to apply a multiplicative component (e.g. Tbabs() * Powerlaw())."
            )
        components = _merged(self._components, other._components)
        return SpectralModel(self._paths + other._paths, components=components)

    def __mul__(self, other) -> SpectralModel:
        other = _as_model(other)
        components = _merged(self._components, other._components)
        if self._paths and other._paths:
            raise ValueError(
                "Cannot multiply two additive models: `*` applies a multiplicative component "
                "(e.g. Tbabs) to a model; use `+` to add two additive components."
            )
        if other._paths:  # self applies after what other gives
            paths = tuple(path + self._factors for path in other._paths)
            return SpectralModel(paths, components=components)
        if self._paths:  # factors written on the right: they commute, an operator does not
            if any(use.component.type == "convolution" for use in other._factors):
                raise ValueError(
                    "A convolution applies to what is written on its right: "
                    "write Gsmooth() * model, not model * Gsmooth()."
                )
            paths = tuple(path + other._factors for path in self._paths)
            return SpectralModel(paths, components=components)
        return SpectralModel(factors=other._factors + self._factors, components=components)

    def __radd__(self, other):
        return _as_model(other) + self

    def __rmul__(self, other):
        return _as_model(other) * self

    @functools.cached_property
    def components(self) -> dict[str, ModelComponent]:
        """The components by name: their own name, or ``<class>_<n>``, in the order
        written."""
        components = {}
        for component in self._components:
            name = component.name or f"{type(component).__name__}_1".lower()
            if not name or "." in name:
                raise ValueError(f"Component names must be non-empty and dot-free: {name!r}.")
            components[increment_name(name, set(components))] = component
        return components

    def __getattr__(self, name):
        if name.startswith("_") or name == "components":
            raise AttributeError(name)
        if name in self.components:
            return self.components[name]
        raise AttributeError(f"{type(self).__name__} has no attribute {name!r}")

    @functools.cached_property
    def paths(self) -> dict[str, list[ComponentNode]]:
        """The path of each additive component, ``{branch: nodes}``: one node per use of a
        component, named ``<model>.<component>`` and made once for this model. A
        component added twice gives the branches ``<name>`` and ``<name>#2``."""
        if self.name is None:
            raise ValueError("Name the model (`.named(...)`) before using its paths.")
        if not self._paths:
            raise ValueError("A model without additive component has no path.")
        names = {component: name for name, component in self.components.items()}
        nodes = {}

        def node(use):
            if use not in nodes:
                kind = KINDS[use.component.type]
                nodes[use] = kind(f"{self.name}.{names[use.component]}", use.component)
            return nodes[use]

        paths = {}
        for path in self._paths:
            branch = names[path[0].component]
            uses = sum(known.split("#")[0] == branch for known in paths)
            paths[branch if not uses else f"{branch}#{uses + 1}"] = [node(use) for use in path]
        return paths

    def photon_flux(
        self,
        e_low: ArrayLike,
        e_high: ArrayLike,
        *,
        params: Mapping | None = None,
        components: bool = False,
    ):
        """The photon flux of the model in each bin ``[e_low, e_high]``.

        Parameters:
            e_low: Lower bounds of the bins, concrete (one bin may be two numbers).
            e_high: Upper bounds of the bins, concrete.
            params: Values of parameters by their name in the model
                (``powerlaw_1.alpha``); the others take their value.
            components: One flux per branch, ``{branch: flux}``, instead of their sum.
        """
        model = self._alone
        shape = np.shape(e_low)  # a single bin is given as two numbers
        graph = model.flux_graph(EnergyGrid(np.atleast_1d(e_low), np.atleast_1d(e_high)))
        flux = evaluate(graph, model._values(graph, params), components=components)["flux"]
        if components:  # not jax.tree.map, which would sort the branches by name
            return {branch: value.reshape(shape) for branch, value in flux.items()}
        return flux.reshape(shape)

    def integrated_flux(
        self,
        e_min: float,
        e_max: float,
        *,
        params: Mapping | None = None,
        energy: bool = False,
        n_points: int = 5,
        n_grid: int = 1_000,
    ) -> jax.Array:
        """The flux of the model between ``e_min`` and ``e_max`` keV: photons, or keV with
        ``energy``, per cm² and second (see `integrate`).

        Parameters:
            params: Values of parameters by their name in the model; draws along leading
                axes, the same for every parameter, give one flux per draw.
        """
        model = self._alone
        values = {name: jnp.asarray(value) for name, value in (params or {}).items()}
        shape = jnp.broadcast_shapes(*(value.shape for value in values.values()))
        known = parameter_nodes(model.flux_graph(EnergyGrid.from_edges([e_min, e_max])))
        draws = {
            known[name].param: jnp.broadcast_to(value, shape).reshape(-1)
            for name, value in model._values(known, values).items()
        }
        flux = integrate(
            model, e_min, e_max, draws, energy=energy, n_points=n_points, n_grid=n_grid
        )
        return flux.reshape(shape)

    @functools.cached_property
    def _alone(self) -> SpectralModel:
        """The model, named ``model`` when it has no name of its own."""
        return self if self.name is not None else self.named("model")

    def flux_graph(self, grid: EnergyGrid) -> nx.MultiDiGraph:
        """The graph of the model alone on `grid`: its paths, labelled by their branch,
        end at an output named ``flux``."""
        graph, flux = nx.MultiDiGraph(), DataNode("flux", grid)
        for branch, path in self.paths.items():
            connect(graph, [*path, flux], branch)
        return graph

    def _values(self, graph, params: Mapping | None) -> dict[str, Any]:
        """The values of ``params``, named in the model, under their names in ``graph`` (or
        in its parameter nodes, by name)."""
        known = parameter_nodes(graph) if isinstance(graph, nx.MultiDiGraph) else graph
        values = {}
        for name, value in (params or {}).items():
            full = f"{self.name}.{name}"
            if full not in known:
                close = difflib.get_close_matches(full, list(known), n=1)
                hint = f" Did you mean {close[0].removeprefix(self.name + '.')!r}?" if close else ""
                raise KeyError(f"The model has no parameter {name!r}.{hint}")
            values[full] = value
        return values

    def derived(self, values: Mapping[Param, Any]) -> dict[str, Any]:
        """Derived quantities of the components, as ``{"<component>.<name>": value}``."""
        derived = {}
        for name, component in self.components.items():
            local = {k: values[p] for k, p in component.parameters().items()}
            for key, value in component.derived_quantities(**local).items():
                if not isinstance(key, str) or not key or "." in key:
                    raise ValueError(
                        f"{type(component).__name__}.derived_quantities returned the name "
                        f"{key!r}; names must be non-empty strings, free of dots."
                    )
                derived[f"{name}.{key}"] = value
        return derived

    def __treescope_repr__(self, path, subtree_renderer):
        from treescope import repr_lib

        shown = {"name": self.name, "components": self.components}
        return repr_lib.render_object_constructor(
            type(self), shown, path=path, subtree_renderer=subtree_renderer
        )

    def _repr_mimebundle_(self, include=None, exclude=None):
        import treescope

        return {"text/html": treescope.render_to_html(self), "text/plain": repr(self)}

    def __repr__(self):
        paths = " + ".join(
            " → ".join(type(use.component).__name__ for use in path) for path in self._paths
        )
        return f"SpectralModel({self.name or ''}{': ' if self.name else ''}{paths})"


def _as_model(x) -> SpectralModel:
    if isinstance(x, SpectralModel):
        return x
    if isinstance(x, ModelComponent):
        return SpectralModel.from_component(x)
    raise TypeError(f"Cannot combine a spectral model with {type(x).__name__}.")


def _merged(first: tuple, second: tuple) -> tuple:
    """The components of both, each once, in the order written."""
    return first + tuple(c for c in second if not any(c is known for known in first))


def increment_name(name: str, used_names: set) -> str:
    """``name``, or, when it is used, the first free name obtained by incrementing its
    ``_<number>`` suffix (``powerlaw_1`` -> ``powerlaw_2``)."""
    base_name, suffix = re.match(r"(.*?)(?:_(\d+))?$", name).groups()
    number = int(suffix) if suffix else 1
    new_name = name
    while new_name in used_names:
        number += 1
        new_name = f"{base_name}_{number}"
    return new_name


#: Draws evaluated together when integrating band fluxes.
_BATCH = 64


@functools.lru_cache(maxsize=32)
def _band(model: SpectralModel, e_min: float, e_max: float, n_points: int, n_grid: int):
    """The graph of ``model`` on ``n_grid`` bins of ``n_points - 1`` sub-bins each between
    ``e_min`` and ``e_max``, its arrays, the middles of the sub-bins, and the compiled
    integration of a batch of draws (compiled once per band)."""
    grid = EnergyGrid.from_edges(np.linspace(e_min, e_max, n_grid * (n_points - 1) + 1))
    graph = model.flux_graph(grid)

    @jax.jit
    def run(values, given, weight):
        def one(draw):
            return jnp.sum(evaluate(graph, draw, given)["flux"] * weight)

        if not values:  # nothing varies: one draw
            return one({})[None]
        return jax.lax.map(one, values, batch_size=_BATCH)

    return graph, arrays(graph), 0.5 * (grid.e_low + grid.e_high), run


def integrate(
    model: SpectralModel,
    e_min: float,
    e_max: float,
    values: Mapping[Param, Any],
    *,
    energy: bool = False,
    n_points: int = 5,
    n_grid: int = 1_000,
) -> jax.Array:
    """The flux of ``model`` between ``e_min`` and ``e_max`` keV for each draw of
    ``values`` (by parameter, the draws along the first axis; the others take their
    value): photons, or keV with ``energy``, per cm² and second.

    The band is cut into ``n_grid`` bins of ``n_points - 1`` sub-bins each, on which the
    model is integrated; the energy flux weights each sub-bin by its middle.
    """
    if n_points < 2:
        raise ValueError(f"n_points must be at least 2, got {n_points}.")
    graph, given, middle, run = _band(model, float(e_min), float(e_max), n_points, n_grid)
    weight = middle if energy else np.ones_like(middle)
    nodes = parameter_nodes(graph).values()
    draws = {node.name: values[node.param] for node in nodes if node.param in values}
    return run(draws, given, weight)
