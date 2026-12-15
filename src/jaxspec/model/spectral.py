"""Spectral models, described as the paths of their additive components.

A model written with ``+``, ``*`` and ``@`` is stored as a set of paths. Each path starts
from an additive component and goes through the multiplicative components and the operators
applied to it, in the order they are applied. For instance,
``Tbabs() * (Powerlaw() + Gauss())`` has two paths: the first goes from the power law to
the absorption, and the second from the line to the absorption. Both paths go through the
same use of ``Tbabs``. Each use of a component becomes a node of the graph (`SourceNode`,
`FactorNode` or `OperatorNode`). The paths are summed where they meet, so a sum needs no
node of its own.
"""

from __future__ import annotations

import functools
import re

from collections.abc import Mapping
from itertools import chain
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np

from numpy.typing import ArrayLike

from ..graph.node import DataNode, Node
from ..graph.param import Param, Parametrised, check_known
from ..graph.space import EnergyGrid, GridCache, energy_grid, twin
from ..graph.walk import arrays, connect, evaluate, parameter_nodes, resolve
from .abc import ModelComponent


class ComponentNode(Node):
    """The node of one use of a component in a model, named ``<model>.<component>``.

    The parameters of the node are the parameters of the component. The node works on any
    energy grid. When several contributions reach it on the same grid, it computes the
    quantities that depend on the grid once for this grid.

    The component is prepared on the host (`prepare`) for each grid the node works on. This
    is done when `resolve` asks the node which space it needs. APEC, for instance, sizes its
    line window at this step.
    """

    component: ModelComponent
    prepared: Any = eqx.field(static=True)  # {grid: the component prepared on it}

    def __init__(self, name: str, component: ModelComponent):
        self.name, self.component, self.space = name, component, None
        self.prepared = GridCache()

    @property
    def frame(self) -> str:
        return self.name.partition(".")[0]  # <model>.<component>: drawn in its model

    def parameters(self) -> dict[str, Param]:
        return self.component.parameters()

    def needs(self, space):
        if energy_grid(space, self.name) not in self.prepared:
            known = twin(self.prepared, space)  # prepared on the same bins already
            self.prepared[space] = (
                self.component.prepare(space.e_low, space.e_high)
                if known is None
                else self.prepared[known]
            )
        return space

    def on(self, grid: EnergyGrid) -> ModelComponent:
        """Return the component ready for `grid`.

        It has the static fields that `prepare` decided on the host, and the arrays that this
        node holds. These arrays are the ones that compiled code receives as arguments.
        """
        structure = jax.tree.structure(self.prepared[grid])
        return jax.tree.unflatten(structure, jax.tree.leaves(self.component))

    @staticmethod
    def by_grid(spaces: dict) -> dict:
        """Group the labels by grid, as ``{grid: [label, ...]}``, in the order of `spaces`.

        Grids that have the same bins, such as the responses of several observations, are
        grouped together under the first of these grids.
        """
        grids = {}
        for label, grid in spaces.items():
            known = twin(grids, grid)
            grids.setdefault(grid if known is None else known, []).append(label)
        return grids

    def per_grid(self, spaces: dict, compute) -> dict:
        """Return ``{label: compute(grid)}``. `compute` is called once per grid, and only once
        for grids that have the same bins."""
        done = {}
        for grid, on_grid in self.by_grid(spaces).items():
            value = compute(grid)
            done |= dict.fromkeys(on_grid, value)
        return {label: done[label] for label in spaces}

    def apply(self, flows, spaces, **params):
        """Apply `_apply` element by element along the leading axes of its parameters and inputs.

        These axes are the leading axes of the parameters of a lot (`Param.dims`) and of the
        inputs that carry them. `_apply` is mapped once per axis. A parameter or an input
        without these axes is given as it is to every element.
        """
        dims = {a: p.dims for a, p in self.parameters().items() if a in params and p.dims}
        inputs = {label for label, x in flows.items() if x is not None and jnp.ndim(x) > 1}
        if dims:  # the leading axes of a parameter of the lot
            lead = len(next(iter(dims.values())))
        else:  # those of an input: all but the energy axis
            lead = max((jnp.ndim(flows[label]) - 1 for label in inputs), default=0)

        def mapped(flows, params):
            return self._apply(flows, spaces, **params)

        in_axes = (
            {label: 0 if label in inputs else None for label in flows},
            {a: 0 if a in dims else None for a in params},
        )
        for _ in range(lead):
            mapped = jax.vmap(mapped, in_axes=in_axes)
        return mapped(flows, params)

    def _apply(self, flows, spaces, **params) -> dict:
        """Compute the output of the node for one element. Each kind of component defines it."""
        raise NotImplementedError


class SourceNode(ComponentNode):
    """The node of an additive component.

    It starts a contribution on every path that leaves it. Each contribution is the flux of
    the component, integrated on the grid of this contribution.
    """

    source = True

    def _apply(self, flows, spaces, **params):
        return self.per_grid(spaces, lambda grid: self.on(grid)._photon_flux(grid.bins(), params))


class FactorNode(ComponentNode):
    """The node of a multiplicative component.

    It multiplies each contribution by the factor of the component, averaged over each bin
    of the grid of this contribution.
    """

    linear = True

    def _apply(self, flows, spaces, **params):
        factors = self.per_grid(spaces, lambda grid: self.on(grid)._factor(grid.bins(), params))
        return {label: factors[label] * x for label, x in flows.items()}


class OperatorNode(ComponentNode):
    """The node of an operator, which transforms the flux (see `OperatorComponent`).

    When its output is needed on a grid, the node takes its input on
    ``component.input_grid(grid)``, and `resolve` adds the reprojection back onto the
    requested grid. The node keeps one input grid for each requested grid, so that the
    sources it transforms share this input grid. The contributions on the same grid are
    transformed together.
    """

    grids: Any = eqx.field(static=True)  # {grid asked: input grid}
    # An operator transforms a sum as the sum of its terms: the paths through it rely on it.
    linear = True

    def __init__(self, name: str, component: ModelComponent):
        super().__init__(name, component)
        self.grids = GridCache()

    def needs(self, space):
        if space not in self.grids:
            self.grids[space] = self.component.input_grid(space)
        return super().needs(self.grids[space])

    def _apply(self, flows, spaces, **params):
        result = {}
        for grid, on_grid in self.by_grid(spaces).items():
            stacked = jnp.stack([flows[label] for label in on_grid])
            component = self.on(grid)
            transformed = jax.vmap(lambda x: component.transform(x, grid, **params))(stacked)
            result.update(zip(on_grid, jnp.unstack(transformed)))
        return result


#: The node of each kind of component.
KINDS = {"additive": SourceNode, "multiplicative": FactorNode, "operator": OperatorNode}


class Use:
    """One use of a component in a model: ``c * c * p`` uses ``c`` twice."""

    __slots__ = ("component",)

    def __init__(self, component: ModelComponent):
        self.component = component


class SpectralModel:
    """A spectral model, described as the paths of its additive components.

    A path starts from an additive component and goes through the multiplicative components
    and the operators applied to it, in the order they are applied. In ``a * b`` and
    ``a @ b``, ``b`` is applied first. The three symbols build the paths as follows:

    - ``m1 + m2`` gathers the paths of the two models.
    - ``f * m`` adds the multiplicative component ``f`` at the end of every path of ``m``.
    - ``op @ m`` adds the operator ``op`` at the end of every path of ``m``.

    Each component is followed by its own symbol, ``*`` for a multiplicative component and
    ``@`` for an operator. As a result, ``Vbroad() @ Tbabs() * m`` absorbs ``m`` with
    ``Tbabs`` and then broadens the result. A model without additive component is a product
    that can then be applied to a model.

    Each use of a component is one node of the graph. For instance, ``c * c * p`` goes
    through two nodes of ``c``, ``p + p`` gives two paths, and ``t * (a + b)`` has a single
    node of ``t`` for both paths. A component object has a single name in the model, which
    is ``<class>_<n>`` by default, numbered in the order the components are written. Its
    parameters are named ``<model>.<component>.<parameter>``.
    """

    def __init__(self, paths=(), factors=(), components=(), *, name: str | None = None):
        if name is not None and (not name or "." in name):
            raise ValueError(f"Model names must be non-empty and dot-free: {name!r}.")
        self._paths = tuple(paths)  # tuples of uses, the additive use first
        self._factors = tuple(factors)  # the uses of a model without additive component
        self._components = tuple(components)  # in the order written
        self.name = name
        # {band: (graph, arrays, edges, run)}: jax.jit caches its compilations on the
        # function, so a band keeps its run; it dies with the model, and is not pickled.
        # The arrays of the components are sent once for all the bands (`arrays`).
        self._bands, self._sent = {}, {}

    def __getstate__(self):
        return {k: v for k, v in vars(self).items() if k not in ("_bands", "_sent")}

    def __setstate__(self, state):
        vars(self).update(state, _bands={}, _sent={})

    @classmethod
    def from_component(cls, component: ModelComponent) -> SpectralModel:
        """Return a model made of ``component`` alone."""
        use = Use(component)
        if component.type == "additive":
            return cls(paths=((use,),), components=(component,))
        return cls(factors=(use,), components=(component,))

    def named(self, name: str) -> SpectralModel:
        """Return this model with the name ``name``, which is used as a prefix for the names
        of its parameters."""
        return SpectralModel(self._paths, self._factors, self._components, name=name)

    def __add__(self, other) -> SpectralModel:
        other = _as_model(other)
        if not (self._paths and other._paths):
            raise ValueError(
                "Cannot add a model without an additive component: `+` sums spectra; use `*` "
                "to apply a multiplicative component (e.g. Tbabs() * Powerlaw()) and `@` to "
                "apply an operator (e.g. Vbroad() @ Gauss())."
            )
        components = _merged(self._components, other._components)
        return SpectralModel(self._paths + other._paths, components=components)

    def __mul__(self, other) -> SpectralModel:
        other = _as_model(other)
        if self._paths and other._paths:
            raise ValueError(
                "Cannot multiply two additive models: `*` applies a multiplicative component "
                "(e.g. Tbabs) to a model; use `+` to add two additive components."
            )
        if self._paths:  # factors written on the right: they commute, an operator does not
            if any(use.component.type == "operator" for use in other._factors):
                raise ValueError(
                    "An operator applies to what is written on its right: "
                    "write Vbroad() @ model, not model * Vbroad()."
                )
            paths = tuple(path + other._factors for path in self._paths)
            return SpectralModel(paths, components=_merged(self._components, other._components))
        return self._after(other, "*")

    def __matmul__(self, other) -> SpectralModel:
        other = _as_model(other)
        if self._paths:
            raise ValueError(
                "An operator applies to what is written on its right: "
                "write Vbroad() @ model, not model @ Vbroad()."
            )
        return self._after(other, "@")

    def _after(self, other: SpectralModel, symbol: str) -> SpectralModel:
        """Apply this model, which has no additive component, after ``other``.

        ``symbol`` is the symbol written between the two models. It follows the component of
        this model that is applied first, so it must be ``@`` when this component is an
        operator and ``*`` when it is a multiplicative component. Python reads
        ``Vbroad() @ Tbabs() * x`` as ``(Vbroad() @ Tbabs()) * x``. Components applied one
        after the other give the same paths whatever their grouping. This expression
        therefore absorbs ``x`` and then broadens the result, as it is written.
        """
        if self._factors:
            first = self._factors[0].component
            name, operator = type(first).__name__, first.type == "operator"
            if operator and symbol == "*":
                raise ValueError(
                    f"{name} is an operator, applied with `@`: "
                    f"write {name}() @ model, not {name}() * model."
                )
            if not operator and symbol == "@":
                raise ValueError(
                    f"{name} is a multiplicative component, applied with `*`: "
                    f"write {name}() * model, not {name}() @ model."
                )
        components = _merged(self._components, other._components)
        factors = self._factors
        if {*other._factors, *chain.from_iterable(other._paths)} & {*factors}:
            # Applied a second time, f * (f * x): other uses of the same components.
            factors = tuple(Use(use.component) for use in factors)
        if other._paths:  # self applies after what other gives
            paths = tuple(path + factors for path in other._paths)
            return SpectralModel(paths, components=components)
        return SpectralModel(factors=other._factors + factors, components=components)

    @functools.cached_property
    def components(self) -> dict[str, ModelComponent]:
        """The components of the model by name, in the order they are written. A component is
        named by its own name, or ``<class>_<n>``."""
        components = {}
        for component in self._components:
            name = component._model_name
            if not name or "." in name or "#" in name:  # `#` numbers the paths of a component
                raise ValueError(
                    f"Component names must be non-empty, dot-free and without '#': {name!r}."
                )
            components[increment_name(name, set(components))] = component
        return components

    def __getattr__(self, name):
        if name.startswith("_") or name == "components":
            raise AttributeError(name)
        if name in self.components:
            return self.components[name]
        raise AttributeError(f"{type(self).__name__} has no attribute {name!r}")

    # Cached, not only for speed: the graph knows nodes by identity, so every Model built on
    # this model must receive the same nodes (shared paths, prepared grids, one batch).
    @functools.cached_property
    def paths(self) -> dict[str, list[ComponentNode]]:
        """The path of each additive component, as ``{branch: nodes}``.

        There is one node per use of a component. A node is named ``<model>.<component>``
        and is created once for this model. A component added twice gives the branches
        ``<name>`` and ``<name>#2``.
        """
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
        """Compute the photon flux of the model in each bin ``[e_low, e_high]``.

        Parameters:
            e_low: Lower bounds of the bins. They must be concrete values. A single bin can
                be given as two numbers.
            e_high: Upper bounds of the bins. They must be concrete values.
            params: Values of some parameters, by their name in the model
                (``powerlaw_1.alpha``). The other parameters keep their current value.
            components: If True, return one flux per branch, as ``{branch: flux}``, instead
                of their sum.
        """
        model = self._with_name
        shape = np.shape(e_low)  # a single bin is given as two numbers
        graph = model.flux_graph(EnergyGrid(np.atleast_1d(e_low), np.atleast_1d(e_high)))
        flux = evaluate(graph, model._values(graph, params), components=components)["flux"]
        # The leading axes, those of a lot, are kept.
        if components:  # not jax.tree.map, which would sort the branches by name
            return {b: value.reshape(value.shape[:-1] + shape) for b, value in flux.items()}
        return flux.reshape(flux.shape[:-1] + shape)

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
        """Compute the flux of the model between ``e_min`` and ``e_max`` keV.

        The flux is in photons per cm² and per second, or in keV per cm² and per second with
        ``energy`` (see `integrate`).

        Parameters:
            params: Values of some parameters, by their name in the model. A value can hold
                several draws along leading axes, placed before the shape of the parameter
                (which includes the shape of a lot). The method then returns one flux per
                draw.
        """
        model = self._with_name
        graph = model._band(float(e_min), float(e_max), n_points, n_grid)[0]
        known = parameter_nodes(graph)
        values = {known[name].param: v for name, v in model._values(graph, params).items()}
        return integrate(
            model, e_min, e_max, values, energy=energy, n_points=n_points, n_grid=n_grid
        )

    @functools.cached_property
    def _with_name(self) -> SpectralModel:
        """The model, named ``model`` when it has no name of its own."""
        return self if self.name is not None else self.named("model")

    def _band(self, e_min: float, e_max: float, n_points: int, n_grid: int):
        """Return what is needed to integrate the model between ``e_min`` and ``e_max``.

        The band is cut into ``n_grid`` bins of ``n_points - 1`` sub-bins each. The method
        returns the resolved graph of the model on these sub-bins, the arrays of this graph,
        the edges of the sub-bins, and the compiled function that integrates a batch of
        draws. This function is compiled once per band. It receives the fixed values as
        arguments, so it never keeps outdated values.
        """
        key = (e_min, e_max, n_points, n_grid)
        if key in self._bands:
            return self._bands[key]
        edges = np.linspace(e_min, e_max, n_grid * (n_points - 1) + 1)
        grid = EnergyGrid.from_edges(edges)
        graph = resolve(self.flux_graph(grid))

        @jax.jit
        def run(values, fixed, given, edges, low, high, energy):
            def one(draw):  # summed over the energy axis alone: a lot keeps one flux per element
                draw, low, high = draw
                # What the draw takes of each sub-bin, between its own bounds: all of it,
                # but at the two ends of a band that is narrower than the grid.
                start = jnp.maximum(edges[:-1], low)
                stop = jnp.maximum(jnp.minimum(edges[1:], high), start)
                weight = (stop - start) / jnp.diff(edges)
                weight = weight * jnp.where(energy, 0.5 * (start + stop), 1.0)
                return jnp.sum(evaluate(graph, draw | fixed, given)["flux"] * weight, axis=-1)

            return jax.lax.map(one, (values, low, high), batch_size=BATCH)

        self._bands[key] = graph, arrays(graph, self._sent), edges, run
        return self._bands[key]

    def flux_graph(self, grid: EnergyGrid) -> nx.MultiDiGraph:
        """Return the graph of the model alone on `grid`. The paths of the model are labelled
        by their branch, and they end at an output named ``flux``."""
        graph, flux = nx.MultiDiGraph(), DataNode("flux", grid)
        for branch, path in self.paths.items():
            connect(graph, [*path, flux], branch)
        return graph

    def _values(self, graph: nx.MultiDiGraph, params: Mapping | None) -> dict[str, Any]:
        """Return the values of ``params`` under their names in ``graph``. ``params`` uses the
        names of the parameters in the model."""
        prefix, params = f"{self.name}.", params or {}
        check_known(
            params, [full.removeprefix(prefix) for full in parameter_nodes(graph)], "The model"
        )
        return {prefix + name: value for name, value in params.items()}

    def derived(self, values: Mapping[Param, Any]) -> dict[str, Any]:
        """Return the derived quantities of the components, as ``{"<component>.<name>": value}``."""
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

    _repr_mimebundle_ = Parametrised._repr_mimebundle_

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
    """Return the components of both tuples, each one once, in the order they are written."""
    return first + tuple(c for c in second if not any(c is known for known in first))


def increment_name(name: str, used_names: set) -> str:
    """Return ``name`` when it is free. Otherwise, return the first free name obtained by
    incrementing its ``_<number>`` suffix (``powerlaw_1`` -> ``powerlaw_2``)."""
    base_name, suffix = re.match(r"(.*?)(?:_(\d+))?$", name).groups()
    number = int(suffix) if suffix else 1
    new_name = name
    while new_name in used_names:
        number += 1
        new_name = f"{base_name}_{number}"
    return new_name


#: Draws evaluated together when integrating band fluxes (and expected counts).
BATCH = 64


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
    """Compute the flux of ``model`` between ``e_min`` and ``e_max`` keV for each draw of
    ``values``.

    ``values`` gives draws by parameter. The draws of a parameter are along the axes placed
    before the shape of this parameter, which includes the shape of a lot. The parameters
    that are not in ``values`` keep their current value. The flux is in photons per cm² and
    per second, or in keV per cm² and per second with ``energy``. It has the shape
    ``(*draws, *lot)``.

    The band is cut into ``n_grid`` bins of ``n_points - 1`` sub-bins each, and the model is
    integrated on these sub-bins. For the energy flux, each sub-bin is weighted by its
    central energy. ``e_min`` and ``e_max`` can hold one bound per draw, which is the case
    for the band of a redshift that varies. The grid then covers all these bands, and each
    draw only takes the part of the grid between its own bounds.
    """
    band = float(np.min(e_min)), float(np.max(e_max))
    graph, given, edges, run = model._band(*band, n_points, n_grid)
    nodes = parameter_nodes(graph).values()
    own = {node.name: node.param.shape for node in nodes if node.param in values}
    draws = {node.name: jnp.asarray(values[node.param]) for node in nodes if node.name in own}
    fixed = {node.name: node.param.value for node in nodes if node.name not in own}
    # The draws: the axes of the bounds, and those of each value before its parameter's.
    lead = jnp.broadcast_shapes(
        np.shape(e_min),
        np.shape(e_max),
        *(v.shape[: v.ndim - len(own[k])] for k, v in draws.items()),
    )
    draws = {k: jnp.broadcast_to(v, lead + own[k]).reshape(-1, *own[k]) for k, v in draws.items()}
    low, high = (jnp.broadcast_to(jnp.asarray(b, float), lead).reshape(-1) for b in (e_min, e_max))
    flux = run(draws, fixed, given, edges, low, high, energy)
    return flux.reshape(lead + flux.shape[1:])
