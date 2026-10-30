from __future__ import annotations

import itertools
import math

from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any
from uuid import uuid4

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy as jsp
import networkx as nx
import numpy as np

from jax.typing import ArrayLike

from ._energy_bins import EnergyBins
from ._graph_util import increment_name, spectral_model_mermaid
from .node import MODEL, Node, Param
from .parameters import Parameters


class ModelComponent(Node):
    """
    Abstract class for model components.

    A component declares its parameters as fields and receives their values as keyword
    arguments in the methods below. It is combined with ``+`` and ``*`` into a
    [`SpectralModel`][jaxspec.model.abc.SpectralModel].
    """

    def prepare(self, e_low, e_high) -> ModelComponent:
        """Return a copy ready to be evaluated on these (concrete) bins; itself by default.

        Components that take static decisions from the energy grid (e.g. APEC sizing its
        line window) make them here, before any evaluation is traced.
        """
        return self

    def derived_quantities(self, **values) -> dict[str, Any]:
        """Quantities to publish in the posterior, as ``{name: value}``.

        Names are non-empty and dot-free; values are computed from the parameter values
        given as keyword arguments.
        """
        return {}

    def named(self, name: str) -> SpectralModel:
        """A spectral model of this component alone, named ``name``."""
        return SpectralModel.from_component(self).named(name)

    def __add__(self, other):
        return SpectralModel.from_component(self) + other

    def __mul__(self, other):
        return SpectralModel.from_component(self) * other


class AdditiveComponent(ModelComponent):
    """
    Abstract class for additive components.

    A component defines its spectrum with one or more of three methods:
    [`continuum`][jaxspec.model.abc.AdditiveComponent.continuum] gives the spectrum at
    given energies,
    [`integrated_continuum`][jaxspec.model.abc.AdditiveComponent.integrated_continuum]
    its integral over each bin, and
    [`cumulative_continuum`][jaxspec.model.abc.AdditiveComponent.cumulative_continuum] a
    primitive of it. The flux in a bin is the integrated continuum (by default, the
    difference of the primitive between the bin bounds) plus the continuum integrated
    numerically. Each method receives the parameter values as keyword arguments.
    """

    type = "additive"

    def continuum(self, energy: ArrayLike, **values):
        r"""
        Compute the continuum of the component.

        It is integrated numerically over each bin, with `n_points` evaluations per bin.

        Parameters:
            energy: The energy at which to compute the continuum.
        """
        return jnp.zeros_like(energy)

    def integrated_continuum(self, e_low: ArrayLike, e_high: ArrayLike, **values):
        r"""
        Compute the integrated continuum between $E_\min$ and $E_\max$.

        By default, this is the difference of
        [`cumulative_continuum`][jaxspec.model.abc.AdditiveComponent.cumulative_continuum]
        between the two bounds, or zero if the component defines no primitive.

        Parameters:
            e_low: Lower bound of the energy bin.
            e_high: Upper bound of the energy bin.
        """
        if _overrides(self, "cumulative_continuum"):
            return EnergyBins(e_low, e_high).difference(
                partial(self.cumulative_continuum, **values)
            )
        return jnp.zeros_like((e_low + e_high) / 2)

    def cumulative_continuum(self, energy: ArrayLike, **values):
        r"""
        Compute a primitive of the continuum: a function $F$ such that
        $F(E_\max) - F(E_\min) = \int_{E_\min}^{E_\max} \mathcal{M}(E) \, \mathrm{d}E$.

        The model evaluates it once at each bin bound and takes the differences, which is
        exact and cheaper than integrating the continuum. Any additive constant works;
        choose one that keeps $F$ small where the flux is faint, since single precision
        loses the difference of two large, close values.

        Parameters:
            energy: The energy at which to compute the primitive.
        """
        return jnp.zeros_like(energy)

    def _no_integrated_part(self):
        """Return 0, after checking that the continuum alone defines the flux."""
        if not _overrides(self, "continuum"):
            raise NotImplementedError(
                f"{type(self).__name__} defines none of continuum, integrated_continuum or "
                "cumulative_continuum, so it has no flux. An additive component must define "
                "at least one of them."
            )
        return 0.0

    def _photon_flux(self, bins: EnergyBins, values: Mapping, n_points: int = 2):
        if _overrides(self, "integrated_continuum"):
            # The bounds as given: components may read them as concrete arrays.
            flux = self.integrated_continuum(bins.e_low, bins.e_high, **values)
        elif _overrides(self, "cumulative_continuum"):
            flux = bins.difference(partial(self.cumulative_continuum, **values))
        else:
            flux = self._no_integrated_part()

        if _overrides(self, "continuum"):
            continuum = jsp.integrate.trapezoid(
                bins.sample(partial(self.continuum, **values), n_points),
                bins.grid(n_points),
                axis=-1,
            )
            flux = continuum + flux

        return flux

    def _energy_flux(self, bins: EnergyBins, values: Mapping, n_points: int = 2):
        if _overrides(self, "integrated_continuum"):
            integrated = self.integrated_continuum(bins.e_low, bins.e_high, **values)
            flux = integrated * (bins.e_high + bins.e_low) / 2.0
        elif _overrides(self, "cumulative_continuum"):
            # Exact flux in each of the n_points - 1 sub-bins, weighted by its mid energy.
            energy = bins.grid(n_points)
            primitive = bins.sample(partial(self.cumulative_continuum, **values), n_points)
            increments = jnp.diff(primitive, axis=-1)
            flux = jnp.sum(increments * (energy[..., 1:] + energy[..., :-1]) / 2.0, axis=-1)
        else:
            flux = self._no_integrated_part()

        if _overrides(self, "continuum"):
            energy = bins.grid(n_points)
            continuum = jsp.integrate.trapezoid(
                bins.sample(partial(self.continuum, **values), n_points) * energy**2,
                jnp.log(energy),
                axis=-1,
            )
            flux = continuum + flux

        return flux

    def photon_flux(self, e_low, e_high, *, params: dict | None = None, n_points: int = 2):
        return SpectralModel.from_component(self).photon_flux(
            e_low, e_high, params=params, n_points=n_points
        )

    def energy_flux(self, e_low, e_high, *, params: dict | None = None, n_points: int = 2):
        return SpectralModel.from_component(self).energy_flux(
            e_low, e_high, params=params, n_points=n_points
        )


def _overrides(component: AdditiveComponent, name: str) -> bool:
    """Whether the class of ``component`` redefines the ``AdditiveComponent`` method ``name``.

    Read from the class while tracing, so skipping an undefined method costs nothing.
    """
    return getattr(type(component), name) is not getattr(AdditiveComponent, name)


class MultiplicativeComponent(ModelComponent):
    """
    Abstract class for multiplicative components.

    A component defines [`factor`][jaxspec.model.abc.MultiplicativeComponent.factor], the
    factor applied to the spectrum at given energies; the model averages it over each bin.
    It receives the parameter values as keyword arguments.
    """

    type = "multiplicative"

    def _factor(self, bins: EnergyBins, values: Mapping, n_points: int = 2):
        energy = bins.grid(n_points)
        factor = bins.sample(partial(self.factor, **values), n_points)
        bin_width = bins.e_high - bins.e_low
        # Shift clipping can collapse a bin; avoid division by zero.
        safe_width = jnp.where(bin_width > 0, bin_width, 1.0)
        avg = jsp.integrate.trapezoid(factor * energy, jnp.log(energy), axis=-1) / safe_width
        return jnp.where(bin_width > 0, avg, 0.0)

    def factor(self, energy: ArrayLike, **values):
        """
        The factor applied to the spectrum at the given energies.

        Parameters:
            energy: The energy at which to compute the factor.
        """
        return jnp.ones_like(energy)


class SpectralModel(Node):
    """A spectral model: components combined with ``+`` and ``*``.

    It is the source node of a forward graph: bound to parameter values, it gives the
    flux over any energy bins. ``graph`` records how the components combine; its
    component nodes carry the component names, and ``components`` holds the objects.
    One object has one name, and using it twice counts it twice (``p + p`` is twice
    ``p``, ``c * c * p`` applies ``c`` twice).

    The flux is computed as the model is written: each component once, then each
    operation of the graph once (``Tbabs() * (a + b)`` is one sum and one product).
    """

    components: dict[str, ModelComponent]
    graph: nx.DiGraph = eqx.field(static=True)

    def __init__(self, graph: nx.DiGraph, components: dict[str, ModelComponent], *, name=None):
        self.graph = graph
        self.components = components
        self.name = name

    def __getattr__(self, name):
        components = self.__dict__.get("components", {})
        if name in components:
            return components[name]
        raise AttributeError(f"{type(self).__name__} has no attribute {name!r}")

    def output_space(self, space):
        if space is None:
            return MODEL
        raise TypeError(f"{self.name or 'A spectral model'} is a source: nothing flows into it.")

    @classmethod
    def from_component(cls, component: ModelComponent) -> SpectralModel:
        """A spectral model of ``component`` alone, named after it: its ``name``, or
        ``<class>_1``."""
        name = component.name
        if name is None:
            name = f"{type(component).__name__}_1".lower()
        elif not name or "." in name:
            raise ValueError(f"Component names must be non-empty and dot-free: {name!r}.")
        graph = nx.DiGraph()
        node_id = str(uuid4())
        graph.add_node(node_id, type=f"{component.type}_component", name=name)
        graph.add_node("out", type="out")
        graph.add_edge(node_id, "out")
        return cls(graph, {name: component})

    def named(self, name: str) -> SpectralModel:
        """This model under the name ``name``, which prefixes its parameter names."""
        return SpectralModel(self.graph, self.components, name=name)

    def compose(self, other: SpectralModel, operation: str) -> SpectralModel:
        """Combine two spectral models with an addition or multiplication node."""
        if operation == "mul" and self.root_nodes and other.root_nodes:
            raise ValueError(
                f"Cannot multiply two additive models "
                f"({'+'.join(self.branches)!r} * {'+'.join(other.branches)!r}). "
                f"`*` applies a multiplicative component (e.g. Tbabs) to a model; use "
                f"`+` to add two additive components together."
            )
        if operation == "add" and not (self.root_nodes and other.root_nodes):
            raise ValueError(
                "Cannot add a model without an additive component: `+` sums spectra; use `*` "
                "to apply a multiplicative component (e.g. Tbabs() * Powerlaw())."
            )

        components = dict(self.components)
        renamed = {}
        for name, component in other.components.items():
            known = next((n for n, c in components.items() if c is component), None)
            if known is None:
                known = increment_name(name, set(components))
                components[known] = component
            renamed[name] = known

        # Fresh node ids, so that composing a model with itself keeps both copies.
        right = nx.relabel_nodes(
            other.graph, {n: str(uuid4()) for n in other.graph if n != "out"}, copy=True
        )
        nx.set_node_attributes(
            right,
            {n: renamed[d["name"]] for n, d in right.nodes(data=True) if "name" in d},
            "name",
        )
        operation_id = str(uuid4())
        graph = nx.compose(
            nx.relabel_nodes(self.graph, {"out": operation_id}),
            nx.relabel_nodes(right, {"out": operation_id}),
        )
        graph.nodes[operation_id]["type"] = f"{operation}_operation"
        graph.add_node("out", type="out")
        graph.add_edge(operation_id, "out")
        return SpectralModel(graph, components)

    def __add__(self, other):
        return self.compose(_as_model(other), operation="add")

    def __mul__(self, other):
        return self.compose(_as_model(other), operation="mul")

    @property
    def root_nodes(self) -> list[str]:
        """Ids of the additive component nodes, where each branch starts."""
        return [n for n, d in self.graph.nodes(data=True) if d["type"] == "additive_component"]

    def _iter_branches(self):
        """Yield ``(branch_name, additive_name)`` for every additive root.

        A multiplicative name appears in the branch name once per use. Names are sorted,
        so branch names are deterministic across processes.
        """
        graph = self.graph
        for root in self.root_nodes:
            path = nx.shortest_path(graph, source=root, target="out")
            factors = []
            for below, node in itertools.pairwise(path):
                if graph.nodes[node]["type"] == "mul_operation":
                    # The other operand has no additive component, hence no addition
                    # (compose refuses both): every component in it multiplies the branch.
                    (other,) = (n for n in graph.pred[node] if n != below)
                    factors += [
                        n
                        for n in (other, *nx.ancestors(graph, other))
                        if graph.nodes[n]["type"] == "multiplicative_component"
                    ]
            mult_names = sorted(graph.nodes[n]["name"] for n in factors)
            add_name = graph.nodes[root]["name"]
            yield "".join(f"{m}*" for m in mult_names) + add_name, add_name

    @property
    def branches(self) -> list[str]:
        return list(dict.fromkeys(branch for branch, _ in self._iter_branches()))

    def owners(self, prefix: str = "") -> list[tuple[str, ModelComponent]]:
        """``(prefix + component name, component)`` pairs, for a parameter table."""
        return [(f"{prefix}{name}", component) for name, component in self.components.items()]

    def prepare(self, e_low, e_high) -> SpectralModel:
        """Every component prepared for these (concrete) bins.

        A new model with the same graph and name, so that preparing twice gives the same
        pytree structure.
        """
        components = {n: c.prepare(e_low, e_high) for n, c in self.components.items()}
        return SpectralModel(self.graph, components, name=self.name)

    def _structure(self) -> tuple:
        """The graph as written: ``(type, component name, operands)`` for each node in
        evaluation order, the operands by their position in it. Models of the same
        structure combine their components the same way."""
        graph, position, nodes = self.graph, {}, []
        for node in nx.topological_sort(graph):
            data = graph.nodes[node]
            operands = tuple(position[p] for p in graph.pred[node])
            nodes.append((data["type"], data.get("name"), operands))
            position[node] = len(position)
        return tuple(nodes)

    def _component_values(
        self, bins: EnergyBins, values: Mapping[Param, Any], *, energy, n_points, without=()
    ) -> dict[str, Any]:
        """The flux of each additive component and the factor of each multiplicative one,
        by component name: the one place a component is evaluated.

        The multiplicative components named in ``without`` are left out: they are worth 1
        and are not evaluated.
        """
        factors = [n for n, c in self.components.items() if isinstance(c, MultiplicativeComponent)]
        if unknown := sorted(set(without) - set(factors)):
            raise ValueError(
                f"Only the multiplicative components of the model, {factors}, can be left "
                f"out: got {unknown}."
            )
        evaluated = {}
        for name, component in self.components.items():
            if name in without:
                continue
            local = {k: values[p] for k, p in component.params().items()}
            if isinstance(component, AdditiveComponent):
                method = component._energy_flux if energy else component._photon_flux
            else:
                method = component._factor
            evaluated[name] = method(bins, local, n_points=n_points)
        # One barrier over all the values: the components are then computed in the same
        # order whichever order the factors are written in. Without it, or with a barrier
        # on each value, Tbabs * Phabs * (...) takes 20 % longer to evaluate than
        # Phabs * Tbabs * (...) on one EPIC-pn spectrum. The compiler drops the barrier and
        # only orders the components differently; why one order is faster is not known.
        return jax.lax.optimization_barrier(evaluated) | dict.fromkeys(without, 1.0)

    def _node_values(self, evaluated: Mapping[str, Any], *, branches: bool = False) -> dict:
        """The value at every node of the graph, ``{node: value}``, from the values of
        the components: each operation is computed once, from the values of its operands.
        The value at ``"out"`` is that of the model.

        With ``branches``, a flux is ``{additive node: flux}``: a sum gathers its
        operands and a product multiplies each of them, so that every additive component
        keeps its own flux through the factors applied to it.
        """
        graph, at = self.graph, {}
        for node in nx.topological_sort(graph):
            data = graph.nodes[node]
            operands = [at[p] for p in graph.pred[node]]
            match data["type"]:
                case "additive_component":
                    flux = evaluated[data["name"]]
                    at[node] = {node: flux} if branches else flux
                case "multiplicative_component":
                    at[node] = evaluated[data["name"]]
                case "add_operation":
                    left, right = operands
                    at[node] = left | right if branches else left + right
                case "mul_operation":
                    at[node] = _times(*operands)
                case "out":
                    (at[node],) = operands
        return at

    def flux(
        self,
        bins: EnergyBins,
        values: Mapping[Param, Any],
        *,
        energy: bool = False,
        n_points: int = 2,
        branches: bool = False,
        without: tuple[str, ...] = (),
    ):
        """The flux per bin, given the value of every Param.

        Parameters:
            bins: The energy bins of this evaluation.
            values: The value of each Param of the components.
            energy: Energy flux instead of photon flux.
            n_points: Quadrature points per bin for the continuum.
            branches: Return ``{branch: flux}`` instead of their sum.
            without: Names of multiplicative components to leave out, e.g. an absorption
                for the unabsorbed flux. The branches keep their names.
        """
        if not self.root_nodes:
            raise ValueError(
                "This model has no additive component, so it produces no flux. "
                "A spectral model needs at least one additive component "
                "(e.g. Powerlaw(), Blackbodyrad()) — multiplicative components such as "
                "Tbabs only modify an existing continuum."
            )
        if n_points < 2:
            raise ValueError(
                f"n_points must be at least 2 (the two bounds of each bin), got {n_points}."
            )

        evaluated = self._component_values(
            bins, values, energy=energy, n_points=n_points, without=without
        )
        out = self._node_values(evaluated, branches=branches)["out"]
        if not branches:
            return out
        result = {}
        for root, (branch, _) in zip(self.root_nodes, self._iter_branches()):
            result[branch] = result[branch] + out[root] if branch in result else out[root]
        return result

    def derived(self, values: Mapping[Param, Any]) -> dict[str, Any]:
        """Derived quantities of the components, as ``{"<component>.<name>": value}``."""
        derived = {}
        for name, component in self.components.items():
            local = {k: values[p] for k, p in component.params().items()}
            for key, value in component.derived_quantities(**local).items():
                if not isinstance(key, str) or not key or "." in key:
                    raise ValueError(
                        f"{type(component).__name__}.derived_quantities returned the name "
                        f"{key!r}; names must be non-empty strings, free of dots."
                    )
                derived[f"{name}.{key}"] = value
        return derived

    def to_mermaid(self, file: str | None = None) -> str | None:
        """
        The mermaid representation of the model.

        Parameters:
            file: The file to write the mermaid representation to.

        Returns:
            The mermaid code, or ``None`` when it is written to ``file``.
        """
        lines, last = spectral_model_mermaid(self, "n")
        code = "\n    ".join(["flowchart LR", *lines, 'out("Output")', f"{last} --> out"])
        if file is None:
            return code
        Path(file).write_text(code + "\n")

    def _prepared(self, e_low, e_high) -> SpectralModel:
        """Prepared for these bins, unless they are traced and so cannot be read."""
        if isinstance(e_low, jax.core.Tracer) or isinstance(e_high, jax.core.Tracer):
            return self
        return self.prepare(e_low, e_high)

    def _bound(self, params: dict | None) -> dict[Param, Any]:
        # On its own, a model fuses nothing: a fixed parameter can take another value.
        table = Parameters(self.owners())
        return table.by_param(table.values(params, override_fixed=True))

    def photon_flux(
        self,
        e_low: ArrayLike,
        e_high: ArrayLike,
        *,
        params: dict | None = None,
        n_points: int = 2,
        split_branches: bool = False,
    ):
        r"""
        Compute the photon flux between $E_\min$ and $E_\max$ by integrating the model.

        $$ \Phi_{\text{photon}}\left(E_\min, ~E_\max\right) =
        \int _{E_\min}^{E_\max}\text{d}E ~ \mathcal{M}\left( E \right)
        \quad \left[\frac{\text{photons}}{\text{cm}^2\text{s}}\right]$$

        Parameters:
            e_low: The lower bound of the energy bins.
            e_high: The upper bound of the energy bins.
            params: Parameter values by name relative to the model (e.g.
                ``"powerlaw_1.alpha"``), fixed ones included; missing ones take their
                initial or fixed value.
            n_points: The number of points used to integrate the model in each bin.
            split_branches: Return ``{branch: flux}``, one entry per additive branch,
                instead of their sum.
        """
        return self._prepared(e_low, e_high).flux(
            EnergyBins(e_low, e_high),
            self._bound(params),
            n_points=n_points,
            branches=split_branches,
        )

    def energy_flux(
        self, e_low: ArrayLike, e_high: ArrayLike, *, params: dict | None = None, n_points: int = 2
    ):
        r"""
        Compute the expected energy flux between $E_\min$ and $E_\max$ by integrating the model.

        $$ \Phi_{\text{energy}}\left(E_\min, ~E_\max\right) =
        \int _{E_\min}^{E_\max}\text{d}E ~ E ~ \mathcal{M}\left( E \right)
        \quad \left[\frac{\text{keV}}{\text{cm}^2\text{s}}\right]$$

        Parameters:
            e_low: The lower bound of the energy bins.
            e_high: The upper bound of the energy bins.
            params: Parameter values by name relative to the model.
            n_points: The number of points used to integrate the model in each bin.
        """
        return self._prepared(e_low, e_high).flux(
            EnergyBins(e_low, e_high), self._bound(params), energy=True, n_points=n_points
        )

    def integrated_flux(
        self,
        e_min: float,
        e_max: float,
        *,
        params: dict | None = None,
        energy: bool = False,
        n_points: int = 5,
        n_grid: int = 1_000,
    ):
        r"""
        Integrate the photon (default) or energy flux of the model over
        $[E_\min, E_\max]$ and return the scalar result.

        Supports batched parameters: every value in ``params`` may carry
        arbitrary leading axes (e.g. ``(n_chains, n_draws)``). The result has the
        same leading shape. The draws are evaluated a few at a time.

        Parameters:
            e_min: Lower bound of the energy band.
            e_max: Upper bound of the energy band.
            params: Parameter values by name relative to the model. If ``None``, uses
                the initial values.
            energy: If ``True``, integrate the energy flux (keV/cm²/s);
                otherwise the photon flux (photons/cm²/s).
            n_points: Quadrature points per energy bin.
            n_grid: Number of grid points across $[E_\min, E_\max]$.
        """
        table = Parameters(self.owners())
        given = params or {}
        leading = np.broadcast_shapes(*(np.shape(v) for v in given.values()))
        n = math.prod(leading)
        flat = {k: jnp.broadcast_to(v, leading).reshape(n) for k, v in given.items()}
        values = jax.vmap(partial(table.values, override_fixed=True), axis_size=n)(flat)
        flux = integrate(
            self,
            e_min,
            e_max,
            table.by_param(values),
            energy=energy,
            n_points=n_points,
            n_grid=n_grid,
        )
        return flux.reshape(leading)


# The draws evaluated at once when a model is mapped over posterior draws: bounds the memory
# of large models.
_BATCH = 64


def integrate(
    model: SpectralModel,
    e_min: float,
    e_max: float,
    values: Mapping[Param, Any],
    *,
    energy: bool,
    n_points: int,
    n_grid: int,
    without: tuple[str, ...] = (),
):
    """The flux of ``model`` over ``[e_min, e_max]`` for each draw of ``values``,
    ``{Param: (n_draws, ...) array}``, integrated on ``n_grid`` linearly spaced edges.
    The multiplicative components named in ``without`` are left out.

    The draws are evaluated ``_BATCH`` at a time. The model's arrays are arguments of the
    compiled function, which is reused by the next call on the same model, band and
    options.
    """
    edges = np.linspace(e_min, e_max, n_grid)
    prepared = model.prepare(edges[:-1], edges[1:])
    slots = tuple(dict.fromkeys(p for c in model.components.values() for p in c.params().values()))
    return _integrate(
        prepared,
        tuple(values[p] for p in slots),
        slots=slots,
        band=(float(e_min), float(e_max), n_grid),
        energy=energy,
        n_points=n_points,
        without=tuple(without),
    )


@eqx.filter_jit
def _integrate(model, columns, *, slots, band, energy, n_points, without):
    edges = np.linspace(*band)

    def one(row):
        bins = EnergyBins(edges[:-1], edges[1:])
        flux = model.flux(
            bins, dict(zip(slots, row)), energy=energy, n_points=n_points, without=without
        )
        return flux.sum()

    return jax.lax.map(one, columns, batch_size=_BATCH)


def _times(left, right):
    """The product of the values of two nodes, of which one may be a flux per branch."""
    if isinstance(left, dict):
        left, right = right, left
    if isinstance(right, dict):
        return {root: left * flux for root, flux in right.items()}
    return left * right


def _as_model(x) -> SpectralModel:
    return x if isinstance(x, SpectralModel) else SpectralModel.from_component(x)
