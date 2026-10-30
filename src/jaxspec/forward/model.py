"""The forward model: a graph of nodes, from spectral models to observations."""

from __future__ import annotations

import itertools
import math

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np
import numpyro
import numpyro.distributions as dist

from jax.typing import ArrayLike

from ..model._graph_util import increment_name, mermaid_label, part_label, spectral_model_mermaid
from ..model.abc import ModelComponent, SpectralModel
from ..model.background import Counts
from ..model.instrument import Scale
from ..model.node import Node, Param
from ..model.parameters import Parameters
from .evaluate import compile_contributions, evaluate, gather
from .observation import Observation
from .response import Instrument

_FALLBACK = {SpectralModel: "model", Observation: "obs"}
# Mermaid shapes of the nodes drawn alone: cylinder, subroutine, parallelogram, stadium.
_SHAPES = {Observation: "[({})]", Instrument: "[[{}]]", Scale: "[/{}/]", Counts: "([{}])"}


class _Compiled(NamedTuple):
    """The compiled evaluation of a model, for one version of its parameter table."""

    key: tuple
    arrays: dict
    run: Callable  # the evaluation, not compiled
    jitted: Callable
    cache: dict  # what _jit compiled


class Model:
    """A forward model: spectral models seen by instruments, ending at observations.

    Nodes are added path by path; ``graph`` is the resulting ``networkx.MultiDiGraph``,
    whose edges are keyed by the label of their path. Every observation reached by a
    path is one Poisson factor of the likelihood.

    ```python
    model = Model()
    model.add_path(src, obs.response, obs.exposure, obs)
    model.add(obs2, src)  # the same with obs2's header response
    model.forward({"src.powerlaw_1.alpha": 1.8})  # {"PN": ..., "MOS": ...}
    ```

    Parameters:
        n_points: Quadrature points per energy bin for spectral models.
        sparse: Store the response operators as sparse matrices.
    """

    def __init__(self, *, n_points: int = 2, sparse: bool = False):
        self.graph = nx.MultiDiGraph()
        self.n_points = n_points
        self.sparse = sparse
        self._parameters = Parameters([])
        self._compiled = None

    # --- building ---------------------------------------------------------------

    def add_path(self, *nodes: Node, label: str | None = None) -> None:
        """Add a path of nodes, from a source to the observation it ends at.

        Each node must accept what the previous one produces (a spectral model, a
        flux on a grid, counts per channel): a ``TypeError`` names the first that does
        not. ``None`` nodes are skipped.
        """
        nodes = tuple(node for node in nodes if node is not None)
        if len(nodes) < 2 or not isinstance(nodes[-1], Observation):
            raise TypeError("A path goes from a source to the observation it ends at.")
        if isinstance(nodes[0], ModelComponent):
            nodes = (self._wrapper(nodes[0]), *nodes[1:])
        space = None
        for node in nodes:
            try:
                space = node.output_space(space)
            except TypeError as error:
                raise TypeError(f"Cannot add {self._describe(node)} to this path: {error}")

        with self._atomic():
            for node in nodes:
                if node not in self.graph:
                    self.graph.add_node(node, name=self._new_name(node))
            label = label or f"{self.name(nodes[-1])}/{self.name(nodes[0])}"
            if any(k == label for *_, k in self.graph.edges(keys=True)):
                raise ValueError(f"A path labelled {label!r} already exists; pass another label.")
            self.graph.add_edges_from((u, v, label) for u, v in itertools.pairwise(nodes))
            if not nx.is_directed_acyclic_graph(self.graph):
                raise ValueError(f"The path {label!r} would create a cycle.")
            self._changed()

    def _wrapper(self, component: ModelComponent) -> SpectralModel:
        """The spectral model of ``component`` alone: the one in the graph, if any, so that
        the component is one source however many times it is added."""
        for node in self.graph:
            if isinstance(node, SpectralModel) and node.name is None:
                if list(node.components.values()) == [component]:
                    return node
        return SpectralModel.from_component(component)

    @contextmanager
    def _atomic(self):
        """Undo the changes made to the graph inside if one of them raises."""
        graph = self.graph.copy()
        try:
            yield
        except BaseException:
            self.graph = graph
            self._changed()
            raise

    def add(self, obs: Observation, source, response=None, *, label=None):
        """Add ``source`` to ``obs`` through ``response``.

        ``response`` is ``obs.response`` by default, or another
        [`Instrument`][jaxspec.forward.response.Instrument], e.g. with effects, or the
        tuple of nodes between the source and the exposure.
        """
        response = obs.response if response is None else response
        if response is None:
            raise ValueError(f"{self._describe(obs)} has no response: pass response=...")
        if not isinstance(source, Node):
            raise TypeError(f"{source!r} is not a node.")
        middle = response if isinstance(response, tuple) else (response,)
        self.add_path(source, *middle, obs.exposure, obs, label=label)

    def add_background(
        self, obs: Observation, bkg: Observation, mode: Literal["own", "fixed"] | None = "own"
    ):
        """Add a background observation to ``obs``.

        - ``"own"``: ``bkg`` is modelled by its own paths and its expected counts, scaled
          to ``obs`` channel by channel, enter ``obs``.
        - ``None``: one latent count per group of ``obs``, fitted to the background counts
          regrouped like ``obs``. Their weak prior, exponential with the measured counts + 1
          as mean, leaves the measured counts to constrain them.
        - ``"fixed"``: the measured background, regrouped like ``obs``, as a fixed
          expectation.
        """
        if bkg.channels != obs.channels:
            raise ValueError("The background and the source must share their channels.")
        if mode not in ("own", "fixed", None):
            raise ValueError(f"mode must be 'own', 'fixed' or None, got {mode!r}.")
        with self._atomic():
            if obs not in self.graph:
                self.graph.add_node(obs, name=self._new_name(obs))
            base = f"{self.name(obs)}_background"
            ratio = obs.background_ratio(bkg)
            if mode == "own":
                self.add_path(bkg, Scale(factor=ratio, name=f"{base}_ratio"), obs)
                return

            group_size = obs.grouping.sum(axis=1)
            counts = obs.grouping @ bkg.counts
            ratio = Scale(factor=(obs.grouping @ ratio) / group_size, name=f"{base}_ratio")
            if mode == "fixed":
                self.add_path(Counts(counts, obs.groups, name=base), ratio, obs)
                return

            prior = dist.Exponential(rate=1.0 / (counts + 1.0))
            latent = Counts(Param(counts + 1.0, prior), obs.groups, name=base)
            # The measured counts, grouped like the source, are the likelihood factor that
            # constrains the latent counts.
            measured = Observation(
                counts, obs.groups, exposure=bkg.exposure_time, name=bkg.name or f"{base}_data"
            )
            self.add_path(latent, ratio, obs)
            self.add_path(latent, measured)

    def copy(self) -> Model:
        """The same nodes, in a graph and a parameter table that evolve apart."""
        new = Model(n_points=self.n_points, sparse=self.sparse)
        new.graph = self.graph.copy()
        new._parameters = Parameters(new._owners())
        new._parameters.carry_over(self._parameters)
        return new

    # --- names -----------------------------------------------------------------

    def name(self, node: Node) -> str:
        return self.graph.nodes[node]["name"]

    def _describe(self, node: Node) -> str:
        return f"{type(node).__name__} {node.name!r}" if node.name else type(node).__name__

    def _new_name(self, node: Node) -> str:
        taken = {data["name"] for _, data in self.graph.nodes(data=True)}
        name = node.name
        if name is not None:
            if name in taken or not name or "." in name:
                raise ValueError(f"Node names must be unique, non-empty and dot-free: {name!r}.")
            return name
        base = next(
            (v for k, v in _FALLBACK.items() if isinstance(node, k)), type(node).__name__.lower()
        )
        return increment_name(f"{base}_1", taken)

    # --- parameters ------------------------------------------------------------

    @property
    def parameters(self) -> Parameters:
        """The parameter table: priors, fixed values, links and shared parameters."""
        return self._parameters

    @property
    def observations(self) -> dict[str, Observation]:
        """The observations receiving at least one path: the factors of the likelihood."""
        return {
            self.name(n): n
            for n in self.graph
            if isinstance(n, Observation) and self.graph.in_degree(n)
        }

    @property
    def _spectral_models(self) -> dict[str, SpectralModel]:
        """The spectral models of the graph, by name."""
        return {self.name(n): n for n in self.graph if isinstance(n, SpectralModel)}

    def _owners(self):
        for node in self.graph:
            name = self.name(node)
            if isinstance(node, SpectralModel | Instrument):
                yield from node.owners(prefix=f"{name}.")
            elif node.params():
                yield name, node

    def _changed(self):
        self._parameters.rebuild(self._owners())

    # --- evaluation ------------------------------------------------------------

    def _compile(self):
        key = (self._parameters.version, self.n_points, self.sparse)
        if self._compiled is not None and self._compiled.key == key:
            return self._compiled
        table, n_points, sparse = self._parameters, self.n_points, self.sparse
        # On the host even when first called from a trace, so that no tracer is cached.
        with jax.ensure_compile_time_eval():
            fixed = table.fixed_values()
            names = {node: self.name(node) for node in self.graph}
            shapes = _shapes(table)
            contributions = compile_contributions(self.graph, names, fixed, shapes)
            arrays, statics = gather(contributions, self.observations, fixed, shapes, sparse=sparse)

        def run(arrays, slots, components=False):
            values = table.by_param(slots)
            return evaluate(
                contributions, statics, arrays, values, n_points=n_points, components=components
            )

        self._compiled = _Compiled(key, arrays, run, jax.jit(run, static_argnames="components"), {})
        return self._compiled

    def __getstate__(self):
        # The compiled evaluation is keyed by the identity of the nodes: a copy (deepcopy,
        # pickle) compiles its own.
        return self.__dict__ | {"_compiled": None}

    def _jit(self, fn, key=None):
        """``fn`` compiled once per compilation of the model, and per ``key``."""
        cache = self._compile().cache
        if (fn.__name__, key) not in cache:
            cache[fn.__name__, key] = jax.jit(fn)
        return cache[fn.__name__, key]

    @property
    def arrays(self) -> dict:
        """The arrays of an evaluation (operators, component tables, observed counts).

        Pass them as an argument of anything compiled around ``forward``: an array
        closed over is embedded in the compiled program instead.
        """
        return self._compile().arrays

    def forward(
        self,
        values: Mapping[str, ArrayLike] | None = None,
        arrays: dict | None = None,
        *,
        components: bool = False,
        strict: bool = True,
    ):
        """Expected counts per observation, ``{name: counts per group}``.

        Parameters:
            values: Parameter values by name (aliases accepted); missing ones take their
                fixed or initial value, and a fixed one can only be given its own.
            arrays: ``model.arrays``, as received by a compiled function.
            components: Return ``{obs: {path label: {branch: counts}}}`` instead; a path
                starting at counts (a latent or fixed background) gives them directly.
                Through an effect on the rate (e.g. pile-up), each branch receives its
                share, energy bin by energy bin, of what the detector records.
            strict: Refuse unknown names; otherwise they are ignored.
        """
        compiled = self._compile()
        slots = self._parameters.values(values, strict=strict)
        return compiled.jitted(
            compiled.arrays if arrays is None else arrays, slots, components=components
        )

    # --- inference ---------------------------------------------------------------

    def numpyro_model(self, arrays=None, observed: bool = True):
        """The generated NumPyro model: one site per free parameter, one factor per observation.

        Pass ``model.arrays`` as ``arrays`` (the fitters do), so that they stay arguments
        of the compiled potential.
        """
        table = self._parameters
        table.check_inference()
        compiled = self._compile()
        arrays = compiled.arrays if arrays is None else arrays

        slots = table.values(
            {
                n: numpyro.sample(n, _shaped(table[n].prior, _row_shape(table[n])))
                for n in table.free
            }
        )
        for name in table.linked:
            numpyro.deterministic(name, slots[name])

        values = table.by_param(slots)
        for name, node in self._spectral_models.items():
            for key, value in node.derived(values).items():
                numpyro.deterministic(f"derived.{name}.{key}", value)

        for name, rate in compiled.run(arrays, slots).items():
            with numpyro.plate(f"observed_plate.{name}", rate.shape[-1]):
                numpyro.sample(
                    f"observed.{name}",
                    dist.Poisson(rate),
                    obs=arrays["data"][name] if observed else None,
                )

    # --- external samplers ------------------------------------------------------

    @property
    def parameter_names(self) -> list[str]:
        """The free parameters, sorted: the coordinates of ``array_to_dict``."""
        return sorted(self._parameters.free)

    def array_to_dict(self, theta) -> dict:
        """Split a flat vector of free parameters (ordered by ``parameter_names``)."""
        shapes = {name: _row_shape(self._parameters[name]) for name in self.parameter_names}
        splits = np.cumsum([math.prod(shape) for shape in shapes.values()])[:-1]
        return {
            name: part.reshape(shape)
            for (name, shape), part in zip(shapes.items(), jnp.split(theta, splits))
        }

    def dict_to_array(self, values: dict):
        """Pack free parameter values into a flat vector ordered by ``parameter_names``."""
        return jnp.concatenate([jnp.ravel(values[name]) for name in self.parameter_names])

    def log_likelihood(self, values: dict, arrays=None, *, per_obs: bool = False):
        """The Poisson log-likelihood at these values of every free parameter (NaN becomes
        -inf)."""
        arrays = self.arrays if arrays is None else arrays
        per_site = self._jit(self._log_likelihood)(self._free_values(values), arrays)
        return per_site if per_obs else sum(per_site.values())

    def _log_likelihood(self, values, arrays):
        sites = numpyro.infer.util.log_likelihood(self.numpyro_model, values, arrays, batch_ndims=0)
        sums = {k.removeprefix("observed."): v.sum() for k, v in sites.items()}
        return {k: jnp.where(jnp.isnan(s), -jnp.inf, s) for k, s in sums.items()}

    def log_posterior_prob(self, values: dict, arrays=None):
        """The log posterior density at these values of every free parameter.

        Out-of-support values and NaN give -inf, so that samplers can reject them.
        """
        arrays = self.arrays if arrays is None else arrays
        return self._jit(self._log_posterior_prob)(self._free_values(values), arrays)

    def _log_posterior_prob(self, values, arrays):
        with numpyro.validation_enabled():
            log_prob, _ = numpyro.infer.util.log_density(self.numpyro_model, (arrays,), {}, values)
        return jnp.where(jnp.isnan(log_prob), -jnp.inf, log_prob)

    def _free_values(self, values: dict) -> dict:
        """``values`` by canonical name, checked to give every free parameter."""
        values = self._parameters.normalise(values)
        missing = [name for name in self._parameters.free if name not in values]
        if missing:
            raise ValueError(f"No value for {missing}: give every free parameter.")
        return values

    def prior_samples(self, key=None, num_samples: int = 100) -> dict:
        """Draws of the free parameters and the deterministic sites from the prior."""
        key = jax.random.key(0) if key is None else key
        draws = numpyro.infer.Predictive(self.numpyro_model, num_samples=num_samples)(
            key, self.arrays, observed=False
        )
        return {k: v for k, v in draws.items() if not k.startswith("observed.")}

    # --- display -----------------------------------------------------------------

    def to_mermaid(self, file: str | None = None) -> str | None:
        """The graph in mermaid syntax, one arrow per pair of connected nodes.

        Spectral models are drawn with their components, and instruments with their
        effects. In a notebook, displaying the model draws this graph.

        Parameters:
            file: The file to write the mermaid code to.

        Returns:
            The mermaid code, or ``None`` when it is written to ``file``.
        """
        graph = self.graph
        # Nodes grouped by the observation they lead to, which untangles the layout.
        order = {}
        topological = list(nx.topological_sort(graph))
        for sink in (n for n in graph if not graph.out_degree(n)):
            upstream = nx.ancestors(graph, sink) | {sink}
            order.update(dict.fromkeys(n for n in topological if n in upstream))

        ids, exits, lines = {}, {}, ["flowchart LR"]
        for i, node in enumerate(order):
            ids[node] = node_id = f"n{i}"
            label = mermaid_label(self.name(node))
            if isinstance(node, SpectralModel):
                parts, exits[node] = spectral_model_mermaid(node, f"{node_id}_")
            elif isinstance(node, Instrument) and node.effects:
                parts = [
                    f"{node_id}_{j}({mermaid_label(part_label(name, effect))})"
                    for j, (name, effect) in enumerate(node.effects.items())
                ]
            else:
                shape = next((s for t, s in _SHAPES.items() if isinstance(node, t)), "[{}]")
                lines.append(f"    {node_id}{shape.format(label)}")
                continue
            lines += [f"    subgraph {node_id} [{label}]", *(f"        {p}" for p in parts)]
            lines.append("    end")
        lines += [
            f"    {exits.get(u, ids[u])} --> {ids[v]}" for u in order for v in graph.successors(u)
        ]

        code = "\n".join(lines)
        if file is None:
            return code
        Path(file).write_text(code + "\n")

    def _repr_mimebundle_(self, include=None, exclude=None):
        # Markdown renderers that know mermaid (JupyterLab 4.1+, nbconvert) draw the graph.
        return {"text/markdown": f"```mermaid\n{self.to_mermaid()}\n```", "text/plain": repr(self)}


def _row_shape(row: Param) -> tuple:
    """The shape of a free row: of its value, or of its prior when it has none."""
    return np.shape(row.value) if row.value is not None else tuple(row.prior.shape())


def _shaped(prior, shape: tuple):
    """``prior`` as the distribution of one site of ``shape``: expanded to the batch
    dimensions it lacks, all of them made event dimensions."""
    batch = shape[: len(shape) - len(prior.event_shape)]
    return prior.expand(batch).to_event(len(batch))


def _shapes(table: Parameters) -> dict[Param, tuple]:
    """The shape of the value of every node Param in ``table``, links included; a free row
    with no value has the shape of its prior.

    Computed on the host, from the current values, so that links need not be traceable.
    """
    missing = {n: np.zeros(_row_shape(table[n])) for n in table.free if table[n].value is None}
    values = table.values(missing)
    return {param: np.shape(value) for param, value in table.by_param(values).items()}


def fakeit(model: Model, values: dict, *, rng_key: int = 0, apply_stat: bool = True) -> dict:
    """Simulated counts of every observation, for one or many parameter sets.

    Values may carry leading batch axes (the same for all); missing parameters take
    their fixed or initial value, and a fixed one can only be given its own. Linked
    parameters and derived quantities, outputs among prior or posterior draws, are
    ignored. Each observation draws its own Poisson noise.

    Parameters:
        model: The forward model.
        values: Parameter values by name, each with the same leading batch shape.
        rng_key: Seed of the Poisson noise.
        apply_stat: Draw Poisson counts (integers) instead of returning expected counts.
    """
    table = model.parameters
    aliases, linked = table.aliases, set(table.linked)
    given = {
        k: v
        for k, v in values.items()
        if aliases.get(k) not in linked and (k in aliases or not k.startswith("derived."))
    }
    values = table.normalise(given)
    forward = model.forward
    if given:
        # The batch shape is read before the fixed rows are dropped, as they may be all
        # that carries it.
        name, value = next(iter(given.items()))
        shape = np.shape(value)
        for n in reversed(shape[: len(shape) - len(_row_shape(table[name]))]):
            forward = jax.vmap(forward, axis_size=n)
    expected = forward({k: jnp.asarray(v) for k, v in values.items()})
    if not apply_stat:
        return expected
    keys = jax.random.split(jax.random.key(rng_key), len(expected))
    return {
        obs: jax.random.poisson(key, rate)
        for key, (obs, rate) in zip(keys, sorted(expected.items()))
    }
