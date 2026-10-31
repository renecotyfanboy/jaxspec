"""The forward model: the graph from spectral models to the counts of observations, and
its Poisson likelihood."""

from __future__ import annotations

import copy
import difflib
import fnmatch
import math

from collections.abc import Mapping, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np
import numpyro
import numpyro.distributions as dist

from ..graph.draw import draw, to_mermaid
from ..graph.fuse import fuse
from ..graph.node import Node, Values
from ..graph.param import Param
from ..graph.walk import arrays, connect, evaluate, labels, parameter_nodes, plan, resolve
from ..model.abc import ModelComponent
from ..model.spectral import SpectralModel
from .observation import Observation


class Model:
    """A forward model: the graph from spectral models to the counts of observations.

    Each contribution is a path from a source to an observation: a spectral model gives
    one per additive component. The edges of a path are keyed by its label, ``<obs>/<model>``
    then the branch of the component, and a node computes each contribution going
    through it once per space, matrices for all at once.

    ```python
    model = Model()
    model.add(pn, src)                                    # src through pn's response
    model.add_background(pn, pn_bkg, bkg)                 # a background model, in both regions
    model.set_parameters({"src.powerlaw_1.alpha": dist.Uniform(0, 5)})
    ```
    """

    def __init__(self):
        self.graph = nx.MultiDiGraph()
        self._models: dict[str, SpectralModel] = {}  # the spectral models, by name
        self._fallback: dict[SpectralModel, SpectralModel] = {}  # unnamed -> named model_<n>
        self._alone: dict[ModelComponent, SpectralModel] = {}  # a component as a model
        self._reset()

    def _reset(self):
        self._evaluated = None
        self._arrays = None
        self._compiled = {}

    # --- building -----------------------------------------------------------------

    def add_path(self, *nodes, label: str | None = None) -> Model:
        """Add the paths through ``nodes``, from a source to an output, as written.

        A spectral model (or a component) at the start gives one path per additive
        component, labelled ``<label>/<branch>``. ``None`` nodes are skipped. Nothing is
        added when the paths are refused.
        """
        nodes = [node for node in nodes if node is not None]
        if len(nodes) < 2:
            raise ValueError("A path goes from a source to an output.")
        first, *rest = nodes
        for node in rest:
            if not isinstance(node, Node):
                raise TypeError(
                    f"{type(node).__name__} is not a node of the graph: a component goes in a "
                    "spectral model, an instrument effect in the instrument of an observation."
                )
        if isinstance(first, ModelComponent):  # one model of it, however often it is added
            first = self._alone.setdefault(first, SpectralModel.from_component(first))
        if isinstance(first, SpectralModel):
            first = self._named(first)
        label = label or f"{rest[-1].name}/{first.name}"
        if isinstance(first, SpectralModel):
            paths = {f"{label}/{b}": [*path, *rest] for b, path in first.paths.items()}
        else:
            paths = {label: [first, *rest]}

        known = set(labels(self.graph))
        for name in paths:
            if name in known:
                raise ValueError(f"The path {name!r} is already in the model.")
        trial = self.graph.copy()
        trial.graph["parameters"] = dict(self.graph.graph.get("parameters", {}))
        for name, path in paths.items():
            connect(trial, path, name)
        if not nx.is_directed_acyclic_graph(trial):
            raise ValueError(f"The path {label!r} would make a cycle.")
        self.graph = trial
        if isinstance(first, SpectralModel):
            self._models[first.name] = first
        self._reset()
        return self

    def add(
        self,
        observation: Observation,
        source,
        *nodes,
        instrument: Sequence[Node] | None = None,
        label: str | None = None,
    ) -> Model:
        """Add the paths of ``source`` (a spectral model or a component) into
        ``observation``: through its instrument, then ``nodes``, then its exposure and its
        grouping.

        The instrument is a tuple of nodes, the response of the observation by default:
        its effects then its response, e.g. ``(shift, tilt, *obs.response)``
        (see `jaxspec.forward.instrument`).
        """
        instrument = observation.response if instrument is None else instrument
        if instrument is None:
            raise ValueError(f"{observation.name} has no response: give its instrument=...")
        tail = (observation.exposure, observation.grouping, observation)
        return self.add_path(source, *instrument, *nodes, *tail, label=label)

    def add_background(self, observation: Observation, background: Observation, source=None):
        """Add the background of ``observation``, measured in ``background``, as given:

        - nothing: the measured counts, as a fixed expectation;
        - a distribution: one free value per group, the expected counts of ``background``,
          with this prior. They face its counts, and enter ``observation`` scaled to its
          region;
        - a spectral model (or a component): its paths through the response of
          ``background`` into it, and through that of ``observation``, scaled by the
          ratio of their BACKSCAL, into it.

        For counts, ``background`` must be grouped like ``observation``
        (``Observation.from_file(..., grouping=observation.grouping)``); they enter it
        through `Observation.counts_scale`, from a `Values` source named
        ``<background>_counts``. Nothing is added when the paths are refused.
        """
        trial = self.copy()  # every path or none
        if source is None or isinstance(source, dist.Distribution):
            scale = observation.counts_scale(background)
            measured = np.asarray(background.grouped_counts, dtype=np.float64)
            values = measured if source is None else Param(measured + 1.0, prior=source)
            counts = Values(f"{background.name}_counts", values, observation.groups)
            if source is not None:
                trial.add_path(counts, background)
            trial.add_path(counts, scale, observation)
        elif isinstance(source, SpectralModel | ModelComponent):
            trial.add(background, source)
            trial.add(observation, source, observation.background_scale(background))
        else:
            raise TypeError(
                "A background is given by nothing (the measured counts), a distribution "
                f"(free counts) or a spectral model, not {type(source).__name__}."
            )
        vars(self).update(vars(trial))
        return self

    def _named(self, model: SpectralModel) -> SpectralModel:
        """The model under its own name, or ``model_<n>``; one model per name."""
        if model.name is None:
            if model not in self._fallback:
                self._fallback[model] = model.named(f"model_{len(self._fallback) + 1}")
            model = self._fallback[model]
        known = self._models.get(model.name)
        if known is not None and known is not model:
            raise ValueError(f"Two different models are named {model.name!r}.")
        return model

    def copy(self) -> Model:
        """A model of the same graph, to which paths can be added apart. Its nodes and its
        parameters are the same objects: setting a parameter sets it in both."""
        twin = copy.copy(self)
        twin.graph = self.graph.copy()
        twin.graph.graph["parameters"] = dict(self.graph.graph.get("parameters", {}))
        twin._models, twin._fallback = dict(self._models), dict(self._fallback)
        twin._alone = dict(self._alone)
        twin._reset()
        return twin

    # --- what is in it --------------------------------------------------------------

    @property
    def parameters(self) -> dict[str, Param]:
        """The parameters, by name: ``<model>.<component>.<parameter>`` for a component,
        ``<node>.<argument>`` for another node."""
        return {name: node.param for name, node in parameter_nodes(self.graph).items()}

    def set_parameters(self, values: Mapping[str, Any]) -> Model:
        """Free (a distribution) or fix (a number, an array) parameters, by name or by
        pattern (``"*.norm"``), in place."""
        parameters = self.parameters
        for key, value in values.items():
            names = fnmatch.filter(parameters, key) if any(c in key for c in "*?[") else [key]
            if not names or names[0] not in parameters:
                raise KeyError(_unknown(key, parameters))
            for name in names:
                parameters[name].set(value)
        return self

    @property
    def observations(self) -> dict[str, Observation]:
        """The observations, by name: the factors of the likelihood."""
        return {node.name: node for node in self.graph if isinstance(node, Observation)}

    @property
    def spectral_models(self) -> dict[str, SpectralModel]:
        """The spectral models, by name."""
        return dict(self._models)

    def plan(self) -> str:
        """The grid each source is evaluated on, and the reprojections on the way."""
        return plan(self.graph)

    def draw(self, parameters: bool = True):
        """Draw the graph with graphviz (its ``dot`` program must be installed)."""
        return draw(self.graph, parameters)

    def to_mermaid(self, parameters: bool = True) -> str:
        """The graph as a mermaid flowchart."""
        return to_mermaid(self.graph, parameters)

    def _repr_mimebundle_(self, include=None, exclude=None):
        # Markdown renderers that know mermaid (JupyterLab 4.1+, nbconvert) draw the graph.
        mermaid = f"```mermaid\n{self.to_mermaid(parameters=False)}\n```"
        return {"text/markdown": mermaid, "text/plain": repr(self)}

    # --- evaluation -------------------------------------------------------------------

    @property
    def evaluated(self) -> nx.MultiDiGraph:
        """The graph walked by `forward`: resolved, its fixed linear nodes fused."""
        if self._evaluated is None:
            self._evaluated = fuse(resolve(self.graph))
        return self._evaluated

    @property
    def arrays(self) -> dict:
        """The arrays of an evaluation: those of the nodes, and the observed counts.

        Pass them as an argument of anything compiled around `forward`: an array closed
        over is embedded in the compiled program instead.
        """
        if self._arrays is None:
            with jax.ensure_compile_time_eval():
                data = {n: jnp.asarray(obs.grouped_counts) for n, obs in self.observations.items()}
            self._arrays = {"nodes": arrays(self.evaluated), "data": data}
        return self._arrays

    def forward(
        self,
        values: Mapping[str, Any] | None = None,
        arrays: Mapping[str, Any] | None = None,
        *,
        components: bool = False,
    ):
        """Expected counts per observation, ``{name: counts per group}``.

        Parameters:
            values: Parameter values by name; the others take the value of their Param.
            arrays: ``model.arrays``, as a compiled function receives them.
            components: ``{name: {label: counts}}`` instead, one entry per contribution.
        """
        arrays = self.arrays if arrays is None else arrays
        counts = evaluate(self.evaluated, self._values(values), arrays["nodes"], components)
        if components:
            return counts
        # A Poisson rate must be positive.
        return {name: jnp.maximum(rate, 1e-6) for name, rate in counts.items()}

    def _values(self, values: Mapping[str, Any] | None) -> dict[str, Any]:
        """The value of every parameter: given, or that of its Param."""
        parameters = self.parameters
        values = {} if values is None else values
        for name in values:
            if name not in parameters:
                raise KeyError(_unknown(name, parameters))
        return {name: values.get(name, param.value) for name, param in parameters.items()}

    # --- inference --------------------------------------------------------------------

    def numpyro_model(self, arrays=None, observed: bool = True):
        """The NumPyro model: one site per free parameter, one factor per observation.

        Pass ``model.arrays`` as ``arrays`` (the fitters do), so that they stay arguments
        of the compiled potential.
        """
        parameters = self.parameters
        unset = [n for n, p in parameters.items() if p.prior is None and not p.fixed]
        if unset:
            raise ValueError(
                f"Neither prior nor fixed value for {unset}: set them before inference, "
                "e.g. with model.set_parameters."
            )
        arrays = self.arrays if arrays is None else arrays
        values = {
            name: p.value if p.prior is None else numpyro.sample(name, _shaped(p.prior, p.shape))
            for name, p in parameters.items()
        }
        by_param = {parameters[name]: value for name, value in values.items()}
        for name, model in self._models.items():
            for key, value in model.derived(by_param).items():
                numpyro.deterministic(f"derived.{name}.{key}", value)

        for name, rate in self.forward(values, arrays).items():
            with numpyro.plate(f"observed_plate.{name}", rate.shape[-1]):
                numpyro.sample(
                    f"observed.{name}",
                    dist.Poisson(rate),
                    obs=arrays["data"][name] if observed else None,
                )

    @property
    def parameter_names(self) -> list[str]:
        """The free parameters, sorted: the coordinates of `array_to_dict`."""
        return sorted(name for name, p in self.parameters.items() if p.prior is not None)

    def array_to_dict(self, theta) -> dict:
        """Split a flat vector of free parameters (ordered by `parameter_names`)."""
        parameters = self.parameters
        shapes = {name: parameters[name].shape for name in self.parameter_names}
        splits = np.cumsum([math.prod(shape) for shape in shapes.values()])[:-1]
        return {
            name: part.reshape(shape)
            for (name, shape), part in zip(shapes.items(), jnp.split(theta, splits))
        }

    def dict_to_array(self, values: dict):
        """Pack free parameter values into a flat vector ordered by `parameter_names`."""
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
        """``values``, checked to give every free parameter and nothing unknown."""
        parameters = self.parameters
        for name in values:
            if name not in parameters:
                raise KeyError(_unknown(name, parameters))
        missing = [name for name in self.parameter_names if name not in values]
        if missing:
            raise ValueError(f"No value for {missing}: give every free parameter.")
        return {name: values[name] for name in self.parameter_names}

    def _jit(self, fn, key=None):
        """``fn`` compiled, kept under its name and ``key`` until the graph changes or a
        parameter is set: its priors and fixed values are part of the compiled code. A new
        function each time, so that jax traces it again rather than reuse what it traced of
        ``fn``."""
        key = (fn.__name__, key, Param.edits)
        if key not in self._compiled:
            self._compiled[key] = jax.jit(lambda *args: fn(*args))
        return self._compiled[key]

    def prior_samples(self, key=None, num_samples: int = 100) -> dict:
        """Draws of the free parameters and the deterministic sites from the prior."""
        key = jax.random.key(0) if key is None else key
        draws = numpyro.infer.Predictive(self.numpyro_model, num_samples=num_samples)(
            key, self.arrays, observed=False
        )
        return {k: v for k, v in draws.items() if not k.startswith("observed.")}

    def __getstate__(self):
        state = dict(self.__dict__)
        state.update(_evaluated=None, _arrays=None, _compiled={})
        return state


def _unknown(name: str, known) -> str:
    close = difflib.get_close_matches(name, list(known), n=1)
    return f"The model has no parameter {name!r}." + (
        f" Did you mean {close[0]!r}?" if close else ""
    )


def _shaped(prior, shape: tuple):
    """``prior`` as the distribution of one site of ``shape``: expanded to the batch
    dimensions it lacks, all of them made event dimensions."""
    batch = shape[: len(shape) - len(prior.event_shape)]
    return prior.expand(batch).to_event(len(batch))


def fakeit(model: Model, values: dict, *, rng_key: int = 0, apply_stat: bool = True) -> dict:
    """Simulated counts of every observation, for one or many parameter sets.

    Values may carry leading batch axes, the same for all; missing parameters take their
    value. Derived quantities, among prior or posterior draws, are ignored. Each
    observation draws its own Poisson noise.

    Parameters:
        model: The forward model.
        values: Parameter values by name, each with the same leading batch shape.
        rng_key: Seed of the Poisson noise.
        apply_stat: Draw Poisson counts (integers) instead of returning expected counts.
    """
    parameters = model.parameters
    given = {k: v for k, v in values.items() if not k.startswith("derived.")}
    for name in given:
        if name not in parameters:
            raise KeyError(_unknown(name, parameters))
    forward = model.forward
    if given:
        name, value = next(iter(given.items()))
        shape = np.shape(value)
        for n in reversed(shape[: len(shape) - len(parameters[name].shape)]):
            forward = jax.vmap(forward, axis_size=n)
    expected = forward({k: jnp.asarray(v) for k, v in given.items()})
    if not apply_stat:
        return expected
    keys = jax.random.split(jax.random.key(rng_key), len(expected))
    return {
        obs: jax.random.poisson(key, rate)
        for key, (obs, rate) in zip(keys, sorted(expected.items()))
    }
