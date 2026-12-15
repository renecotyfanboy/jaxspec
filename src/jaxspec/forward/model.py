"""The forward model, which is the graph that links spectral models to the counts of
observations. It also defines the likelihood, with one factor per observation."""

from __future__ import annotations

import contextlib
import copy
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

from ..graph.draw import to_mermaid
from ..graph.fuse import fuse
from ..graph.node import Node, ParamNode, Values
from ..graph.param import Param, check_known
from ..graph.walk import arrays, connect, evaluate, parameter_nodes, plan
from ..model.abc import ModelComponent
from ..model.spectral import SpectralModel, _as_model
from .lot import Lot
from .observation import Observation


class Model:
    """A forward model, which is the graph that links spectral models to the counts of
    observations.

    Each contribution to an observation is a path of this graph, from a source to the
    observation. A spectral model gives one path for each of its
    [`paths`][jaxspec.model.spectral.SpectralModel.paths]. The edges of a path are keyed by
    the label of the path, which is ``<obs>/<model>`` followed by the branch of the
    component. A node computes the contributions that go through it once per space, and a
    matrix multiplies all of them at once.

    ```python
    model = Model()
    model.add(pn, src)                                    # src goes through the response of pn
    model.add_background(pn, pn_bkg, bkg)                 # a background model, in both regions
    model.set_parameters({"src.powerlaw_1.alpha": dist.Uniform(0, 5)})
    ```
    """

    def __init__(self):
        self.graph = nx.MultiDiGraph()
        self._models: dict[str, SpectralModel] = {}  # the spectral models, by name
        # A component or an unnamed model -> its model named model_<n>
        self._named_as: dict[ModelComponent | SpectralModel, SpectralModel] = {}
        self._reset()

    def _reset(self):
        self._evaluated = None
        self._arrays = None
        self._compiled = {}

    # --- building -----------------------------------------------------------------

    def add_path(self, *nodes, label: str | None = None) -> Model:
        """Add the paths that go through ``nodes``, exactly as they are written.

        The first node is a source and the last node is an output. When the source is a
        spectral model (or a component), each of its
        [`paths`][jaxspec.model.spectral.SpectralModel.paths] continues through the nodes
        that follow the source. These paths are labelled ``<label>/<branch>``, and the
        default label is ``<output>/<model>``. A node that is ``None`` is skipped, such as
        the absent ARF of a `Response` unpacked into a path. If the paths are refused,
        nothing is added to the model.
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
        trial = self.copy()  # If the method fails, it doesn't modify the base model
        if isinstance(first, ModelComponent | SpectralModel):
            first = trial._named(first)
        label = label or f"{rest[-1].name}/{first.name}"
        if isinstance(first, SpectralModel):
            new = {f"{label}/{b}": [*path, *rest] for b, path in first.paths.items()}
        else:
            # Custom source node or Values for added background
            new = {label: [first, *rest]}

        known = {k for u, _, k in trial.graph.edges(keys=True) if not isinstance(u, ParamNode)}
        for name, path in new.items():
            if name in known:
                raise ValueError(f"The path {name!r} is already in the model.")
            connect(trial.graph, path, name)
        if not nx.is_directed_acyclic_graph(trial.graph):
            raise ValueError(f"The path {label!r} would make a cycle.")
        if isinstance(first, SpectralModel):
            trial._models[first.name] = first
        trial._reset()  # its graph changed
        vars(self).update(vars(trial))
        return self

    def add(
        self,
        observation: Observation | Lot,
        source,
        *nodes,
        instrument: Sequence[Node] | None = None,
        label: str | None = None,
    ) -> Model:
        """Add the paths that go from ``source`` (a spectral model or a component) to
        ``observation``, which can also be a lot.

        These paths go through the instrument of the observation, then through ``nodes``,
        and finally through the exposure and the grouping of the observation. The instrument
        is a tuple of nodes. By default, it is the response of the observation. To add
        instrument effects, give the effects followed by the response, e.g.
        ``(shift, tilt, *obs.response)`` (see `jaxspec.forward.instrument`). The paths are
        labelled ``<label>/<branch>``, and the default label is ``<observation>/<model>``.
        When a source reaches an observation twice, through two matrices of its response,
        the second path needs its own label.
        """
        instrument = observation.response if instrument is None else instrument
        if instrument is None:
            raise ValueError(f"{observation.name} has no response: give its instrument=...")
        tail = (observation.exposure, observation.grouping, observation)
        return self.add_path(source, *instrument, *nodes, *tail, label=label)

    def add_background(
        self, observation: Observation | Lot, background: Observation | Lot, source=None
    ):
        """Add the background of ``observation``, which is measured in ``background``.

        The background is added in one of three ways, depending on ``source``:

        - If ``source`` is not given, the measured counts of ``background`` are added as a
          fixed expectation.
        - If ``source`` is a distribution, the expected counts of ``background`` are free,
          with one value per group and this distribution as their prior. These expected
          counts are compared to the counts of ``background``. They are also added to
          ``observation``, scaled to its region.
        - If ``source`` is a spectral model (or a component), its paths are added twice.
          They go through the response of ``background`` into ``background``, and through
          the response of ``observation`` into ``observation``, scaled by the ratio of their
          BACKSCAL.

        In the first two cases, ``background`` must be grouped like ``observation``
        (``Observation.from_file(..., grouping=observation.grouping)``). The counts come
        from a `Values` source named ``<background>_counts``, and they are scaled into
        ``observation`` by `Observation.counts_scale`. If the paths are refused, nothing is
        added to the model.

        The background of a lot is either a lot built along it, with one background per
        observation, or a single observation used for all of them (`Lot.counts_scale`). Free
        counts take the shape of ``background``:

        ```python
        bkg = model.lot(backgrounds, name="pulses_bkg", along=lot)
        model.add_background(lot, bkg, Powerlaw(alpha=dist.Uniform(0, 3), norm=lot.each(prior)))
        ```
        """
        trial = self.copy()  # every path or none
        measured = np.asarray(background.grouped_counts, dtype=np.float64)

        def counts(values):
            return Values(f"{background.name}_counts", values, observation.groups)

        if source is None:
            trial.add_path(counts(measured), observation.counts_scale(background), observation)
        elif isinstance(source, dist.Distribution):
            scale = observation.counts_scale(background)
            # One per group of the background, and per observation of a lot of them. Starts
            # at the measured counts, + 1 to stay positive where none were counted (the
            # support of the usual priors on counts).
            free = counts(Param(measured + 1.0, prior=source, dims=background.dims))
            trial.add_path(free, background)
            trial.add_path(free, scale, observation)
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

    def lot(self, observations, *, name: str, along: Lot | None = None) -> Lot:
        """Build a [`Lot`][jaxspec.forward.lot.Lot] from ``observations``. You can then
        add the lot to the model like an observation, with `add`. Building the lot does not
        change the model.

        ```python
        lot = model.lot(pulses, name="pulses")
        f = lot.each(dist.Uniform(0, 1))                  # one value per observation
        model.add(lot, absorption * Tbpcf(nh=column, f=f) * Powerlaw(alpha=index, norm=norm))
        bkg = model.lot(backgrounds, name="pulses_bkg", along=lot)  # one background per pulse
        model.add_background(lot, bkg)
        ```
        """
        return Lot(observations, name=name, along=along)

    def _named(self, source: ModelComponent | SpectralModel) -> SpectralModel:
        """Return the spectral model of ``source``. A named model keeps its name, and a
        component or an unnamed model is named ``model_<n>``. Two different models cannot
        have the same name."""
        model = source
        if isinstance(source, ModelComponent) or source.name is None:
            if source not in self._named_as:
                name = f"model_{len(self._named_as) + 1}"
                self._named_as[source] = _as_model(source).named(name)
            model = self._named_as[source]
        known = self._models.get(model.name)
        if known is not None and known is not model:
            raise ValueError(f"Two different models are named {model.name!r}.")
        return model

    def copy(self) -> Model:
        """Return a model with a copy of the graph, so that paths can be added to it without
        changing this model. The nodes and the parameters are the same objects in both
        models: setting a parameter in one model also sets it in the other."""
        twin = copy.copy(self)
        twin.graph = self.graph.copy()
        twin.graph.graph["parameters"] = dict(self.graph.graph.get("parameters", {}))
        twin._models, twin._named_as = dict(self._models), dict(self._named_as)
        # The same graph: what its evaluation is made of depends on no parameter, and is
        # shared. Its compiled functions close over the model they were compiled for.
        twin._evaluated, twin._arrays, twin._compiled = self._evaluated, self._arrays, {}
        return twin

    # --- what is in it --------------------------------------------------------------

    @property
    def parameters(self) -> dict[str, Param]:
        """The parameters of the model, by name. The name is
        ``<model>.<component>.<parameter>`` for the parameter of a component, and
        ``<node>.<argument>`` for the parameter of another node."""
        return {name: node.param for name, node in parameter_nodes(self.graph).items()}

    def set_parameters(self, values: Mapping[str, Any]) -> Model:
        """Set parameters in place, by name or by pattern (``"*.norm"``). A distribution makes
        a parameter free, with this distribution as its prior. A number or an array fixes
        the parameter."""
        parameters, named = self.parameters, {}
        for key in values:  # every name before anything is set
            names = fnmatch.filter(parameters, key) if any(c in key for c in "*?[") else [key]
            check_known(names or [key], parameters, "The model")
            named[key] = names
        for key, names in named.items():
            for name in names:
                parameters[name].set(values[key])
        return self

    @property
    def observations(self) -> dict[str, Observation | Lot]:
        """The outputs of the model (observations or lots), by name. Each output is one factor
        of the likelihood."""
        return {node.name: node for node in self.graph if isinstance(node, Observation | Lot)}

    def _place(self, target: Observation | Lot) -> tuple[str, tuple[int, ...]]:
        """Locate ``target`` among the outputs, as ``(output, index)``. For an observation of
        a lot, the index is its position in the shape of the lot. Otherwise, the index is
        ``()``."""
        for name, output in self.observations.items():
            if output is target:
                return name, ()
            for flat, obs in enumerate(output.elements):  # an observation is its own
                if obs is target:
                    return name, tuple(int(i) for i in np.unravel_index(flat, output.shape))
        raise KeyError(f"{getattr(target, 'name', target)!r} is not in the model.")

    @property
    def spectral_models(self) -> dict[str, SpectralModel]:
        """The spectral models, by name."""
        return dict(self._models)

    def plan(self) -> str:
        """Describe the grid on which each source is evaluated, and the reprojections along
        its paths."""
        return plan(self.graph)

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
        """The graph that `forward` walks. It is resolved, and its fixed linear nodes are fused."""
        if self._evaluated is None:
            self._evaluated = fuse(self.graph)
        return self._evaluated

    @property
    def arrays(self) -> dict:
        """The arrays used by an evaluation: the arrays of the nodes, the observed counts, and
        the errors of the observations that have errors (those with a Gaussian likelihood).

        Pass these arrays as an argument to any function that you compile around `forward`.
        Otherwise, the function closes over them and they are embedded in the compiled
        program.
        """
        if self._arrays is None:
            outputs = self.observations
            with jax.ensure_compile_time_eval():
                data = {n: jnp.asarray(obs.grouped_counts) for n, obs in outputs.items()}
                errors = {
                    n: jnp.asarray(e)
                    for n, obs in outputs.items()
                    if (e := obs.grouped_errors) is not None
                }
            self._arrays = {"nodes": arrays(self.evaluated), "data": data, "errors": errors}
        return self._arrays

    def forward(
        self,
        values: Mapping[str, Any] | None = None,
        arrays: Mapping[str, Any] | None = None,
        *,
        components: bool = False,
    ):
        """Compute the expected counts of each observation, as ``{name: counts per group}``.

        Parameters:
            values: Parameter values by name. A parameter that is not given takes the value
                of its `Param`.
            arrays: The arrays of the model (``model.arrays``), which a compiled function
                receives as an argument.
            components: Return ``{name: {label: counts}}`` instead, with one entry per
                contribution.
        """
        arrays = self.arrays if arrays is None else arrays
        check_known(values or {}, self.parameters, "The model")
        counts = evaluate(self.evaluated, values, arrays["nodes"], components)
        if components:
            return counts
        # NumPyro's Poisson takes a rate of 0, but its gradient there is NaN (xlogy: 0/0).
        return {name: jnp.maximum(rate, 1e-6) for name, rate in counts.items()}

    # --- inference --------------------------------------------------------------------

    def numpyro_model(self, arrays=None, observed: bool = True):
        """The NumPyro model. It has one site per free parameter and one factor per
        observation, which is the distribution given by its `Observation.likelihood`.

        Pass ``model.arrays`` as ``arrays``, as the fitters do, so that these arrays stay
        arguments of the compiled potential.
        """
        parameters = self.parameters
        unset = [n for n, p in parameters.items() if p.prior is None and not p.fixed]
        if unset:
            raise ValueError(
                f"Neither prior nor fixed value for {unset}: set them before inference, "
                "e.g. with model.set_parameters."
            )
        arrays = self.arrays if arrays is None else arrays
        values = {}
        for name, p in parameters.items():
            if p.prior is None:
                values[name] = p.value
                continue
            # A parameter of a lot: one value per element, in a plate per axis of the lot.
            lead = len(p.dims)
            with _plates(p.dims, p.shape[:lead]):
                values[name] = numpyro.sample(name, _shaped(p.prior, p.shape[lead:]))
        by_param = {parameters[name]: value for name, value in values.items()}
        for name, model in self._models.items():
            for key, value in model.derived(by_param).items():
                numpyro.deterministic(f"derived.{name}.{key}", value)

        outputs = self.observations
        for name, expected in self.forward(values, arrays).items():
            output = outputs[name]
            with _plates((*output.dims, f"observed_plate.{name}"), expected.shape):
                numpyro.sample(
                    f"observed.{name}",
                    output.likelihood(expected, arrays["errors"].get(name)),
                    obs=arrays["data"][name] if observed else None,
                )

    @property
    def parameter_names(self) -> list[str]:
        """The names of the free parameters, in the order `array_to_dict` reads them."""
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
        """Compute the log-likelihood for ``values``, which must give every free parameter. A
        NaN becomes -inf."""
        arrays = self.arrays if arrays is None else arrays
        per_site = self._jit(self._log_likelihood)(self._free_values(values), arrays)
        return per_site if per_obs else sum(per_site.values())

    def _log_likelihood(self, values, arrays):
        sites = numpyro.infer.util.log_likelihood(self.numpyro_model, values, arrays, batch_ndims=0)
        sums = {k.removeprefix("observed."): v.sum() for k, v in sites.items()}
        return {k: jnp.where(jnp.isnan(s), -jnp.inf, s) for k, s in sums.items()}

    def log_posterior_prob(self, values: dict, arrays=None):
        """Compute the log posterior density for ``values``, which must give every free
        parameter.

        Values outside the support of a prior and NaN give -inf, so that samplers can reject
        them.
        """
        arrays = self.arrays if arrays is None else arrays
        return self._jit(self._log_posterior_prob)(self._free_values(values), arrays)

    def _log_posterior_prob(self, values, arrays):
        with numpyro.validation_enabled():
            log_prob, _ = numpyro.infer.util.log_density(self.numpyro_model, (arrays,), {}, values)
        return jnp.where(jnp.isnan(log_prob), -jnp.inf, log_prob)

    def _free_values(self, values: dict) -> dict:
        """Check that ``values`` gives every free parameter and no unknown name, and return
        the values of the free parameters."""
        check_known(values, self.parameters, "The model")
        missing = [name for name in self.parameter_names if name not in values]
        if missing:
            raise ValueError(f"No value for {missing}: give every free parameter.")
        return {name: values[name] for name in self.parameter_names}

    def _jit(self, fn, key=None):
        """Compile ``fn`` and keep the compiled function under its name and ``key``.

        The compiled function is reused until the graph changes or a parameter is set,
        because the priors and the fixed values are part of the compiled code. Each
        compilation wraps ``fn`` in a new function, so that jax traces it again instead of
        reusing its previous trace of ``fn``. There is one entry per name and ``key``, which
        is replaced when a parameter was set since its compilation.
        """
        edits, compiled = self._compiled.get((fn.__name__, key), (None, None))
        if edits != Param.edits:
            compiled = jax.jit(lambda *args: fn(*args))
            self._compiled[fn.__name__, key] = Param.edits, compiled
        return compiled

    def prior_samples(self, key=None, num_samples: int = 100) -> dict:
        """Draw the free parameters and the deterministic sites from the prior."""
        key = jax.random.key(0) if key is None else key
        draws = numpyro.infer.Predictive(self.numpyro_model, num_samples=num_samples)(
            key, self.arrays, observed=False
        )
        return {k: v for k, v in draws.items() if not k.startswith("observed.")}

    def __getstate__(self):
        state = dict(self.__dict__)
        state.update(_evaluated=None, _arrays=None, _compiled={})
        return state


@contextlib.contextmanager
def _plates(names: Sequence[str], sizes: Sequence[int]):
    """Open one NumPyro plate per name, over the last ``len(names)`` batch dimensions."""
    with contextlib.ExitStack() as stack:
        for axis, (name, size) in enumerate(zip(names, sizes)):
            stack.enter_context(numpyro.plate(name, size, dim=axis - len(names)))
        yield


def _shaped(prior, shape: tuple):
    """Return ``prior`` as the distribution of one site of ``shape``. The prior is expanded
    to the batch dimensions that it lacks, and all its batch dimensions are then made
    event dimensions."""
    batch = shape[: len(shape) - len(prior.event_shape)]
    return prior.expand(batch).to_event(len(batch))


def fakeit(model: Model, values: dict, *, rng_key: int = 0, apply_stat: bool = True) -> dict:
    """Simulate the counts of every observation, for one or many sets of parameters.

    The values may carry leading batch axes, which must be the same for every parameter.
    A parameter that is not given keeps its value. The derived quantities that come with
    prior or posterior draws are ignored. The noise of each observation is drawn from
    its own likelihood: the counts are either Poisson counts (integers), or Gaussian
    counts with the errors of the observation.

    Parameters:
        model: The forward model.
        values: Parameter values by name, each with the same leading batch shape.
        rng_key: Seed of the noise.
        apply_stat: Draw noisy counts instead of returning expected counts.
    """
    parameters = model.parameters
    given = {k: v for k, v in values.items() if not k.startswith("derived.")}
    check_known(given, parameters, "The model")  # before the batch shape is read from a parameter
    forward = model.forward
    if given:
        name, value = next(iter(given.items()))
        shape = np.shape(value)
        for n in reversed(shape[: len(shape) - len(parameters[name].shape)]):
            forward = jax.vmap(forward, axis_size=n)
    expected = forward({k: jnp.asarray(v) for k, v in given.items()})
    if not apply_stat:
        return expected
    outputs = model.observations
    keys = jax.random.split(jax.random.key(rng_key), len(expected))
    return {
        obs: outputs[obs].likelihood(rate, outputs[obs].grouped_errors).sample(key)
        for key, (obs, rate) in zip(keys, sorted(expected.items()))
    }
