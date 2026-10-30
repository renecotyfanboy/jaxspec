"""Compilation of a forward graph into contributions, and their evaluation.

A contribution to an observation is a source (a spectral model integrated on a grid, or
counts) followed by the linear nodes of its path (area, redistribution, exposure, fixed
scales, the AREASCAL of the observation for a spectral model, grouping). Runs of fixed
linear nodes are multiplied once, on the host, into one operator: evaluating a
contribution is one matrix product (a run of diagonal maps, such as an area alone, stays
a vector). Free scalar scales, and the scales placed before the grid, which must be
scalars (one element), multiply the result. A free array scale multiplies its own axis
in place: it splits the contribution into two operators,
``after @ (factor * (before @ x))``. The flux reaches the last grid of the contribution
before any of these applies, so array scales, fixed or free, and ARFs go after that
grid: between two grids, only scalars, which commute with the resampling, are accepted.

An instrument unfolds into its grid, its area and its redistribution, and its effects
apply in place between them (a ``Step``, which splits the operators like a free array
scale). The effects on the energies the model is evaluated at shift the bins of the
first grid instead. The contributions reaching an effect on the rate through the same
instrument, for the same observation, are summed there and continue as one. The arrays
(component and effect tables, operators, observed counts) are gathered apart, so that a
compiled evaluation receives them as arguments rather than as constants.

The graph tells which work contributions share. Spectral models of the same structure
(component classes and settings, tables, the way they combine) are evaluated in one
vectorised call, the parameters they share entering once. A flux reaching its
observation through fixed linear nodes only leaves its fixed scalars (the exposure) aside:
contributions through the same nodes, into observations grouped alike, then share one
operator, and their fluxes are stacked and folded in a single product.
"""

from __future__ import annotations

import hashlib
import itertools
import math

from dataclasses import dataclass, field, fields
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse

from jax.experimental.sparse import BCOO

from ..model._energy_bins import EnergyBins
from ..model.abc import SpectralModel
from ..model.background import Counts
from ..model.instrument import InstrumentEffect, Scale, redefines
from ..model.node import MODEL, Param
from .grid import EnergyGrid
from .observation import Observation
from .response import ARF, Instrument


@dataclass(frozen=True)
class Step:
    """The effects of an instrument redefining ``method``, applied in place."""

    method: str
    instrument: Instrument
    effects: tuple[InstrumentEffect, ...]


@dataclass(eq=False)
class Contribution:
    """One contribution to an observation (see the module docstring)."""

    observation: str
    label: str
    model: SpectralModel | None = None
    counts: Param | None = None
    #: The effects that shift the energies the model is evaluated at.
    shifts: tuple[InstrumentEffect, ...] = ()
    grids: tuple[EnergyGrid, ...] = ()
    #: The fixed linear nodes, and the Params of the free array scales and the Steps
    #: between them.
    linear: list = field(default_factory=list)
    prefactors: list = field(default_factory=list)
    #: The number of prefactors placed before the step on the rate, when there is one.
    before_rate: int | None = None
    #: The observation the contribution was heading to at that step, which sums the
    #: contributions heading to one observation (a background's, before it enters another).
    rate_at: str | None = None
    space: Any = None

    @property
    def flux_key(self) -> tuple:
        return (self.model, *self.shifts, *self.grids)


@dataclass(eq=False)
class AreaScaling:
    """The AREASCAL of an observation, a factor on its effective area per channel. It
    scales what the sources of the observation give, not the backgrounds entering it,
    whose ratio carries it."""

    areascal: np.ndarray

    def output_space(self, space):
        return space

    def matrix(self):
        return scipy.sparse.diags_array(self.areascal)


def paths_into(graph, node) -> list[tuple[str, list]]:
    """The labelled paths ending at ``node``, each as ``(label, [source, ..., node])``."""
    paths = []
    for _, _, label in graph.in_edges(node, keys=True):
        path = [node]
        while True:
            previous = [u for u, _, k in graph.in_edges(path[-1], keys=True) if k == label]
            if not previous:
                break
            path.append(previous[0])
        paths.append((label, path[::-1]))
    return sorted(paths, key=lambda item: item[0])


def compile_contributions(
    graph, names: dict, fixed: dict[Param, Any], shapes: dict
) -> list[Contribution]:
    """Every contribution of the graph, observation by observation.

    ``shapes`` gives the shape of the value of every Param, as the parameter table sets it.
    """
    # One per observation, so that the contributions into it can share their operators.
    areas = {
        obs: AreaScaling(obs.areascal)
        for obs in graph
        if isinstance(obs, Observation) and np.any(obs.areascal != 1)
    }

    def contributions_into(obs) -> list[Contribution]:
        contributions = []
        for label, (source, *middle, _) in paths_into(graph, obs):
            if isinstance(source, Observation):  # a background: extend its contributions
                if not graph.in_degree(source):
                    raise ValueError(
                        f"{names[source]!r} enters {names[obs]!r} but has no path of its own: "
                        "add its paths, or use add_background(..., 'fixed' / None) for its "
                        "measured counts."
                    )
                starts = contributions_into(source)
                for contribution in starts:
                    contribution.label = f"{label}/{contribution.label}"
            elif isinstance(source, Counts):
                starts = [Contribution(names[obs], label, counts=source.counts, space=source.space)]
            else:
                starts = [Contribution(names[obs], label, model=source, space=MODEL)]
                if obs in areas:
                    middle = [*middle, areas[obs]]
            for contribution in starts:
                for node in middle:
                    _extend(contribution, node, fixed, shapes)
                contribution.observation = names[obs]
                contributions.append(contribution)
        return contributions

    contributions = []
    for obs in graph:
        if isinstance(obs, Observation):
            for contribution in contributions_into(obs):
                # Counts, or channels an identity grouping keeps, are on the groups already.
                if contribution.space != obs.groups:
                    contribution.linear.append(obs)
                contributions.append(contribution)
    return contributions


def _extend(contribution: Contribution, node, fixed, shapes):
    if isinstance(node, Instrument):
        _unfold(contribution, node, fixed, shapes)
    elif isinstance(node, EnergyGrid):
        # The flux reaches this grid before ``linear`` applies: only scalars commute.
        if not all(_is_scalar(n, shapes) for n in contribution.linear):
            raise TypeError(
                f"In the path {contribution.label!r}, "
                f"{node.name or 'EnergyGrid'} follows an array "
                "(an ARF or an array Scale): only scalar factors can stand between two grids."
            )
        contribution.grids += (node,)
    elif isinstance(node, Scale) and (contribution.space is MODEL or node.factor not in fixed):
        shape = shapes[node.factor]
        if math.prod(shape) == 1:
            contribution.prefactors.append(node.factor)
        elif contribution.space is MODEL:  # add_path saw the value, e.g. None for a Link
            raise TypeError(
                f"In the path {contribution.label!r}, a factor before the energy grid must be a "
                f"scalar; {node.name or 'Scale'} has shape {shape}."
            )
        else:
            contribution.linear.append(node.factor)
    else:
        contribution.linear.append(node)
    contribution.space = node.output_space(contribution.space)


def _unfold(contribution: Contribution, instrument: Instrument, fixed, shapes):
    """The grid, area and redistribution of ``instrument``, with its effects in place."""

    def redefining(method):
        return tuple(e for e in instrument.effects.values() if redefines(e, method))

    def step(method):
        effects = redefining(method)
        return [Step(method, instrument, effects)] if effects else []

    contribution.shifts += redefining("shift")
    _extend(contribution, instrument.grid, fixed, shapes)
    contribution.linear += step("gain")
    if instrument.arf is not None:
        contribution.linear.append(instrument.arf)
    if rate := step("rate"):
        contribution.linear += rate
        contribution.before_rate = len(contribution.prefactors)
        contribution.rate_at = contribution.observation
    contribution.linear += step("redistribution") or [instrument.rmf]
    contribution.linear += step("channels")


def _steps(contribution: Contribution) -> list:
    """``contribution.linear`` in application order: fixed-node runs (one operator each),
    and the Params of the free array scales and the Steps between them."""
    steps = []
    for item in contribution.linear:
        if isinstance(item, Param | Step):
            steps.append(item)
        elif steps and isinstance(steps[-1], list):
            steps[-1].append(item)
        else:
            steps.append([item])
    return steps


def _effects(contribution: Contribution):
    yield from contribution.shifts
    for item in contribution.linear:
        if isinstance(item, Step):
            yield from item.effects


def fuse(nodes, fixed: dict[Param, Any]):
    """The product of the fixed linear maps of ``nodes``, in path order, on the host.

    A run of diagonal maps (areas and scales) is returned as its diagonal, a vector, or a
    0-d array when it is a scalar.
    """
    if all(isinstance(node, Scale | ARF) for node in nodes):
        diagonal = np.float64(1.0)
        for node in nodes:
            diagonal = diagonal * (_factor(node, fixed) if isinstance(node, Scale) else node.area)
        return np.asarray(diagonal)
    matrix, scalar = None, np.float64(1.0)
    for node in nodes:
        if isinstance(node, Scale):
            factor = _factor(node, fixed)
            if factor.ndim == 0:
                scalar = scalar * factor
                continue
            step = scipy.sparse.diags_array(factor)
        else:
            step = scipy.sparse.csr_array(node.matrix(), dtype=np.float64)
        matrix = step if matrix is None else step @ matrix
    return matrix * scalar


def _factor(scale: Scale, fixed) -> np.ndarray:
    """The fixed factor of ``scale``, clipped at 0; one element becomes a 0-d array."""
    factor = np.clip(np.asarray(fixed[scale.factor], dtype=np.float64), 0, None)
    return factor.reshape(()) if factor.size == 1 else factor


def gather(
    contributions: list[Contribution],
    observations: dict,
    fixed: dict,
    shapes: dict,
    *,
    sparse: bool,
):
    """The arrays of an evaluation, and the static parts of the prepared models and effects.

    Returns ``(arrays, statics)``: ``arrays`` holds the operators, the fixed scalars of
    the contributions sharing theirs, the redistribution matrices altered by effects, the
    arrays of the prepared models and of the effects, and the observed counts; each array
    appears once, whatever the number of nodes sharing it. ``statics`` holds the static
    parts of the prepared models and effects, the signature of each model, and the
    operator each sharing contribution uses.
    """
    operators, scalars, matrices, models, effects = {}, {}, {}, {}, {}
    statics = {"models": {}, "effects": {}, "signatures": {}, "shared": {}}
    for contribution in contributions:
        steps = _steps(contribution)
        shared = _shares_operator(contribution, steps)
        for nodes in steps:
            if isinstance(nodes, Step) and nodes.method == "redistribution":
                rmf = nodes.instrument.rmf
                if _key(rmf) not in matrices:
                    matrices[_key(rmf)] = rmf.redistribution.toarray().astype(np.float64)
            if not isinstance(nodes, list):  # applied in place
                continue
            if shared:
                factors = [node for node in nodes if _is_scalar(node, shapes)]
                nodes = [node for node in nodes if node not in factors]
                key = statics["shared"][_row_key(contribution)] = _shared_key(nodes)
                scalars[_row_key(contribution)] = math.prod(
                    (_factor(node, fixed) for node in factors), start=np.float64(1.0)
                )
            else:
                key = _operator_key(nodes)
            if key not in operators:
                matrix = fuse(nodes, fixed)
                if np.ndim(matrix) < 2:
                    operators[key] = matrix
                else:
                    operators[key] = BCOO.from_scipy_sparse(matrix) if sparse else matrix.toarray()
        for effect in _effects(contribution):
            if _key(effect) not in effects:
                effects[_key(effect)], statics["effects"][_key(effect)] = eqx.partition(
                    effect, eqx.is_array
                )
        if contribution.model is not None:
            grid = contribution.grids[0]
            model_key = _model_key(contribution)
            if model_key not in statics["models"]:
                prepared = contribution.model.prepare(grid.e_low, grid.e_high)
                models[model_key], statics["models"][model_key] = eqx.partition(
                    prepared, eqx.is_array
                )
                statics["signatures"][model_key] = _signature(prepared, shapes)

    converted = {}

    def once(x):
        if id(x) not in converted:
            converted[id(x)] = x if isinstance(x, BCOO) else jnp.asarray(x)
        return converted[id(x)]

    arrays = {
        "operators": operators,
        "scalars": scalars,
        "matrices": matrices,
        "models": models,
        "effects": effects,
        "data": {name: obs.grouped_counts for name, obs in observations.items()},
    }
    return jax.tree.map(once, arrays, is_leaf=lambda x: isinstance(x, BCOO)), statics


def _key(node) -> str:
    return str(id(node))


def _operator_key(nodes) -> str:
    return "/".join(_key(node) for node in nodes)


def _model_key(contribution: Contribution) -> str:
    return f"{id(contribution.model)}/{id(contribution.grids[0])}"


def _row_key(contribution: Contribution) -> str:
    return f"{contribution.observation}/{contribution.label}"


def _shares_operator(contribution: Contribution, steps: list) -> bool:
    """Whether ``contribution`` is a flux reaching its observation through fixed linear
    nodes only (the scalars between its grids commute, and are set aside like the
    exposure): other contributions may then share its operator."""
    return contribution.model is not None and len(steps) == 1 and isinstance(steps[0], list)


def _is_scalar(node, shapes) -> bool:
    return isinstance(node, Scale) and math.prod(shapes[node.factor]) == 1


def _shared_key(nodes) -> str:
    """The key of the product of ``nodes``, the same for observations grouped alike."""
    return "/".join(_grouping_key(n) if isinstance(n, Observation) else _key(n) for n in nodes)


def _grouping_key(observation: Observation) -> str:
    grouping = observation.grouping
    digest = hashlib.sha1(np.asarray(grouping.shape, dtype=np.int64).tobytes())
    for part in (grouping.indptr, grouping.indices):
        digest.update(np.asarray(part, dtype=np.int64).tobytes())
    digest.update(np.asarray(grouping.data, dtype=np.float64).tobytes())
    return f"grouping:{digest.hexdigest()}"


def _signature(model: SpectralModel, shapes: dict) -> tuple:
    """What the flux of ``model`` depends on, but the values of its parameters.

    Models of the same signature (component classes and settings, tables shared by
    identity, the graph they are written as, the shapes of the values, the slots holding
    the same parameter) are one function of these values.
    """
    slots = {}
    components = tuple(
        (
            name,
            type(component),
            _settings(component),
            tuple(
                (shapes[p], slots.setdefault(p, len(slots))) for p in component.params().values()
            ),
        )
        for name, component in model.components.items()
    )
    return components, model._structure()


def _settings(component) -> tuple:
    """The fields of ``component`` but its parameters and its name, arrays by identity."""
    settings = []
    for f in fields(component):
        value = getattr(component, f.name)
        if f.name == "name" or isinstance(value, Param) or f.metadata.get("param_set"):
            continue
        leaves, treedef = jax.tree.flatten(value)
        settings.append((f.name, treedef, tuple(_identity(leaf) for leaf in leaves)))
    return tuple(settings)


def _identity(leaf):
    try:
        hash(leaf)
    except TypeError:
        return id(leaf)
    return leaf


def evaluate(
    contributions: list[Contribution],
    statics: dict,
    arrays: dict,
    values: dict[Param, Any],
    *,
    n_points: int,
    components: bool,
):
    """Expected counts of every observation: ``{obs: counts}``.

    With ``components=True``, ``{obs: {contribution label: {branch: counts}}}`` instead,
    where a contribution starting at counts gives its counts directly, and the
    contributions summed at an effect on the rate share what it records in proportion to
    their rates, energy bin by energy bin (in the bins none of them reaches, in proportion
    to their whole rates).
    """

    def effect(e: InstrumentEffect):
        """``e`` with its arrays, and the values of its parameters."""
        combined = eqx.combine(arrays["effects"][_key(e)], statics["effects"][_key(e)])
        return combined, {k: values[p] for k, p in e.params().items()}

    def run(step: Step, x):
        applied = [effect(e) for e in step.effects]
        grid = step.instrument.grid
        if step.method == "redistribution":
            matrix = arrays["matrices"][_key(step.instrument.rmf)]
            for e, v in applied:
                matrix = e.redistribution(matrix, **v)
            return matrix @ x
        for e, v in applied:
            if step.method == "gain":
                x = jnp.clip(e.gain(0.5 * (grid.e_low + grid.e_high), **v), min=0.0) * x
            elif step.method == "rate":
                x = e.rate(x, grid.e_low, grid.e_high, **v)
            else:
                x = e.channels(x, **v)
        return x

    def apply(steps, x):
        for step in steps:
            if isinstance(step, Param):
                x = jnp.clip(values[step], min=0.0) * x
            elif isinstance(step, Step):
                x = run(step, x)
            else:
                operator = arrays["operators"][_operator_key(step)]
                x = operator * x if operator.ndim < 2 else operator @ x
        return x

    def scale(x, prefactors):
        for factor in prefactors:  # one element each
            x = x * jnp.clip(values[factor], min=0.0).reshape(())
        return x

    def weight(contribution):
        """The fixed scalars and prefactors of a contribution sharing its operator, a 0-d
        value."""
        return scale(arrays["scalars"][_row_key(contribution)], contribution.prefactors)

    def finish(steps, prefactors, x, floor):
        y = scale(apply(steps, x), prefactors)
        return y if floor is None else jnp.clip(y, min=floor)

    def add(observation, label, y):
        if components:
            out.setdefault(observation, {})[label] = y
        else:
            out[observation] = out[observation] + y if observation in out else y

    def model_of(contribution):
        model_key = _model_key(contribution)
        return eqx.combine(arrays["models"][model_key], statics["models"][model_key])

    def bins_of(contribution):
        bins = contribution.grids[0].bins()
        for e, v in map(effect, contribution.shifts):
            bins = EnergyBins(
                jnp.clip(e.shift(bins.e_low, **v), min=1e-6),
                jnp.clip(e.shift(bins.e_high, **v), min=1e-6),
                contiguous=bins.contiguous,
            )
        return bins

    def fluxes_of(members):
        """The flux of each of ``members``, models of one signature on the same grids, on
        their last grid, from one call vectorised over the values of the parameters they
        do not share."""
        first = members[0]
        shared, batched, stacked = {}, [], []
        for name, component in first.model.components.items():
            for local, param in component.params().items():
                column = [m.model.components[name].params()[local] for m in members]
                if all(p is param for p in column):
                    shared[param] = values[param]
                else:
                    batched.append(param)
                    stacked.append(jnp.stack([jnp.asarray(values[p]) for p in column]))
        model, bins = model_of(first), bins_of(first)

        def one(row):
            v = {**shared, **dict(zip(batched, row))}
            flux = model.flux(bins, v, n_points=n_points, branches=components)
            for source, target in itertools.pairwise(first.grids):
                flux = jax.tree.map(lambda f: target.redistribute(f, source), flux)
            return flux

        if not stacked:
            return [one([])] * len(members)
        leaves, treedef = jax.tree.flatten(jax.vmap(one)(stacked))
        # jnp.unstack splits in one op: indexing row by row makes the backward O(N^2).
        rows = [jnp.unstack(leaf) for leaf in leaves]
        return [jax.tree.unflatten(treedef, [r[i] for r in rows]) for i in range(len(members))]

    def fold(contribution, x):
        """``x`` through the shared operator of ``contribution``, with its fixed scalars."""
        op = arrays["operators"][statics["shared"][_row_key(contribution)]]
        return jnp.clip(op @ x * weight(contribution), min=1e-6)

    fluxes, alike = {}, {}
    for contribution in contributions:
        if contribution.model is not None:
            model_key = _model_key(contribution)
            signature = (statics["signatures"][model_key], contribution.shifts, contribution.grids)
            alike.setdefault(signature, {}).setdefault(contribution.flux_key, contribution)
    for members in alike.values():
        fluxes.update(zip(members, fluxes_of(list(members.values()))))

    out, groups, batches = {}, {}, {}
    for contribution in contributions:
        observation, label = contribution.observation, contribution.label
        if contribution.model is not None:
            base, floor = fluxes[contribution.flux_key], 1e-6
        else:
            base, floor = jnp.asarray(values[contribution.counts]), None

        row = _row_key(contribution)
        if row in statics["shared"]:
            if components:
                add(observation, label, jax.tree.map(lambda x: fold(contribution, x), base))
            else:
                batches.setdefault(statics["shared"][row], []).append(contribution)
            continue
        steps = _steps(contribution)
        if contribution.before_rate is None:
            add(
                observation,
                label,
                jax.tree.map(lambda x: finish(steps, contribution.prefactors, x, floor), base),
            )
            continue
        at = _rate_index(steps)
        before = contribution.prefactors[: contribution.before_rate]
        head = jax.tree.map(lambda x: scale(apply(steps[:at], x), before), base)
        tail, after = steps[at + 1 :], contribution.prefactors[contribution.before_rate :]
        joint = groups.setdefault((steps[at], contribution.rate_at, observation), (tail, after, []))
        if joint[:2] != (tail, after):
            raise ValueError(
                f"The paths through {steps[at].instrument.name or 'an instrument'} into "
                f"{observation!r} are summed before its effect on the rate: they must "
                "continue alike after it."
            )
        joint[2].append((label, head))

    for key, members in batches.items():
        operator = arrays["operators"][key]
        into = {}
        for member in members:
            into.setdefault(member.observation, []).append(member)
        if len(into) < len(members):
            # The lines into one observation are summed before the product, which is
            # linear: one matrix-vector product each (a thin matrix product is slower).
            for observation, lines in into.items():
                x = sum(fluxes[m.flux_key] * weight(m) for m in lines)
                add(observation, None, jnp.clip(operator @ x, min=1e-6))
            continue
        folded = (operator @ jnp.stack([fluxes[m.flux_key] for m in members]).T).T
        folded = folded * jnp.stack([weight(m) for m in members])[:, None]
        for member, row in zip(members, jnp.unstack(folded)):
            add(member.observation, None, jnp.clip(row, min=1e-6))

    for (step, _, observation), (tail, after, members) in groups.items():
        total = sum(leaf for _, head in members for leaf in jax.tree.leaves(head))
        recorded = run(step, total)
        if not components:
            add(observation, None, finish(tail, after, recorded, 1e-6))
            continue
        reached = total > 0
        share = recorded / jnp.where(reached, total, 1.0)
        whole = jnp.sum(total)
        whole = jnp.where(whole > 0, whole, 1.0)

        def part(h):
            y = jnp.where(reached, h * share, recorded * jnp.sum(h) / whole)
            return finish(tail, after, y, 1e-6)

        for label, head in members:
            add(observation, label, jax.tree.map(part, head))
    order = dict.fromkeys(contribution.observation for contribution in contributions)
    return {observation: out[observation] for observation in order}


def _rate_index(steps: list) -> int:
    return next(i for i, s in enumerate(steps) if isinstance(s, Step) and s.method == "rate")
