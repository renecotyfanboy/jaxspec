"""Building a graph, placing its reprojections, and walking it.

A graph is a networkx ``MultiDiGraph`` whose edges are keyed by the label of the
contribution they carry: a contribution only follows the edges of its label. The edges
from a parameter node are keyed by the argument they feed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import networkx as nx

from .node import DataNode, Node, ParamNode, Reprojection
from .space import EnergyGrid


def connect(graph: nx.MultiDiGraph, nodes: Sequence[Node], label: str):
    """Add the path of one contribution: an edge from each node to the next, keyed by
    `label`, and the parameters of the nodes, plugged by the name of their argument."""
    graph.add_edges_from((u, v, label) for u, v in pairwise(nodes))
    for node in nodes:
        plug_parameters(graph, node)


def plug_parameters(graph: nx.MultiDiGraph, node: Node):
    """Plug a parameter node into each argument of `node` that a parameter feeds. A
    parameter is one node per graph, named after the first node it feeds
    (``<node>.<argument>``): a Param shared by several nodes feeds them all."""
    known = graph.graph.setdefault("parameters", {})
    for argument, param in node.parameters().items():
        if param not in known:
            name = f"{node.name}.{argument}"
            if any(other.name == name for other in known.values()):
                raise ValueError(f"Two different parameters would be named {name!r}.")
            known[param] = ParamNode(name, param)
        graph.add_edge(known[param], node, key=argument)


def parameter_nodes(graph: nx.MultiDiGraph) -> dict[str, ParamNode]:
    """The parameter nodes of the graph, by name, in the order they were plugged."""
    return {node.name: node for node in graph.graph.get("parameters", {}).values()}


def plugged(graph: nx.MultiDiGraph, node: Node) -> bool:
    """Whether a parameter node is plugged into `node`."""
    return any(isinstance(param, ParamNode) for param in graph.predecessors(node))


def labels(graph: nx.MultiDiGraph) -> list[str]:
    """The labels of the contributions: the keys of the edges, but those of the parameters."""
    return list(
        dict.fromkeys(key for u, _, key in graph.edges(keys=True) if not isinstance(u, ParamNode))
    )


def path_of(graph: nx.MultiDiGraph, label: str) -> list[Node]:
    """The nodes one contribution goes through, in order: the edges keyed by its label."""
    edges = [(u, v) for u, v, key in graph.edges(keys=True) if key == label]
    return list(nx.topological_sort(nx.DiGraph(edges)))


def same(space: Any, target: Any) -> bool:
    """Whether values on `space` are on `target` already."""
    if isinstance(space, EnergyGrid) and isinstance(target, EnergyGrid):
        return target.same_bins(space)
    return space == target


def describe(space: Any, outputs: Sequence = ()) -> str:
    """A short description of a space; channels are groups when one of the `outputs` (the
    spaces of the outputs of a graph) is on them."""
    if isinstance(space, EnergyGrid):
        return f"{len(space)} bins" + (f" ({space.name})" if space.name else "")
    if space is None:
        return ""
    groups = any(space is output for output in outputs)
    return f"{len(space)} {'groups' if groups else 'channels'}"


def resolve(graph: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """The graph to evaluate, read once backwards along each contribution.

    Each node takes its input on the space it `needs` for what the node after it takes:
    a node that works on any grid takes the space of the node after it, so that nothing
    is converted; a node with a space of its own keeps it; a convolution takes a wider
    grid. A `Reprojection` is placed where a node gives another grid than the next one
    takes, shared by the contributions that need the same. The space of each
    contribution at each node is in ``graph.graph["spaces"]``.
    """
    if graph.graph.get("resolved"):
        return graph
    names = [node.name for node in graph if isinstance(node, DataNode)]
    for name in {name for name in names if names.count(name) > 1}:
        raise ValueError(f"Two outputs are named {name!r}: `evaluate` returns them by name.")
    resolved = nx.MultiDiGraph()
    resolved.graph.update(graph.graph)
    spaces, transfers = {}, {}
    for label in labels(graph):
        path = path_of(graph, label)
        if not path[0].source:
            raise ValueError(f"{label} does not start at a source: {path[0].name}.")
        if not isinstance(path[-1], DataNode):
            raise ValueError(f"{label} does not end at an output: {path[-1].name}.")
        nodes, needed = [], None  # needed: the space the node after takes
        for node in reversed(path):
            space = node.needs(needed)
            output = node.output(space)
            if needed is not None and not same(output, needed):
                if not (isinstance(output, EnergyGrid) and isinstance(needed, EnergyGrid)):
                    raise TypeError(
                        f"{node.name} gives {describe(output) or 'no space'}, "
                        f"{nodes[0].name} takes {describe(needed)} ({label})."
                    )
                key = (node, nodes[0], needed)
                if key not in transfers:
                    transfers[key] = Reprojection(output, needed)
                nodes.insert(0, transfers[key])
            nodes.insert(0, node)
            spaces[node, label] = needed = space
        resolved.add_edges_from((u, v, label) for u, v in pairwise(nodes))
    for param, node, argument in graph.edges(keys=True):
        if isinstance(param, ParamNode):
            resolved.add_edge(param, node, key=argument)
    resolved.graph.update(spaces=spaces, resolved=True)
    return resolved


def plan(graph: nx.MultiDiGraph) -> str:
    """What `resolve` decided, one line per contribution: the grid its source is
    evaluated on, and the reprojections on its way."""
    resolved = resolve(graph)
    spaces, lines = resolved.graph["spaces"], []
    outputs = [node.space for node in resolved if isinstance(node, DataNode)]
    for label in labels(resolved):
        path = path_of(resolved, label)
        steps = [f"{path[0].name} on {describe(spaces[path[0], label], outputs)}"]
        steps += [
            f"reprojected onto {describe(node.target)} for {after.name}"
            for node, after in pairwise(path)
            if isinstance(node, Reprojection)
        ]
        lines.append(f"{label}: " + ", ".join(steps))
    return "\n".join(lines)


def arrays(graph: nx.MultiDiGraph) -> list[list[jax.Array]]:
    """The arrays of the nodes of the resolved graph, in the order `evaluate` walks it.

    Compiled code receives them as arguments, instead of holding them as constants. An
    array held by several nodes (the tables of a component used twice) is sent once.
    """
    sent = {}

    def send(x):
        if id(x) not in sent:
            sent[id(x)] = jnp.asarray(x)
        return sent[id(x)]

    # Concrete arrays even when first asked inside a trace, so that they can be kept.
    with jax.ensure_compile_time_eval():
        return [
            [send(x) for x in _arrays_of(node)] if node.traced else []
            for node in nx.topological_sort(resolve(graph))
        ]


def _arrays_of(node: Node) -> list:
    return [x for x in jax.tree.leaves(node) if eqx.is_array(x)]


def _with_arrays(node: Node, given: Sequence) -> Node:
    """The node with its arrays replaced by `given`, in the order of `_arrays_of`."""
    leaves, structure = jax.tree.flatten(node)
    given = iter(given)
    return jax.tree.unflatten(structure, [next(given) if eqx.is_array(x) else x for x in leaves])


def evaluate(
    graph: nx.MultiDiGraph,
    values: Mapping[str, Any] | None = None,
    arrays: Sequence | None = None,
    components: bool = False,
) -> dict:
    """What reaches every output (`DataNode`), in one walk of the resolved graph in
    topological order: ``{output: value}``, or ``{output: {label: value}}`` with
    `components`.

    `values` gives parameters by name; the others take the value of their `Param`.
    `arrays`, from `arrays(graph)`, gives the nodes their arrays (in compiled code).

    Without `components`, contributions that go on through the same linear nodes to the
    same output are summed where they meet: the nodes after compute once for all of them.
    """
    graph = resolve(graph)
    spaces = graph.graph["spaces"]
    values = {} if values is None else values
    order = list(nx.topological_sort(graph))
    given = {} if arrays is None else dict(zip(order, arrays))
    written = labels(graph)  # outputs list their contributions in this order
    paths = {} if components else {label: path_of(graph, label) for label in written}
    inbox = {node: {} for node in graph}  # what reaches each node, {label: value}
    outputs = {}
    for node in order:
        if isinstance(node, ParamNode):
            continue  # read by the nodes it is plugged into
        params = {
            argument: values[param.name] if param.name in values else param.param.value
            for param, _, argument in graph.in_edges(node, keys=True)
            if isinstance(param, ParamNode)
        }
        incoming = inbox[node]
        if node.source:  # a source starts one contribution per path
            incoming = {label: None for *_, label in graph.out_edges(node, keys=True)}
        elif node.linear and not components:
            incoming = _summed(incoming, node, paths)
        on = {label: spaces.get((node, label), node.space) for label in incoming}
        live = _with_arrays(node, given[node]) if node in given and node.traced else node
        result = live.apply(incoming, on, **params)
        if isinstance(node, DataNode):
            parts = {label: result[label] for label in written if label in result}
            outputs[node.name] = parts if components else sum(parts.values())
        for _, successor, label in graph.out_edges(node, keys=True):
            if label in result:  # not summed into another
                inbox[successor][label] = result[label]
    return outputs


def _summed(values: dict, node: Node, paths: Mapping[str, list[Node]]) -> dict:
    """`values`, with the contributions whose path from `node` to their output is the
    same, and made of linear nodes, summed under the first of their labels."""
    summed, first = {}, {}
    for label, value in values.items():
        rest = paths[label][paths[label].index(node) :]
        key = tuple(rest) if all(part.linear for part in rest) else label
        if key in first:
            summed[first[key]] = summed[first[key]] + value
        else:
            first[key], summed[label] = label, value
    return summed
