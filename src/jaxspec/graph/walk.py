"""Functions to build a graph, add its reprojections, and walk it.

A graph is a networkx ``MultiDiGraph``. The key of each edge is the label of the
contribution that the edge carries, and a contribution only follows the edges that carry
its label. The key of an edge that starts from a parameter node is the name of the
argument that the parameter feeds.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from itertools import pairwise
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import networkx as nx

from .node import DataNode, Node, ParamNode, Reprojection
from .space import EnergyGrid, describe


def connect(graph: nx.MultiDiGraph, nodes: Sequence[Node], label: str):
    """Add the path of one contribution to the graph. The function adds an edge with the key
    `label` from each node to the next one, and plugs the parameters of the nodes."""
    graph.add_edges_from((u, v, label) for u, v in pairwise(nodes))
    for node in nodes:
        plug_parameters(graph, node)


def plug_parameters(graph: nx.MultiDiGraph, node: Node):
    """Plug the parameters of `node` into it. Each parameter gets an edge to `node`, and the
    key of this edge is the name of the argument that the parameter feeds. A Param has a
    single `ParamNode` in a graph, named after the first node that it feeds."""
    known = graph.graph.setdefault("parameters", {})
    for argument, param in node.parameters().items():
        if param not in known:
            name = f"{node.name}.{argument}"
            if any(other.name == name for other in known.values()):
                raise ValueError(f"Two different parameters would be named {name!r}.")
            known[param] = ParamNode(name, param)
        graph.add_edge(known[param], node, key=argument)


def parameter_nodes(graph: nx.MultiDiGraph) -> dict[str, ParamNode]:
    """The parameter nodes of the graph, by name, in the order in which they were plugged."""
    return {node.name: node for node in graph.graph.get("parameters", {}).values()}


def feeds(graph: nx.MultiDiGraph, node: Node | None = None) -> list[tuple[ParamNode, Node, str]]:
    """The parameters plugged in the graph, or in `node` alone when it is given. Each one is a
    tuple ``(parameter node, the node it feeds, the argument)``."""
    edges = graph.edges(keys=True) if node is None else graph.in_edges(node, keys=True)
    return [edge for edge in edges if isinstance(edge[0], ParamNode)]


def paths(graph: nx.MultiDiGraph) -> dict[str, list[Node]]:
    """The nodes that each contribution goes through, in order, by label."""
    edges: dict[str, list] = {}
    for u, v, label in graph.edges(keys=True):
        if not isinstance(u, ParamNode):
            edges.setdefault(label, []).append((u, v))
    return {label: list(nx.topological_sort(nx.DiGraph(pairs))) for label, pairs in edges.items()}


def same(space: Any, target: Any) -> bool:
    """Whether values defined on `space` are already defined on `target`."""
    if isinstance(space, EnergyGrid) and isinstance(target, EnergyGrid):
        return target.same_bins(space)
    return space == target


def resolve(graph: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """Return the graph to evaluate, in which the space of each node is chosen and the
    reprojections are added.

    `resolve` reads each contribution backwards, from its output. Each node takes its input
    on the space that it `needs` in order to give its output on the space that the next
    node takes. When a node gives another grid than the grid that the next node takes,
    `resolve` adds a `Reprojection` between them. The space of each contribution at each
    node is stored in ``graph.graph["spaces"]``.

    `resolve` raises an error for a path that does not start at a source or does not end at
    an output, for two outputs with the same name, and for two spaces that no reprojection
    can join. A graph that is already resolved, or that was made by `fuse`, is returned as
    it is.
    """
    if graph.graph.get("resolved"):
        return graph
    names = [node.name for node in graph if isinstance(node, DataNode)]
    for name in {name for name in names if names.count(name) > 1}:
        raise ValueError(f"Two outputs are named {name!r}: `evaluate` returns them by name.")
    resolved = nx.MultiDiGraph()
    resolved.graph.update(graph.graph)
    spaces, transfers = {}, {}
    for label, path in paths(graph).items():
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
    for param, node, argument in feeds(graph):
        resolved.add_edge(param, node, key=argument)
    resolved.graph.update(spaces=spaces, resolved=True)
    return resolved


def decisions(graph: nx.MultiDiGraph) -> Iterator[tuple[str, list[Node], Any]]:
    """The contributions of the resolved graph. Each one is a tuple
    ``(label, path, space of its source)``, and the path includes the reprojections."""
    resolved = resolve(graph)
    for label, path in paths(resolved).items():
        yield label, path, resolved.graph["spaces"][path[0], label]


def plan(graph: nx.MultiDiGraph) -> str:
    """The decisions of `resolve`, as text. For each contribution, the text gives the grid of
    its source and its reprojections."""
    lines = []
    for label, path, space in decisions(graph):
        steps = [f"{path[0].name} on {describe(space)}"]
        steps += [
            f"reprojected onto {describe(node.target)} for {after.name}"
            for node, after in pairwise(path)
            if isinstance(node, Reprojection)
        ]
        lines.append(f"{label}: " + ", ".join(steps))
    return "\n".join(lines)


def arrays(graph: nx.MultiDiGraph, sent: dict | None = None) -> list[list[jax.Array]]:
    """The arrays of the nodes, in the order in which `evaluate` walks the nodes. They are
    meant to be passed to compiled code as arguments, so that they are not embedded in it
    as constants.

    An array held by several nodes is sent only once. An array held by several graphs is
    also sent only once, when these graphs are given the same ``sent`` dict.
    """
    sent = {} if sent is None else sent

    def send(x):
        if id(x) not in sent:
            sent[id(x)] = x, jnp.asarray(x)  # x kept alive: its id stays its own
        return sent[id(x)][1]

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
    """Walk the graph and return the value that reaches each output, as ``{output: value}``.
    With `components`, the contributions are returned separately, as
    ``{output: {label: value}}``.

    `values` gives the values of parameters by name, and the other parameters take the
    value of their `Param`. In compiled code, `arrays` gives the arrays of the nodes, as
    returned by `arrays(graph)`. Without `components`, the contributions that go on through
    the same linear nodes are summed at the node where they meet, so that the following
    nodes compute only once.
    """
    graph = resolve(graph)
    spaces = graph.graph["spaces"]
    values = {} if values is None else values
    order = list(nx.topological_sort(graph))
    given = {} if arrays is None else dict(zip(order, arrays))
    written = paths(graph)  # outputs list their contributions in this order
    inbox = {node: {} for node in graph}  # what reaches each node, {label: value}
    outputs = {}
    for node in order:
        if isinstance(node, ParamNode):
            continue  # read by the nodes it is plugged into
        params = {
            argument: values.get(param.name, param.param.value)
            for param, _, argument in feeds(graph, node)
        }
        incoming = inbox[node]
        if node.source:  # a source starts one contribution per path
            incoming = {label: None for *_, label in graph.out_edges(node, keys=True)}
        elif node.linear and not components:
            incoming = _summed(incoming, node, written)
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
    """Return `values` after summing the contributions that can be summed at `node`: those
    whose path from `node` onwards is the same and only goes through linear nodes. The sum
    is stored under the first of their labels."""
    summed, first = {}, {}
    for label, value in values.items():
        rest = paths[label][paths[label].index(node) :]
        key = tuple(rest) if all(part.linear for part in rest) else label
        if key in first:
            summed[first[key]] = summed[first[key]] + value
        else:
            first[key], summed[label] = label, value
    return summed
