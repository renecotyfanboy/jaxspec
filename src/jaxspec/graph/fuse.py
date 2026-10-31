"""The fusion of fixed linear nodes: a rewrite of the resolved graph that `evaluate` walks
as it is."""

from __future__ import annotations

from itertools import pairwise

import networkx as nx
import numpy as np
import scipy.sparse

from .node import DiagonalNode, MatrixNode, Node, ParamNode
from .walk import labels, path_of, plugged, resolve


def fused_node(run: list[Node]) -> Node:
    """One node for a run of fixed linear nodes: their product, formed once on the host,
    from the space of the first to that of the last. A run of one node is that node."""
    if len(run) == 1:
        return run[0]
    name = "·".join(part.name for part in run)
    operators = [part.operator() for part in run]
    space = run[0].space
    if all(np.ndim(operator) == 1 for operator in operators):  # diagonals stay a diagonal
        return DiagonalNode(name, np.prod(operators, axis=0), space=space)
    product, output = None, space
    for part, operator in zip(run, operators):
        if np.ndim(operator) == 1:
            operator = scipy.sparse.diags_array(operator)
        product = operator if product is None else operator @ product
        output = part.output(part.space or output)
    return MatrixNode(name, product, space=space, output_space=output)


def fuse(graph: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """The resolved graph with each run of fixed linear nodes along its paths, the
    reprojections included, replaced by one node computing their product.

    The factors that are a single number, fixed or free, commute: they are moved before
    the run, where contributions scaled differently can still be summed. Runs of the same
    content share their node, which multiplies all their contributions at once.
    """
    resolved = resolve(graph)
    fused, shared = nx.MultiDiGraph(), {}
    fused.graph.update(resolved.graph)
    for label in labels(resolved):
        nodes, run, scalars = [], [], []
        for node in path_of(resolved, label):
            if node.scalar:  # commutes: moved before the run
                scalars.append(node)
                continue
            if node.operator() is not None and not plugged(resolved, node):
                run.append(node)
                continue
            nodes += scalars
            if run:
                key = tuple(part.key() for part in run)
                if key not in shared:
                    shared[key] = fused_node(run)
                nodes.append(shared[key])
            nodes.append(node)
            run, scalars = [], []
        fused.add_edges_from((u, v, label) for u, v in pairwise(nodes))
    for param, node, argument in resolved.edges(keys=True):
        if isinstance(param, ParamNode) and node in fused:
            fused.add_edge(param, node, key=argument)
    return fused
