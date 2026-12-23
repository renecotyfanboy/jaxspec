"""The fusion of fixed linear nodes. `fuse` rewrites the resolved graph, and `evaluate` walks
the rewritten graph as it is."""

from __future__ import annotations

from itertools import chain, pairwise

import networkx as nx
import numpy as np
import scipy.sparse

from .node import DiagonalNode, MatrixNode, Node, Reprojection
from .walk import feeds, paths, resolve


def fused_node(run: list[Node]) -> Node:
    """Return a single node that computes the product of a run of fixed linear nodes. A run
    of one node gives this node itself, except for a matrix node without a dense matrix,
    which is rebuilt with its dense matrix."""
    if len(run) == 1:
        node = run[0]
        if isinstance(node, MatrixNode) and node.matrix is None:
            return MatrixNode(node.name, node.sparse, node.space, node.output_space)
        return node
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
    """Return the resolved graph in which each run of fixed linear nodes, reprojections
    included, is replaced by a single node. This node is the product of the nodes of the
    run, and the product is computed only once.

    - A factor that is a single number stays out of the products. Between two nodes of a
      product, it commutes with them, so `fuse` moves it before this product. It crosses
      no other node, because another path may share this node.
    - Two runs with the same content share a single node.
    - Some runs differ only by the vectors that they start with, for instance the ARFs of
      several regions in front of one RMF. `fuse` keeps these vectors apart from the rest
      of the run, and the runs share the rest.
    - A run is cut where its product would cost more than its pieces.
    """
    resolved = resolve(graph)
    runs = {label: _runs(path) for label, path in paths(resolved).items()}
    followed = {}  # the starts of the runs each rest of a run follows, by its content
    for part in chain.from_iterable(runs.values()):
        if isinstance(part, list):
            start, rest = _split(_fixed(part))
            if rest:
                followed.setdefault(_key(rest), set()).add(_key(start))

    fused, shared = nx.MultiDiGraph(), {}
    fused.graph.update(resolved.graph)

    def node_of(run):
        key = _key(run)
        if key not in shared:
            shared[key] = fused_node(run)
        return shared[key]

    for label, parts in runs.items():
        nodes = []
        for part in parts:
            if not isinstance(part, list):
                nodes.append(part)
                continue
            fixed = _fixed(part)
            start, rest = _split(fixed)
            if start and rest and len(followed[_key(rest)]) > 1:
                pieces = [start, *_cut(rest)]
            else:
                pieces = _cut(fixed)
            for piece in pieces:  # a number inside a piece moves before it
                stop = part.index(piece[-1]) + 1
                nodes += [node for node in part[:stop] if node.scalar] + [node_of(piece)]
                part = part[stop:]
            nodes += part  # the numbers after the last piece
        fused.add_edges_from((u, v, label) for u, v in pairwise(nodes))
    for param, node, argument in feeds(resolved):
        if node in fused:
            fused.add_edge(param, node, key=argument)
    return fused


def _runs(path: list[Node]) -> list:
    """The nodes of `path`, in which each run of fixed linear nodes is given as a list. A
    run also holds the factors that are a single number, at their place in the path."""
    nodes, run = [], []
    for node in path:
        if node.scalar or node.operator() is not None:
            run.append(node)
            continue
        if run:
            nodes.append(run)
        nodes.append(node)
        run = []
    return nodes


def _fixed(run: list[Node]) -> list[Node]:
    """The fixed linear nodes of a run: the run without its single numbers."""
    return [node for node in run if not node.scalar]


def _split(run: list[Node]) -> tuple[list[Node], list[Node]]:
    """Split a run into the vectors that it starts with (diagonals) and the rest of the run."""
    count = next((i for i, part in enumerate(run) if np.ndim(part.operator()) != 1), len(run))
    return run[:count], run[count:]


def _cost(run: list[Node]) -> int:
    """The number of multiplications per spectrum of the node that a run makes. A matrix is
    counted as dense."""
    if len(run) == 1 and isinstance(run[0], Reprojection):
        return len(run[0].shares)
    shapes = [np.shape(part.operator()) for part in run]
    if all(len(shape) == 1 for shape in shapes):
        return shapes[0][0]
    return shapes[-1][0] * shapes[0][-1]


def _cut(run: list[Node]) -> list[list[Node]]:
    """Cut `run` into the consecutive pieces with the lowest total cost. Between two cuts of
    the same cost, the one with the fewest pieces is chosen."""
    best = [(0, [])]  # the cost and the pieces of each start of the run, run[:stop]
    for stop in range(1, len(run) + 1):
        options = (
            (best[i][0] + _cost(run[i:stop]), best[i][1] + [run[i:stop]]) for i in range(stop)
        )
        best.append(min(options, key=lambda option: (option[0], len(option[1]))))
    return best[-1][1]


def _key(run: list[Node]) -> tuple:
    """Runs of the same key compute the same thing."""
    return tuple(part.key() for part in run)
