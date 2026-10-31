"""Drawings of a graph from left to right: graphviz (`draw`, `to_dot`) and mermaid
(`to_mermaid`).

Each contribution has its colour and keeps its nodes on a straight line; an edge shared
by several contributions shows a line for each. The outputs end in one column, and the
pieces that do not share their nodes (one per camera) are framed. Each node shows its
space, and an edge tells what reaching its node takes.
"""

from __future__ import annotations

import collections
import html
import shutil
import subprocess

from itertools import pairwise

import networkx as nx

from .node import DataNode, Node, ParamNode, Reprojection
from .walk import describe, labels, path_of, resolve

PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2",
           "#7f7f7f", "#bcbd22", "#17becf"]  # fmt: skip


def _outputs(graph) -> list:
    return [node.space for node in graph if isinstance(node, DataNode)]


def _label(node: Node, outputs) -> str:
    """What a node shows under its name: its space, and the space it gives."""
    space, output = describe(node.space, outputs), describe(node.output(node.space), outputs)
    if output and output != space:
        space = f"{space} → {output}" if space else output
    return space


def annotations(graph) -> dict:
    """What `resolve` decided on each edge: the grid a source is evaluated on, and the
    reprojections placed between two nodes."""
    resolved = resolve(graph)
    spaces, found = resolved.graph["spaces"], collections.defaultdict(set)
    outputs = _outputs(resolved)
    for label in labels(resolved):
        path = path_of(resolved, label)
        for u, v in pairwise(path):
            if u.source:
                found[u, v].add(f"on {describe(spaces[u, label], outputs)}")
        for u, between, v in zip(path, path[1:], path[2:]):
            if isinstance(between, Reprojection):
                found[u, v].add("reprojected")
    return found


def frames(graph, shown) -> list[set]:
    """The parts drawn in a frame, as sets of nodes: what reaches the outputs once the
    parameters and the nodes of the spectral models are set aside, in connected pieces,
    each with the nodes that feed it alone. Nothing for a single piece."""
    core = graph.subgraph(n for n in shown if n.framed)
    pieces = [
        set(piece)
        for piece in nx.weakly_connected_components(core)
        if any(isinstance(node, DataNode) for node in piece)
    ]
    if len(pieces) < 2:
        return []
    placed = set().union(*pieces)
    for node in reversed(list(nx.topological_sort(graph))):  # its successors first
        if node not in shown or node in placed or isinstance(node, ParamNode):
            continue
        successors = set(graph.successors(node))
        for piece in pieces:
            if successors and successors <= piece:
                piece.add(node)
                placed.add(node)
                break
    return pieces


def lanes(graph) -> tuple[dict, dict]:
    """The contributions on each edge, in their order, and the colour of each: one line
    per contribution in the drawings."""
    order = labels(graph)
    colour = {label: PALETTE[i % len(PALETTE)] for i, label in enumerate(order)}
    crossing = collections.defaultdict(list)
    for label in order:
        path = path_of(graph, label)
        for u, v in pairwise(path):
            crossing[u, v].append(label)
    return crossing, colour


def to_dot(graph, parameters: bool = True) -> str:
    """The graph in the DOT language of graphviz, as `draw` renders it."""
    shown = [node for node in graph if parameters or not isinstance(node, ParamNode)]
    ids = {node: f"n{i}" for i, node in enumerate(shown)}
    outputs = _outputs(graph)
    order = labels(graph)
    crossing, colour = lanes(graph)
    line = {}  # a node is drawn on the line of the first contribution through it
    for i, label in enumerate(order):
        for node in path_of(graph, label):
            line.setdefault(node, i)

    def declare(node):
        shape, fill = node.style
        shape = "parallelogram" if node.scalar else shape
        text, space = html.escape(node.name or type(node).__name__), _label(node, outputs)
        if space:
            text += f'<br/><font point-size="8" color="#55606e">{space}</font>'
        group = f', group="c{line[node]}"' if node in line else ""
        return f'{ids[node]} [label=<{text}>, shape={shape}, fillcolor="{fill}"{group}];'

    lines = [
        "digraph {",
        "rankdir=LR; newrank=true; splines=polyline; nodesep=0.2; ranksep=0.45;",
        "bgcolor=transparent;",
        'node [fontname=Helvetica, fontsize=10, height=0.3, margin="0.1,0.03",'
        ' style="rounded,filled", color="#7f8c9d"];',
        'edge [color="#7f8c9d", arrowsize=0.6, penwidth=1.3, fontname=Helvetica, fontsize=8,'
        ' fontcolor="#55606e"];',
    ]
    pieces = frames(graph, shown)
    for k, piece in enumerate(pieces):
        lines.append(
            f'subgraph cluster_{k} {{ style="rounded,filled"; fillcolor="#f7f8fa";'
            ' color="#d5dae1";'
        )
        lines += [declare(node) for node in shown if node in piece]
        lines.append("}")
    framed = set().union(*pieces)
    lines += [declare(node) for node in shown if node not in framed]
    sinks = [ids[n] for n in shown if isinstance(n, DataNode) and not graph.out_degree(n)]
    if sinks:
        lines.append("{rank=same; " + "; ".join(sinks) + "}")

    steps = annotations(graph)
    for (u, v), labels_on in crossing.items():
        if u not in ids or v not in ids:
            continue
        # One line per contribution, a transparent one between two to space them.
        colours = ":transparent:".join(colour[label] for label in labels_on)
        weight = 10 if line[u] == line[v] else 1  # straight along a contribution
        text = ", ".join(sorted(steps[u, v]))
        lines.append(f'{ids[u]} -> {ids[v]} [color="{colours}", label="{text}", weight={weight}];')
    for u, v in dict.fromkeys((u, v) for u, v in graph.edges() if isinstance(u, ParamNode)):
        if u in ids:
            lines.append(f"{ids[u]} -> {ids[v]} [style=dashed];")
    rows = "".join(  # the legend, three contributions a row
        "<tr>"
        + "".join(
            f'<td><font color="{colour[label]}">━━</font></td>'
            f'<td align="left">{html.escape(label)}</td>'
            for label in order[i : i + 3]
        )
        + "</tr>"
        for i in range(0, len(order), 3)
    )
    lines.append(
        f'label=<<table border="0" cellspacing="5">{rows}</table>>;'
        " labelloc=b; labeljust=l; fontname=Helvetica; fontsize=9;"
    )
    lines.append("}")
    return "\n".join(lines)


class SVG(str):
    """An SVG drawing, shown as a picture by Jupyter."""

    def _repr_svg_(self):
        return str(self)


def draw(graph, parameters: bool = True) -> SVG:
    """Draw the graph with graphviz, which must be installed (its ``dot`` program)."""
    dot = shutil.which("dot")
    if dot is None:
        raise RuntimeError("Drawing a graph needs graphviz: its `dot` program was not found.")
    svg = subprocess.run(
        [dot, "-Tsvg"], input=to_dot(graph, parameters), capture_output=True, text=True, check=True
    ).stdout
    return SVG(svg)


def to_mermaid(graph, parameters: bool = True) -> str:
    """The graph as a mermaid flowchart from left to right, as `draw` draws it: the same
    shapes, spaces, frames and labels, and a link of its colour per contribution."""
    shown = [node for node in graph if parameters or not isinstance(node, ParamNode)]
    ids = {node: f"n{i}" for i, node in enumerate(shown)}
    outputs = _outputs(graph)

    def declare(node):
        opening, closing = ("[/", "/]") if node.scalar else node.brackets
        space = _label(node, outputs)
        text = (node.name or type(node).__name__) + (
            f"<br/><small>{space}</small>" if space else ""
        )
        return f'{ids[node]}{opening}"{text}"{closing}'

    lines = ['%%{init: {"flowchart": {"curve": "linear"}}}%%', "flowchart LR"]
    pieces = frames(graph, shown)
    for k, piece in enumerate(pieces):
        lines.append(f'    subgraph frame{k} [" "]')
        lines += [f"        {declare(node)}" for node in shown if node in piece]
        lines += ["    end", f"    style frame{k} fill:#f7f8fa,stroke:#d5dae1"]
    framed = set().union(*pieces)
    lines += [f"    {declare(node)}" for node in shown if node not in framed]

    steps = annotations(graph)
    crossing, colour = lanes(graph)
    styles = []  # the links are numbered in order: those of the contributions come first
    for (u, v), labels_on in crossing.items():
        if u not in ids or v not in ids:
            continue
        text = ", ".join(sorted(steps[u, v]))
        for j, label in enumerate(labels_on):
            arrow = f'-->|"{text}"|' if text and j == 0 else "-->"
            lines.append(f"    {ids[u]} {arrow} {ids[v]}")
            styles.append(f"    linkStyle {len(styles)} stroke:{colour[label]},stroke-width:2px")
    for u, v in dict.fromkeys((u, v) for u, v in graph.edges() if isinstance(u, ParamNode)):
        if u in ids:
            lines.append(f"    {ids[u]} -.-> {ids[v]}")
    lines += styles
    for kind in dict.fromkeys(type(node) for node in shown):
        members = [ids[node] for node in shown if type(node) is kind]
        lines.append(f"    classDef {kind.__name__} fill:{kind.style[1]},stroke:#7f8c9d")
        lines.append(f"    class {','.join(members)} {kind.__name__}")
    return "\n".join(lines)
