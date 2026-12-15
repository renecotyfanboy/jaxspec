"""The drawing of a graph as a mermaid flowchart (`to_mermaid`)."""

from __future__ import annotations

import collections
import html

from itertools import pairwise

from .node import DataNode, Node, ParamNode, Reprojection
from .space import describe
from .walk import decisions, paths

PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2",
           "#7f7f7f", "#bcbd22", "#17becf"]  # fmt: skip
#: Node line; fill and line of the outputs and of the frames. Translucent fills read on light
#: and dark pages alike.
LINE, OUTPUT, FRAME = "#9aa5b1", ("#c9a2274d", "#c9a227"), ("#3b82f61f", "#c3d6ee")


def _label(node: Node) -> str:
    """The text that a node shows under its name: its space, and the space of its output."""
    space, output = describe(node.space), describe(node.output(node.space))
    if output and output != space:
        space = f"{space} → {output}" if space else output
    return space


def annotations(graph) -> tuple[dict, set]:
    """The annotations of a drawing: a dictionary ``{source: the grids it is evaluated on}``,
    and the edges on which `resolve` added a reprojection."""
    grids, reprojected = collections.defaultdict(dict), set()
    for _, path, space in decisions(graph):
        grids[path[0]][describe(space)] = None
        for u, between, v in zip(path, path[1:], path[2:]):
            if isinstance(between, Reprojection):
                reprojected.add((u, v))
    return {source: "on " + ", ".join(found) for source, found in grids.items()}, reprojected


def frames(graph, shown) -> dict:
    """The frame of each node, as given by `Node.frame`. A parameter takes the frame of the
    nodes that it feeds, when these nodes are all in the same frame."""
    found = {node: node.frame for node in shown if node.frame is not None}
    for node in shown:
        if isinstance(node, ParamNode):
            fed = {found.get(target) for target in graph.successors(node)}
            if len(fed) == 1 and None not in fed:
                found[node] = fed.pop()
    return found


def _name(node: Node, frame: str | None) -> str:
    """The name that a node shows: its name without the prefix of its frame, HTML-escaped."""
    name = node.name or type(node).__name__
    return html.escape(name.removeprefix(f"{frame}.") if frame else name)


class Lanes:
    """The coloured lines of a drawing. Each source has one line: a spectral model as a whole,
    or a source outside any spectral model. The class stores the lines drawn on each edge,
    and the number of lines that enter (`ins`) and leave (`outs`) each node. The paths of a
    source share the line of this source where they meet."""

    def __init__(self, graph):
        self.colour, edges = {}, collections.defaultdict(dict)
        for path in paths(graph).values():
            lane = path[0].frame or path[0]
            self.colour.setdefault(lane, PALETTE[len(self.colour) % len(PALETTE)])
            for u, v in pairwise(path):
                edges[u, v][lane] = None
        self.edges = {edge: list(on) for edge, on in edges.items()}
        self.ins, self.outs = collections.Counter(), collections.Counter()
        for (u, v), on in self.edges.items():
            self.outs[u] += len(on)
            self.ins[v] += len(on)


def to_mermaid(graph, parameters: bool = True) -> str:
    """Return the graph as a mermaid flowchart, drawn from left to right. Each source has one
    coloured line, each spectral model has a frame, the outputs are in the last column, and
    a lot is drawn as a stack.

    The drawing is best with mermaid ≥ 11.3 and the ELK layout (JupyterLab ≥ 4.4). Without
    ELK, the lines of an edge fan out.
    """
    shown = [node for node in graph if parameters or not isinstance(node, ParamNode)]
    ids = {node: f"n{i}" for i, node in enumerate(shown)}
    lanes = Lanes(graph)
    grids, reprojected = annotations(graph)
    framed = frames(graph, shown)

    def declare(node):
        # Two lines and one shape for every node, so one height: ELK spreads the links of a
        # side over its height, and those of a chain of nodes then stay straight. The lines
        # are not wrapped (wrappingWidth), which would make a box taller.
        note = grids.get(node) or _label(node) or "&nbsp;"
        text = f"{_name(node, framed.get(node))}<br/><small>{note}</small>"
        if isinstance(node, DataNode) and node.shape:  # a lot: a stack, of its shape
            text = text.replace("<small>", f"<small>{' × '.join(map(str, node.shape))} × ")
            return f'{ids[node]}@{{ shape: st-rect, label: "{text}" }}'
        return f'{ids[node]}("{text}")'

    # JupyterLab loads ELK only for a diagram that names it as its defaultRenderer.
    lines = ["---", "config:", "  layout: elk", "  flowchart:", "    defaultRenderer: elk"]
    lines += ["    wrappingWidth: 400", "---", "flowchart LR"]
    members = collections.defaultdict(list)
    for node in shown:
        if node in framed:
            members[framed[node]].append(node)
    # ELK lays the frames out in the reverse order of their declaration.
    for k, (frame, nodes) in reversed(list(enumerate(members.items()))):
        lines.append(f'    subgraph frame{k} ["{html.escape(frame)}"]')
        lines += [f"        {declare(node)}" for node in nodes]
        lines += ["    end", f"    style frame{k} fill:{FRAME[0]},stroke:{FRAME[1]}"]
    lines += [f"    {declare(node)}" for node in shown if node not in framed]

    links = []  # (link, its style if any): linkStyle numbers them in the order written
    for (u, v), on in lanes.edges.items():
        for lane in on:
            link = '---|"reprojected"|' if (u, v) in reprojected and lane == on[0] else "---"
            style = f"stroke:{lanes.colour[lane]},stroke-width:2px"
            links.append((f"{ids[u]} {link} {ids[v]}", style))
    feeds = [(u, v) for u, v in dict.fromkeys(graph.edges()) if isinstance(u, ParamNode)]
    links += [(f"{ids[u]} -.-> {ids[v]}", None) for u, v in feeds if u in ids]
    lines += [f"    {link}" for link, _ in links]
    # ELK puts each node in the column that makes the links the shortest: a source of a
    # short path ends up to the right, and an output to the left. A hidden node before the
    # first column, linked to each source of a spectral model by more links than leave it,
    # pulls them into that column; a hidden node after the last does the same for the
    # outputs. Hidden, the scaffold leaves no margin.
    starts = [node for node in shown if node in framed and node.source]
    ends = [node for node in shown if isinstance(node, DataNode)]
    scaffold = [f"    first ~~~ {ids[n]}" for n in starts for _ in range(lanes.outs[n] + 1)]
    scaffold += [f"    {ids[n]} ~~~ last" for n in ends for _ in range(lanes.ins[n] + 1)]
    hidden = ["first"] * bool(starts) + ["last"] * bool(ends)
    lines += [f'    {name}[" "]' for name in hidden] + scaffold
    lines += [f"    linkStyle {k} {style}" for k, (_, style) in enumerate(links) if style]
    if scaffold:  # numbered after the links written before it
        numbers = ",".join(str(len(links) + k) for k in range(len(scaffold)))
        lines.append(f"    linkStyle {numbers} display:none")
        lines.append("    classDef scaffold display:none")
        lines.append(f"    class {','.join(hidden)} scaffold")
    lines.append(f"    classDef default fill:transparent,stroke:{LINE}")
    alone = [node for node in shown if node.source and node not in framed]
    if alone:  # the sources outside the spectral models, in the colours of their frames
        lines.append(f"    classDef source fill:{FRAME[0]},stroke:{FRAME[1]}")
        lines.append(f"    class {','.join(ids[n] for n in alone)} source")
    if ends:
        lines.append(f"    classDef output fill:{OUTPUT[0]},stroke:{OUTPUT[1]},stroke-width:2px")
        lines.append(f"    class {','.join(ids[n] for n in ends)} output")
    return "\n".join(lines)
