"""Helper functions to deal with the graph logic within model building"""

import re


def increment_name(name: str, used_names: set):
    """
    Return ``name``, or, when it is used, the first free name obtained by incrementing
    its ``_<number>`` suffix (``powerlaw_1`` -> ``powerlaw_2``).

    Parameters:
        name: The name to increment.
        used_names: The set of names that are already used.
    """
    base_name, suffix = re.match(r"(.*?)(?:_(\d+))?$", name).groups()
    number = int(suffix) if suffix else 1

    new_name = name
    while new_name in used_names:
        number += 1
        new_name = f"{base_name}_{number}"

    return new_name


_OPERATIONS = {"add_operation": "+", "mul_operation": "×"}


def mermaid_label(text: str) -> str:
    """``text`` as a quoted mermaid label, with its quotes and angle brackets escaped."""
    for char, code in [('"', "#quot;"), ("<", "#lt;"), (">", "#gt;")]:
        text = text.replace(char, code)
    return f'"{text}"'


def part_label(name: str, part) -> str:
    """How a component or an effect named ``name`` is drawn: ``Powerlaw (1)`` for
    ``powerlaw_1``, ``Powerlaw (hard)`` for ``hard``."""
    cls = type(part).__name__
    return f"{cls} ({name.removeprefix(f'{cls.lower()}_')})"


def spectral_model_mermaid(model, prefix: str) -> tuple[list[str], str]:
    """The nodes and arrows of a spectral model in mermaid syntax, output node aside, with
    ids ``<prefix><n>``; and the id of the node its spectrum leaves from."""
    graph = model.graph
    ids = {node: f"{prefix}{i}" for i, node in enumerate(n for n in graph if n != "out")}
    lines = []
    for node, node_id in ids.items():
        data = graph.nodes[node]
        if data["type"] in _OPERATIONS:
            lines.append(f"{node_id}{{{mermaid_label(_OPERATIONS[data['type']])}}}")
        else:
            label = part_label(data["name"], model.components[data["name"]])
            lines.append(f"{node_id}({mermaid_label(label)})")
    lines += [f"{ids[u]} --> {ids[v]}" for u, v in graph.edges() if v != "out"]
    return lines, ids[next(graph.predecessors("out"))]
