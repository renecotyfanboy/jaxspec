"""What notebooks show: treescope renderings with their figures, and drawings of graphs."""

import collections
import json
import re

import equinox as eqx
import matplotlib.pyplot as plt
import numpy as np
import numpyro.distributions as dist
import scipy.sparse
import treescope

from jaxspec.forward import ARF, RMF, Model, Observation
from jaxspec.graph import Channels, DiagonalNode, EnergyGrid, Param, Parametrised, _display
from jaxspec.model.additive import Blackbodyrad, Powerlaw
from jaxspec.model.multiplicative import Tbabs

FIGURE = "<Arrayviz rendering>"  # what an arrayviz figure shows in text mode


class Spectrum(Parametrised):
    """Counts per group, drawn under them as observations draw theirs."""

    values: np.ndarray
    groups: Channels = eqx.field(static=True)

    def _treescope_figures(self):
        groups = self.groups
        return {
            "values": lambda: _display.spectrum(
                self.values, groups.e_min, groups.e_max, "counts", "counts"
            )
        }


def test_spectral_model_renders_its_components_and_parameters():
    model = (Tbabs(nh=dist.Uniform(0.0, 1.0)) * (Powerlaw() + Blackbodyrad())).named("src")
    text = treescope.render_to_text(model)

    assert "name='src'" in text
    assert "'powerlaw_1': Powerlaw(" in text
    assert "nh=Param(1.0, Uniform(low=0.0, high=1.0))" in text
    assert "_energy" not in text  # lookup tables stay hidden


def test_every_node_of_a_model_renders(observations):
    obs = observations[0]
    tilt = DiagonalNode(
        "tilt", Param(np.ones(len(obs.channels)), dist.Normal(1.0, 0.1)), obs.channels
    )
    model = Model().add(obs, Powerlaw().named("src"), tilt)

    for node in model.graph:
        treescope.render_to_text(node)
        treescope.render_to_html(node)
    assert "Normal(" in treescope.render_to_text(model.parameters["tilt.factor"])


def test_distribution_arguments_are_rendered():
    text = treescope.render_to_text(Param(np.ones(50), dist.Normal(np.zeros(50), 1.0)))

    assert text.startswith("Param(")
    assert "Normal(" in text and "loc=# np.ndarray float64(50,)" in text
    assert treescope.render_to_text(Param(2.0, fixed=True)) == "Param(2.0, fixed)"


def test_counts_and_response_come_with_figures(observations):
    obs = observations[0]
    rmf, arf = obs.response.rmf, obs.response.arf

    text = treescope.render_to_text(rmf)
    assert "sparse=<csr_array float32(4096, 2067) nnz:" in text
    assert "# log10 of the matrix" in text and text.count(FIGURE) == 1
    assert "matrix=" not in text  # no dense copy to show
    text = treescope.render_to_text(arf)
    assert "factor=<np.ndarray float64(2067,)" in text and text.count(FIGURE) == 1
    assert treescope.render_to_text(obs).count(FIGURE) == 1

    # Nothing to draw: zero counts.
    assert FIGURE not in treescope.render_to_text(Observation.mock(obs.response, 1e3))
    for value in (obs, obs.response):
        treescope.render_to_html(value)


def test_the_areas_of_a_lot_are_shown_together(observations):
    one = observations[0].response.arf
    arf = ARF(one.grid, np.linspace(1.0, 0.5, 3)[:, None] * one.area)  # an area per observation
    text = treescope.render_to_text(arf)
    figure = plt.figure()
    arf.plot()

    assert "factor=<np.ndarray float64(3, 2067)" in text and text.count(FIGURE) == 1
    assert "# effective area, mean of 3 [cm²]" in text
    assert len(figure.axes[0].patches) == 3
    plt.close(figure)


def test_a_failing_figure_does_not_hide_the_node(observations, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("no figure")

    monkeypatch.setattr(_display, "matrix", fail)
    text = treescope.render_to_text(observations[0].response.rmf)

    assert "sparse=<csr_array" in text
    assert "<figure: RuntimeError('no figure')>" in text


def test_long_spectra_are_gathered_in_blocks():
    edges = np.geomspace(0.1, 10.0, 1001)
    groups = Channels(np.arange(1000), edges[:-1], edges[1:])
    text = treescope.render_to_text(Spectrum(np.ones(1000), groups))

    assert "# counts [counts], log scale, summed over" in text and FIGURE in text
    blocks = _display._log_blocks(edges[1:], 100)
    assert blocks[0] == 0 and np.all(np.diff(blocks) >= 0)
    assert set(np.unique(blocks)) == set(range(blocks[-1] + 1))  # no empty block


def test_channels_in_decreasing_energy_are_drawn():
    """Gratings list their channels from high to low energy: the figures are the same."""
    edges = np.geomspace(0.35, 2.5, 301)
    low, high = edges[:-1], edges[1:]
    down = Channels(np.arange(300), low[::-1].copy(), high[::-1].copy())
    text = treescope.render_to_text(Spectrum(np.arange(300.0), down))
    assert FIGURE in text and "<figure:" not in text

    bounds = _display._block_bounds(_display._log_blocks(high, 100), low, high)
    blocks = _display._log_blocks(down.e_max, 100)
    np.testing.assert_array_equal(_display._block_bounds(blocks, down.e_min, down.e_max), bounds)

    grid = EnergyGrid.from_edges(edges[:41])
    channels = Channels(np.arange(40), grid.e_low[::-1].copy(), grid.e_high[::-1].copy())
    rmf = RMF(grid, channels, scipy.sparse.csr_array(np.eye(40)[::-1]))
    text = treescope.render_to_text(rmf)
    assert FIGURE in text and "<figure:" not in text


def test_the_step_outline_joins_the_bins():
    bins, outline = _display._step(np.array([0, 2, 1]), 3, width=2)

    np.testing.assert_array_equal(bins, [0, 0, 1, 1, 2, 2])
    expected = [
        [1, 1, 1, 0, 0, 0],
        [1, 0, 1, 0, 1, 1],
        [1, 0, 1, 1, 1, 1],
    ]
    np.testing.assert_array_equal(outline, np.array(expected, dtype=bool))


def test_values_that_are_not_positive_lie_on_a_row_of_their_own():
    groups = Channels(np.arange(3), np.array([1.0, 2.0, 3.0]), np.array([2.0, 3.0, 4.0]))
    html = treescope.render_to_html(Spectrum(np.array([5.0, 0.0, 3.0]), groups), compressed=False)

    assert json.dumps("≤ 0 counts") in html  # the label of the bottom row, as embedded


def test_mermaid_draws_a_link_per_source_on_each_edge(observations):
    pn, mos1 = observations[:2]
    src = (Tbabs() * (Powerlaw() + Blackbodyrad())).named("src")
    model = Model().add(pn, src).add(mos1, src)
    mermaid = model.to_mermaid(parameters=False)
    parameters = set(model.parameters)
    shown = [n for n in model.graph if n.name not in parameters]

    header = mermaid[: mermaid.index("flowchart LR")]  # the ELK layout, labels unwrapped
    assert "  layout: elk\n" in header and "    wrappingWidth: 400\n" in header
    assert "    defaultRenderer: elk\n" in header  # what JupyterLab looks for to load ELK
    links = [line for line in mermaid.splitlines() if " --- " in line]
    edges = {(u, v) for u, v in model.graph.edges() if u.name not in parameters}
    assert len(links) == len(edges)  # one source: one link on each edge
    # The nodes of the model in its frame, under their own name; the outputs apart.
    assert mermaid.count("subgraph") == 1 and 'subgraph frame0 ["src"]' in mermaid
    assert '("tbabs_1<br/>' in mermaid and "src.tbabs_1" not in mermaid
    # Two lines and one shape for every node, so one height: ELK keeps the links straight.
    nodes = [line for line in mermaid.splitlines() if re.match(r"\s+n\d+\(", line)]
    assert len(nodes) == len(shown) and all(line.endswith('</small>")') for line in nodes)
    assert all(f'"{n.name}' in mermaid for n in shown if n.frame is None)
    drawn_apart = mermaid.splitlines()[-1].split()  # class <the two cameras> output
    assert drawn_apart[0] == "class" and drawn_apart[2] == "output"
    assert len(drawn_apart[1].split(",")) == 2


def test_the_contributions_of_a_source_share_its_line(observations):
    pn, mos1 = observations[:2]
    src = (Tbabs() * (Powerlaw() + Blackbodyrad())).named("src")
    model = Model().add(pn, src).add(mos1, src).add(pn, Powerlaw().named("other"))
    mermaid = model.to_mermaid(parameters=False)

    names = dict(re.findall(r'(n\d+)\("([^<"]+)<br/>', mermaid))
    colours = re.findall(r"linkStyle \d+ stroke:(#\w+)", mermaid)
    lines = collections.defaultdict(list)  # {(from, to): [the colour of each link]}
    for (u, v), colour in zip(re.findall(r"(n\d+) --- (n\d+)", mermaid), colours):
        lines[names[u], names[v]].append(colour)
    # The two components of src meet in tbabs_1 and go on as one line, which splits towards
    # each camera; the line of other, in a colour of its own, goes beside it into PN.
    (blue,) = lines["tbabs_1", "PN_arf"]
    assert [lines[u, v] for u, v in lines if v == "tbabs_1"] == [[blue], [blue]]
    assert lines["tbabs_1", "MOS1_arf"] == lines["MOS1_grouping", "MOS1"] == [blue]
    (orange,) = set(lines["PN_grouping", "PN"]) - {blue}
    assert sorted(lines["PN_grouping", "PN"]) == sorted([blue, orange])


def test_a_lot_is_drawn_as_a_stack_of_its_shape(observations):
    pn = observations[0]
    model = Model()
    model.add(model.lot([pn, pn, pn], name="trio"), Powerlaw().named("src"))
    mermaid = model.to_mermaid(parameters=False)

    stack = r'n\d+@\{ shape: st-rect, label: "trio<br/><small>3 × \d+ groups</small>" \}'
    assert re.search(stack, mermaid)
    assert '("PN<br/>' not in mermaid  # the lot, not its observations


def test_the_sources_of_the_models_and_the_outputs_have_their_columns(observations):
    pn, mos1 = observations[:2]
    src = (Tbabs() * (Powerlaw() + Blackbodyrad())).named("src")
    model = Model().add(pn, src).add(mos1, src)
    mermaid = model.to_mermaid(parameters=False)

    # Hidden links pull the two sources, of one line each, into the first column, and the
    # two cameras, of one line each, into the last: one link more than their lines.
    assert mermaid.count("first ~~~ n") == mermaid.count(" ~~~ last") == 2 * 2
    links = sum(" --- " in line for line in mermaid.splitlines())
    hidden = ",".join(str(k) for k in range(links, links + 8))  # numbered after the lines
    assert f"linkStyle {hidden} display:none" in mermaid
    assert "class first,last scaffold" in mermaid


def test_a_model_draws_its_graph_in_notebooks(observations):
    model = Model()
    model.add(observations[0], Powerlaw().named("src"))
    bundle = model._repr_mimebundle_()

    assert bundle["text/markdown"] == f"```mermaid\n{model.to_mermaid(parameters=False)}\n```"
