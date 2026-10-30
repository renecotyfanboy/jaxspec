"""What notebooks show: treescope renderings with their figures, and drawings of graphs."""

import json

import equinox as eqx
import numpy as np
import numpyro.distributions as dist
import scipy.sparse
import treescope

from jaxspec.forward import RMF, Channels, EnergyGrid, Model, Observation
from jaxspec.graph import DiagonalNode, Param, Parametrised, _display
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
    text = treescope.render_to_text(arf)
    assert "factor=<np.ndarray float64(2067,)" in text and text.count(FIGURE) == 1
    assert treescope.render_to_text(obs).count(FIGURE) == 1

    # Nothing to draw: zero counts.
    assert FIGURE not in treescope.render_to_text(Observation.mock(obs.response, 1e3))
    for value in (obs, obs.response):
        treescope.render_to_html(value)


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


def test_mermaid_draws_a_link_per_contribution(observations):
    pn, mos1 = observations[:2]
    src = (Tbabs() * (Powerlaw() + Blackbodyrad())).named("src")
    model = Model().add(pn, src).add(mos1, src)
    mermaid = model.to_mermaid(parameters=False)
    parameters = set(model.parameters)

    assert mermaid.startswith('%%{init: {"flowchart": {"curve": "linear"}}}%%\nflowchart LR')
    assert all(f'"{n.name}' in mermaid for n in model.graph if n.name not in parameters)
    links = [line for line in mermaid.splitlines() if "-->" in line]
    paths = [e for e in model.graph.edges(keys=True) if e[0].name not in parameters]
    assert len(links) == len(paths)  # one link per contribution on each edge
    assert "subgraph frame1" in mermaid  # one frame per camera


def test_a_model_draws_its_graph_in_notebooks(observations):
    model = Model()
    model.add(observations[0], Powerlaw().named("src"))
    bundle = model._repr_mimebundle_()

    assert bundle["text/markdown"] == f"```mermaid\n{model.to_mermaid(parameters=False)}\n```"
