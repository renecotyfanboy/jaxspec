import json

import numpy as np
import numpyro.distributions as dist
import scipy.sparse
import treescope

from jaxspec.forward import Channels, Instrument, Model, Observation
from jaxspec.forward.grid import EnergyGrid
from jaxspec.forward.response import RMF
from jaxspec.model import ConstantGain, Counts, _display
from jaxspec.model.additive import Blackbodyrad, Powerlaw
from jaxspec.model.multiplicative import Tbabs
from jaxspec.model.node import Param

FIGURE = "<Arrayviz rendering>"  # what an arrayviz figure shows in text mode


def test_spectral_model_renders_its_components_and_parameters():
    model = (Tbabs(nh=dist.Uniform(0.0, 1.0)) * (Powerlaw() + Blackbodyrad())).named("src")
    text = treescope.render_to_text(model)

    assert "name='src'" in text
    assert "'powerlaw_1': Powerlaw(" in text
    assert "nh=Param(1.0, Uniform(low=0.0, high=1.0))" in text
    assert "_energy" not in text  # lookup tables stay hidden


def test_array_parameters_are_summarised(observations):
    obs = observations[0]
    bkg = Observation.from_file(obs.background_file, response=obs.response, name="PN_bkg")
    model = Model()
    model.add(obs, Powerlaw().named("src"))
    model.add_background(obs, bkg, None)

    text = repr(model.parameters)
    assert "'src.powerlaw_1.alpha': Param(1.7)," in text
    assert "'PN_background.counts': Param(" in text
    assert "Exponential(" in text and f"<np.ndarray float64({len(obs.groups)},)" in text

    for node in model.graph:
        treescope.render_to_text(node)
        treescope.render_to_html(node)


def test_distribution_arguments_are_rendered():
    text = treescope.render_to_text(Param(np.ones(50), dist.Normal(np.zeros(50), 1.0)))

    assert text.startswith("Param(")
    assert "Normal(" in text and "loc=# np.ndarray float64(50,)" in text
    assert treescope.render_to_text(Param(2.0, fixed=True)) == "Param(2.0, fixed)"


def test_counts_and_response_come_with_figures(observations):
    obs = observations[0]
    rmf, arf = obs.response.rmf, obs.response.arf

    text = treescope.render_to_text(rmf)
    assert "redistribution=<csr_array float32(4096, 2067) nnz:" in text
    assert "# log10 of the matrix" in text and text.count(FIGURE) == 1
    text = treescope.render_to_text(arf)
    assert "area=<np.ndarray float64(2067,)" in text and text.count(FIGURE) == 1
    assert treescope.render_to_text(obs).count(FIGURE) == 1
    assert treescope.render_to_text(Counts(obs.grouped_counts * 1.0, obs.groups)).count(FIGURE)

    # Nothing to draw: zero counts, or a single value.
    assert FIGURE not in treescope.render_to_text(Observation.mock(obs.response, 1e3))
    assert FIGURE not in treescope.render_to_text(Counts(1.0, obs.groups))

    for value in (obs, obs.response):
        treescope.render_to_html(value)


def test_a_failing_figure_does_not_hide_the_node(observations, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("no figure")

    monkeypatch.setattr(_display, "matrix", fail)
    text = treescope.render_to_text(observations[0].response.rmf)

    assert "redistribution=<csr_array" in text
    assert "<figure: RuntimeError('no figure')>" in text


def test_long_spectra_are_gathered_in_blocks():
    edges = np.geomspace(0.1, 10.0, 1001)
    groups = Channels(np.arange(1000), edges[:-1], edges[1:])
    text = treescope.render_to_text(Counts(np.ones(1000), groups))

    assert "# counts [counts], log scale, summed over" in text and FIGURE in text
    blocks = _display._log_blocks(edges[1:], 100)
    assert blocks[0] == 0 and np.all(np.diff(blocks) >= 0)
    assert set(np.unique(blocks)) == set(range(blocks[-1] + 1))  # no empty block


def test_channels_in_decreasing_energy_are_drawn():
    """Gratings list their channels from high to low energy: the figures are the same."""
    edges = np.geomspace(0.35, 2.5, 301)
    low, high = edges[:-1], edges[1:]
    down = Channels(np.arange(300), low[::-1].copy(), high[::-1].copy())
    text = treescope.render_to_text(Counts(np.arange(300.0), down))
    assert FIGURE in text and "<figure:" not in text

    bounds = _display._block_bounds(_display._log_blocks(high, 100), low, high)
    blocks = _display._log_blocks(down.e_max, 100)
    np.testing.assert_array_equal(_display._block_bounds(blocks, down.e_min, down.e_max), bounds)

    grid = EnergyGrid.from_edges(edges[:41])
    channels = Channels(np.arange(40), grid.e_low[::-1].copy(), grid.e_high[::-1].copy())
    rmf = RMF(grid=grid, channels=channels, redistribution=scipy.sparse.csr_array(np.eye(40)[::-1]))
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
    html = treescope.render_to_html(Counts(np.array([5.0, 0.0, 3.0]), groups), compressed=False)

    assert json.dumps("≤ 0 counts") in html  # the label of the bottom row, as embedded


def test_mermaid_draws_models_and_instruments_with_their_parts(observations, tmp_path):
    pn, mos1 = observations[:2]
    src = Powerlaw().named("src")
    model = Model()
    model.add(pn, src)
    model.add(mos1, src, Instrument(mos1.response, ConstantGain(), name="MOS1_cal"))
    expected = """flowchart LR
    subgraph n0 ["src"]
        n0_0("Powerlaw (1)")
    end
    n1[["PN_response"]]
    n2[/"PN_exposure"/]
    n3[("PN")]
    subgraph n4 ["MOS1_cal"]
        n4_0("ConstantGain (1)")
    end
    n5[/"MOS1_exposure"/]
    n6[("MOS1")]
    n0_0 --> n1
    n0_0 --> n4
    n1 --> n2
    n2 --> n3
    n4 --> n5
    n5 --> n6"""

    assert model.to_mermaid() == expected
    assert model.to_mermaid(tmp_path / "model.mmd") is None
    assert (tmp_path / "model.mmd").read_text() == expected + "\n"


def test_mermaid_draws_one_arrow_per_pair_of_nodes_and_escapes_names(observations):
    obs = observations[0]
    model = Model()
    model.add(obs, (Tbabs() * Powerlaw()).named('say "hi"'))
    model.add(obs, Blackbodyrad().named("bb"))  # the same response and exposure
    mermaid = model.to_mermaid()

    assert 'subgraph n0 ["say #quot;hi#quot;"]' in mermaid
    assert "n0_1 --> n2" in mermaid and "n1_0 --> n2" in mermaid  # from the product, from bb
    assert mermaid.count(" --> ") == 2 + 2 + 2  # inside the model, into the response, after


def test_mermaid_draws_the_background_recipes(observations):
    obs = observations[0]
    bkg = Observation.from_file(obs.background_file, response=obs.response, name="PN_bkg")
    model = Model()
    model.add(obs, Powerlaw().named("src"))
    model.add_background(obs, bkg, None)
    mermaid = model.to_mermaid()

    assert '(["PN_background"])' in mermaid and '[/"PN_background_ratio"/]' in mermaid
    assert '[("PN")]' in mermaid and '[("PN_bkg")]' in mermaid


def test_a_model_draws_its_graph_in_notebooks(observations):
    model = Model()
    model.add(observations[0], Powerlaw().named("src"))
    bundle = model._repr_mimebundle_()

    assert bundle["text/markdown"] == f"```mermaid\n{model.to_mermaid()}\n```"
