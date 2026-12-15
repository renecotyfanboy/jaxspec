"""Capture the 0.4 ``PileupModel`` numbers that the 0.5 ``Pileup`` effect must reproduce.

Run once on the 0.4 code (commit 08126b7), in the jaxspec-312 env, with the 0.4 sources
first on the path::

    git archive 08126b7 src | tar -x -C /tmp/jaxspec04
    PYTHONPATH=/tmp/jaxspec04/src python tests/_deferred/golden/capture_pileup.py --out tests/_deferred/golden

Writes ``pileup.npz``: a synthetic response on a uniform grid (pile-up assumes one), a
spectrum, and the expected counts of ``PileupModel.fold`` for a few sets of constants.
0.4 convolved circularly, so piled-up energies above the top of the grid came back at its
bottom: only ``confined``, a spectrum cut above ``cutoff`` keV that piles up nothing above
the grid, is still reproduced by 0.5. Not collected by pytest.
"""

# ruff: noqa: E402

import argparse

from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from flax import nnx

from jaxspec.model.instrument import PileupModel

EDGES = np.linspace(0.5, 10.5, 101)
CHANNELS = np.linspace(0.5, 10.5, 81)
EXPOSURE = 1e4

CASES = {
    "strong": dict(alpha=0.5, psf_frac=0.95, frame_time=3.2, frac_expo=1.0, num_regions=1.0,
                   g0=1.0, npiled=5, scale=1.0),
    "constants": dict(alpha=0.3, psf_frac=0.9, frame_time=1.6, frac_expo=0.8, num_regions=2.0,
                      g0=0.9, npiled=3, scale=1.0),
    "faint": dict(alpha=0.5, psf_frac=0.95, frame_time=3.2, frac_expo=1.0, num_regions=1.0,
                  g0=1.0, npiled=5, scale=1e-4),
    "confined": dict(alpha=0.5, psf_frac=0.95, frame_time=3.2, frac_expo=1.0, num_regions=1.0,
                     g0=1.0, npiled=5, scale=2.0, cutoff=2.0),
}  # fmt: skip


class Native(PileupModel):
    """The model integrated on the response grid itself: no resampling."""

    def _redistribute_to_native(self, spectrum, cache, eval_energies):
        return spectrum


def response():
    e_low, e_high = EDGES[:-1], EDGES[1:]
    centre = 0.5 * (e_low + e_high)
    area = 400.0 * np.exp(-(np.log(centre / 1.5) ** 2) / 0.8) + 50.0
    c_low, c_high = CHANNELS[:-1], CHANNELS[1:]
    c_centre = 0.5 * (c_low + c_high)
    sigma = 0.08 * np.sqrt(centre)
    matrix = np.exp(-0.5 * ((c_centre[:, None] - centre[None, :]) / sigma[None, :]) ** 2)
    matrix /= matrix.sum(axis=0, keepdims=True)
    grouping = np.kron(np.eye(c_centre.size // 2), np.ones((1, 2)))
    return e_low, e_high, area, matrix, grouping


def spectrum(e_low, e_high, area):
    """A power law, normalised to 0.2 counts/s through the area."""
    flux = (e_low**-0.7 - e_high**-0.7) / 0.7
    return flux * 0.2 / np.sum(area * flux)


def main(out: Path):
    e_low, e_high, area, matrix, grouping = response()
    flux = spectrum(e_low, e_high, area)
    cache = {
        "in_energies": jnp.stack([e_low, e_high]),
        "area": jnp.asarray(area),
        "redistribution": jnp.asarray(matrix),
        "grouping": jnp.asarray(grouping),
        "exposure": EXPOSURE,
    }
    arrays = dict(
        e_low=e_low, e_high=e_high, area=area, redistribution=matrix, grouping=grouping,
        channels=CHANNELS, exposure=np.float64(EXPOSURE), flux=flux,
    )  # fmt: skip
    for case, c in CASES.items():
        model = Native(
            frac_expo=c["frac_expo"],
            frame_time=c["frame_time"],
            num_regions=c["num_regions"],
            g0=c["g0"],
            npiled=c["npiled"],
        )
        model.alpha = nnx.Param(jnp.asarray(c["alpha"]))
        model.psf_frac = nnx.Param(jnp.asarray(c["psf_frac"]))
        kept = e_high <= c.get("cutoff", np.inf)
        counts = model.fold(jnp.asarray(c["scale"] * flux * kept), cache, cache["in_energies"])
        for key, value in c.items():
            arrays[f"{case}/{key}"] = np.float64(value)
        arrays[f"{case}/counts"] = np.asarray(counts)
    np.savez(out / "pileup.npz", **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    main(parser.parse_args().out)
