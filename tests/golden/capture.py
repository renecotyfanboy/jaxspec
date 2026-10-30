"""Capture the 0.4 reference numbers that the 0.5 graph rewrite must reproduce.

Run once on the 0.4 code (commit 08126b7), in the jaxspec-312 env::

    MPLBACKEND=Agg python tests/golden/capture.py --out tests/golden

Writes ``golden.npz`` (every array, flat keys) and ``names.json`` (the 0.4 -> 0.5 name
map of the forward cases). Not collected by pytest. Deleted once 0.5.0 declares parity.
"""

# ruff: noqa: E402

import argparse
import inspect
import json
import sys
import tempfile

from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist

from flax import nnx
from numpyro.handlers import seed, substitute, trace
from numpyro.infer import log_likelihood

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tests/ (write_table)

from test_tabulated import write_table

from jaxspec.data.util import load_example_obsconf, load_example_pha
from jaxspec.fit import BayesianModel, TiedParameter
from jaxspec.model.abc import SpectralModel
from jaxspec.model.additive import APEC, Additiveconstant, Blackbodyrad, Gauss, Powerlaw
from jaxspec.model.background import BackgroundWithError, SubtractedBackground
from jaxspec.model.instrument import ConstantGain, ConstantShift, InstrumentModel
from jaxspec.model.list import additive_components, multiplicative_components
from jaxspec.model.multiplicative import Tbabs
from jaxspec.model.tabulated import ATable, ETable, MTable

SEED = 20260925
GRID = np.geomspace(0.3, 10.0, 401)
OBS = ("PN", "MOS1", "MOS2")


def _no_args(cls) -> bool:
    return all(
        p.default is not p.empty or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        for p in list(inspect.signature(cls.__init__).parameters.values())[1:]
    )


def _params(model) -> dict[str, float]:
    """Flat ``{relative path: default value}`` of a model's parameters."""
    pure = nnx.to_pure_dict(nnx.split(model, nnx.Param, ...)[1])
    flat = {}

    def walk(tree, prefix):
        for key, value in tree.items():
            path = f"{prefix}{key}"
            if isinstance(value, dict):
                walk(value, f"{path}.")
            else:
                flat[path] = np.asarray(value, dtype=float)

    walk(pure, "")
    return flat


def _draw(defaults, rng) -> dict[str, np.ndarray]:
    """A perturbed parameter set: x(0.8..1.2) around non-zero defaults, 0..0.05 at zero."""
    return {
        k: v * rng.uniform(0.8, 1.2) if np.any(v != 0) else 0.05 * rng.uniform(0, 1) + 0 * v
        for k, v in defaults.items()
    }


def _capture_model(out, name, model, e_low, e_high, rng):
    defaults = _params(model)
    for i, values in enumerate([defaults] + [_draw(defaults, rng) for _ in range(3)]):
        flux = model.photon_flux(e_low, e_high, params=values)
        out[f"models/{name}/{i}/flux"] = np.asarray(flux)
        for key, value in values.items():
            out[f"models/{name}/{i}/params/{key}"] = np.asarray(value)
        branches = model.photon_flux(e_low, e_high, params=values, split_branches=True)
        for branch, value in branches.items():
            out[f"models/{name}/{i}/branches/{branch}"] = np.asarray(value)


def _tables(directory: Path) -> dict[str, Path]:
    """Three deterministic OGIP tables (additive, multiplicative, exponential)."""
    rng = np.random.default_rng(SEED)
    edges = np.geomspace(0.2, 12.0, 121)
    specs = [
        {"name": "logxi", "method": 1, "values": [1.0, 10.0, 100.0], "initial": 10.0},
        {"name": "gamma", "method": 0, "values": [1.5, 2.0, 2.5, 3.0], "initial": 2.0},
    ]
    shape = (3 * 4, len(edges) - 1)
    paths = {}
    for kind, additive, spectra in [
        ("atable", True, rng.uniform(0.1, 1.0, shape) * np.diff(edges)),
        ("mtable", False, rng.uniform(0.2, 1.0, shape)),
        ("etable", False, rng.uniform(0.0, 2.0, shape)),
    ]:
        path = directory / f"{kind}.fits"
        write_table(
            path,
            param_specs=specs,
            energ_lo=edges[:-1],
            energ_hi=edges[1:],
            spectra=spectra,
            additive=additive,
            redshift=True,
        )
        paths[kind] = path
    return paths


def capture_models(out):
    rng = np.random.default_rng(SEED)
    e_low, e_high = jnp.asarray(GRID[:-1]), jnp.asarray(GRID[1:])

    for name, cls in sorted(additive_components.items()):
        if name == "APEC" or not _no_args(cls):
            continue
        _capture_model(out, name, SpectralModel.from_component(cls()), e_low, e_high, rng)

    for name, cls in sorted(multiplicative_components.items()):
        if not _no_args(cls):
            continue
        _capture_model(
            out, f"{name}*Additiveconstant", cls() * Additiveconstant(), e_low, e_high, rng
        )

    p = Powerlaw()
    t = Tbabs()
    sub = Tbabs() * Powerlaw()
    composites = {
        "tbabs*(powerlaw+blackbodyrad)": Tbabs() * (Powerlaw() + Blackbodyrad()),
        "p+p": p + p,
        "t*powerlaw+t*gauss": t * Powerlaw() + t * Gauss(),
        "sub+sub": sub + sub,
    }
    for name, model in composites.items():
        _capture_model(out, name, model, e_low, e_high, rng)

    pn = load_example_obsconf("NGC7793_ULX4_PN")
    pn_low, pn_high = (jnp.asarray(x) for x in pn.in_energies)
    for broadening in (False, True):
        for abundances, prefix in [("fixed", ""), ("free", "v"), ("all", "vv")]:
            name = f"{'b' if broadening else ''}{prefix}apec"
            model = SpectralModel.from_component(APEC(broadening=broadening, abundances=abundances))
            _capture_model(out, name, model, pn_low, pn_high, rng)

    with tempfile.TemporaryDirectory() as tmp:
        paths = _tables(Path(tmp))
        tables = {
            "atable": SpectralModel.from_component(ATable(paths["atable"])),
            "mtable*Additiveconstant": MTable(paths["mtable"]) * Additiveconstant(),
            "etable*Additiveconstant": ETable(paths["etable"]) * Additiveconstant(),
        }
        for name, model in tables.items():
            _capture_model(out, name, model, e_low, e_high, rng)


def capture_responses(out):
    rng = np.random.default_rng(SEED)
    obsconfs = load_example_obsconf("NGC7793_ULX4_ALL")
    phas = load_example_pha("NGC7793_ULX4_ALL")
    for name, obsconf in obsconfs.items():
        # Parity condition of the background cases: no group mixes good and bad channels.
        grouping = np.asarray(phas[name].grouping.data.todense(), dtype=float)
        bad = np.asarray(phas[name].quality.data) != 0
        mixed = (grouping @ bad > 0) & (grouping @ ~bad > 0)
        assert not mixed.any(), f"{name}: a group mixes good and bad channels"

        tm = np.asarray(obsconf.transfer_matrix.data.todense())
        e_low, e_high = obsconf.in_energies
        probes = [((e_low + e_high) / 2) ** -1.7 * (e_high - e_low), rng.uniform(0, 1, e_low.size)]
        out[f"responses/{name}/shape"] = np.asarray(tm.shape)
        out[f"responses/{name}/nnz"] = np.asarray(np.count_nonzero(tm))
        for i, probe in enumerate(probes):
            out[f"responses/{name}/probe_{i}"] = probe
            out[f"responses/{name}/tm_probe_{i}"] = tm @ probe
        out[f"responses/{name}/in_energies"] = obsconf.in_energies
        out[f"responses/{name}/out_energies"] = obsconf.out_energies
        out[f"responses/{name}/exposure"] = np.asarray(obsconf.exposure.data)
        for field in ("folded_counts", "folded_background", "folded_backratio"):
            out[f"responses/{name}/{field}"] = np.asarray(getattr(obsconf, field).data)


def half(x):
    """The tie of case C6 (0.5: ``Link(half, alpha)``)."""
    return 0.5 * x


SHARED = {
    "spectrum.powerlaw_1.alpha": dist.Uniform(0, 5),
    "spectrum.powerlaw_1.norm": dist.LogUniform(1e-5, 1e-2),
    "spectrum.blackbodyrad_1.kT": dist.Uniform(0, 5),
    "spectrum.blackbodyrad_1.norm": dist.LogUniform(1e-2, 1e2),
    "spectrum.tbabs_1.nh": dist.Uniform(0, 1),
}
FIXED = {
    "spectrum.powerlaw_1.alpha": 1.7,
    "spectrum.powerlaw_1.norm": 3e-4,
    "spectrum.blackbodyrad_1.kT": 0.7,
    "spectrum.blackbodyrad_1.norm": 10.0,
    "spectrum.tbabs_1.nh": 0.2,
}


def _cases(obsconfs):
    grid_lo = min(float(o.in_energies[0].min()) for o in obsconfs.values())
    grid_hi = max(float(o.in_energies[1].max()) for o in obsconfs.values())
    energy_grid = np.geomspace(0.8 * grid_lo, 1.2 * grid_hi, 3000)

    def calib():
        return InstrumentModel(gain=ConstantGain(), shift=ConstantShift())

    tied = {k: v for k, v in SHARED.items() if k != "spectrum.blackbodyrad_1.kT"}
    tied["spectrum.blackbodyrad_1.kT"] = TiedParameter("spectrum.powerlaw_1.alpha", half)

    return {
        "C1": (dict(prior=SHARED), FIXED),
        "C2": (
            dict(
                prior=SHARED
                | {
                    "instrument.gain.factor[*]": dist.Uniform(0.8, 1.2),
                    "instrument.shift.offset[*]": dist.Uniform(-0.05, 0.05),
                },
                instrument_model={"PN": None, "MOS1": calib(), "MOS2": calib()},
            ),
            FIXED
            | {
                "forward.instrument.MOS1.gain.factor": 1.05,
                "forward.instrument.MOS2.gain.factor": 0.95,
                "forward.instrument.MOS1.shift.offset": 0.01,
                "forward.instrument.MOS2.shift.offset": -0.02,
            },
        ),
        "C3": (
            dict(
                prior=SHARED | {"instrument.shift.offset": dist.Uniform(-0.05, 0.05)},
                instrument_model={"PN": InstrumentModel(shift=ConstantShift())},
                energy_grid=energy_grid,
            ),
            FIXED | {"instrument.shift.offset": 0.02},
        ),
        "C5a": (dict(prior=SHARED, background_model=SubtractedBackground()), FIXED),
        "C5b": (
            dict(prior=SHARED, background_model=BackgroundWithError()),
            FIXED
            | {
                f"forward.background.{name}.countrate": np.asarray(o.folded_background.data) + 1.0
                for name, o in obsconfs.items()
            },
        ),
        "C6": (
            dict(prior=tied),
            {k: v for k, v in FIXED.items() if k != "spectrum.blackbodyrad_1.kT"},
        ),
    }


def _rates(bm, theta):
    tr = trace(substitute(seed(bm.numpyro_model, 0), data=theta)).get_trace()
    rates = {}
    for site, record in tr.items():
        if record["type"] == "sample" and record["is_observed"]:
            fn = record["fn"]
            while not hasattr(fn, "rate"):
                fn = fn.base_dist
            rates[site] = np.asarray(fn.rate)
    return rates


def capture_forward(out):
    obsconfs = load_example_obsconf("NGC7793_ULX4_ALL")
    spectral_model = Tbabs() * (Powerlaw() + Blackbodyrad())

    for case, (kwargs, fixed) in _cases(obsconfs).items():
        bm = BayesianModel(spectral_model, observations=obsconfs, **kwargs)
        draws = bm.prior_samples(jax.random.key(SEED), num_samples=2)
        points = [{k: jnp.asarray(v) for k, v in fixed.items()}] + [
            {k: draws[k][i] for k in bm.parameter_names} for i in range(2)
        ]
        for i, theta in enumerate(points):
            prefix = f"forward/{case}/{i}"
            for key, value in theta.items():
                out[f"{prefix}/theta/{key}"] = np.asarray(value)
            for site, rate in _rates(bm, theta).items():
                out[f"{prefix}/rate/{site}"] = rate
            out[f"{prefix}/log_posterior"] = np.asarray(bm.log_posterior_prob(theta))
            per_site = log_likelihood(bm.numpyro_model, {k: v[None] for k, v in theta.items()})
            for site, value in per_site.items():
                out[f"{prefix}/loglik/{site}"] = np.asarray(value.sum())

    for name, obsconf in obsconfs.items():
        out[f"forward/counts/{name}"] = np.asarray(obsconf.folded_counts.data)
        out[f"forward/background_counts/{name}"] = np.asarray(obsconf.folded_background.data)


# 0.4 site/parameter names -> 0.5 names (model "src", nodes "<obs>_shift", "<obs>_bkg").
NAMES = {
    "prefixes": {"spectrum.": "src."},
    "exact": {
        **{f"forward.instrument.{o}.gain.factor": f"{o}.src.scale" for o in OBS},
        **{f"forward.instrument.{o}.shift.offset": f"{o}_shift.offset" for o in OBS},
        "instrument.shift.offset": "PN_shift.offset",
        **{f"forward.background.{o}.countrate": f"{o}.background.counts" for o in OBS},
        **{f"observed_background.{o}": f"observed.{o}_bkg" for o in OBS},
    },
    "branches": {
        "p+p": {"powerlaw_1": ["powerlaw_1", "powerlaw_2"]},
        "t*powerlaw+t*gauss": {
            "tbabs_1*powerlaw_1": ["tbabs_1*powerlaw_1"],
            "tbabs_1*gauss_1": ["tbabs_2*gauss_1"],
        },
        # 0.4 merged the two copies of ``sub`` (1x flux, names tbabs_2/powerlaw_2 only);
        # 0.5 counts both, like p+p: new branch = 2 x the old one.
        "sub+sub": {"tbabs_1*powerlaw_1": ["tbabs_2*powerlaw_2", "tbabs_2*powerlaw_2"]},
    },
    "params": {
        "sub+sub": {
            "tbabs_2.nh": "tbabs_1.nh",
            "powerlaw_2.alpha": "powerlaw_1.alpha",
            "powerlaw_2.norm": "powerlaw_1.norm",
        },
    },
    "notes": {
        "C3": "0.5 applies the shift to the model before resampling; parity at rtol 1e-3.",
        "C6": "blackbodyrad_1.kT = half(powerlaw_1.alpha), a Link in 0.5.",
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    out = {}
    capture_models(out)
    capture_responses(out)
    capture_forward(out)
    np.savez_compressed(args.out / "golden.npz", **out)
    (args.out / "names.json").write_text(json.dumps(NAMES, indent=2) + "\n")
    print(f"{len(out)} arrays -> {args.out}")


if __name__ == "__main__":
    main()
