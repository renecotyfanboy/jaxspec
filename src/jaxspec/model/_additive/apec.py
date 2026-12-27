"""APEC plasma emission from precomputed AtomDB CIE tables.

Lines are integrated analytically over output bins. The continuum is broadened by FFT on a
log-energy grid and conservatively rebinned. The runtime supports JIT, batching and autodiff.
"""

from __future__ import annotations

import copy
import warnings

from functools import lru_cache
from pathlib import Path
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from scipy.fft import next_fast_len

from ...graph.param import Param, check_known, param, param_set, to_param
from ...util.online_storage import table_manager
from ..abc import AdditiveComponent
from ..operators import C_KMS

MU_C2_KEV = 931494.0  # atomic mass unit * c^2 [keV]
NORM_CONST = 1.0e14  # maps table emissivities to the XSPEC norm convention
TABLE_RESOURCE = "apec_cie_v3.1.3.npz"

# Thresholds for checkpointed line batches.
LINE_GRID_MIN_BATCHED = 2_000_000
LINE_GRID_PER_BATCH = 600_000
# fmt: off
ELEMENT_SYMBOLS = ("H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
                   "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
                   "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn")  # index = Z - 1
# fmt: on
VAPEC_SYMBOLS = ("He", "C", "N", "O", "Ne", "Mg", "Al", "Si", "S", "Ar", "Ca", "Fe", "Ni")
VAPEC_IDX = np.array([ELEMENT_SYMBOLS.index(s) for s in VAPEC_SYMBOLS])
# The scalar APEC abundance scales the VAPEC metals except helium.
METAL_MASK = np.isin(
    np.arange(len(ELEMENT_SYMBOLS)),
    [ELEMENT_SYMBOLS.index(s) for s in VAPEC_SYMBOLS if s != "He"],
)


def table_is_available() -> bool:
    """Return whether the AtomDB table is usable: already cached, or fetchable."""
    if (Path(table_manager.abspath) / TABLE_RESOURCE).is_file():
        return True

    import requests

    try:
        return table_manager.is_available(TABLE_RESOURCE)
    except requests.RequestException:  # no network, proxy, DNS failure...
        return False


@lru_cache(maxsize=1)
def load_apec_table() -> dict[str, np.ndarray]:
    """Load and cache the AtomDB table as NumPy arrays, downloading it on first use."""
    path = table_manager.fetch(TABLE_RESOURCE, progressbar=True)

    with np.load(path) as data:
        return {
            "E0": np.asarray(data["E0"], np.float64),
            "Zidx": np.asarray(data["Zidx"], np.int32),
            "Amass": np.asarray(data["Amass"], np.float64),
            "g": np.asarray(data["g"], np.float32),  # (L, nT), float32 halves memory
            "logTg": np.asarray(data["logTg"], np.float64),
            "cont": np.asarray(data["cont"], np.float32),  # (30, n_ebins_c, nTc)
            "logTc": np.asarray(data["logTc"], np.float64),
            "E_ref_edges": np.asarray(data["E_ref_edges"], np.float64),
            "elem_amass": np.asarray(data["elem_amass"], np.float64),
        }


def restrict_band(
    table: dict[str, np.ndarray],
    e_lo_band: float,
    e_hi_band: float,
    z_max: float = 0.3,
    margin_frac: float = 0.05,
) -> dict[str, np.ndarray]:
    """Restrict a table to the rest-frame energies needed for an observed band.

    ``margin_frac`` retains broadened wings. Flux outside the requested band is unavailable.
    """
    e_min = e_lo_band * (1.0 - margin_frac)
    e_max = e_hi_band * (1.0 + margin_frac) * (1.0 + z_max)
    out = dict(table)

    mask = (table["E0"] >= e_min) & (table["E0"] <= e_max)
    for key in ("E0", "Zidx", "Amass", "g"):
        out[key] = np.ascontiguousarray(table[key][mask])

    edges = table["E_ref_edges"]
    i0 = max(int(np.searchsorted(edges, e_min, side="right")) - 1, 0)
    i1 = min(int(np.searchsorted(edges, e_max, side="left")), edges.size - 1)
    i1 = max(i1, i0 + 1)
    out["E_ref_edges"] = np.ascontiguousarray(edges[i0 : i1 + 1])
    out["cont"] = np.ascontiguousarray(table["cont"][:, i0:i1, :])

    return out


def _fft_length(n_cont_bins: int) -> int:
    """Return the length of the zero-padded continuum spectra, for a linear FFT convolution."""
    return next_fast_len(n_cont_bins + 256)


def _prepare_runtime_table(table: dict[str, np.ndarray]) -> dict[str, jax.Array]:
    """Return the runtime form of a table, as device arrays.

    Continuum bins are replaced by their zero-padded spectra for linear FFT convolution. The
    arrays are placed on the default device once, so every component and every compiled
    function built from the same table shares one buffer.
    """
    n_fft = _fft_length(table["cont"].shape[1])
    spectra = np.fft.rfft(table["cont"].astype(np.float64), n=n_fft, axis=1)
    arrays = {key: value for key, value in table.items() if key != "cont"}
    arrays["cont_F"] = np.ascontiguousarray(spectra.transpose(2, 0, 1).astype(np.complex64))
    return {key: jax.device_put(value) for key, value in arrays.items()}


def runtime_table() -> dict[str, jax.Array]:
    """Return the cached full table in runtime form."""
    return _runtime_table(jax.config.read("jax_enable_x64"))


def restricted_table(
    e_lo_band: float,
    e_hi_band: float,
    z_max: float = 0.3,
    margin_frac: float = 0.05,
) -> dict[str, jax.Array]:
    """Return a cached, band-restricted table in runtime form."""
    return _restricted_table(
        e_lo_band, e_hi_band, z_max, margin_frac, jax.config.read("jax_enable_x64")
    )


# Cached: the FFT of the table and its copy on the device are done once per process, and
# components share the buffers. The float64 switch is part of the cache keys: device
# arrays keep the dtype of their first load.
@lru_cache(maxsize=2)
def _runtime_table(x64: bool) -> dict[str, jax.Array]:
    return _prepare_runtime_table(load_apec_table())


# Cached likewise per band (bounded: a fit uses a few bands, a new one evicts the oldest).
@lru_cache(maxsize=8)
def _restricted_table(e_lo_band, e_hi_band, z_max, margin_frac, x64):
    return _prepare_runtime_table(
        restrict_band(load_apec_table(), e_lo_band, e_hi_band, z_max, margin_frac)
    )


def _temperature_weights(logT_nodes, kT):
    """Return the bracket and left weight for clipped, linear-in-temperature interpolation."""
    logT_nodes = jnp.asarray(logT_nodes)  # A traced index cannot gather from a NumPy table.
    logT = jnp.log10(kT)
    i = jnp.clip(jnp.searchsorted(logT_nodes, logT) - 1, 0, logT_nodes.shape[0] - 2)
    T0, T1 = 10.0 ** logT_nodes[i], 10.0 ** logT_nodes[i + 1]
    w = jnp.clip((T1 - kT) / (T1 - T0), 0.0, 1.0)
    return i, w


def _interp_T(logT_nodes, table_lastaxis, kT):
    """2-node temperature interpolation along the last axis."""
    i, w = _temperature_weights(logT_nodes, kT)
    lo = jnp.take(table_lastaxis, i, axis=-1)
    hi = jnp.take(table_lastaxis, i + 1, axis=-1)
    return w * lo + (1.0 - w) * hi


def _deposit_lines(acc, e_low, e_high, A, E_obs, s, M, K):
    """Integrate a line batch over nearby bins and add it to ``acc``."""
    j0 = jnp.clip(jnp.searchsorted(e_low, E_obs, side="right") - 1, 0, M - 1).astype(jnp.int32)
    offs = jnp.arange(-(K // 2), K - (K // 2), dtype=jnp.int32)  # (K,)
    jj = j0[:, None] + offs[None, :]  # (L, K)
    valid = (jj >= 0) & (jj < M)
    idx = jnp.clip(jj, 0, M - 1)
    ce_hi = jax.lax.erf(((e_high[idx] - E_obs[:, None]) / s[:, None]).astype(jnp.float32))
    ce_lo = jax.lax.erf(((e_low[idx] - E_obs[:, None]) / s[:, None]).astype(jnp.float32))
    d = jnp.where(valid, 0.5 * A.astype(jnp.float32)[:, None] * (ce_hi - ce_lo), 0.0)
    return acc.at[idx.ravel()].add(d.ravel())


def suggest_line_chunks(n_lines: int, k_window: int) -> int:
    """Return the automatic batch count for an ``(n_lines, k_window)`` grid."""
    grid = int(n_lines) * int(k_window)
    if grid <= LINE_GRID_MIN_BATCHED:
        return 1
    return -(-grid // LINE_GRID_PER_BATCH)


def _line_flux(e_low, e_high, A, E_obs, s, M, K, n_chunks):
    """Accumulate line flux in one operation or a checkpointed scan."""
    if n_chunks is None:
        n_chunks = suggest_line_chunks(A.shape[0], K)
    zeros = jnp.zeros(M, dtype=jnp.float32)

    if n_chunks <= 1:
        return _deposit_lines(zeros, e_low, e_high, A, E_obs, s, M, K)

    L = A.shape[0]
    size = -(-L // n_chunks)
    pad = size * n_chunks - L
    if pad:
        # Keep every scan batch the same shape.
        A = jnp.pad(A, (0, pad))
        E_obs = jnp.pad(E_obs, (0, pad), constant_values=1.0)
        s = jnp.pad(s, (0, pad), constant_values=1.0)

    @jax.checkpoint  # Recompute the erf grid during the backward pass.
    def body(acc, batch):
        A_c, E_c, s_c = batch
        return _deposit_lines(acc, e_low, e_high, A_c, E_c, s_c, M, K), None

    batches = tuple(x.reshape(n_chunks, size) for x in (A, E_obs, s))
    line_flux, _ = jax.lax.scan(body, zeros, batches)
    return line_flux


def apec_flux(
    e_low,
    e_high,
    kT,
    abund_vec,
    sigma_v,
    norm,
    *,
    E0,
    Zidx,
    Amass,
    g,
    logTg,
    cont_F,
    logTc,
    E_ref_edges,
    elem_amass,
    k_window,
    line_chunks=None,
):
    """Return integrated line and continuum photon flux per output bin.

    ``abund_vec`` contains 30 abundances relative to AG89 solar. ``k_window`` and
    ``line_chunks`` are static, and ``line_chunks=None`` selects the batch count automatically.
    Bins may be non-contiguous. All the energies are in the rest frame of the source. The
    component applies its redshift to the bins that it gives to this function, as every other
    component does.
    """
    e_low = jnp.asarray(e_low)
    e_high = jnp.asarray(e_high)
    M = e_low.shape[0]
    K = int(k_window)

    g_now = _interp_T(logTg, g, kT)
    A = norm * NORM_CONST * abund_vec[Zidx] * g_now
    # The 1e-24 floor keeps flux and gradients finite at kT = v = 0.
    turb2 = (sigma_v / C_KMS) ** 2 + 1e-24
    s = jnp.sqrt(2.0) * E0 * jnp.sqrt(kT / (Amass * MU_C2_KEV) + turb2)
    line_flux = _line_flux(e_low, e_high, A, E0, s, M, K, line_chunks)

    # Gaussian broadening in log-energy is a Fourier-space multiplication.
    edges = jnp.asarray(E_ref_edges)
    Nc = edges.shape[0] - 1
    n_fft = _fft_length(Nc)
    du_c = jnp.log(edges[1]) - jnp.log(edges[0])
    i_T, w_T = _temperature_weights(logTc, kT)
    w32 = w_T.astype(jnp.float32)
    F_now = w32 * jnp.take(cont_F, i_T, axis=0) + (1 - w32) * jnp.take(cont_F, i_T + 1, axis=0)
    sig_elem = jnp.sqrt(kT / (elem_amass * MU_C2_KEV) + turb2) / du_c
    mf = jnp.arange(F_now.shape[1])
    G = jnp.exp(-2.0 * (jnp.pi * sig_elem[:, None] * mf[None, :] / n_fft) ** 2)
    spec = jnp.sum(abund_vec.astype(jnp.float32)[:, None] * F_now * G.astype(jnp.float32), axis=0)
    cont_sum = jnp.fft.irfft(spec, n=n_fft)[:Nc].astype(float)
    zero = jnp.zeros(1, cont_sum.dtype)
    forward = jnp.concatenate([zero, jnp.cumsum(cont_sum)])
    forward_lo = jnp.interp(e_low, edges, forward)
    cont = jnp.interp(e_high, edges, forward) - forward_lo
    if cont_sum.dtype != jnp.float64:
        # In single precision, each bin differences the cumulative flux counted from the
        # nearer end of the table, so that a faint bin never subtracts two large totals.
        backward = jnp.concatenate([jnp.cumsum(cont_sum[::-1])[::-1], zero])
        backward_lo = jnp.interp(e_low, edges, backward)
        cont = jnp.where(
            forward_lo < backward_lo, cont, backward_lo - jnp.interp(e_high, edges, backward)
        )
    cont_flux = norm * NORM_CONST * cont

    return line_flux.astype(cont_flux.dtype) + cont_flux


# The component evaluates through this wrapper: the tables are arguments of the compiled
# function rather than constants embedded in it (~7x faster compilation). The forward model
# passes them as arguments of its own compiled function too. Window and batching are static.
_apec_flux_jit = jax.jit(apec_flux, static_argnames=("k_window", "line_chunks"))


def suggest_k_window(
    e_low,
    e_high,
    table: dict[str, np.ndarray],
    kT_max: float = 15.0,
    v_max: float = 500.0,
    n_sigma: float = 4.5,
) -> int:
    """Return the smallest 32-bin multiple covering ``n_sigma`` of every line of ``table``.

    This NumPy-only helper sizes each line at its local bin width. Changing ``k_window``
    recompiles the model.
    """
    e_low = np.asarray(e_low)
    e_high = np.asarray(e_high)
    width = e_high - e_low
    energy = np.asarray(table["E0"])
    mass = np.asarray(table["Amass"])
    in_grid = (energy >= e_low[0]) & (energy <= e_high[-1])
    if not in_grid.any():
        return 32
    energy, mass = energy[in_grid], mass[in_grid]
    frac = np.sqrt(kT_max / (mass * MU_C2_KEV) + (v_max / C_KMS) ** 2)
    j = np.clip(np.searchsorted(e_low, energy, side="right") - 1, 0, e_low.size - 1)
    K = int(np.ceil(float(np.max(2.0 * n_sigma * energy * frac / width[j]))))
    return max(32, int(np.ceil(K / 32.0)) * 32)


@lru_cache
def _abundance_ratio(abundance_table: str) -> np.ndarray:
    """Return the abundances of a solar table relative to AG89.

    The result is cached. Components that are built alike therefore share the array by
    identity, and they are evaluated in one batch. The cache is unbounded, but it is keyed on
    the name of a table and there are only a few tables. An unknown name raises an error and
    is not cached.
    """
    if abundance_table == "angr":
        return np.ones(len(ELEMENT_SYMBOLS))

    from ...util.abundance import abundance_table as abundance_df

    valid_tables = [column for column in abundance_df.columns if column != "Element"]
    if abundance_table not in valid_tables:
        raise ValueError(
            f"Unknown abundance table {abundance_table!r}, expected one of {valid_tables}"
        )
    ratio = np.asarray(abundance_df[abundance_table], float)
    return ratio / np.asarray(abundance_df["angr"], float)


class APEC(AdditiveComponent):
    r"""Collisionally ionized plasma emission from AtomDB 3.1.3.

    This component represents the XSPEC `apec`, `bapec`, `vapec`, `bvapec`, `vvapec` and
    `bvvapec` variants. Lines and the pseudo-continuum are thermally broadened, and
    ``broadening=True`` adds turbulent velocity broadening.

    !!! abstract "Parameters"
        * $kT$ (`kT`) $\left[\text{keV}\right]$ : Plasma temperature
        * $A$ (`abund`) $\left[\text{dimensionless}\right]$ : Abundance of the 12 vapec metals
          relative to solar, available when ``abundances="fixed"``
        * $A_Z$ (`He`, `C`, `N`, `O`, `Ne`, `Mg`, `Al`, `Si`, `S`, `Ar`, `Ca`, `Fe`, `Ni`)
          $\left[\text{dimensionless}\right]$ : Individual abundances relative to solar,
          available when ``abundances="free"``
        * $A_Z$ (`H`, `He`, ..., `Zn`) $\left[\text{dimensionless}\right]$ : All 30 individual
          abundances relative to solar, available when ``abundances="all"``
        * $v$ (`velocity`) $\left[\text{km s}^{-1}\right]$ : Gaussian turbulent velocity
          broadening, available when ``broadening=True``
        * $z$ (`redshift`) $\left[\text{dimensionless}\right]$ : Redshift
        * $K$ (`norm`) : Normalization
          $\frac{10^{-14}}{4\pi \left[D_A (1+z)\right]^2} \int n_e n_H dV$ (XSPEC convention)

    !!! abstract "Constructor arguments"
        * `broadening` : add the ``velocity`` parameter
        * `abundances` : ``"fixed"`` for one metal abundance, ``"free"`` for the 13 vapec
          abundances, or ``"all"`` for all 30 elements
        * `abundance_table` : solar abundance scale from
          [`abundance_table`][jaxspec.util.abundance.abundance_table]
        * `energy_band` : optional observed ``(e_min, e_max)`` band in keV. Only the lines
          that can reach it are computed: give the band of the data, a fit on a Resolve grid
          runs about 20 times faster. The flux outside this band is unavailable
        * `k_window` : number of nearby output bins receiving each line. ``"auto"`` (default)
          sizes it from the energy grid, for $kT \leq 15$ keV and $v \leq 500$ km/s. Pass an
          integer for broader lines
        * `line_chunks` : static line batch count. ``None`` selects it automatically
        * `z_max` : largest redshift covered by ``energy_band``

    !!! warning
        Constructor arguments are static: changing them requires a new component and JIT
        compilation. The evaluation is compiled once per energy grid shape and window. The
        tables are device arrays shared by the components built for the same band and passed
        as arguments of that compiled function. Enable JAX float64 for full table precision.

    !!! warning "Table coverage"
        The table covers 0.1–15 keV in the rest frame. Emissivities clip to its temperature
        range, 0.0813–38.5 keV.
    """

    kT: Param = param(1.0)
    redshift: Param = param(0.0)
    norm: Param = param(1.0)
    velocity: Param | None = eqx.field(static=True, default=None)
    #: The abundance parameters: ``abund``, the 13 vapec symbols, or all 30 elements.
    abundance_params: tuple[tuple[str, Param], ...] = param_set()
    abundances: str = eqx.field(static=True, default="fixed")
    k_window: int | None = eqx.field(static=True, default=None)
    line_chunks: int | None = eqx.field(static=True, default=None)
    tables: dict[str, jax.Array] = eqx.field(repr=False, default=None)
    _ab_ratio: np.ndarray = eqx.field(repr=False, default=None)

    def __init__(
        self,
        broadening: bool = False,
        abundances: Literal["fixed", "free", "all"] = "fixed",
        abundance_table: str = "angr",
        energy_band: tuple[float, float] | None = None,
        k_window: int | Literal["auto"] = "auto",
        line_chunks: int | None = None,
        z_max: float = 0.3,
        *,
        kT=None,
        redshift=None,
        norm=None,
        velocity=None,
        name=None,
        **abundance_values,
    ):
        self.kT, self.redshift, self.norm = kT, redshift, norm
        if velocity is not None and not broadening:
            raise TypeError("velocity is a parameter only with broadening=True")
        self.velocity = to_param(velocity, 0.0) if broadening else None
        self.name = name

        symbols = {"fixed": ("abund",), "free": VAPEC_SYMBOLS, "all": ELEMENT_SYMBOLS}
        if abundances not in symbols:
            raise ValueError(f"abundances must be 'fixed', 'free' or 'all', got {abundances!r}")
        check_known(abundance_values, symbols[abundances], f"APEC(abundances={abundances!r})")
        self.abundance_params = tuple(
            (symbol, to_param(abundance_values.get(symbol), 1.0)) for symbol in symbols[abundances]
        )

        if k_window == "auto":
            self.k_window = None
        elif isinstance(k_window, str) or int(k_window) < 1:
            raise ValueError(f"k_window must be a positive integer or 'auto', got {k_window!r}")
        else:
            self.k_window = int(k_window)

        self.abundances = abundances
        self.line_chunks = None if line_chunks is None else int(line_chunks)
        self.tables = (
            restricted_table(*energy_band, z_max=z_max)
            if energy_band is not None
            else runtime_table()
        )
        self._ab_ratio = _abundance_ratio(abundance_table)

    def _suggest_k_window(self, e_low, e_high) -> int:
        """Suggest a safe `k_window` for this component and energy grid."""
        return suggest_k_window(e_low, e_high, self.tables)

    def prepare(self, e_low, e_high) -> APEC:
        """Return this component with its line window sized for these concrete bins.

        An explicit ``k_window`` is kept, and the component warns if it is smaller than the
        suggested window. With ``"auto"``, the window is set on a copy of the component.
        """
        needed = self._suggest_k_window(e_low, e_high)
        if self.k_window is not None:
            if needed > self.k_window:
                warnings.warn(
                    f"APEC k_window={self.k_window} is smaller than the {needed} suggested "
                    "for this energy grid (sized for kT <= 15 keV, v <= 500 km/s): line "
                    "wings will be silently truncated. Pass k_window=... at construction.",
                    stacklevel=2,
                )
            return self
        prepared = copy.copy(self)
        object.__setattr__(prepared, "k_window", needed)
        return prepared

    def _abund_vector(self, values):
        """Return per-element abundances relative to AG89 solar."""
        if self.abundances == "fixed":
            vector = jnp.where(METAL_MASK, values["abund"], 1.0)
        elif self.abundances == "free":
            abund = jnp.stack([values[symbol] for symbol in VAPEC_SYMBOLS])
            vector = jnp.ones(len(ELEMENT_SYMBOLS)).at[VAPEC_IDX].set(abund)
        else:
            vector = jnp.stack([values[symbol] for symbol in ELEMENT_SYMBOLS])
        return vector * self._ab_ratio

    def integrated_continuum(self, e_low, e_high, *, kT, norm, velocity=0.0, **abund):
        k_window = self.k_window
        if k_window is None:
            if isinstance(e_low, jax.core.Tracer):
                raise ValueError(
                    "APEC k_window='auto' needs concrete energies to size its line window: "
                    "evaluate it in a spectral model (photon_flux, a Model), which sizes it "
                    "for each grid, or pass k_window=... at construction."
                )
            k_window = self._suggest_k_window(e_low, e_high)
        return _apec_flux_jit(
            e_low,
            e_high,
            kT,
            self._abund_vector(abund),
            velocity,
            norm,
            k_window=k_window,
            line_chunks=self.line_chunks,
            **self.tables,
        )
