"""Tests for the APEC additive component (the XSPEC apec model family)."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from numpy.testing import assert_allclose, assert_array_equal

# The APEC table is a large artifact downloaded on first use.
from jaxspec.model._additive import apec as _apec

if not _apec.table_is_available():
    pytest.skip("APEC table is neither cached nor reachable", allow_module_level=True)

from jaxspec.model import additive
from jaxspec.model._additive.apec import ELEMENT_SYMBOLS, VAPEC_SYMBOLS
from jaxspec.model.additive import APEC

ENERGY = jnp.geomspace(0.5, 10.0, 1000)
E_LOW, E_HIGH = ENERGY[:-1], ENERGY[1:]

ALL_VARIANTS = [
    pytest.param(broadening, abundances, id=f"{'b' if broadening else ''}{prefix}apec")
    for broadening in (False, True)
    for abundances, prefix in [("fixed", ""), ("free", "v"), ("all", "vv")]
]


def _values(component, **param_values):
    """Every parameter value of the component: the given ones, else the initial ones."""
    return {name: p.value for name, p in component.parameters().items()} | param_values


def evaluate(component, e_low=E_LOW, e_high=E_HIGH, **param_values):
    """The per-bin photon flux of the component at these parameter values."""
    values = _values(component, **param_values)
    return np.asarray(component.integrated_continuum(e_low, e_high, **values))


# --- Construction & registration ----------------------------------------------


def test_registration():
    assert "APEC" in additive.__all__


@pytest.mark.parametrize("broadening, abundances", ALL_VARIANTS)
def test_parameter_sets(broadening, abundances):
    component = APEC(broadening=broadening, abundances=abundances)
    params = set(component.parameters())

    expected = {"kT", "redshift", "norm"}
    if broadening:
        expected |= {"velocity"}
    expected |= {
        "fixed": {"abund"},
        "free": set(VAPEC_SYMBOLS),
        "all": set(ELEMENT_SYMBOLS),
    }[abundances]

    assert params == expected


def test_invalid_arguments_raise():
    with pytest.raises(ValueError, match="abundances"):
        APEC(abundances="everything")
    with pytest.raises(ValueError, match="abundance table"):
        APEC(abundance_table="not_a_table")
    with pytest.raises(ValueError, match="k_window"):
        APEC(k_window="wide")
    with pytest.raises(ValueError, match="k_window"):
        APEC(k_window=0)
    for line_chunks in (0, -3):
        with pytest.raises(ValueError, match="line_chunks"):
            APEC(line_chunks=line_chunks)
    with pytest.raises(TypeError, match="broadening"):
        APEC(velocity=300.0)


# --- Flux evaluation -----------------------------------------------------------


@pytest.mark.parametrize("broadening, abundances", ALL_VARIANTS)
def test_flux_sanity(broadening, abundances):
    out = evaluate(APEC(broadening=broadening, abundances=abundances), kT=4.0, norm=1e-3)

    assert out.shape == E_LOW.shape
    assert np.all(np.isfinite(out))
    # the FFT-broadened continuum may ring at the ~1e-7 relative level, nothing more
    assert out.min() >= -out.max() * 1e-6
    assert out.max() > 0


def test_variants_agree_at_solar():
    """With every abundance at 1, apec == vapec == vvapec by construction."""
    reference = evaluate(APEC(), kT=3.0)
    assert_allclose(evaluate(APEC(abundances="free"), kT=3.0), reference, rtol=1e-12)
    assert_allclose(evaluate(APEC(abundances="all"), kT=3.0), reference, rtol=1e-12)


def test_fixed_abund_scales_only_vapec_metals():
    """The scalar abundance leaves H, He and trace elements at solar values."""
    metals = {symbol: 0.3 for symbol in VAPEC_SYMBOLS if symbol != "He"}
    reference = evaluate(APEC(abundances="all"), kT=6.0, **metals)
    assert_allclose(evaluate(APEC(), kT=6.0, abund=0.3), reference, rtol=1e-12)


def test_norm_linearity():
    component = APEC()
    assert_allclose(
        evaluate(component, kT=5.0, norm=2e-3),
        2 * evaluate(component, kT=5.0, norm=1e-3),
        rtol=1e-7,
    )


def test_single_precision_keeps_the_faint_continuum():
    """Without float64, bins far above the continuum peak keep their precision."""
    energy = np.linspace(0.3, 12.0, 2341)  # 5 eV bins
    e_low, e_high = energy[:-1], energy[1:]
    reference = evaluate(APEC(energy_band=(0.3, 12.0)), e_low, e_high, kT=1.0, abund=0.3)
    with jax.enable_x64(False):
        single = evaluate(APEC(energy_band=(0.3, 12.0)), e_low, e_high, kT=1.0, abund=0.3)

    assert single.dtype == np.float32 and np.all(single > 0)
    tail = e_low > 5.0
    assert np.median(np.abs(single[tail] / reference[tail] - 1)) < 1e-3


def test_zero_velocity_matches_unbroadened():
    broadened = APEC(broadening=True)
    assert_allclose(evaluate(broadened, kT=2.0, velocity=0.0), evaluate(APEC(), kT=2.0), rtol=1e-12)


def test_abundance_table_wiring():
    """Abundance parameters expressed in another solar table rescale per element."""
    from jaxspec.util.abundance import abundance_table as abundance_df

    ratio = np.asarray(abundance_df["aspl"], float) / np.asarray(abundance_df["angr"], float)

    aspl = APEC(abundances="all", abundance_table="aspl")
    assert_allclose(np.asarray(aspl._ab_ratio), ratio)

    # solar abundances in 'aspl' == explicitly rescaled abundances in the native 'angr'
    angr_rescaled = {symbol: ratio[i] for i, symbol in enumerate(ELEMENT_SYMBOLS)}
    assert_allclose(
        evaluate(aspl, kT=4.0, norm=1e-3),
        evaluate(APEC(abundances="all"), kT=4.0, norm=1e-3, **angr_rescaled),
        rtol=1e-10,
    )


def test_abundance_table_fixed_mode():
    """In 'fixed' mode the rescaling composes with the single-abund mask: the 12 vapec metals
    get abund * ratio, everything else (H, He, traces) gets ratio alone."""
    from jaxspec.util.abundance import abundance_table as abundance_df

    ratio = np.asarray(abundance_df["aspl"], float) / np.asarray(abundance_df["angr"], float)
    metals = {symbol for symbol in VAPEC_SYMBOLS if symbol != "He"}

    expected_params = {
        symbol: (0.5 if symbol in metals else 1.0) * ratio[i]
        for i, symbol in enumerate(ELEMENT_SYMBOLS)
    }
    assert_allclose(
        evaluate(APEC(abundance_table="aspl"), kT=4.0, abund=0.5),
        evaluate(APEC(abundances="all"), kT=4.0, **expected_params),
        rtol=1e-10,
    )


def test_kT_clips_to_table_grid():
    """Out-of-grid kT clips the emissivity interpolation to the nearest tabulated node."""
    from jaxspec.model._additive.apec import _interp_T, load_apec_table

    table = load_apec_table()
    assert_allclose(
        np.asarray(_interp_T(table["logTg"], table["g"], 500.0)), table["g"][:, -1], rtol=0
    )
    assert_allclose(
        np.asarray(_interp_T(table["logTg"], table["g"], 1e-3)), table["g"][:, 0], rtol=0
    )


def test_suggest_k_window():
    """Window sizing follows the local resolution and has a floor of 32 bins."""
    log_grid = np.geomspace(0.3, 10.0, 2001)
    linear_grid = np.arange(0.3, 12.0, 0.002)  # 2 eV linear bins

    component = APEC(energy_band=(0.3, 10.0))
    assert component._suggest_k_window(log_grid[:-1], log_grid[1:]) == 32
    assert component._suggest_k_window(linear_grid[:-1], linear_grid[1:]) > 32


def test_prepare_sizes_the_window_from_the_grid():
    """``prepare`` resolves ``k_window="auto"`` from the concrete grid, on a copy."""
    component = APEC(energy_band=(0.3, 10.0))
    assert component.k_window is None

    log_grid = np.geomspace(0.3, 10.0, 2001)
    prepared = component.prepare(log_grid[:-1], log_grid[1:])
    assert prepared.k_window == component._suggest_k_window(log_grid[:-1], log_grid[1:]) == 32
    assert component.k_window is None and prepared.kT is component.kT

    linear_grid = np.arange(0.3, 10.0, 0.002)  # a finer grid needs a wider window
    prepared = component.prepare(linear_grid[:-1], linear_grid[1:])
    assert prepared.k_window == component._suggest_k_window(linear_grid[:-1], linear_grid[1:])
    assert prepared.k_window > 32


def test_prepare_warns_about_a_too_small_explicit_window():
    linear_grid = np.arange(0.3, 10.0, 0.002)
    component = APEC(energy_band=(0.3, 10.0), k_window=8)

    with pytest.warns(UserWarning, match="smaller than"):
        assert component.prepare(linear_grid[:-1], linear_grid[1:]) is component


def test_k_window_auto_matches_explicit_window():
    """The automatic window reproduces an explicit one of the same size exactly."""
    grid = np.geomspace(0.3, 10.0, 2001)
    e_low, e_high = jnp.asarray(grid[:-1]), jnp.asarray(grid[1:])
    values = dict(kT=4.0, velocity=250.0, redshift=0.02, norm=1e-3)
    auto = evaluate(APEC(broadening=True, energy_band=(0.3, 10.0)), e_low, e_high, **values)
    explicit = evaluate(
        APEC(broadening=True, energy_band=(0.3, 10.0), k_window=32), e_low, e_high, **values
    )
    assert_array_equal(auto, explicit)


def test_traced_grid_needs_a_prepared_window():
    """An auto window is never guessed under a trace: prepare the model on the grid first."""
    component = APEC(energy_band=(0.3, 10.0))
    values = _values(component, kT=4.0)

    with pytest.raises(ValueError, match="k_window='auto'"):
        jax.jit(lambda lo, hi: component.integrated_continuum(lo, hi, **values))(E_LOW, E_HIGH)

    prepared = component.prepare(E_LOW, E_HIGH)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        traced = jax.jit(lambda lo, hi: prepared.integrated_continuum(lo, hi, **values))(
            E_LOW, E_HIGH
        )
    assert_array_equal(np.asarray(traced), evaluate(component, kT=4.0))


def test_tables_are_device_arrays_shared_by_identity():
    """Components of one band share the runtime table; parameters are not array leaves."""
    first = APEC(energy_band=(0.5, 10.0))
    second = APEC(broadening=True, abundances="free", energy_band=(0.5, 10.0))
    assert isinstance(first.tables["cont_F"], jax.Array)
    assert first.tables["cont_F"] is second.tables["cont_F"]
    for component in (first, second):
        leaves = jax.tree.leaves(component)
        assert all(leaf is not p for leaf in leaves for p in component.parameters().values())


def test_energy_band_restriction():
    """A band-restricted component reproduces the full table inside its band."""
    energy = jnp.geomspace(2.0, 10.0, 500)
    e_low, e_high = energy[:-1], energy[1:]

    full = evaluate(APEC(broadening=True), e_low, e_high, kT=6.0, velocity=200.0, norm=1e-3)
    banded_component = APEC(broadening=True, energy_band=(2.0, 10.0), k_window=64)
    banded = evaluate(banded_component, e_low, e_high, kT=6.0, velocity=200.0, norm=1e-3)

    from jaxspec.model._additive.apec import load_apec_table

    full_table = load_apec_table()
    assert banded_component.tables["E0"].size < full_table["E0"].size
    assert banded_component.tables["E_ref_edges"].size < full_table["E_ref_edges"].size
    assert_allclose(banded, full, rtol=1e-4, atol=full.max() * 1e-7)


@pytest.mark.parametrize("line_chunks", [1, 2, 3, 8, 16])
def test_line_chunks_leave_the_flux_untouched(line_chunks):
    """Line batching changes flux only at the float32 accumulation floor."""
    values = dict(kT=4.0, velocity=300.0, redshift=0.05, norm=1e-3)
    reference = evaluate(APEC(broadening=True, energy_band=(0.5, 10.0), line_chunks=1), **values)
    batched = evaluate(
        APEC(broadening=True, energy_band=(0.5, 10.0), line_chunks=line_chunks), **values
    )

    assert_allclose(batched, reference, rtol=0, atol=reference.max() * 1e-6)


@pytest.mark.parametrize("line_chunks", [2, 3, 8])
def test_line_chunks_are_exact_under_jit(line_chunks):
    """Line batching preserves JIT-compiled flux."""

    def flux(chunks):
        component = APEC(broadening=True, energy_band=(0.5, 10.0), line_chunks=chunks)
        prepared = component.prepare(E_LOW, E_HIGH)
        values = _values(component, kT=4.0, velocity=300.0, redshift=0.05, norm=1e-3)
        return np.asarray(
            jax.jit(lambda lo, hi: prepared.integrated_continuum(lo, hi, **values))(E_LOW, E_HIGH)
        )

    assert_array_equal(flux(line_chunks), flux(1))


def test_line_chunks_leave_the_gradient_untouched():
    """Line batching preserves gradients."""
    from jaxspec.model._additive.apec import apec_flux, restricted_table

    static = restricted_table(0.5, 10.0)

    def grad_of(line_chunks):
        def total(kT, abund_vec, sigma_v, z, norm):
            return jnp.sum(
                apec_flux(
                    E_LOW,
                    E_HIGH,
                    kT,
                    abund_vec,
                    sigma_v,
                    z,
                    norm,
                    k_window=128,
                    line_chunks=line_chunks,
                    **static,
                )
            )

        return jax.jit(jax.grad(total, argnums=(0, 1, 2, 3, 4)))

    args = (
        jnp.asarray(4.0),
        jnp.ones(30),
        jnp.asarray(300.0),
        jnp.asarray(0.05),
        jnp.asarray(1e-3),
    )
    reference = grad_of(1)(*args)

    for line_chunks in (2, 3, 8):
        for got, expected in zip(grad_of(line_chunks)(*args), reference):
            got, expected = np.asarray(got), np.asarray(expected)
            assert_allclose(got, expected, rtol=0, atol=np.abs(expected).max() * 1e-6)


def test_suggest_line_chunks_leaves_small_grids_alone():
    """Automatic batching leaves small grids intact."""
    from jaxspec.model._additive.apec import LINE_GRID_MIN_BATCHED, suggest_line_chunks

    assert suggest_line_chunks(500, 32) == 1
    assert suggest_line_chunks(LINE_GRID_MIN_BATCHED, 1) == 1
    assert suggest_line_chunks(2 * LINE_GRID_MIN_BATCHED, 1) > 1
    assert suggest_line_chunks(35_000, 128) > suggest_line_chunks(35_000, 64)
    assert APEC(energy_band=(0.5, 10.0), line_chunks=4).line_chunks == 4
    assert APEC(energy_band=(0.5, 10.0)).line_chunks is None


def test_non_contiguous_bins_drop_gap_flux():
    """On a gapped grid, every requested bin still gets its exact per-bin integral."""
    energy = np.geomspace(2.0, 10.0, 65)
    component = APEC()

    full = evaluate(component, jnp.asarray(energy[:-1]), jnp.asarray(energy[1:]), kT=6.0)
    gapped = evaluate(
        component, jnp.asarray(energy[:-1][::2]), jnp.asarray(energy[1:][::2]), kT=6.0
    )

    assert_allclose(gapped, full[::2], rtol=1e-5, atol=full.max() * 1e-7)


def test_golden_regression():
    """Pin the packaged table and flux calculation to a fixed reference spectrum."""
    golden = np.array(
        [
            8.747585658476269e-06,
            8.464542152211487e-06,
            8.377475787980345e-06,
            8.10348018973792e-06,
            8.767128524332193e-06,
            7.3499991458275365e-06,
            7.160885415341173e-06,
            7.080141170465946e-06,
            6.598943797448115e-06,
            6.682849660163545e-06,
            6.0677243658118605e-06,
            5.782767495108239e-06,
            5.686548984042072e-06,
            5.545077216717291e-06,
            5.02217603974503e-06,
            4.7377416867389865e-06,
            4.548867503894613e-06,
            4.289873425429776e-06,
            4.009101619344152e-06,
            3.846551191254229e-06,
            3.5850376793959667e-06,
            3.33335299162623e-06,
            5.3933159081174845e-06,
            8.215893294555353e-06,
            2.6139576233754804e-06,
            2.524913541974423e-06,
            3.0876202697048746e-06,
            2.5577855714061457e-06,
            2.126099279196294e-06,
            1.8216416756242863e-06,
            1.6300877010553572e-06,
            1.4735602329603932e-06,
        ]
    )

    energy = np.geomspace(2.0, 10.0, 33)
    got = evaluate(
        APEC(broadening=True, abundances="free"),
        jnp.asarray(energy[:-1]),
        jnp.asarray(energy[1:]),
        kT=6.0,
        velocity=200.0,
        redshift=0.05,
        norm=1e-3,
        Fe=0.7,
        O=1.3,
        Si=0.5,
    )

    assert_allclose(got, golden, rtol=1e-3, atol=golden.max() * 1e-6)
