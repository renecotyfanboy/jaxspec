"""Tests for :mod:`jaxspec.model._energy_bins`: the shared-point layout of energy bins."""

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
import pytest

from test_tabulated import write_table

from jaxspec.forward.grid import redistribute
from jaxspec.model import additive, multiplicative
from jaxspec.model._energy_bins import EnergyBins, is_contiguous
from jaxspec.model.abc import (
    AdditiveComponent,
    MultiplicativeComponent,
    SpectralModel,
    _overrides,
)
from jaxspec.model.additive import Additiveconstant, Gauss, Powerlaw
from jaxspec.model.node import Param, param
from jaxspec.model.tabulated import ATable, ETable, MTable

EDGES = np.geomspace(0.3, 12.0, 41)
E_LOW, E_HIGH = EDGES[:-1], EDGES[1:]
N_BINS = E_LOW.size


def _gapped():
    keep = np.ones(N_BINS, bool)
    keep[N_BINS // 2] = False
    return E_LOW[keep], E_HIGH[keep]


@pytest.mark.parametrize(
    "e_low, e_high, expected",
    [
        (E_LOW, E_HIGH, True),
        (jnp.asarray(E_LOW), jnp.asarray(E_HIGH), True),
        (list(E_LOW), list(E_HIGH), True),
        (*_gapped(), False),
        (E_LOW[::-1], E_HIGH[::-1], False),
        (E_LOW, E_HIGH * 1.01, False),
        (E_LOW[None, :], E_HIGH[None, :], False),
        (0.5, 1.5, False),
        (np.array([]), np.array([]), False),
        (E_LOW[:-1], E_HIGH, False),
    ],
    ids=["numpy", "jax", "list", "gap", "reversed", "overlap", "2-D", "scalar", "empty", "shape"],
)
def test_is_contiguous(e_low, e_high, expected):
    assert is_contiguous(e_low, e_high) is expected


def test_is_contiguous_is_false_for_traced_bounds():
    seen = []
    jax.jit(lambda lo, hi: seen.append(is_contiguous(lo, hi)) or lo)(E_LOW, E_HIGH)
    assert seen == [False]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n_points", [2, 3, 5, 30])
def test_shared_points_rebuild_the_linspace_grid(n_points, dtype):
    """Arranged per bin, the distinct points are exactly the per-bin linspace sub-grids."""
    bins = EnergyBins(E_LOW.astype(dtype), E_HIGH.astype(dtype))

    got = bins.sample(lambda energy: energy, n_points)

    assert got.dtype == bins.grid(n_points).dtype
    np.testing.assert_array_equal(np.asarray(got), np.asarray(bins.grid(n_points)))


@pytest.mark.parametrize("n_points", [2, 5])
def test_sample_evaluates_once_per_distinct_point(n_points):
    shapes = []

    def fn(energy):
        shapes.append(energy.shape)
        return jnp.log(energy)

    bins = EnergyBins(E_LOW, E_HIGH)
    values = bins.sample(fn, n_points)

    assert shapes == [(N_BINS * (n_points - 1) + 1,)]
    np.testing.assert_array_equal(np.asarray(values), np.asarray(jnp.log(bins.grid(n_points))))


def test_per_bin_broadcasts_energy_independent_values():
    bins = EnergyBins(E_LOW, E_HIGH)
    np.testing.assert_array_equal(np.asarray(bins.sample(lambda e: 2.5, 3)), 2.5)
    assert bins.sample(lambda e: 2.5, 3).shape == (N_BINS, 3)


@pytest.mark.parametrize(
    "e_low, e_high",
    [(E_LOW, E_HIGH), _gapped(), (E_LOW[::-1], E_HIGH[::-1]), (0.5, 1.5)],
    ids=["contiguous", "gapped", "reversed", "scalar"],
)
def test_difference_matches_bound_evaluations(e_low, e_high):
    def primitive(energy):
        return energy**-0.7 / -0.7

    got = EnergyBins(e_low, e_high).difference(primitive)
    expected = primitive(jnp.asarray(e_high)) - primitive(jnp.asarray(e_low))

    assert got.shape == np.shape(e_low)
    np.testing.assert_allclose(np.asarray(got), np.asarray(expected), rtol=1e-13)


# --- Additive engine ------------------------------------------------------------------


def _make_toy(*, continuum=False, integrated=False, cumulative=False, record=None):
    """An additive component defining the requested methods, with distinct spectra."""
    namespace = {"__annotations__": {"norm": Param}, "norm": param(1.0)}
    if continuum:

        def continuum_fn(self, energy, *, norm):
            return norm * energy**-2.0

        namespace["continuum"] = continuum_fn
    if integrated:

        def integrated_fn(self, e_low, e_high, *, norm):
            return 2.0 * norm * (e_high - e_low)

        namespace["integrated_continuum"] = integrated_fn
    if cumulative:

        def cumulative_fn(self, energy, *, norm):
            if record is not None:
                record.append(energy)
            return 3.0 * norm * jnp.log(energy)

        namespace["cumulative_continuum"] = cumulative_fn
    return type("Toy", (AdditiveComponent,), namespace)()


def _trapezoid_part(e_low, e_high, n_points):
    energy = jnp.linspace(e_low, e_high, n_points, axis=-1)
    return jsp.integrate.trapezoid(energy**-2.0, energy, axis=-1)


@pytest.mark.parametrize(
    "methods, parts",
    [
        ({"cumulative": True}, ["cumulative"]),
        ({"continuum": True, "cumulative": True}, ["continuum", "cumulative"]),
        ({"continuum": True, "integrated": True}, ["continuum", "integrated"]),
        # integrated_continuum replaces the primitive (e.g. a subclass redefining it), so
        # nothing is counted twice.
        ({"integrated": True, "cumulative": True}, ["integrated"]),
        ({"continuum": True, "integrated": True, "cumulative": True}, ["continuum", "integrated"]),
    ],
)
@pytest.mark.parametrize("n_points", [2, 5])
def test_flux_is_integrated_part_plus_continuum(methods, parts, n_points):
    expected = {
        "continuum": _trapezoid_part(E_LOW, E_HIGH, n_points),
        "integrated": 2.0 * (E_HIGH - E_LOW),
        "cumulative": 3.0 * np.log(E_HIGH / E_LOW),
    }
    got = _make_toy(**methods).photon_flux(E_LOW, E_HIGH, n_points=n_points)
    np.testing.assert_allclose(
        np.asarray(got), sum(np.asarray(expected[p]) for p in parts), rtol=1e-12
    )


def test_primitive_is_evaluated_once_per_bound():
    seen = []
    toy = _make_toy(cumulative=True, record=seen)

    toy.photon_flux(E_LOW, E_HIGH)
    assert [e.shape for e in seen] == [(N_BINS + 1,)]

    seen.clear()
    jax.jit(lambda lo, hi: toy.photon_flux(lo, hi))(E_LOW, E_HIGH)
    assert [e.shape for e in seen] == [(N_BINS, 2)]


@pytest.mark.parametrize(
    "e_low, e_high", [(E_LOW, E_HIGH), _gapped(), (0.5, 1.5)], ids=["contiguous", "gap", "scalar"]
)
def test_default_integrated_continuum_differences_the_primitive(e_low, e_high):
    toy = _make_toy(cumulative=True)
    np.testing.assert_allclose(
        np.asarray(toy.integrated_continuum(e_low, e_high, norm=1.0)),
        3.0 * np.log(np.asarray(e_high) / np.asarray(e_low)),
        rtol=1e-12,
    )
    np.testing.assert_array_equal(
        np.asarray(_make_toy(continuum=True).integrated_continuum(E_LOW, E_HIGH, norm=1.0)), 0.0
    )


@pytest.mark.parametrize("n_points", [2, 5, 30])
def test_primitive_energy_flux_splits_bins(n_points):
    """Each bin is split in n_points - 1 sub-bins, weighted by their mid energies."""
    got = _make_toy(cumulative=True).energy_flux(E_LOW, E_HIGH, n_points=n_points)

    sub = np.linspace(E_LOW, E_HIGH, n_points, axis=-1)
    expected = np.sum(3.0 * np.log(sub[:, 1:] / sub[:, :-1]) * (sub[:, 1:] + sub[:, :-1]) / 2, -1)
    np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-12)


def test_primitive_energy_flux_converges_on_a_wide_bin():
    """A single wide bin gets the exact energy flux once split finely enough."""
    params = {"powerlaw_1.alpha": 2.0, "powerlaw_1.norm": 1.0}
    flux = Powerlaw().energy_flux(0.5, 1.5, params=params, n_points=10_000)
    np.testing.assert_allclose(float(flux), np.log(3.0), rtol=1e-8)


def test_component_defining_no_method_raises():
    with pytest.raises(NotImplementedError, match="defines none of continuum"):
        _make_toy().photon_flux(E_LOW, E_HIGH)


def test_fewer_than_two_points_per_bin_raises():
    with pytest.raises(ValueError, match="at least 2"):
        Powerlaw().photon_flux(E_LOW, E_HIGH, n_points=1)


def test_numpy_bounds_give_arrays():
    flux = Additiveconstant().photon_flux(E_LOW, E_HIGH)
    assert isinstance(flux, jax.Array)
    np.testing.assert_allclose(np.asarray(flux), E_HIGH - E_LOW, rtol=1e-15)


def _defaults(component):
    return {name: p.value for name, p in component.params().items()}


def _per_bin_photon_flux(component, e_low, e_high, n_points):
    """The per-bin reference evaluation, through the public methods."""
    v = _defaults(component)
    energy = jnp.linspace(e_low, e_high, n_points, axis=-1)
    continuum = jsp.integrate.trapezoid(component.continuum(energy, **v), energy, axis=-1)
    return continuum + component.integrated_continuum(e_low, e_high, **v)


def _per_bin_energy_flux(component, e_low, e_high, n_points):
    v = _defaults(component)
    energy = jnp.linspace(e_low, e_high, n_points, axis=-1)
    continuum = jsp.integrate.trapezoid(
        component.continuum(energy, **v) * energy**2, jnp.log(energy), axis=-1
    )
    return continuum + component.integrated_continuum(e_low, e_high, **v) * (e_high + e_low) / 2.0


GRIDS = {
    "contiguous": (jnp.asarray(E_LOW), jnp.asarray(E_HIGH)),
    "gap": tuple(jnp.asarray(x) for x in _gapped()),
    "unsorted": (jnp.asarray(E_LOW[::-1]), jnp.asarray(E_HIGH[::-1])),
    "zero-width": (jnp.array([0.5, 1.0, 1.0, 2.0]), jnp.array([1.0, 1.0, 2.0, 2.0])),
    "scalar": (jnp.asarray(0.5), jnp.asarray(1.5)),
    "2-D": (jnp.stack([E_LOW, 1.1 * E_LOW]), jnp.stack([E_HIGH, 1.1 * E_HIGH])),
}
ADDITIVE = {name: getattr(additive, name) for name in additive.__all__ if name != "APEC"}


@pytest.mark.parametrize("n_points", [2, 5])
@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("name", sorted(ADDITIVE))
def test_additive_flux_matches_per_bin_evaluation(name, grid, n_points):
    """Sharing bounds changes nothing but the cost, for every registered component."""
    component = ADDITIVE[name]()
    e_low, e_high = GRIDS[grid]

    np.testing.assert_allclose(
        np.asarray(component.photon_flux(e_low, e_high, n_points=n_points)),
        np.asarray(_per_bin_photon_flux(component, e_low, e_high, n_points)),
        rtol=1e-13,
        atol=0,
    )
    # A primitive's energy flux splits each bin into n_points - 1 sub-bins (see
    # test_primitive_energy_flux_splits_bins), which the per-bin formula only matches at 2.
    if n_points == 2 or not _overrides(component, "cumulative_continuum"):
        np.testing.assert_allclose(
            np.asarray(component.energy_flux(e_low, e_high, n_points=n_points)),
            np.asarray(_per_bin_energy_flux(component, e_low, e_high, n_points)),
            rtol=1e-13,
            atol=0,
        )


# --- Built-in primitives ---------------------------------------------------------------
#
# Powerlaw, Gauss and ATable define cumulative_continuum; each is checked against its
# flux integrated bin by bin.


def _powerlaw_per_bin(alpha, norm, e_low, e_high):
    s = 1 - alpha
    if s == 0:
        return norm * np.log(e_high / e_low)
    return norm * (np.expm1(s * np.log(e_high)) - np.expm1(s * np.log(e_low))) / s


@pytest.mark.parametrize("alpha", [0.5, 1.0, 1.0 - 1e-9, 1.0 + 1e-9, 1.7, 3.0])
@pytest.mark.parametrize("grid", ["contiguous", "gap", "unsorted", "scalar"])
def test_powerlaw_primitive_matches_per_bin_formula(alpha, grid):
    e_low, e_high = (np.asarray(x) for x in GRIDS[grid])
    params = {"powerlaw_1.alpha": alpha, "powerlaw_1.norm": 2e-3}
    np.testing.assert_allclose(
        np.asarray(Powerlaw().photon_flux(e_low, e_high, params=params)),
        _powerlaw_per_bin(alpha, 2e-3, e_low, e_high),
        rtol=1e-9,
    )


@pytest.mark.parametrize("alpha", [1.0, 1.0 - 1e-9, 1.0 + 1e-9])
def test_powerlaw_gradient_at_the_pole(alpha):
    """d/dalpha of the flux in [a, b] is -norm (ln(b)^2 - ln(a)^2) / 2 at alpha = 1."""
    params = {"powerlaw_1.alpha": alpha, "powerlaw_1.norm": 2e-3}

    def total(a):
        return Powerlaw().photon_flux(E_LOW, E_HIGH, params={**params, "powerlaw_1.alpha": a})

    expected = -2e-3 * (np.log(E_HIGH) ** 2 - np.log(E_LOW) ** 2) / 2
    np.testing.assert_allclose(np.asarray(jax.jacfwd(total)(alpha)), expected, rtol=1e-7)


@pytest.mark.parametrize("alpha", [0.95, 0.999, 1.0001, 1.001, 1.05])
def test_powerlaw_near_one_in_single_precision(alpha):
    """Near alpha = 1 the flux of 5 eV bins stays as accurate as elsewhere in float32."""
    edges = np.arange(0.3, 12.0, 0.005).astype(np.float32)
    params = {"powerlaw_1.alpha": np.float32(alpha), "powerlaw_1.norm": np.float32(1.0)}

    with jax.enable_x64(False):
        flux = Powerlaw().photon_flux(edges[:-1], edges[1:], params=params)

    assert flux.dtype == np.float32
    edges = edges.astype(np.float64)
    expected = _powerlaw_per_bin(float(np.float32(alpha)), 1.0, edges[:-1], edges[1:])
    np.testing.assert_allclose(np.asarray(flux, dtype=np.float64), expected, rtol=3e-3)


@pytest.mark.parametrize("line", [(6.4, 0.1), (1.0, 0.5), (3.0, 1.0)])
@pytest.mark.parametrize("grid", ["contiguous", "gap", "unsorted", "scalar"])
def test_gauss_primitive_matches_per_bin_formula(line, grid):
    el, sigma = line
    e_low, e_high = GRIDS[grid]
    params = {"gauss_1.El": el, "gauss_1.sigma": sigma, "gauss_1.norm": 1e-3}

    upper = jsp.stats.norm.cdf(e_high, loc=el, scale=sigma)
    lower = jsp.stats.norm.cdf(e_low, loc=el, scale=sigma)
    factor = 2 / (1 - jsp.special.erf(-el / (sigma * np.sqrt(2))))
    expected = np.asarray(1e-3 * (upper - lower) * factor)

    np.testing.assert_allclose(
        np.asarray(Gauss().photon_flux(e_low, e_high, params=params)),
        expected,
        rtol=1e-9,
        atol=1e-12 * np.abs(expected).max(),
    )


@pytest.mark.parametrize("grid", ["contiguous", "gap", "unsorted", "zero-width", "scalar"])
def test_atable_primitive_matches_rebinned_table(tmp_path, grid):
    edges = np.geomspace(0.2, 15.0, 41)
    path = write_table(
        tmp_path / "a.fits",
        param_specs=[{"name": "p", "method": 0, "values": [1.0, 3.0], "initial": 1.7}],
        energ_lo=edges[:-1],
        energ_hi=edges[1:],
        spectra=np.stack([np.diff(edges) * edges[:-1] ** -p for p in (1.0, 3.0)]),
        redshift=True,
    )
    atable = ATable(path, z=0.1)
    e_low, e_high = GRIDS[grid]
    values = _defaults(atable)

    scale, one_plus_z = atable._energy_scale(values)
    table_edges = atable.e_edges  # as stored in the file, not the float64 grid above
    rebinned = redistribute(
        atable._interpolated_table_values(values),
        jnp.asarray(table_edges[:-1]),
        jnp.asarray(table_edges[1:]),
        jnp.atleast_1d(e_low) * scale,
        jnp.atleast_1d(e_high) * scale,
    )
    expected = np.asarray(rebinned / one_plus_z).reshape(np.shape(e_low))

    np.testing.assert_allclose(
        np.asarray(SpectralModel.from_component(atable).photon_flux(e_low, e_high)),
        expected,
        rtol=1e-12,
        atol=1e-15,
    )


def test_subclass_redefining_integrated_continuum_replaces_the_primitive():
    """A subclass redefining integrated_continuum replaces the primitive it inherits."""

    class Flat(Gauss):
        def integrated_continuum(self, e_low, e_high, *, El, sigma, norm):
            return jnp.asarray(e_high - e_low) * norm

    np.testing.assert_allclose(
        np.asarray(Flat().photon_flux(E_LOW, E_HIGH)), E_HIGH - E_LOW, rtol=1e-14
    )


# --- Multiplicative engine ------------------------------------------------------------


def _per_bin_factor(component, e_low, e_high, n_points):
    """The per-bin reference average of a multiplicative factor."""
    energy = jnp.linspace(e_low, e_high, n_points, axis=-1)
    factor = component.factor(energy, **_defaults(component))
    bin_width = e_high - e_low
    safe_width = jnp.where(bin_width > 0, bin_width, 1.0)
    avg = jsp.integrate.trapezoid(factor * energy, jnp.log(energy), axis=-1) / safe_width
    return jnp.where(bin_width > 0, avg, 0.0)


MULTIPLICATIVE = {name: getattr(multiplicative, name) for name in multiplicative.__all__}


@pytest.mark.parametrize("n_points", [2, 5])
@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("name", sorted(MULTIPLICATIVE))
def test_factor_matches_per_bin_evaluation(name, grid, n_points):
    component = MULTIPLICATIVE[name]()
    e_low, e_high = GRIDS[grid]
    np.testing.assert_allclose(
        np.asarray(component._factor(EnergyBins(e_low, e_high), _defaults(component), n_points)),
        np.asarray(_per_bin_factor(component, e_low, e_high, n_points)),
        rtol=1e-13,
        atol=0,
    )


def test_factor_evaluates_once_per_distinct_point():
    shapes = []

    class Toy(MultiplicativeComponent):
        tau: Param = param(0.3)

        def factor(self, energy, *, tau):
            shapes.append(energy.shape)
            return jnp.exp(-tau / energy)

    (Toy() * Powerlaw()).photon_flux(E_LOW, E_HIGH, n_points=5)
    assert shapes == [(4 * N_BINS + 1,)]


@pytest.mark.parametrize("table", ["mtable", "etable"])
@pytest.mark.parametrize("grid", ["contiguous", "gap", "unsorted", "zero-width", "scalar"])
def test_table_factor_matches_per_bin_evaluation(tmp_path, table, grid):
    """Shared bounds give the same table averages as the per-bin evaluation."""
    edges = np.geomspace(0.2, 15.0, 41)
    path = write_table(
        tmp_path / "m.fits",
        param_specs=[{"name": "t", "method": 0, "values": [0.1, 1.0], "initial": 0.5}],
        energ_lo=edges[:-1],
        energ_hi=edges[1:],
        spectra=np.stack([np.exp(-t / edges[:-1]) for t in (0.1, 1.0)]),
        additive=False,
    )
    component = (MTable if table == "mtable" else ETable)(path)
    e_low, e_high = GRIDS[grid]

    values = _defaults(component)
    np.testing.assert_allclose(
        np.asarray(component._factor(EnergyBins(e_low, e_high), values)),
        np.asarray(component._factor(EnergyBins(e_low, e_high, contiguous=False), values)),
        rtol=1e-13,
        atol=0,
    )
