import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.interpolate
import scipy.stats

from jaxspec.model import additive, multiplicative
from jaxspec.model.additive import (
    _H,
    _HC,
    Blackbody,
    Blackbodyrad,
    Gauss,
    Lorentz,
    NSatmos,
    Powerlaw,
)
from jaxspec.model.multiplicative import (
    Edge,
    FDcut,
    Gabs,
    Highecut,
    Phabs,
    Tbabs,
    Tbpcf,
    Wabs,
)
from jaxspec.model.operators import C_KMS

additive_components = {name: getattr(additive, name) for name in additive.__all__}
multiplicative_components = {name: getattr(multiplicative, name) for name in multiplicative.__all__}


@pytest.mark.parametrize("name", sorted({**additive_components, **multiplicative_components}))
def test_every_component_exposes_fittable_parameters(name):
    """Every component declares at least one parameter."""
    component = {**additive_components, **multiplicative_components}[name]()

    assert len(component.parameters()) > 0


def test_tbpcf_at_full_covering_fraction_matches_tbabs():
    """At `f=1` a partial-covering absorber is a plain absorber.

    The two read the same Wilms cross-section table and must interpolate it the same way
    (log-log), or identical physics gives slightly different transmission.
    """
    energy = jnp.geomspace(0.3, 12.0, 500)
    tbabs, tbpcf = Tbabs(), Tbpcf()

    np.testing.assert_allclose(
        np.asarray(tbpcf.factor(energy, nh=1.0, f=1.0)),
        np.asarray(tbabs.factor(energy, nh=1.0)),
        rtol=1e-12,
    )


def test_cross_section_tables_are_shared_between_components():
    """The cached loader must hand out the same array object, not a fresh copy."""
    assert Tbabs()._sigma is Tbpcf()._sigma
    assert Tbabs()._energy is Tbabs()._energy


@pytest.mark.parametrize("cls", [Phabs, Wabs])
def test_photoelectric_cross_section_is_extrapolated_past_its_table(cls):
    """The table spans 0.1-20 keV, where it is interpolated linearly. Outside it the
    cross-section is extrapolated in log-log, as for Tbabs, instead of vanishing above 20 keV
    (and absorbing everything below 0.1 keV)."""
    absorber = cls()
    table_energy, table_sigma = absorber._energy, absorber._sigma
    loglog = scipy.interpolate.interp1d(
        np.log(table_energy), np.log(table_sigma), fill_value="extrapolate"
    )

    for energy, nh in [(np.array([0.05, 0.08]), 1e-3), (np.array([19.99, 20.01, 25, 40, 80]), 50)]:
        inside = (energy >= table_energy[0]) & (energy <= table_energy[-1])
        sigma = np.where(
            inside, np.interp(energy, table_energy, table_sigma), np.exp(loglog(np.log(energy)))
        )
        np.testing.assert_allclose(absorber.factor(energy, nh=nh), np.exp(-nh * sigma), rtol=1e-10)


def test_edge_follows_xspec():
    """xszedg.f: exp(-D x^-3) for x = E / Ec >= 1, else 1."""
    energy = np.array([4.0, 4.9, 5.0, 7.0, 7.2, 8.0, 10.0, 20.0])
    x = energy / 7.1
    expected = np.where(x >= 1, np.exp(-0.8 / x**3), 1.0)

    got = Edge().factor(energy, Ec=7.1, D=0.8)

    np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-14)


def test_edge_gradients_are_finite_below_the_edge():
    values = {"edge_1.Ec": 20.0, "edge_1.D": 1.0, "edge_1.redshift": 0.1}
    edges = np.geomspace(0.3, 12.0, 50)

    def total(values):
        model = Edge(redshift=0.0) * Powerlaw()
        return model.photon_flux(edges[:-1], edges[1:], params=values).sum()

    grads = jax.grad(total)(values)

    assert all(np.isfinite(float(g)) for g in grads.values()), grads


# --- Redshift ---------------------------------------------------------------------------
#
# As the redshifted models of XSPEC: the spectrum of the source read at E (1 + z), so a
# bin receives the photons emitted between its bounds times 1 + z, over 1 + z.

_Z = 0.2
FINE = np.linspace(0.3, 12.0, 4001)


def _flux(component, edges=FINE):
    return np.asarray(component.photon_flux(edges[:-1], edges[1:]))


def test_a_redshifted_power_law_is_that_of_xspec():
    """powerLaw.cxx, zpowerLaw: K (E (1 + z))^-alpha."""
    shifted = FINE * (1 + _Z)
    expected = np.diff(shifted ** (1 - 1.7) / (1 - 1.7)) / (1 + _Z)

    got = _flux(Powerlaw(alpha=1.7, norm=1.0, redshift=_Z))

    np.testing.assert_allclose(got, expected, rtol=1e-11)


@pytest.mark.parametrize("cls", [Gauss, Lorentz])
def test_a_redshifted_line_is_the_line_moved_and_dimmed(cls):
    moved = cls(El=6.4 / (1 + _Z), sigma=0.05 / (1 + _Z), norm=2.0)

    got = _flux(cls(El=6.4, sigma=0.05, norm=2.0, redshift=_Z))

    np.testing.assert_allclose(got, _flux(moved) / (1 + _Z), rtol=1e-11, atol=1e-14)


def test_a_redshifted_factor_is_read_in_the_frame_of_the_absorber():
    middles = (FINE[:-1] + FINE[1:]) / 2
    expected = FDcut().factor(middles * (1 + _Z), Ec=5.0, Ef=1.0)

    got = (FDcut(Ec=5.0, Ef=1.0, redshift=_Z) * Powerlaw(alpha=0.0, norm=1.0)).photon_flux(
        FINE[:-1], FINE[1:]
    ) / np.diff(FINE)

    np.testing.assert_allclose(np.asarray(got), np.asarray(expected), rtol=1e-3)


def test_a_component_without_redshift_has_no_such_parameter():
    assert "redshift" not in Powerlaw().parameters()
    assert "redshift" in Powerlaw(redshift=0.1).parameters()
    assert "redshift" in Tbabs(redshift=0.1).parameters()


# --- Lines in energy, wavelength, frequency, of a width or a velocity --------------------


@pytest.mark.parametrize("cls", [Gauss, Lorentz])
def test_a_velocity_is_a_width_relative_to_the_position(cls):
    in_energy = _flux(cls(El=6.4, velocity=3000.0))
    in_wavelength = _flux(cls(lambdal=_HC / 6.4, velocity=3000.0))

    np.testing.assert_array_equal(in_energy, _flux(cls(El=6.4, sigma=6.4 * 3000.0 / C_KMS)))
    np.testing.assert_array_equal(
        in_wavelength, _flux(cls(lambdal=_HC / 6.4, sigma=_HC / 6.4 * 3000.0 / C_KMS))
    )


@pytest.mark.parametrize("cls", [Gauss, Lorentz])
def test_a_line_in_frequency_is_the_line_in_energy(cls):
    got = _flux(cls(nul=6.4 / _H, sigma=0.05 / _H))

    np.testing.assert_allclose(got, _flux(cls(El=6.4, sigma=0.05)), rtol=1e-9, atol=1e-14)


@pytest.mark.parametrize("cls, lost", [(Gauss, 1e-12), (Lorentz, 5e-4)])
def test_a_line_in_wavelength_holds_its_photons(cls, lost):
    """And, narrow, it is the line in energy of the same relative width."""
    width = 2e-3  # in Angström, at 1.94 Angström
    got = _flux(cls(lambdal=_HC / 6.4, sigma=width, norm=2.0))

    np.testing.assert_allclose(got.sum(), 2.0, rtol=lost)
    in_energy = _flux(cls(El=6.4, sigma=width * 6.4**2 / _HC, norm=2.0))
    np.testing.assert_allclose(got, in_energy, atol=2e-3 * in_energy.max())


@pytest.mark.parametrize(
    "arguments",
    [{"El": 6.4, "lambdal": 1.9}, {"lambdal": 1.9, "nul": 1e18}, {"El": 6.4, "nul": 1e18}],
)
def test_a_line_has_one_position(arguments):
    with pytest.raises(TypeError, match="takes one position"):
        Gauss(**arguments)


def test_a_line_has_one_width():
    with pytest.raises(TypeError, match="takes one width"):
        Lorentz(sigma=0.1, velocity=100.0)
    assert set(Gauss(lambdal=12.0, velocity=100.0).parameters()) == {"lambdal", "velocity", "norm"}


# Values whose exponential overflows float64 somewhere on 0.3-12 keV.
EXP_OVERFLOW = {
    "Blackbody": (Blackbody, {"kT": 0.01, "norm": 1.0}),
    "Blackbodyrad": (Blackbodyrad, {"kT": 0.01, "norm": 1.0}),
    "FDcut": (FDcut, {"Ec": 5.0, "Ef": 0.005}),
    "Highecut": (Highecut, {"Ec": 10.0, "Ef": 0.005}),
}


@pytest.mark.parametrize("name", EXP_OVERFLOW)
def test_exponential_cutoffs_have_finite_gradients(name):
    cls, values = EXP_OVERFLOW[name]
    model = cls() if cls in (Blackbody, Blackbodyrad) else cls() * Powerlaw()
    params = {f"{name.lower()}_1.{k}": v for k, v in values.items()}
    edges = np.geomspace(0.3, 12.0, 200)

    grads = jax.grad(lambda p: model.photon_flux(edges[:-1], edges[1:], params=p).sum())(params)

    assert all(np.isfinite(float(g)) for g in grads.values()), grads


@pytest.mark.parametrize(
    "line",
    [
        lambda: Gauss(redshift=0.1),
        lambda: Gauss(lambdal=12.0, redshift=0.1),
        lambda: Gauss(nul=5e17, sigma=1e15),
        lambda: Lorentz(lambdal=12.0, velocity=300.0),
    ],
)
def test_lines_evaluate_in_single_precision_without_warnings(line):
    edges = np.geomspace(0.3, 12.0, 100).astype(np.float32)

    with jax.enable_x64(False), warnings.catch_warnings():
        warnings.simplefilter("error")
        flux = line().photon_flux(edges[:-1], edges[1:])

    assert flux.dtype == np.float32


# --- NSatmos ----------------------------------------------------------------------------


def _nsatmos(energy, *, Tinf, mass, radius, distance, norm):
    """nsatmos.f: the table interpolated linearly in log T, log g and mu_crit (scipy), then
    in log-log in energy, and zero outside the energies of the table."""
    table = NSatmos()
    temperature, gravity, mucrit, table_energy, flux = (
        table._tab_temperature,
        table._tab_gravity,
        table._tab_mucrit,
        table._tab_energy,
        table._tab_flux,
    )
    r = 1e5 * radius / (2.95e5 * mass)
    zred1 = 1 / np.sqrt(1 - 1 / r)
    log_g = np.log10(6.67e-8 * 1.99e33 * mass / (1e5 * radius) ** 2 * zred1)
    mu = np.sqrt(1 - 6.75 / r**2 + 6.75 / r**3) if r < 1.5 else 0.0
    grid = scipy.interpolate.RegularGridInterpolator(
        (temperature, gravity, mucrit), flux, bounds_error=False, fill_value=None
    )  # extrapolated linearly beyond the table
    spectrum = grid([Tinf, log_g, mu])[0]

    e = table_energy * 10 ** (Tinf - 6) / zred1
    shift = 3 * (Tinf - 6) - np.log10(zred1) + 2 * np.log10(1e5 * radius / (3.09e21 * distance))
    log_counts = spectrum + shift - np.log10(1.602e-9 * e)
    counts = 10 ** np.interp(np.log(energy), np.log(e), log_counts)
    return norm * np.where((energy >= e[0]) & (energy <= e[-1]), counts, 0.0)


NS_EDGES = np.geomspace(0.3, 12.0, 300)
NSATMOS_CASES = {
    "between nodes": dict(Tinf=6.1, mass=1.4, radius=10.0, distance=10.0, norm=1.0),
    "compact": dict(Tinf=6.25, mass=2.0, radius=8.0, distance=5.0, norm=0.5),  # 1.36 R_S
    "table ends at 6.3 keV": dict(Tinf=5.3, mass=1.4, radius=10.0, distance=10.0, norm=1.0),
    "below the table": dict(Tinf=4.9, mass=1.4, radius=10.0, distance=10.0, norm=1.0),
}


@pytest.mark.parametrize("case", NSATMOS_CASES)
def test_nsatmos_follows_xspec(case):
    values = NSATMOS_CASES[case]
    params = {f"nsatmos_1.{k}": v for k, v in values.items()}

    got = NSatmos().photon_flux(NS_EDGES[:-1], NS_EDGES[1:], params=params)

    e_low, e_high = NS_EDGES[:-1], NS_EDGES[1:]
    expected = (_nsatmos(e_low, **values) + _nsatmos(e_high, **values)) / 2 * (e_high - e_low)
    np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-10)


@pytest.mark.parametrize(
    "mass, radius",
    [(3.0, 8.0), (1.4, 1.5), (3.0, 2.0)],
    ids=["0.9 R_S", "0.36 R_S, log g above the table", "0.23 R_S, log g above the table"],
)
def test_nsatmos_inside_its_schwarzschild_radius_is_dark_with_finite_gradients(mass, radius):
    params = {"nsatmos_1.mass": mass, "nsatmos_1.radius": radius}

    def total(params):
        return NSatmos().photon_flux(NS_EDGES[:-1], NS_EDGES[1:], params=params).sum()

    assert total(params) == 0.0
    grads = jax.grad(total)(params)
    assert all(np.isfinite(float(g)) for g in grads.values()), grads


def test_nsatmos_table_is_shared_between_components():
    assert NSatmos()._tab_flux is NSatmos()._tab_flux


# --- Delta lines ----------------------------------------------------------------------
#
# A line of width <= 0 is a delta line: its whole flux, the sigma -> 0+ limit of the
# profile, lands in the bin e_low <= E < e_high containing the line energy.

LINE_EDGES = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
LINE_BIN = 1  # [1.0, 1.5), which contains the 1.25 keV line of every case below

# name: (a line with the parameters of the case, those placing it at 1.25 keV with norm 2,
#        delta flux, a width narrow enough to converge to the delta, tolerance of that
#        convergence)
DELTA_LINES = {
    "Gauss": (Gauss, {"El": 1.25}, 2.0, 1e-6, 1e-12),
    "Gauss z": (
        lambda: Gauss(redshift=0.0),
        {"El": 1.25 * (1 + _Z), "redshift": _Z},
        2.0 / (1 + _Z),
        1e-6,
        1e-12,
    ),
    "Gauss a": (lambda: Gauss(lambdal=1.0), {"lambdal": _HC / 1.25}, 2.0, 1e-5, 1e-12),
    "Gauss a z": (
        lambda: Gauss(lambdal=1.0, redshift=0.0),
        {"lambdal": _HC / (1.25 * (1 + _Z)), "redshift": _Z},
        2.0 / (1 + _Z),
        1e-5,
        1e-12,
    ),
    "Gauss nu": (lambda: Gauss(nul=1.0), {"nul": 1.25 / _H}, 2.0, 1e-6 / _H, 1e-12),
    # Heavy Lorentzian wings leave ~1e-4 of the flux outside the line bin.
    "Lorentz": (Lorentz, {"El": 1.25}, 2.0, 1e-4, 1e-3),
    "Lorentz a": (lambda: Lorentz(lambdal=1.0), {"lambdal": _HC / 1.25}, 2.0, 1e-3, 1e-3),
}


def _line_params(name, **values):
    make, position, *_ = DELTA_LINES[name]
    prefix = f"{type(make()).__name__.lower()}_1"
    return {f"{prefix}.{k}": v for k, v in {**position, "norm": 2.0, **values}.items()}


def _line_flux(name, sigma, n_points=2, jit=False):
    make = DELTA_LINES[name][0]
    params = _line_params(name, sigma=sigma)

    def flux(e_low, e_high):
        return make().photon_flux(e_low, e_high, params=params, n_points=n_points)

    if jit:  # traced bounds, as in a fit
        flux = jax.jit(flux)
    return np.asarray(flux(LINE_EDGES[:-1], LINE_EDGES[1:]))


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("sigma", [0.0, -0.1])
@pytest.mark.parametrize("name", DELTA_LINES)
def test_line_without_width_is_a_delta_line(name, sigma, jit):
    """A width <= 0 puts the whole line flux in the bin of the line, and nothing elsewhere."""
    expected = np.zeros(LINE_EDGES.size - 1)
    expected[LINE_BIN] = DELTA_LINES[name][2]

    np.testing.assert_allclose(_line_flux(name, sigma, jit=jit), expected, rtol=1e-14, atol=0)


@pytest.mark.parametrize("cls", [Gauss, Lorentz])
# No frequency: E / h rounds an edge one ulp either way, by the jax version and the array
# shape. A frequency takes the branch of an energy, which El tests.
@pytest.mark.parametrize("position", [{"El": 1.5}, {"lambdal": _HC / 1.5}])
def test_delta_line_on_a_bin_edge_goes_to_the_upper_bin(cls, position):
    flux = cls(**position, sigma=0.0).photon_flux(LINE_EDGES[:-1], LINE_EDGES[1:])

    np.testing.assert_array_equal(np.asarray(flux), [0.0, 0.0, 1.0, 0.0, 0.0])


@pytest.mark.parametrize("n_points", [2, 10, 100, 1000])
@pytest.mark.parametrize("name", DELTA_LINES)
def test_delta_line_energy_flux_converges_to_the_line_energy(name, n_points):
    """The energy flux of a delta line is its flux times the mid energy of the sub-bin
    holding the line, so it converges to flux * E_line as n_points grows."""
    make, _, delta, *_ = DELTA_LINES[name]
    e_low, e_high, line = 1.0, 3.0, 1.25  # a line far from the bin mid energy
    params = _line_params(name, sigma=0.0)

    model = make().named("m")
    flux = model.integrated_flux(
        e_low, e_high, params=params, energy=True, n_points=n_points, n_grid=1
    )

    half_sub_bin = (e_high - e_low) / (n_points - 1) / 2
    np.testing.assert_allclose(float(flux), delta * line, rtol=half_sub_bin / line, atol=0)


@pytest.mark.parametrize("name", DELTA_LINES)
def test_narrow_line_converges_to_the_delta_line(name):
    *_, sigma, rtol = DELTA_LINES[name]
    delta = _line_flux(name, 0.0)

    narrow = _line_flux(name, sigma)

    np.testing.assert_allclose(narrow, delta, rtol=rtol, atol=rtol * delta.max())


_Z_LINE = 0.3


def _over_positive(profile, edges):
    """The share of a scipy profile in each bin, of what it holds above 0."""
    return np.diff(profile.cdf(edges)) / profile.sf(0.0)


# name: (the line of a width at 6.4012 keV observed, its exact flux per bin)
EXACT_LINES = {
    "Lorentz": (
        lambda sigma: Lorentz(El=6.4012, sigma=sigma),
        lambda edges, sigma: _over_positive(scipy.stats.cauchy(6.4012, sigma / 2), edges),
    ),
    "Gauss z": (
        lambda sigma: Gauss(El=6.4012 * (1 + _Z_LINE), sigma=sigma, redshift=_Z_LINE),
        lambda edges, sigma: _over_positive(
            scipy.stats.norm(6.4012 * (1 + _Z_LINE), sigma), edges * (1 + _Z_LINE)
        )
        / (1 + _Z_LINE),
    ),
    # sigma in Angström; a wavelength falls as the energy grows
    "Gauss a": (
        lambda sigma: Gauss(lambdal=_HC / 6.4012, sigma=sigma),
        lambda edges, sigma: -_over_positive(scipy.stats.norm(_HC / 6.4012, sigma), _HC / edges),
    ),
    "Lorentz a": (
        lambda sigma: Lorentz(lambdal=_HC / 6.4012, sigma=sigma),
        lambda edges, sigma: -_over_positive(
            scipy.stats.cauchy(_HC / 6.4012, sigma / 2), _HC / edges
        ),
    ),
}


@pytest.mark.parametrize("sigma", [1e-3, 5e-3, 0.1])
@pytest.mark.parametrize("name", EXACT_LINES)
def test_lines_are_integrated_exactly_in_each_bin(name, sigma):
    """However narrow the line is next to the bins (15 eV here), as XSPEC does."""
    line, exact = EXACT_LINES[name]
    edges = np.arange(6.0, 7.0, 0.015)

    got = line(sigma).photon_flux(edges[:-1], edges[1:])

    np.testing.assert_allclose(np.asarray(got), exact(edges, sigma), rtol=1e-9, atol=1e-13)


@pytest.mark.parametrize("sigma", [0.1, 0.5])
def test_lorentz_wings_are_exact_in_single_precision(sigma):
    """The wings of a resolved Lorentzian carry a few percent of its flux."""
    edges = np.arange(0.3, 12.0, 0.005, dtype=np.float32)
    params = {"lorentz_1.El": np.float32(6.4), "lorentz_1.sigma": np.float32(sigma)}

    with jax.enable_x64(False):
        got = Lorentz().photon_flux(edges[:-1], edges[1:], params=params)

    a = 2 * (edges.astype(np.float64) - np.float32(6.4)) / np.float32(sigma)
    # over the photons above 0 keV
    exact = np.diff(np.arctan(a)) / np.pi / (0.5 + np.arctan(2 * 6.4 / sigma) / np.pi)
    assert got.dtype == np.float32
    np.testing.assert_allclose(np.asarray(got), exact, rtol=1e-5)


@pytest.mark.parametrize("sigma", [0.1, 0.0, -0.1])
@pytest.mark.parametrize("name", DELTA_LINES)
def test_line_gradients_are_finite_at_any_width(name, sigma):
    cls = DELTA_LINES[name][0]

    def total(params):
        return cls().photon_flux(LINE_EDGES[:-1], LINE_EDGES[1:], params=params).sum()

    grads = jax.grad(total)(_line_params(name, sigma=sigma))

    assert all(np.isfinite(float(g)) for g in grads.values()), grads


# --- Gabs -------------------------------------------------------------------------------

GABS_EDGES = np.arange(3.0, 79.0 + 1e-9, 0.04)  # bins of 40 eV, as NuSTAR's


def _absorbed(tau, sigma, E0):
    """The equivalent width of the line, in keV, from the photon flux of a flat continuum."""
    model = (Gabs(tau=tau, sigma=sigma, E0=E0) * Powerlaw(alpha=0.0, norm=1.0)).named("m")
    width = np.diff(GABS_EDGES)
    factor = np.asarray(model.photon_flux(GABS_EDGES[:-1], GABS_EDGES[1:])) / width
    return np.sum((1 - factor) * width)


@pytest.mark.parametrize("E0", [6.70, 6.72, 6.98], ids=["mid-bin", "on an edge", "near one"])
def test_gabs_keeps_a_line_narrower_than_a_bin(E0):
    """A shallow line of 5 eV on bins of 40 eV has the equivalent width of the exact mean of
    exp(-tau g) over each bin, wherever it lies."""
    tau, sigma = 1e-4, 0.005  # a depth of 0.008 at its centre
    energy = np.linspace(GABS_EDGES[:-1], GABS_EDGES[1:], 4001, axis=-1)
    g = scipy.stats.norm.pdf(energy, E0, sigma) / scipy.stats.norm.cdf(E0 / sigma)
    mean = np.trapezoid(np.exp(-tau * g), energy, axis=-1) / np.diff(GABS_EDGES)
    exact = np.sum((1 - mean) * np.diff(GABS_EDGES))

    np.testing.assert_allclose(_absorbed(tau, sigma, E0), exact, rtol=1e-2)


def test_gabs_of_no_width_is_a_delta_line():
    """All its optical depth in the bin that holds E0."""
    np.testing.assert_allclose(_absorbed(1e-3, 0.0, 6.70), 0.04 * (1 - np.exp(-1e-3 / 0.04)))
