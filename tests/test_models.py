import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.interpolate
import scipy.stats

from jaxspec.model import additive, multiplicative
from jaxspec.model.additive import (
    _HC,
    Additiveconstant,
    Agauss,
    Blackbody,
    Blackbodyrad,
    Gauss,
    Lorentz,
    NSatmos,
    Powerlaw,
    Zagauss,
    Zgauss,
)
from jaxspec.model.multiplicative import (
    FDcut,
    Highecut,
    MultiplicativeConstant,
    Phabs,
    Tbabs,
    Wabs,
    Zedge,
)

additive_components = {name: getattr(additive, name) for name in additive.__all__}
multiplicative_components = {name: getattr(multiplicative, name) for name in multiplicative.__all__}


@pytest.mark.parametrize("test_input", list(additive_components.keys()))
def test_additive_components(test_input):
    energy = jnp.geomspace(0.5, 10, 1000)
    e_low = energy[:-1]
    e_high = energy[1:]

    spectral_model = (
        MultiplicativeConstant()
        * MultiplicativeConstant()
        * (Additiveconstant() + additive_components[test_input]())
    )
    out = spectral_model.photon_flux(e_low, e_high)
    assert out.shape == e_low.shape


@pytest.mark.parametrize("name", sorted({**additive_components, **multiplicative_components}))
def test_every_component_exposes_fittable_parameters(name):
    """Every component declares at least one parameter."""
    component = {**additive_components, **multiplicative_components}[name]()

    assert len(component.params()) > 0


@pytest.mark.parametrize("test_input", list(multiplicative_components.keys()))
def test_multiplicative_components(test_input):
    energy = jnp.geomspace(0.5, 10, 1000)
    e_low = energy[:-1]
    e_high = energy[1:]

    spectral_model = (
        MultiplicativeConstant()
        * multiplicative_components[test_input]()
        * (Additiveconstant() + Additiveconstant())
    )
    out = spectral_model.photon_flux(e_low, e_high)
    assert out.shape == e_low.shape


def test_mermaid_representation(tmp_path):
    spectral_model = Tbabs() * (Powerlaw() + Blackbodyrad())
    expected = """flowchart LR
    n0("Tbabs (1)")
    n1{"×"}
    n2("Powerlaw (1)")
    n3{"+"}
    n4("Blackbodyrad (1)")
    n0 --> n1
    n2 --> n3
    n3 --> n1
    n4 --> n3
    out("Output")
    n1 --> out"""

    assert spectral_model.to_mermaid() == expected
    assert spectral_model.to_mermaid(tmp_path / "model.mmd") is None
    assert (tmp_path / "model.mmd").read_text() == expected + "\n"


def test_mermaid_labels_components_by_class_and_number():
    mermaid = (MultiplicativeConstant() * (Powerlaw() + Powerlaw())).to_mermaid()

    assert '("MultiplicativeConstant (1)")' in mermaid
    assert '("Powerlaw (1)")' in mermaid and '("Powerlaw (2)")' in mermaid


def test_tbpcf_at_full_covering_fraction_matches_tbabs():
    """At `f=1` a partial-covering absorber is a plain absorber.

    The two read the same Wilms cross-section table and must interpolate it the same way
    (log-log), or identical physics gives slightly different transmission.
    """
    from jaxspec.model.multiplicative import Tbpcf

    energy = jnp.geomspace(0.3, 12.0, 500)
    tbabs, tbpcf = Tbabs(), Tbpcf()

    np.testing.assert_allclose(
        np.asarray(tbpcf.factor(energy, nh=1.0, f=1.0)),
        np.asarray(tbabs.factor(energy, nh=1.0)),
        rtol=1e-12,
    )


def test_cross_section_tables_are_shared_between_components():
    """The cached loader must hand out the same array object, not a fresh copy."""
    from jaxspec.model.multiplicative import Tbpcf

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


def test_zedge_follows_xspec():
    """xszedg.f: exp(-D x^-3) for x = E (1 + z) / Ec >= 1, else 1."""
    energy = np.array([4.0, 4.9, 5.0, 7.0, 7.2, 8.0, 10.0, 20.0])
    for z in (0.0, 0.5):
        x = energy * (1 + z) / 7.1
        expected = np.where(x >= 1, np.exp(-0.8 / x**3), 1.0)

        got = Zedge().factor(energy, Ec=7.1, D=0.8, z=z)

        np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-14)


def test_zedge_gradients_are_finite_below_the_edge():
    values = {"zedge_1.Ec": 20.0, "zedge_1.D": 1.0, "zedge_1.z": 0.1}
    edges = np.geomspace(0.3, 12.0, 50)

    def total(values):
        return (Zedge() * Powerlaw()).photon_flux(edges[:-1], edges[1:], params=values).sum()

    grads = jax.grad(total)(values)

    assert all(np.isfinite(float(g)) for g in grads.values()), grads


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


@pytest.mark.parametrize("cls", [Agauss, Zagauss, Zgauss])
def test_lines_evaluate_in_single_precision_without_warnings(cls):
    edges = np.geomspace(0.3, 12.0, 100).astype(np.float32)

    with jax.enable_x64(False), warnings.catch_warnings():
        warnings.simplefilter("error")
        flux = cls().photon_flux(edges[:-1], edges[1:])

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
    grid = scipy.interpolate.RegularGridInterpolator((temperature, gravity, mucrit), flux)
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
_Z = 0.2

# name: (component, parameters placing the line at 1.25 keV with norm 2, delta flux,
#        a width narrow enough to converge to the delta, tolerance of that convergence)
DELTA_LINES = {
    "Gauss": (Gauss, {"El": 1.25}, 2.0, 1e-6, 1e-12),
    "Zgauss": (Zgauss, {"El": 1.25 * (1 + _Z), "redshift": _Z}, 2.0 / (1 + _Z) ** 2, 1e-3, 1e-9),
    "Agauss": (Agauss, {"lambdal": _HC / 1.25}, 2.0 * 1.25**2 / _HC, 1e-3, 1e-6),
    "Zagauss": (
        Zagauss,
        {"lambdal": _HC / (1.25 * (1 + _Z)), "redshift": _Z},
        2.0 * (1.25 * (1 + _Z)) ** 2 / _HC,
        1e-3,
        1e-6,
    ),
    # Heavy Lorentzian wings leave ~1e-4 of the flux outside the line bin.
    "Lorentz": (Lorentz, {"E_l": 1.25}, 2.0, 1e-4, 1e-3),
}


def _line_params(name, **values):
    cls, position, *_ = DELTA_LINES[name]
    prefix = f"{cls.__name__.lower()}_1"
    return {f"{prefix}.{k}": v for k, v in {**position, "norm": 2.0, **values}.items()}


def _line_flux(name, sigma, n_points=2, jit=False):
    cls = DELTA_LINES[name][0]
    params = _line_params(name, sigma=sigma)

    def flux(e_low, e_high):
        return cls().photon_flux(e_low, e_high, params=params, n_points=n_points)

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


@pytest.mark.parametrize("cls, line", [(Gauss, "El"), (Zgauss, "El"), (Lorentz, "E_l")])
def test_delta_line_on_a_bin_edge_goes_to_the_upper_bin(cls, line):
    prefix = f"{cls.__name__.lower()}_1"
    params = {f"{prefix}.{line}": 1.5, f"{prefix}.sigma": 0.0, f"{prefix}.norm": 1.0}

    flux = cls().photon_flux(LINE_EDGES[:-1], LINE_EDGES[1:], params=params)

    np.testing.assert_array_equal(np.asarray(flux), [0.0, 0.0, 1.0, 0.0, 0.0])


# Lorentz integrates each bin as a whole, so its energy flux takes the mid energy of the bin.
@pytest.mark.parametrize("n_points", [2, 10, 100, 1000])
@pytest.mark.parametrize("name", [name for name in DELTA_LINES if name != "Lorentz"])
def test_delta_line_energy_flux_converges_to_the_line_energy(name, n_points):
    """The energy flux of a delta line is its flux times the mid energy of the sub-bin
    holding the line, so it converges to flux * E_line as n_points grows."""
    cls, _, delta, *_ = DELTA_LINES[name]
    e_low, e_high, line = 1.0, 3.0, 1.25  # a line far from the bin mid energy
    params = _line_params(name, sigma=0.0)

    flux = cls().energy_flux(
        np.array([e_low]), np.array([e_high]), params=params, n_points=n_points
    )

    half_sub_bin = (e_high - e_low) / (n_points - 1) / 2
    np.testing.assert_allclose(np.asarray(flux), [delta * line], rtol=half_sub_bin / line, atol=0)


@pytest.mark.parametrize("name", DELTA_LINES)
def test_narrow_line_converges_to_the_delta_line(name):
    *_, sigma, rtol = DELTA_LINES[name]
    delta = _line_flux(name, 0.0)

    # Agauss and Zagauss integrate their profile numerically, which needs fine sub-bins.
    narrow = _line_flux(name, sigma, n_points=20_001 if name in ("Agauss", "Zagauss") else 2)

    np.testing.assert_allclose(narrow, delta, rtol=rtol, atol=rtol * delta.max())


_Z_LINE = 0.3
# name: (component, parameters of a line at 6.4012 keV observed, its exact flux per bin)
EXACT_LINES = {
    "Lorentz": (
        Lorentz,
        lambda sigma: {"E_l": 6.4012, "sigma": sigma},
        lambda edges, sigma: np.diff(scipy.stats.cauchy(6.4012, sigma / 2).cdf(edges)),
    ),
    "Zgauss": (
        Zgauss,
        lambda sigma: {"El": 6.4012 * (1 + _Z_LINE), "sigma": sigma, "redshift": _Z_LINE},
        lambda edges, sigma: np.diff(
            scipy.stats.norm(6.4012 * (1 + _Z_LINE), sigma).cdf(edges * (1 + _Z_LINE))
        )
        / (1 + _Z_LINE) ** 2,
    ),
}


@pytest.mark.parametrize("sigma", [1e-3, 5e-3, 0.1])
@pytest.mark.parametrize("name", EXACT_LINES)
def test_lines_are_integrated_exactly_in_each_bin(name, sigma):
    """However narrow the line is next to the bins (15 eV here), as XSPEC does."""
    cls, position, exact = EXACT_LINES[name]
    edges = np.arange(6.0, 7.0, 0.015)
    params = {f"{name.lower()}_1.{k}": v for k, v in position(sigma).items()}

    got = cls().photon_flux(edges[:-1], edges[1:], params=params)

    np.testing.assert_allclose(np.asarray(got), exact(edges, sigma), rtol=1e-9, atol=1e-13)


@pytest.mark.parametrize("sigma", [0.1, 0.5])
def test_lorentz_wings_are_exact_in_single_precision(sigma):
    """The wings of a resolved Lorentzian carry a few percent of its flux."""
    edges = np.arange(0.3, 12.0, 0.005, dtype=np.float32)
    params = {"lorentz_1.E_l": np.float32(6.4), "lorentz_1.sigma": np.float32(sigma)}

    with jax.enable_x64(False):
        got = Lorentz().photon_flux(edges[:-1], edges[1:], params=params)

    a = 2 * (edges.astype(np.float64) - np.float32(6.4)) / np.float32(sigma)
    exact = np.diff(np.arctan(a)) / np.pi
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
