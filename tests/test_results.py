"""`FitResult` on posterior draws written by hand: the fluxes and the luminosities, what
is registered, the convergence, the chain, and the comparison of two results."""

import arviz as az
import astropy.units as u
import numpy as np
import numpyro.distributions as dist
import pytest

from astropy.cosmology import FlatLambdaCDM, Planck18

from jaxspec.forward import Model
from jaxspec.model import Diskbb, Powerlaw, Tbabs
from jaxspec.plot import plot_corner_comparison
from jaxspec.result import FitResult

PHOTONS = u.photon / u.cm**2 / u.s


def powerlaw_result(observations, posterior, prior=None, **params):
    """A result of a power law on PN, named "src", with the given posterior draws."""
    priors = {"alpha": dist.Uniform(0, 5), "norm": dist.LogUniform(1e-5, 1e-2)}
    model = Model()
    model.add(observations[0], Powerlaw(**(priors | params)).named("src"))
    return FitResult(
        model, az.from_dict({"posterior": posterior} | ({"prior": prior} if prior else {}))
    )


def draws(n_chains=1, n_draws=70, seed=0):
    """Posterior draws of the power law, spread around alpha = 1.5 and norm = 1e-3."""
    rng = np.random.default_rng(seed)
    shape = (n_chains, n_draws)
    return {
        "src.powerlaw_1.alpha": 1.5 + 0.1 * rng.standard_normal(shape),
        "src.powerlaw_1.norm": 1e-3 * (1 + 0.1 * rng.standard_normal(shape)),
    }


def energy_flux(posterior, e_min, e_max):
    """The analytic energy flux of the power law draws over [e_min, e_max], in keV/cm2/s."""
    alpha, norm = posterior["src.powerlaw_1.alpha"], posterior["src.powerlaw_1.norm"]
    return norm * (e_max ** (2 - alpha) - e_min ** (2 - alpha)) / (2 - alpha)


@pytest.mark.parametrize("frame", ["observer", "source"])
def test_luminosity_of_a_power_law(observations, frame):
    """4 pi D_L^2 times the flux of the band as given, or divided by 1 + z for a band in
    the frame of the source (XSPEC lumin), for every draw."""
    posterior, z = draws(), 1.0
    result = powerlaw_result(observations, posterior)
    shift = 1.0 if frame == "observer" else 1.0 / (1 + z)
    flux = energy_flux(posterior, 2.0 * shift, 10.0 * shift) * u.keV / u.cm**2 / u.s
    expected = (4 * np.pi * Planck18.luminosity_distance(z) ** 2 * flux).to(u.erg / u.s)

    value = result.luminosity(2.0, 10.0, redshift=z, frame=frame)
    np.testing.assert_allclose(value, expected.value, rtol=1e-6)


@pytest.mark.parametrize("frame", ["observer", "source"])
@pytest.mark.parametrize("free", [True, False])
def test_luminosity_at_the_redshift_of_a_parameter(observations, frame, free):
    """A parameter of the fit as the redshift: its value when it is fixed, and when it is
    free a distance and a band for each draw."""
    posterior = draws()
    z = np.linspace(0.05, 0.3, 70)[None] if free else 0.1
    if free:
        posterior["src.powerlaw_1.redshift"] = z
    result = powerlaw_result(observations, posterior, redshift=dist.Uniform(0, 1) if free else z)
    param = result.model.parameters["src.powerlaw_1.redshift"]
    # The power law of the draws is the one emitted: observed, it is read at E(1 + z),
    # over 1 + z.
    shift = 1.0 if frame == "observer" else 1.0 / (1 + z)
    emitted = energy_flux(posterior, 2.0 * shift * (1 + z), 10.0 * shift * (1 + z))
    flux = emitted / (1 + z) ** 2 * u.keV / u.cm**2 / u.s
    expected = (4 * np.pi * Planck18.luminosity_distance(z) ** 2 * flux).to(u.erg / u.s)

    value = result.luminosity(2.0, 10.0, redshift=param, frame=frame, register=True)
    np.testing.assert_allclose(value, expected.value, rtol=1e-6)
    registered = result.inference_data.posterior["derived.src.luminosity_2_10"]
    assert registered.attrs["redshift"] == "src.powerlaw_1.redshift"
    with pytest.raises(ValueError, match="not a parameter of the fit"):
        result.luminosity(2.0, 10.0, redshift=Powerlaw(redshift=0.1).redshift)


def test_flux_of_a_model_written_with_the_components_of_the_fit(observations):
    """A model written with components of the fit takes their posterior: the power law
    without its absorption, in energy or in photons as the unit says."""
    posterior = draws()
    powerlaw = Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-5, 1e-2))
    model = Model()
    model.add(observations[0], (Tbabs(nh=1.0) * powerlaw).named("src"))
    result = FitResult(model, az.from_dict({"posterior": posterior}))

    expected = (energy_flux(posterior, 2.0, 10.0) * u.keV).to_value(u.erg)
    np.testing.assert_allclose(result.flux(2.0, 10.0, model=powerlaw), expected, rtol=1e-6)
    assert np.all(result.flux(2.0, 10.0) < expected)  # the model of the fit is absorbed
    alpha, norm = posterior["src.powerlaw_1.alpha"], posterior["src.powerlaw_1.norm"]
    photons = norm * (10.0 ** (1 - alpha) - 2.0 ** (1 - alpha)) / (1 - alpha)
    np.testing.assert_allclose(result.flux(2.0, 10.0, PHOTONS, model=powerlaw), photons, rtol=1e-6)

    with pytest.raises(ValueError, match="Name the model"):
        result.flux(2.0, 10.0, model=powerlaw, register=True)
    result.luminosity(2.0, 10.0, redshift=0.1, model=powerlaw.named("bare"), register=True)
    assert "derived.bare.luminosity_2_10" in result.inference_data.posterior


def test_luminosity_takes_a_redshift_or_a_distance(observations):
    result = powerlaw_result(observations, draws())

    with pytest.raises(ValueError):
        result.luminosity(0.7, 1.2)
    with pytest.raises(ValueError):
        result.luminosity(0.7, 1.2, distance=10 * u.kpc, redshift=0.1)
    # A distance is the luminosity distance of a nearby source, even a star at 10 pc.
    distance, flux = 10 * u.pc, result.flux(0.7, 1.2) * u.erg / u.cm**2 / u.s
    np.testing.assert_allclose(
        result.luminosity(0.7, 1.2, distance=distance, register=True),
        (4 * np.pi * distance**2 * flux).to_value(u.erg / u.s),
        rtol=1e-6,
    )
    with pytest.raises(ValueError, match="already"):  # registered for another distance
        result.luminosity(0.7, 1.2, distance=2 * distance, register=True)


def test_registered_bands_keep_their_edges(observations):
    result = powerlaw_result(observations, draws())
    low = result.flux(0.2, 2.0, PHOTONS, register=True)
    high = result.flux(0.25, 2.0, PHOTONS, register=True)
    luminosity = result.luminosity(0.25, 2.0, redshift=0.1, register=True)

    posterior = result.inference_data.posterior
    np.testing.assert_array_equal(posterior["derived.src.photon_flux_0.2_2"], low)
    np.testing.assert_array_equal(posterior["derived.src.photon_flux_0.25_2"], high)
    np.testing.assert_array_equal(posterior["derived.src.luminosity_0.25_2"], luminosity)


def test_a_registered_name_is_not_reused_for_another_band(observations):
    result = powerlaw_result(observations, draws())
    result.flux(0.1234567, 2.0, register=True)
    result.flux(0.1234567, 2.0, register=True)

    with pytest.raises(ValueError, match="already"):
        result.flux(0.12345671, 2.0, register=True)


@pytest.mark.parametrize(
    "other",
    [
        {"frame": "observer"},
        {"redshift": 0.1},
        {"unit": u.W},
        {"cosmology": FlatLambdaCDM(H0=70, Om0=0.3)},
    ],
    ids=["frame", "redshift", "unit", "cosmology"],
)
def test_a_registered_luminosity_is_not_replaced_by_another_one(observations, other):
    result = powerlaw_result(observations, draws())
    first = result.luminosity(2.0, 10.0, redshift=1.0, register=True)

    with pytest.raises(ValueError, match="already"):
        result.luminosity(2.0, 10.0, **({"redshift": 1.0} | other), register=True)
    posterior = result.inference_data.posterior
    np.testing.assert_array_equal(posterior["derived.src.luminosity_2_10"], first)


def test_input_parameters_refuse_a_free_parameter_missing_from_the_posterior(observations):
    """A NumPyro model of your own must record what it gives forward under the names of
    the parameters: a free one missing from the posterior raises."""
    posterior = draws()
    del posterior["src.powerlaw_1.alpha"]
    result = powerlaw_result(observations, posterior)

    with pytest.raises(ValueError, match="src.powerlaw_1.alpha"):
        result.input_parameters


def test_input_parameters_follow_the_posterior(observations):
    """Nothing is cached: dropping draws is seen by the next flux."""
    result = powerlaw_result(observations, draws())
    assert result.flux(0.5, 2.0).shape == (1, 70)

    result.inference_data = result.inference_data.sel(draw=slice(20, None))
    assert result.flux(0.5, 2.0).shape == (1, 50)


def test_to_chain_of_a_single_parameter(observations):
    posterior = draws()
    del posterior["src.powerlaw_1.alpha"]
    result = powerlaw_result(observations, posterior, alpha=1.5)

    samples = result.to_chain("one").samples
    np.testing.assert_array_equal(
        samples["src.powerlaw_1.norm"], posterior["src.powerlaw_1.norm"][0]
    )


def disk_result(observations, posterior, prior=None, **disk):
    """A power law of the draws and a disk on PN, named "src"."""
    priors = {"alpha": dist.Uniform(0, 5), "norm": dist.LogUniform(1e-5, 1e-2)}
    model = Model()
    model.add(observations[0], (Powerlaw(**priors) + Diskbb(**disk)).named("src"))
    return FitResult(
        model, az.from_dict({"posterior": posterior} | ({"prior": prior} if prior else {}))
    )


DERIVED = "derived.src.diskbb_1.norm_xspec"


@pytest.mark.parametrize(
    "prior", [None, {DERIVED: np.arange(10.0)[None]}], ids=["no prior", "prior"]
)
def test_constant_quantities_are_left_out(observations, prior):
    """A quantity derived from fixed parameters only cannot vary: it has no R-hat and no
    spread, so it is neither in the convergence check nor in the chain, whatever the other
    groups of the result hold."""
    posterior = draws(n_chains=4, n_draws=1000) | {DERIVED: np.ones((4, 1000))}
    result = disk_result(observations, posterior, prior=prior, Tin=1.0, norm=1e-3)

    assert result.converged
    assert set(result.to_chain("constant").samples.columns) == {
        "src.powerlaw_1.alpha",
        "src.powerlaw_1.norm",
        "weight",
    }
    result.table()
    result.plot_corner()


def test_a_quantity_of_free_parameters_is_kept_even_constant(observations):
    """Constant in the posterior only, as in a chain that never moved: it is kept."""
    posterior = draws(n_chains=4, n_draws=1000)
    posterior |= {
        "src.diskbb_1.Tin": np.ones((4, 1000)),
        "src.diskbb_1.norm": np.full((4, 1000), 1e-3),
        DERIVED: np.ones((4, 1000)),
    }
    free = {"Tin": dist.Uniform(0.1, 5.0), "norm": dist.LogUniform(1e-6, 1e-2)}
    result = disk_result(observations, posterior, **free)

    assert not result.converged
    assert DERIVED in result.to_chain("stuck").samples.columns


def test_a_parameter_that_never_moved_has_not_converged(observations):
    posterior = draws(n_chains=4, n_draws=1000)
    posterior["src.powerlaw_1.alpha"] = np.full((4, 1000), 1.5)

    assert not powerlaw_result(observations, posterior).converged


def test_a_fitter_that_judged_its_convergence_is_believed(observations):
    """VI and NS note in the attributes whether they converged: the chains are not read."""
    result = powerlaw_result(observations, draws(n_chains=4, n_draws=1000))
    assert result.converged

    result.inference_data.attrs["converged"] = 0
    assert not result.converged


def test_compare(observations):
    results = {f"run {seed}": powerlaw_result(observations, draws(seed=seed)) for seed in (0, 1)}
    plot_corner_comparison(results)
