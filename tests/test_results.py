import arviz as az
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import numpyro.distributions as dist
import pytest

from astropy.cosmology import FlatLambdaCDM, Planck18

from jaxspec.forward import Model
from jaxspec.model import Diskbb, Powerlaw
from jaxspec.plot import plot_corner_comparison
from jaxspec.result import FitResult


def powerlaw_result(observations, posterior, prior=None, **params):
    """A result of a power law on PN, named "src", with the given posterior draws."""
    priors = {"alpha": dist.Uniform(0, 5), "norm": dist.LogUniform(1e-5, 1e-2)}
    model = Model()
    model.add(observations[0], Powerlaw(**(priors | params)).named("src"))
    return FitResult(model, az.from_dict(posterior=posterior, prior=prior))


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


@pytest.mark.parametrize("observer_frame", [True, False], ids=["observer", "rest"])
def test_luminosity_of_a_power_law(observations, observer_frame):
    """4 pi D_L^2 times the flux of the band as given, or divided by 1 + z for a band in
    the frame of the source (XSPEC lumin), for every draw."""
    posterior, z = draws(), 1.0
    result = powerlaw_result(observations, posterior)
    shift = 1.0 if observer_frame else 1.0 / (1 + z)
    flux = energy_flux(posterior, 2.0 * shift, 10.0 * shift) * u.keV / u.cm**2 / u.s
    expected = (4 * np.pi * Planck18.luminosity_distance(z) ** 2 * flux).to(u.erg / u.s)

    value = result.luminosity(2.0, 10.0, redshift=z, observer_frame=observer_frame)
    np.testing.assert_allclose(value, expected.value, rtol=1e-6)


def test_registered_bands_keep_their_edges(observations):
    result = powerlaw_result(observations, draws())
    low = result.photon_flux(0.2, 2.0, register=True)
    high = result.photon_flux(0.25, 2.0, register=True)
    luminosity = result.luminosity(0.25, 2.0, redshift=0.1, register=True)

    posterior = result.inference_data.posterior
    np.testing.assert_array_equal(posterior["derived.src.photon_flux_0.2_2"], low)
    np.testing.assert_array_equal(posterior["derived.src.photon_flux_0.25_2"], high)
    np.testing.assert_array_equal(posterior["derived.src.luminosity_0.25_2"], luminosity)


def test_a_registered_name_is_not_reused_for_another_band(observations):
    result = powerlaw_result(observations, draws())
    result.energy_flux(0.1234567, 2.0, register=True)
    result.energy_flux(0.1234567, 2.0, register=True)

    with pytest.raises(ValueError, match="already"):
        result.energy_flux(0.12345671, 2.0, register=True)


@pytest.mark.parametrize(
    "other",
    [
        {"observer_frame": False},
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


def test_input_parameters_compute_the_links(observations):
    posterior = draws()
    del posterior["src.powerlaw_1.norm"]
    result = powerlaw_result(observations, posterior)
    result.model.parameters.link("src.powerlaw_1.norm", lambda a: 1e-4 * a, "src.powerlaw_1.alpha")

    values = result.input_parameters
    np.testing.assert_allclose(
        values["src.powerlaw_1.norm"], 1e-4 * posterior["src.powerlaw_1.alpha"]
    )


def test_input_parameters_follow_the_posterior_and_the_table(observations):
    """Nothing is cached: dropping draws, or fixing a parameter on the result, is seen by
    the next flux."""
    result = powerlaw_result(observations, draws())
    assert result.photon_flux(0.5, 2.0).shape == (1, 70)

    result.inference_data = result.inference_data.sel(draw=slice(20, None))
    assert result.photon_flux(0.5, 2.0).shape == (1, 50)

    result.model.parameters.fix("src.powerlaw_1.alpha", value=2.0)
    np.testing.assert_array_equal(result.input_parameters["src.powerlaw_1.alpha"], 2.0)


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
    return FitResult(model, az.from_dict(posterior=posterior, prior=prior))


DERIVED = "derived.src.diskbb_1.norm_xspec"


@pytest.mark.parametrize("prior", [None, {DERIVED: np.arange(10.0)}], ids=["no prior", "prior"])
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


@pytest.mark.slow
def test_plot_ppc(get_result_list):
    for result in get_result_list[1]:
        result.plot_ppc(components=True, background=False)


@pytest.mark.slow
@pytest.mark.parametrize("rebin", ["min_counts", "grouping"])
def test_plot_rebin(get_result_list, rebin):
    result = get_result_list[1][0]
    result.plot_ppc(components=True, background=False, **{rebin: 10})


@pytest.mark.slow
@pytest.mark.parametrize("scale", ["linear", "semilogx", "semilogy", "loglog"])
def test_plot_scales(get_result_list, scale):
    result = get_result_list[1][0]
    result.plot_ppc(components=True, background=False, scale=scale)


@pytest.mark.slow
def test_plot_ppc_components(get_result_list):
    for result in get_result_list[1]:
        result.plot_ppc(n_sigmas=2)


@pytest.mark.slow
@pytest.mark.parametrize("x_unit", ["angstrom", "keV", "Hz", "nm", "attoGauss"])
def test_plot_ppc_units(get_result_list, x_unit):
    for result in get_result_list[1]:
        if x_unit == "attoGauss":
            with pytest.raises(ValueError):
                result.plot_ppc(x_unit=x_unit)

        else:
            result.plot_ppc(x_unit=x_unit)


@pytest.mark.slow
@pytest.mark.parametrize("y_type", ["counts", "countrate", "photon_flux", "photon_flux_density"])
def test_plot_ppc_dtypes(get_result_list, y_type):
    for result in get_result_list[1]:
        result.plot_ppc(y_type=y_type)


@pytest.mark.slow
def test_plot_corner(get_result_list):
    for result in get_result_list[1]:
        result.plot_corner()


@pytest.mark.slow
def test_to_chain(get_result_list):
    for name, result in zip(*get_result_list):
        result.to_chain(name)


@pytest.mark.slow
def test_table(request, get_result_list):
    print(request.node.name)
    for result in get_result_list[1]:
        print(result.table())


@pytest.mark.slow
def test_compare(request, get_result_list):
    plot_corner_comparison({name: res for name, res in zip(*get_result_list)})
    plt.suptitle(request.node.name)
    plt.show()


@pytest.mark.slow
def test_posterior_photon_flux(get_joint_mcmc_result):
    result = get_joint_mcmc_result[0]
    e_min, e_max = 0.7, 1.2
    result.photon_flux(e_min, e_max, register=True)
    posterior = result.inference_data.posterior
    assert f"derived.src.photon_flux_{e_min:g}_{e_max:g}" in posterior.data_vars


@pytest.mark.slow
def test_posterior_energy_flux(get_joint_mcmc_result):
    result = get_joint_mcmc_result[0]
    e_min, e_max = 0.7, 1.2
    result.energy_flux(e_min, e_max, register=True)
    posterior = result.inference_data.posterior
    assert f"derived.src.energy_flux_{e_min:g}_{e_max:g}" in posterior.data_vars


@pytest.mark.slow
def test_posterior_luminosity(get_joint_mcmc_result):
    result = get_joint_mcmc_result[0]
    e_min, e_max = 0.7, 1.2

    with pytest.raises(ValueError):
        result.luminosity(e_min, e_max, register=True)

    with pytest.raises(ValueError):
        result.luminosity(e_min, e_max, distance=10 * u.kpc, redshift=0.1, register=True)

    # Distance-only path exercises the distance -> redshift conversion.
    result.luminosity(e_min, e_max, distance=10 * u.kpc)

    result.luminosity(e_min, e_max, redshift=0.1, register=True)

    posterior = result.inference_data.posterior
    assert f"derived.src.luminosity_{e_min:g}_{e_max:g}" in posterior.data_vars


@pytest.mark.slow
def test_plot_ppc_min_counts_grouping_mutually_exclusive(get_result_list):
    result = get_result_list[1][0]
    with pytest.raises(ValueError, match="mutually exclusive"):
        result.plot_ppc(min_counts=10, grouping=10)
