"""The fitters: what they return, and what they compile."""

import subprocess
import sys

import jax
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest

from conftest import joint_model, source_model
from helpers import no_captured_constants
from jax.scipy.special import logsumexp
from numpyro.infer import Predictive, log_likelihood
from numpyro.infer.autoguide import AutoLaplaceApproximation
from numpyro.optim import Adam

from jaxspec.fit import MCMCFitter, NSFitter, VIFitter
from jaxspec.fit._fitter._vi import _settled
from jaxspec.forward import Model
from jaxspec.graph import DiagonalNode, Param
from jaxspec.model.additive import Band, Powerlaw
from jaxspec.model.multiplicative import Tbabs

FREE = {
    "src.blackbodyrad_1.kT",
    "src.blackbodyrad_1.norm",
    "src.powerlaw_1.alpha",
    "src.powerlaw_1.norm",
    "src.tbabs_1.nh",
}
TINY = dict(num_chains=1, num_warmup=5, num_samples=5, mcmc_kwargs={"progress_bar": False})


def test_inference_data_groups_and_names(quick_joint_result):
    inference_data = quick_joint_result.inference_data
    observed = {"observed.PN", "observed.MOS1", "observed.MOS2"}

    assert set(inference_data.children) == {
        "posterior",
        "prior",
        "posterior_predictive",
        "log_likelihood",
        "observed_data",
    }
    assert set(inference_data.posterior.data_vars) == FREE
    assert set(inference_data.prior.data_vars) == FREE
    assert set(inference_data.posterior_predictive.data_vars) == observed
    assert set(inference_data.observed_data.data_vars) == observed
    assert set(inference_data.log_likelihood.data_vars) == observed | {"full"}
    np.testing.assert_array_equal(
        inference_data.observed_data["observed.PN"],
        quick_joint_result.model.observations["PN"].grouped_counts,
    )


def test_nodes_named_with_an_underscore_keep_their_parameters(observations):
    """A node name may start with "_": its parameters stay in every group, while the
    private sites of the NumPyro model (such as an auto guide's ``_auto_latent``) do not.
    """
    cross = DiagonalNode("_cross", Param(1.0, prior=dist.Uniform(0.8, 1.2)))
    model = Model().add(observations[0], source_model(), cross)

    def numpyro_model(arrays, observed=True):
        numpyro.sample("_private", dist.Normal(0.0, 1.0))
        model.numpyro_model(arrays, observed)

    result = MCMCFitter(model, numpyro_model=numpyro_model).fit(**TINY)

    inference_data = result.inference_data
    assert set(inference_data.posterior.data_vars) == FREE | {"_cross.factor"}
    assert set(inference_data.prior.data_vars) == FREE | {"_cross.factor"}
    assert "_cross.factor" in result.to_chain("test").samples.columns


def test_the_fitter_keeps_its_own_paths(observations):
    model = joint_model(observations[:1])
    fitter = MCMCFitter(model)
    model.add(observations[1], model.spectral_models["src"])

    assert set(fitter.model.observations) == {"PN"}


def test_a_result_keeps_its_parameters_as_fitted(observations):
    """Setting a parameter after a fit changes neither the result nor its fluxes: it noted
    what was free and the value of what was fixed."""
    model = joint_model(observations[:1])
    model.set_parameters({"src.blackbodyrad_1.norm": 10.0})
    result = MCMCFitter(model).fit(**TINY)
    flux = result.flux(0.5, 2.0)
    model.set_parameters({"src.blackbodyrad_1.norm": 1.0, "src.tbabs_1.nh": 0.3})

    np.testing.assert_array_equal(result.input_parameters["src.blackbodyrad_1.norm"], 10.0)
    assert "src.tbabs_1.nh" in result._varying()
    np.testing.assert_array_equal(result.flux(0.5, 2.0), flux)


def test_rng_key_reaches_the_predictive_draws(observations, monkeypatch):
    """The predictive draws take a key of their own from ``rng_key``."""
    keys = []
    build = MCMCFitter.build_inference_data

    def recorded(self, *args, key=None, **kwargs):
        keys.append(key)
        return build(self, *args, key=key, **kwargs)

    monkeypatch.setattr(MCMCFitter, "build_inference_data", recorded)
    model = joint_model(observations[:1])
    first, second = (MCMCFitter(model).fit(rng_key=seed, **TINY) for seed in (0, 1))

    assert keys[0] is not None and not np.array_equal(
        jax.random.key_data(keys[0]), jax.random.key_data(keys[1])
    )
    assert not np.array_equal(
        first.inference_data.posterior_predictive["observed.PN"],
        second.inference_data.posterior_predictive["observed.PN"],
    )


def test_one_run_per_draw_gives_what_numpyro_gives(quick_joint_result):
    """The predictive counts and the log-likelihood come from one run of the model per draw:
    the counts NumPyro's Predictive draws with the same key, the log-likelihood its
    log_likelihood gives."""
    posterior = quick_joint_result.inference_data.posterior
    samples = {k: v.values.reshape(-1, *v.shape[2:]) for k, v in posterior.data_vars.items()}
    fitter = MCMCFitter(quick_joint_result.model)
    key = jax.random.key(3)
    data = fitter.build_inference_data(samples, key=key)

    arrays = fitter.model.arrays
    predictive = Predictive(fitter.numpyro_model, samples)
    counts = predictive(jax.random.split(key)[0], arrays, observed=False)
    likelihood = log_likelihood(fitter.numpyro_model, samples, arrays)
    for site in ("observed.PN", "observed.MOS1", "observed.MOS2"):
        np.testing.assert_array_equal(data.posterior_predictive[site].values[0], counts[site])
        np.testing.assert_allclose(
            data.log_likelihood[site].values[0], likelihood[site], rtol=1e-12
        )


def test_an_own_numpyro_model_fits_the_model_as_it_is(observations):
    """The NumPyro model calls the user's model: the fit and its result see its edits."""
    model = joint_model(observations[:1])

    def numpyro_model(arrays, observed=True):
        model.numpyro_model(arrays, observed)

    fitter = MCMCFitter(model, numpyro_model=numpyro_model)
    model.set_parameters({"src.tbabs_1.nh": 0.3})
    result = fitter.fit(**TINY)

    assert "src.tbabs_1.nh" not in result.inference_data.posterior
    np.testing.assert_array_equal(result.input_parameters["src.tbabs_1.nh"], 0.3)


def test_other_observed_sites_are_not_likelihood_factors(observations):
    """A measurement or a factor in a NumPyro model of your own is neither a likelihood
    term of an observation nor a posterior variable."""
    model = joint_model(observations[:1])

    def numpyro_model(arrays, observed=True):
        values = {name: numpyro.sample(name, model.parameters[name].prior) for name in FREE}
        numpyro.sample("alpha_measured", dist.Normal(values["src.powerlaw_1.alpha"], 0.1), obs=1.8)
        numpyro.factor("penalty", -values["src.tbabs_1.nh"])
        counts = model.forward(values, arrays)["PN"]
        with numpyro.plate("observed_plate.PN", counts.shape[-1]):
            numpyro.sample(
                "observed.PN", dist.Poisson(counts), obs=arrays["data"]["PN"] if observed else None
            )

    inference_data = MCMCFitter(model, numpyro_model=numpyro_model).fit(**TINY).inference_data

    assert set(inference_data.log_likelihood.data_vars) == {"observed.PN"}
    assert set(inference_data.posterior.data_vars) == FREE


def test_importing_the_fitters_leaves_the_backend_alone():
    """The device count can still be set after the import (numpyro.set_host_device_count)."""
    code = (
        "import jaxspec.fit, jaxspec.plot, jaxspec.result; from jax._src import xla_bridge; "
        "assert not xla_bridge._backends"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_laplace_posterior_has_the_fitted_covariance(observations):
    """VI draws the guide's posterior: a Laplace guide yields a spread, not a point.

    The Laplace covariance lives in the guide's transform, which only
    ``sample_posterior`` reaches; drawing the guide as a model collapses every draw onto
    the MAP, silently. The model is small and the optimiser reaches the MAP, where the
    Hessian is positive definite: otherwise numpyro legitimately falls back to a point.
    """
    source = (
        Tbabs(nh=dist.Uniform(0, 1))
        * Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-5, 1e-2))
    ).named("src")
    fitter = VIFitter(joint_model(observations[:1], source))
    with no_captured_constants():  # and VI compiles no array of the model
        result = fitter.fit(
            num_steps=2000,
            num_samples=100,
            guide=AutoLaplaceApproximation(fitter.numpyro_model),
            optimizer=Adam(1e-2),
        )

    posterior = result.inference_data.posterior
    assert set(posterior.data_vars) == {
        "src.tbabs_1.nh",
        "src.powerlaw_1.alpha",
        "src.powerlaw_1.norm",
    }
    for name in posterior.data_vars:
        samples = np.asarray(posterior[name])
        # The collapsed path gives a relative spread of ~1e-16, a Laplace posterior ~1e-2.
        assert np.std(samples) / np.abs(np.mean(samples)) > 1e-6, name


@pytest.mark.slow
def test_nested_sampling_gives_the_evidence_of_a_grid(observations):
    """The evidence is the mean of the likelihood over the prior, here taken on a grid. The
    model is NaN where alpha1 < alpha2, a likelihood of zero that costs 1.3 in log-evidence."""
    alpha1, alpha2 = "src.band_1.alpha1", "src.band_1.alpha2"
    band = Band(alpha1=dist.Uniform(-2.5, -1.5), alpha2=dist.Uniform(-3, 1), Ec=100.0, norm=5.5e-8)
    model = joint_model(observations[:1], (Tbabs(nh=0.19) * band).named("src"))
    with no_captured_constants():
        result = NSFitter(model).fit(num_live_points=500)

    grid = [
        low + width * (np.arange(n) + 0.5) / n for low, width, n in ((-2.5, 1, 400), (-3, 4, 100))
    ]
    points = [x.ravel() for x in np.meshgrid(*grid)]
    likelihood = jax.vmap(lambda a, b: model.log_likelihood({alpha1: a, alpha2: b}))(*points)
    evidence = logsumexp(likelihood) - np.log(likelihood.size)
    attrs = result.inference_data.attrs
    assert abs(attrs["log_Z_mean"] - evidence) < 4 * attrs["log_Z_uncert"] < 0.8
    posterior = result.inference_data.posterior
    assert set(posterior.data_vars) == {alpha1, alpha2}
    assert (posterior[alpha1] > posterior[alpha2]).all()
    assert result.converged


def test_nested_sampling_stopped_before_it_converges_has_no_result(observations):
    fitter = NSFitter(joint_model(observations[:1]))
    with pytest.raises(RuntimeError, match="after 1 iterations without converging"):
        fitter.fit(num_live_points=20, nss_kwargs={"max_iterations": 1})


def test_vi_converges_once_its_loss_no_longer_moves():
    noise = np.random.default_rng(0).standard_normal(1000)

    assert _settled(100 + noise)
    assert not _settled(np.linspace(200, 100, 1000) + noise)
    assert not _settled(np.full(1000, np.nan))


def test_an_own_numpyro_model(observations):
    """The escape hatch: a NumPyro model calling the user's model on its arrays, with a
    prior of its own for the cross-calibration of MOS1."""
    pn, mos1 = observations[:2]
    src = source_model()
    model = joint_model([pn], src)
    model.add(mos1, src, DiagonalNode("MOS1_cal", Param(1.0, prior=dist.Uniform(0.5, 1.5))))

    def numpyro_model(arrays, observed=True):
        scale = numpyro.sample("scale", dist.HalfNormal(0.1))
        values = {name: numpyro.sample(name, model.parameters[name].prior) for name in FREE}
        values["MOS1_cal.factor"] = numpyro.sample("MOS1_cal.factor", dist.LogNormal(0.0, scale))
        for name, counts in model.forward(values, arrays).items():
            with numpyro.plate(f"observed_plate.{name}", counts.shape[-1]):
                numpyro.sample(
                    f"observed.{name}",
                    dist.Poisson(counts),
                    obs=arrays["data"][name] if observed else None,
                )

    result = MCMCFitter(model, numpyro_model=numpyro_model).fit(**TINY)

    columns = set(result.to_chain("test").samples.columns)
    assert columns == FREE | {"MOS1_cal.factor", "scale", "weight"}


def test_a_result_reads_the_parameters_a_numpyro_model_of_ones_own_samples(observations):
    """A parameter without prior in the model, sampled under its name by the NumPyro model
    given to the fitter, is a free one for the result."""
    obs = observations[0]
    model = Model().add(obs, Powerlaw().named("own"))

    def numpyro_model(arrays, observed=True):
        values = {
            "own.powerlaw_1.alpha": numpyro.sample("own.powerlaw_1.alpha", dist.Uniform(0, 5)),
            "own.powerlaw_1.norm": numpyro.sample(
                "own.powerlaw_1.norm", dist.LogUniform(1e-5, 1e-2)
            ),
        }
        counts = model.forward(values, arrays)[obs.name]
        with numpyro.plate(f"observed_plate.{obs.name}", counts.shape[-1]):
            numpyro.sample(
                f"observed.{obs.name}",
                dist.Poisson(counts),
                obs=arrays["data"][obs.name] if observed else None,
            )

    result = MCMCFitter(model, numpyro_model=numpyro_model).fit(**TINY)

    drawn = result.inference_data.posterior["own.powerlaw_1.alpha"].values
    read = np.asarray(result.input_parameters["own.powerlaw_1.alpha"])
    np.testing.assert_allclose(read.ravel(), drawn.ravel())  # not the default of the Param


def test_an_ensemble_has_two_walkers_per_free_value_by_default(observations):
    model = Model().add(observations[0], source_model())
    walkers = 2 * len(model.parameter_names)
    result = MCMCFitter(model).fit(sampler="aies", **(TINY | dict(num_chains=None)))
    assert result.inference_data.posterior.sizes["chain"] == walkers
