"""The fitters: what they return, and what they compile."""

import warnings

import jax
import numpy as np
import pytest

from conftest import _quick_fit, joint_model, source_model

from jaxspec.fit import MCMCFitter, NSFitter, VIFitter

FREE = {
    "src.blackbodyrad_1.kT",
    "src.blackbodyrad_1.norm",
    "src.powerlaw_1.alpha",
    "src.powerlaw_1.norm",
    "src.tbabs_1.nh",
}


@pytest.fixture
def no_captured_constants():
    """Turn the warning about arrays embedded in a compiled program into an error."""
    previous = jax.config.jax_captured_constants_warn_bytes
    jax.config.update("jax_captured_constants_warn_bytes", 1_000_000)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="A large amount of constants")
            yield
    finally:
        jax.config.update("jax_captured_constants_warn_bytes", previous)


def test_inference_data_groups_and_names(quick_joint_result):
    inference_data = quick_joint_result.inference_data
    observed = {"observed.PN", "observed.MOS1", "observed.MOS2"}

    assert set(inference_data.groups()) == {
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


def test_links_are_in_the_posterior(observations):
    model = joint_model(observations[:1])
    model.parameters.link("src.blackbodyrad_1.kT", lambda a: 0.5 * a, "src.powerlaw_1.alpha")
    posterior = _quick_fit(model).inference_data.posterior

    np.testing.assert_allclose(
        posterior["src.blackbodyrad_1.kT"], 0.5 * posterior["src.powerlaw_1.alpha"], rtol=1e-12
    )


def test_nodes_named_with_an_underscore_keep_their_parameters(observations):
    """A node name may start with "_": its parameters stay in every group, while the
    private sites of the NumPyro model (such as an auto guide's ``_auto_latent``) do not.
    """
    import numpyro
    import numpyro.distributions as dist

    from jaxspec.forward import Model
    from jaxspec.model.instrument import Scale

    model = Model()
    cross = Scale(factor=dist.Uniform(0.8, 1.2), name="_cross")
    model.add(observations[0], source_model(), (cross, observations[0].response))

    def numpyro_model(arrays, observed=True):
        numpyro.sample("_private", dist.Normal(0.0, 1.0))
        model.numpyro_model(arrays, observed)

    result = MCMCFitter(model, numpyro_model=numpyro_model).fit(
        num_chains=1, num_warmup=20, num_samples=20, mcmc_kwargs={"progress_bar": False}
    )

    inference_data = result.inference_data
    assert set(inference_data.posterior.data_vars) == FREE | {"_cross.factor"}
    assert set(inference_data.prior.data_vars) == FREE | {"_cross.factor"}
    assert "_cross.factor" in result.to_chain("test").samples.columns


def test_the_fitter_keeps_its_own_copy(observations):
    model = joint_model(observations[:1])
    fitter = MCMCFitter(model)
    model.parameters.fix("src.tbabs_1.nh", value=0.1)

    assert "src.tbabs_1.nh" in fitter.model.parameter_names


TINY = dict(num_chains=1, num_warmup=5, num_samples=5, mcmc_kwargs={"progress_bar": False})


def test_each_result_keeps_its_own_model(observations):
    """Editing the model of a result changes neither the fitter nor its next fits."""
    fitter = MCMCFitter(joint_model(observations[:1]))
    result = fitter.fit(**TINY)
    result.model.parameters.fix("src.tbabs_1.nh", value=0.3)

    assert "src.tbabs_1.nh" in fitter.model.parameter_names
    assert "src.tbabs_1.nh" in fitter.fit(**TINY).inference_data.posterior


def test_an_own_numpyro_model_fits_the_model_as_it_is(observations):
    """The NumPyro model calls the user's model: the fit and its result see its edits."""
    model = joint_model(observations[:1])

    def numpyro_model(arrays, observed=True):
        model.numpyro_model(arrays, observed)

    fitter = MCMCFitter(model, numpyro_model=numpyro_model)
    model.parameters.fix("src.tbabs_1.nh", value=0.3)
    result = fitter.fit(**TINY)

    assert "src.tbabs_1.nh" not in result.inference_data.posterior
    np.testing.assert_array_equal(result.input_parameters["src.tbabs_1.nh"], 0.3)


def test_other_observed_sites_are_not_likelihood_factors(observations):
    """A measurement or a factor in a NumPyro model of your own is neither a likelihood
    term of an observation nor a posterior variable."""
    import numpyro
    import numpyro.distributions as dist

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
    import subprocess
    import sys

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
    import numpyro.distributions as dist

    from numpyro.infer.autoguide import AutoLaplaceApproximation
    from numpyro.optim import Adam

    from jaxspec.model.additive import Powerlaw
    from jaxspec.model.multiplicative import Tbabs

    source = (
        Tbabs(nh=dist.Uniform(0, 1))
        * Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-5, 1e-2))
    ).named("src")
    fitter = VIFitter(joint_model(observations[:1], source))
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


def test_nuts_compiles_no_array(observations, no_captured_constants):
    _quick_fit(joint_model(observations))


def test_vi_compiles_no_array(observations, no_captured_constants):
    VIFitter(joint_model(observations)).fit(num_steps=10, num_samples=10)


@pytest.mark.slow
def test_nested_sampling_keeps_dotted_names(observations):
    """jaxns needs identifiers: sites are renamed for the run and back afterwards."""
    pytest.importorskip("jaxns")
    result = NSFitter(joint_model(observations[:1])).fit(
        num_samples=10, num_live_points=50, termination_kwargs={"max_samples": 200}, verbose=False
    )

    assert set(result.inference_data.posterior.data_vars) == FREE
    assert np.isfinite(result.inference_data.attrs["log_Z_mean"])


def test_an_own_numpyro_model(observations):
    """The escape hatch: a NumPyro model calling the user's model on its arrays.

    The gain it samples is free in the table, as a fixed row cannot be given another value.
    """
    import numpyro
    import numpyro.distributions as dist

    from jaxspec.forward import Instrument
    from jaxspec.model import ConstantGain

    pn, mos1 = observations[:2]
    src = source_model()
    model = joint_model([pn], src)
    gain = ConstantGain(factor=dist.Uniform(0.5, 1.5))
    model.add(mos1, src, Instrument(mos1.response, gain, name="MOS1_cal"))

    def numpyro_model(arrays, observed=True):
        scale = numpyro.sample("scale", dist.HalfNormal(0.1))
        values = {name: numpyro.sample(name, model.parameters[name].prior) for name in FREE}
        values["MOS1_cal.constantgain_1.factor"] = numpyro.sample(
            "MOS1_cal.constantgain_1.factor", dist.LogNormal(0.0, scale)
        )
        for name, counts in model.forward(values, arrays).items():
            with numpyro.plate(f"observed_plate.{name}", counts.shape[-1]):
                numpyro.sample(
                    f"observed.{name}",
                    dist.Poisson(counts),
                    obs=arrays["data"][name] if observed else None,
                )

    result = MCMCFitter(model, numpyro_model=numpyro_model).fit(
        num_chains=1, num_warmup=10, num_samples=10, mcmc_kwargs={"progress_bar": False}
    )

    columns = set(result.to_chain("test").samples.columns)
    assert columns == FREE | {"MOS1_cal.constantgain_1.factor", "scale", "weight"}
