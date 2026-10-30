"""Derived quantities declared by model components.

A component may publish quantities derived from its parameters — `Diskbb`'s XSPEC
normalization is the shipped example. The spectral model collects them and the forward
model registers one `numpyro.deterministic` site per spectral model,
``derived.<model>.<component>.<name>``.
"""

import numpy as np
import numpyro.distributions as dist
import pytest

from conftest import joint_model
from helpers import disk_band_photon_flux

from jaxspec.model._additive.disk import STANDARD_RADIAL_EXPONENT
from jaxspec.model.additive import Blackbodyrad, Diskbb, Powerlaw
from jaxspec.model.multiplicative import Tbabs

BAND = (0.5, 10.0)


def disk_source(name="src", **disk):
    disk = {"Tin": dist.Uniform(0.1, 5.0), "norm": dist.LogUniform(1e-6, 1e-2)} | disk
    return (Tbabs(nh=dist.Uniform(0.0, 1.0)) * Diskbb(**disk)).named(name)


def derived_sites(model):
    return {key for key in model.prior_samples(num_samples=1) if key.startswith("derived.")}


def values_of(source, **overrides):
    """Initial values of every parameter of ``source``, keyed by Param."""
    values = {
        p: p.value
        for component in source.components.values()
        for p in component.parameters().values()
    }
    for name, value in overrides.items():
        component, parameter = name.split(".")
        values[source.components[component].parameters()[parameter]] = value
    return values


# --- The hook itself -------------------------------------------------------------


def test_components_publish_nothing_by_default():
    """An ordinary component publishes nothing, so it adds no site to the posterior."""
    assert Powerlaw().derived_quantities(alpha=1.0, norm=1.0) == {}
    assert Tbabs().derived_quantities(nh=1.0) == {}


def test_a_spectral_model_collects_its_components():
    source = (Tbabs() * (Diskbb() + Powerlaw())).named("src")

    assert set(source.derived(values_of(source))) == {"diskbb_1.norm_xspec"}


def test_nothing_is_collected_without_a_publishing_component():
    source = (Tbabs() * (Powerlaw() + Blackbodyrad())).named("src")

    assert source.derived(values_of(source)) == {}


def test_collection_uses_the_given_values_not_the_defaults():
    source = (Tbabs() * Diskbb()).named("src")
    derived = source.derived(values_of(source, **{"diskbb_1.Tin": 1.7, "diskbb_1.norm": 2.5e-3}))

    expected = 2.5e-3 / float(disk_band_photon_flux(1.7, STANDARD_RADIAL_EXPONENT, *BAND))
    np.testing.assert_allclose(derived["diskbb_1.norm_xspec"], expected, rtol=1e-10)


@pytest.mark.parametrize("name", ["", "a.b"])
def test_a_dotted_or_empty_quantity_name_is_rejected(name):
    """Site names are split on dots, so a dotted quantity name would be ambiguous."""

    class BadName(Powerlaw):
        def derived_quantities(self, **values):
            return {name: 1.0}

    source = BadName().named("src")
    with pytest.raises(ValueError, match="free of dots"):
        source.derived(values_of(source))


# --- Sites -----------------------------------------------------------------------


def test_a_model_on_several_observations_registers_one_site(observations):
    """One spectral model is one set of values, whatever the number of observations."""
    assert derived_sites(joint_model(observations, disk_source())) == {
        "derived.src.diskbb_1.norm_xspec"
    }


def test_distinct_models_register_one_site_each(observations):
    """One model per observation: each registers its own site."""
    from jaxspec.forward import Model

    model = Model()
    for obs in observations:
        model.add(obs, disk_source(f"src_{obs.name}"))

    assert derived_sites(model) == {
        f"derived.src_{obs.name}.diskbb_1.norm_xspec" for obs in observations
    }


def test_published_value_matches_the_sampled_parameters(observations):
    """The site is the XSPEC normalization of the parameters drawn for that sample."""
    samples = joint_model(observations, disk_source()).prior_samples(num_samples=3)

    tin, norm = samples["src.diskbb_1.Tin"], samples["src.diskbb_1.norm"]
    expected = norm / np.asarray(disk_band_photon_flux(tin, STANDARD_RADIAL_EXPONENT, *BAND))
    np.testing.assert_allclose(samples["derived.src.diskbb_1.norm_xspec"], expected, rtol=1e-10)


def test_derived_sites_are_not_free_parameters(observations):
    """Deterministic sites are not coordinates of the parameter vector."""
    model = joint_model(observations, disk_source())

    assert model.parameter_names == ["src.diskbb_1.Tin", "src.diskbb_1.norm", "src.tbabs_1.nh"]
