"""The likelihood of an observation, one factor per observation of the model, summed:
Poisson counts, or Gaussian ones when they come with errors (a spectrum that is not counts,
such as a pulsed spectrum)."""

import numpy as np
import numpyro.distributions as dist
import scipy.sparse

from scipy.stats import norm, poisson

from jaxspec.forward import ARF, RMF, Model, Observation, Response, fakeit
from jaxspec.graph import Channels, EnergyGrid
from jaxspec.model.additive import Powerlaw

N = 32
EXPOSURE = 1e3
EDGES = np.geomspace(1.0, 10.0, N + 1)
VALUES = {"src.powerlaw_1.alpha": 1.7, "src.powerlaw_1.norm": 1e-2}
RNG = np.random.default_rng(3)


def response():
    """Channels one to one with the energy bins, behind 100 cm²."""
    grid = EnergyGrid.from_edges(EDGES)
    channels = Channels(np.arange(N), EDGES[:-1], EDGES[1:])
    redistribution = scipy.sparse.eye_array(N, format="csr")
    return Response(ARF(grid=grid, area=np.full(N, 100.0)), RMF(grid, channels, redistribution))


RESPONSE = response()


def observation(name, errors=None, **kwargs):
    """Counts, or with ``errors`` a spectrum of floats around them."""
    counts = RNG.poisson(50, N) if errors is None else RNG.normal(50, 3, N)
    channels = RESPONSE.rmf.channels
    return Observation(
        counts, channels, exposure=EXPOSURE, errors=errors, response=RESPONSE, name=name, **kwargs
    )


def source():
    return Powerlaw(alpha=dist.Uniform(0, 4), norm=dist.LogUniform(1e-5, 1)).named("src")


def test_counts_with_errors_have_a_gaussian_likelihood():
    errors = RNG.uniform(1, 5, N)
    obs = observation("pulsed", errors=errors)
    model = Model().add(obs, source())
    expected = np.asarray(model.forward(VALUES)["pulsed"])

    assert not np.all(obs.grouped_counts == np.round(obs.grouped_counts))  # kept as floats
    np.testing.assert_allclose(
        model.log_likelihood(VALUES),
        norm.logpdf(obs.grouped_counts, expected, errors).sum(),
        rtol=1e-10,
    )


def test_the_factors_of_the_observations_are_summed():
    """A Poisson factor for counts, a Gaussian one for a spectrum with errors."""
    counts, pulsed = observation("counts"), observation("pulsed", errors=RNG.uniform(1, 5, N))
    src = source()
    model = Model().add(counts, src).add(pulsed, src)
    expected = model.forward(VALUES)
    per_obs = model.log_likelihood(VALUES, per_obs=True)

    np.testing.assert_allclose(
        per_obs["counts"],
        poisson.logpmf(counts.grouped_counts, expected["counts"]).sum(),
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        per_obs["pulsed"],
        norm.logpdf(pulsed.grouped_counts, expected["pulsed"], pulsed.grouped_errors).sum(),
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        model.log_likelihood(VALUES), per_obs["counts"] + per_obs["pulsed"], rtol=1e-12
    )


def test_a_group_without_error_holds_no_measurement():
    """The errors of a group add in quadrature; a group whose error is zero is left out."""
    pairs = scipy.sparse.csr_array(
        (np.ones(N), (np.repeat(np.arange(N // 2), 2), np.arange(N))), shape=(N // 2, N)
    )
    errors = np.ones(N)
    errors[:4] = 0.0  # the first two groups
    errors[4] = 0.0  # one channel of the third

    obs = observation("pulsed", errors=errors, grouping=pairs)

    assert len(obs.groups) == N // 2 - 2
    np.testing.assert_allclose(obs.groups.e_min, EDGES[4:-1:2])
    np.testing.assert_allclose(obs.grouped_errors, [1.0] + [np.sqrt(2.0)] * (N // 2 - 3))


def test_a_lot_of_spectra_with_errors():
    observations = [observation(f"pulse_{i}", errors=RNG.uniform(1, 5, N)) for i in range(3)]
    model = Model()
    lot = model.lot(observations, name="pulses")
    norm_each = lot.each(dist.LogUniform(1e-5, 1))
    model.add(lot, Powerlaw(alpha=dist.Uniform(0, 4), norm=norm_each).named("src"))
    values = {"src.powerlaw_1.alpha": 1.7, "src.powerlaw_1.norm": np.array([1e-2, 2e-2, 3e-2])}
    expected = np.asarray(model.forward(values)["pulses"])

    assert lot.grouped_errors.shape == (3, N)
    np.testing.assert_allclose(
        model.log_likelihood(values),
        norm.logpdf(lot.grouped_counts, expected, lot.grouped_errors).sum(),
        rtol=1e-10,
    )


def test_the_errors_reach_the_likelihood_through_the_arrays():
    """The errors are arguments of the compiled likelihood, never constants of it."""
    obs = observation("pulsed", errors=RNG.uniform(1, 5, N))
    model = Model().add(obs, source())
    arrays = model.arrays
    doubled = arrays | {"errors": {"pulsed": 2 * arrays["errors"]["pulsed"]}}
    expected = np.asarray(model.forward(VALUES)["pulsed"])

    np.testing.assert_allclose(
        model.log_likelihood(VALUES, doubled),
        norm.logpdf(obs.grouped_counts, expected, 2 * obs.grouped_errors).sum(),
        rtol=1e-10,
    )


def test_fakeit_draws_the_noise_of_each_likelihood():
    counts, pulsed = observation("counts"), observation("pulsed", errors=np.full(N, 3.0))
    src = source()
    model = Model().add(counts, src).add(pulsed, src)
    expected = model.forward(VALUES)

    draws = fakeit(model, {name: np.full(4000, value) for name, value in VALUES.items()})

    assert np.issubdtype(np.asarray(draws["counts"]).dtype, np.integer)
    np.testing.assert_allclose(np.std(draws["pulsed"], axis=0), 3.0, rtol=0.1)
    np.testing.assert_allclose(np.mean(draws["pulsed"], axis=0), expected["pulsed"], atol=0.5)
