"""OGIP readers and ``Observation.from_file`` on small synthetic files, and on the
example spectra where their headers matter."""

import gzip
import warnings

from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
import scipy.sparse

from astropy.io import fits

from jaxspec.data.ogip import OGIP_ARF, OGIP_PHA, OGIP_RMF, OGIPWarning
from jaxspec.data.util import data_path_finder, example_files
from jaxspec.forward import RMF, Model, Observation, Response, fakeit
from jaxspec.forward.response import load_response, load_responses
from jaxspec.graph import Channels, EnergyGrid
from jaxspec.model.additive import Powerlaw

# A file that follows OGIP is read without a word: here every warning of the readers is an
# error, but where a test writes a departure from the standard and expects its warning.
pytestmark = pytest.mark.filterwarnings("error::jaxspec.data.ogip.OGIPWarning")

# Real files, small and public, where a test needs one.
FILES = Path(__file__).parent / "files"

N = 64
RNG = np.random.default_rng(0)
TOTAL = RNG.poisson(20, N)
BACKGROUND = RNG.poisson(30, N)


def response(n=N):
    """An identity redistribution on ``n`` channels, without effective area."""
    grid = EnergyGrid.from_edges(np.linspace(1.0, 9.0, n + 1))
    channels = Channels(np.arange(n), grid.e_low, grid.e_high)
    matrix = scipy.sparse.eye_array(n, format="csr")
    return Response(None, RMF(grid, channels, matrix))


# The keywords of a spectrum that the readers look for, for one that is not grouped, of good
# quality, and names no other file.
KEYWORDS = dict(BACKSCAL=1.0, AREASCAL=1.0, GROUPING=0, QUALITY=0)
KEYWORDS |= dict(BACKFILE="none", RESPFILE="none", ANCRFILE="none")


def spectrum(
    values, column="COUNTS", fmt="J", columns=(), first=0, channel=True, numbers=None, **header
):
    """A SPECTRUM extension of a type I PHA file as OGIP has it, ungrouped and of good
    quality: all the channels of its detector, numbered from ``first``, and what is a column
    is not a keyword too. The departures a test wants are asked for: no CHANNEL column, its
    ``numbers``, a keyword left out (given as None), or written next to its column."""
    n = len(values)
    table = [fits.Column(column, fmt, array=values), *columns]
    keywords = dict(EXPOSURE=1e3, DETCHANS=n, **KEYWORDS)
    if channel:
        numbers = first + np.arange(n) if numbers is None else numbers
        table.insert(0, fits.Column("CHANNEL", "J", array=numbers))
        keywords |= dict(TLMIN1=first, TLMAX1=first + n - 1)
    for given in columns:
        keywords.pop(given.name, None)
    keywords |= header
    hdu = fits.BinTableHDU.from_columns(table, name="SPECTRUM")
    hdu.header.update(HDUCLAS1="SPECTRUM", HDUCLAS2="TOTAL")
    hdu.header.update({key: value for key, value in keywords.items() if value is not None})
    return hdu


def write(path, *extensions):
    fits.HDUList([fits.PrimaryHDU(), *extensions]).writeto(path)
    return path


@pytest.mark.parametrize("compressed", [False, True], ids=["fits", "fits.gz next to fits"])
def test_a_background_stored_in_the_spectrum_file(tmp_path, compressed):
    """A Chandra Source Catalog pha3 file holds the source and the background spectra, and
    its BACKFILE names the file itself: the background read is the second one."""
    path = write(
        tmp_path / "pha3.fits",
        spectrum(TOTAL, BACKSCAL=1e-7, BACKFILE="pha3.fits"),
        fits.ImageHDU(np.zeros((2, 2), np.uint8), name="MASK"),
        spectrum(BACKGROUND, HDUCLAS2="BKG", BACKSCAL=4e-6),
    )
    if compressed:  # as shipped, with a decompressed copy kept beside it
        path = tmp_path / "pha3.fits.gz"
        path.write_bytes(gzip.compress((tmp_path / "pha3.fits").read_bytes()))

    obs = Observation.from_file(path, response=response())
    bkg = Observation.from_file(obs.background_file, response=obs.response)

    np.testing.assert_array_equal(obs.counts, TOTAL)
    np.testing.assert_array_equal(bkg.counts, BACKGROUND)
    assert bkg.background_file is None
    np.testing.assert_allclose(obs.background_scale(bkg).factor, 0.025, rtol=1e-12)


def test_a_file_that_stores_a_background_gives_it_when_read_as_one(tmp_path):
    """Copied under another name, its BACKFILE naming the original, or given to
    `background`, a pha3 file gives the background it stores, not its spectrum."""
    path = write(
        tmp_path / "pha3.fits",
        spectrum(TOTAL, BACKSCAL=1e-7, BACKFILE="pha3.fits"),
        spectrum(BACKGROUND, HDUCLAS2="BKG", BACKSCAL=4e-6),
    )
    copy = tmp_path / "renamed.pha"
    copy.write_bytes(path.read_bytes())
    alone = write(tmp_path / "src.pha", spectrum(TOTAL))

    renamed = Observation.from_file(copy, response=response())
    np.testing.assert_array_equal(renamed.background().counts, BACKGROUND)
    given = Observation.from_file(alone, response=response()).background(path)
    np.testing.assert_array_equal(given.counts, BACKGROUND)
    np.testing.assert_allclose(given.backscal, 4e-6)


def test_the_band_keeps_the_groups_that_touch_its_edges(tmp_path):
    """A group from e_min to e_max lies inside the band (e_min, e_max)."""
    path = write(tmp_path / "src.pha", spectrum(TOTAL))
    grid = response().rmf.grid
    obs = Observation.from_file(path, response=response(), band=(grid.e_low[8], grid.e_high[15]))

    np.testing.assert_array_equal(obs.groups.e_min, grid.e_low[8:16])


def test_a_spectrum_that_names_no_response_needs_one(tmp_path):
    """As the background stored in a pha3 file, whose RESPFILE is 'none'."""
    path = write(tmp_path / "bkg.fits", spectrum(BACKGROUND, RESPFILE="none"))

    with pytest.raises(ValueError, match="RESPFILE"):
        Observation.from_file(path)


def test_several_spectra_of_one_kind_are_refused(tmp_path):
    path = write(tmp_path / "two.fits", spectrum(TOTAL), spectrum(BACKGROUND))

    with pytest.raises(ValueError, match="2 source spectra"):
        OGIP_PHA.from_file(path)


@pytest.mark.parametrize("fmt", ["E", "D"])
def test_a_rate_column_gives_its_counts(tmp_path, fmt):
    """RATE * EXPOSURE lands just below a whole number in many channels; it is rounded."""
    exposure = 12345.6
    path = write(tmp_path / "rate.fits", spectrum(TOTAL / exposure, "RATE", fmt, EXPOSURE=exposure))

    np.testing.assert_array_equal(Observation.from_file(path, response=response()).counts, TOTAL)


def test_a_bright_single_precision_rate_column_gives_its_counts(tmp_path):
    """Single precision cannot tell whole counts apart past ~1e4 counts in a channel."""
    counts = np.random.default_rng(1).poisson(1e5, N)
    exposure = 12345.6
    path = write(
        tmp_path / "rate.fits", spectrum(counts / exposure, "RATE", "E", EXPOSURE=exposure)
    )

    np.testing.assert_array_equal(Observation.from_file(path, response=response()).counts, counts)


def test_a_rate_spectrum_with_errors_is_read_for_a_gaussian_likelihood(tmp_path):
    """A pulsed spectrum: RATE and STAT_ERR in counts per second (HDUCLAS3 = RATE,
    POISSERR = F). The counts are RATE * EXPOSURE as they are, the errors of a group add in
    quadrature, and a group without error holds no measurement."""
    exposure = 2e3
    rate, stat_err = RNG.uniform(0.5, 2.0, N), RNG.uniform(0.01, 0.05, N)
    rate[:8] = stat_err[:8] = 0.0  # nothing measured in the first group
    columns = [
        fits.Column("STAT_ERR", "E", array=stat_err),
        fits.Column("GROUPING", "I", array=np.where(np.arange(N) % 8 == 0, 1, -1)),
    ]
    hdu = spectrum(
        rate, "RATE", "E", columns=columns, EXPOSURE=exposure, HDUCLAS3="RATE", POISSERR=False
    )
    path = write(tmp_path / "pulsed.fits", hdu)

    obs = Observation.from_file(path, response=response(), likelihood="gaussian")

    def stored(x):  # single precision, per group of 8 channels but the first
        return (x.astype(np.float32).astype(np.float64) * exposure).reshape(-1, 8)[1:]

    assert len(obs.groups) == N // 8 - 1
    np.testing.assert_allclose(obs.grouped_counts, stored(rate).sum(-1), rtol=1e-12)
    np.testing.assert_allclose(
        obs.grouped_errors, np.sqrt(np.square(stored(stat_err)).sum(-1)), rtol=1e-12
    )


def test_the_poisson_likelihood_uses_the_counts_alone(tmp_path):
    columns = [fits.Column("STAT_ERR", "D", array=np.sqrt(TOTAL))]
    path = write(tmp_path / "pha.fits", spectrum(TOTAL, columns=columns, POISSERR=False))

    obs = Observation.from_file(path, response=response())

    assert obs.errors is None and obs.grouped_errors is None
    np.testing.assert_array_equal(obs.grouped_counts, TOTAL)


def test_a_gaussian_likelihood_needs_stat_err(tmp_path):
    path = write(tmp_path / "pha.fits", spectrum(TOTAL))

    with pytest.raises(ValueError, match="no STAT_ERR"):
        Observation.from_file(path, response=response(), likelihood="gaussian")
    with pytest.raises(ValueError, match="Unknown likelihood"):
        Observation.from_file(path, response=response(), likelihood="chi2")


def test_a_net_spectrum_with_errors_is_fitted_as_it_is(tmp_path):
    """With a Gaussian likelihood, the counts are the net ones: no background is read."""
    net = TOTAL - 0.1 * BACKGROUND
    columns = [fits.Column("STAT_ERR", "E", array=np.sqrt(TOTAL + 0.01 * BACKGROUND))]
    hdu = spectrum(net, fmt="E", columns=columns, HDUCLAS2="NET", BACKFILE="missing.fits")
    path = write(tmp_path / "net.fits", hdu)

    obs = Observation.from_file(path, response=response(), likelihood="gaussian")

    np.testing.assert_array_equal(obs.counts, net.astype(np.float32))
    assert obs.background_file is None


def test_a_net_spectrum_gives_back_the_total_counts(tmp_path):
    """The net counts are stored as floats; the total is rebuilt and rounded once."""
    write(tmp_path / "bkg.fits", spectrum(BACKGROUND, BACKSCAL=10.0))
    net = TOTAL - 0.1 * BACKGROUND
    path = write(tmp_path / "net.fits", spectrum(net, fmt="E", HDUCLAS2="NET", BACKFILE="bkg.fits"))

    np.testing.assert_array_equal(Observation.from_file(path, response=response()).counts, TOTAL)


@pytest.mark.parametrize(
    "backfile, error", [("none", ValueError), ("moved.fits", FileNotFoundError)]
)
def test_a_net_spectrum_needs_its_background(tmp_path, backfile, error):
    path = write(
        tmp_path / "net.fits",
        spectrum(TOTAL - 0.1 * BACKGROUND, fmt="E", HDUCLAS2="NET", BACKFILE=backfile),
    )

    with pytest.raises(error):
        Observation.from_file(path, response=response())


@pytest.mark.parametrize(
    "grouping, groups",
    [
        # 0 is "no grouping": the channel is a group of its own (CIAO tabStops).
        ([1, -1, 0, 0, 1, -1, 0, -1], [[0, 1], [2], [3], [4, 5], [6, 7]]),
        ([0] * 8, [[i] for i in range(8)]),
    ],
)
def test_a_channel_not_grouped_is_a_group_of_its_own(tmp_path, grouping, groups):
    """OGIP has 0 for a file whose channels are not grouped at all. Next to grouped channels
    it is not defined, and read with a warning."""
    column = fits.Column("GROUPING", "I", array=np.array(grouping))
    path = write(tmp_path / "grouped.fits", spectrum(TOTAL[:8], columns=[column]))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        obs = Observation.from_file(path, response=response(8))

    assert [list(np.flatnonzero(row)) for row in obs.grouping.sparse.toarray()] == groups
    assert len(caught) == (1 if any(grouping) else 0)
    assert all("GROUPING holds [0] next to" in str(w.message) for w in caught)


def test_data_pha_defaults_to_good_channels_ungrouped():
    pha = OGIP_PHA(np.ones(8), 100.0)

    assert not pha.quality.any()
    assert (pha.grouping != scipy.sparse.eye_array(8)).nnz == 0


def test_areascal_scales_the_counts_of_the_source():
    """AREASCAL multiplies the expected counts of the sources (a factor on the effective
    area), whether the path is added by ``add`` or by hand."""
    instrument = response()
    areascal = np.linspace(0.5, 1.0, N)
    full, scaled, by_hand = (
        observation(instrument, "full"),
        observation(instrument, "scaled", areascal=areascal),
        observation(instrument, "by_hand", areascal=areascal),
    )
    source = Powerlaw().named("src")
    model = Model()
    model.add(full, source)
    model.add(scaled, source)
    model.add_path(source, *instrument, by_hand.exposure, by_hand.grouping, by_hand)

    counts = model.forward()

    np.testing.assert_allclose(scaled.exposure.factor, 1e3 * areascal, rtol=1e-15)
    assert full.exposure.scalar and full.exposure.factor == 1e3
    np.testing.assert_allclose(counts["scaled"], areascal * counts["full"], rtol=1e-12)
    np.testing.assert_allclose(counts["by_hand"], counts["scaled"], rtol=1e-12)
    np.testing.assert_array_equal(fakeit(model, {}, apply_stat=False)["scaled"], counts["scaled"])


def test_the_areascal_of_a_modelled_background_cancels():
    """The AREASCAL of a background scales its own expected counts only: what its model
    brings into the source does not depend on it."""
    instrument = response()

    def background_counts(areascal):
        obs = observation(instrument, "obs")
        bkg = observation(instrument, "bkg", backscal=10.0, areascal=areascal)
        particles = Powerlaw().named("particles")
        model = Model().add(bkg, particles).add(obs, particles, obs.background_scale(bkg))
        return model.forward()["obs"]

    np.testing.assert_allclose(
        background_counts(np.linspace(0.5, 1.0, N)), background_counts(1.0), rtol=1e-12
    )


def observation(instrument, name, **kwargs):
    channels = instrument.rmf.channels
    return Observation(TOTAL, channels, exposure=1e3, response=instrument, name=name, **kwargs)


def ragged(items):
    """A 1-D object array of arrays, as a variable-length FITS column wants."""
    out = np.empty(len(items), dtype=object)
    for i, item in enumerate(items):
        out[i] = np.asarray(item)
    return out


def rmf(
    path,
    n_grp,
    f_chan,
    n_chan,
    matrix,
    channels=4,
    *,
    storage="variable",
    tlmin=True,
    matrix_unit=None,
    energy_unit=None,
    full=False,
    extra_matrix=False,
    names=("MATRIX", "EBOUNDS"),
):
    """An RMF of ``len(n_grp)`` energy bins between 1 and 2 keV. ``channels`` is their
    number, or the channel numbers of EBOUNDS. F_CHAN, N_CHAN and MATRIX are variable-length
    columns, fixed-width ones padded with junk past the N_GRP groups (``"fixed"``), or
    scalars (``"scalar"``: one group of one channel per row). ``names`` are those of its two
    extensions."""
    n = len(n_grp)
    channels = np.arange(channels) if np.ndim(channels) == 0 else np.asarray(channels)
    f_chan = [np.atleast_1d(f) for f in f_chan]
    n_chan = [np.atleast_1d(c) for c in n_chan]
    matrix = [np.atleast_1d(m) for m in matrix]
    if storage == "variable":
        columns = [
            fits.Column("F_CHAN", "PJ()", array=ragged(f_chan)),
            fits.Column("N_CHAN", "PJ()", array=ragged(n_chan)),
            fits.Column("MATRIX", "PD()", unit=matrix_unit, array=ragged(matrix)),
        ]
    elif storage == "fixed":

        def padded(items, junk):
            out = np.full((n, max(len(x) for x in items) + 1), junk)
            for i, x in enumerate(items):
                out[i, : len(x)] = x
            return out

        groups, values = padded(f_chan, -999), padded(matrix, np.nan)
        columns = [
            fits.Column("F_CHAN", f"{groups.shape[1]}J", array=groups),
            fits.Column("N_CHAN", f"{groups.shape[1]}J", array=padded(n_chan, -999)),
            fits.Column("MATRIX", f"{values.shape[1]}D", unit=matrix_unit, array=values),
        ]
    else:
        columns = [
            fits.Column("F_CHAN", "J", array=np.concatenate(f_chan)),
            fits.Column("N_CHAN", "J", array=np.concatenate(n_chan)),
            fits.Column("MATRIX", "D", unit=matrix_unit, array=np.concatenate(matrix)),
        ]

    edges = np.linspace(1.0, 2.0, n + 1) * (1.0 if energy_unit is None else u.keV.to(energy_unit))
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column("ENERG_LO", "D", unit=energy_unit, array=edges[:-1]),
            fits.Column("ENERG_HI", "D", unit=energy_unit, array=edges[1:]),
            fits.Column("N_GRP", "J", array=n_grp),
            *columns,
        ],
        name=names[0],
    )
    if tlmin is not False:  # the first channel: that of EBOUNDS, or the number given
        table.header["TLMIN4"] = int(channels.min()) if tlmin is True else tlmin
    if full:
        table.header["HDUCLAS3"] = "FULL"
    bounds = np.linspace(1.0, 2.0, len(channels) + 1)
    ebounds = fits.BinTableHDU.from_columns(
        [
            fits.Column("CHANNEL", "J", array=channels),
            fits.Column("E_MIN", "D", array=bounds[:-1]),
            fits.Column("E_MAX", "D", array=bounds[1:]),
        ],
        name=names[1],
    )
    return write(path, table, ebounds, *([table.copy()] if extra_matrix else []))


def arf(path, e_low, e_high, area, unit="cm2", energy_unit="keV", name="SPECRESP"):
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column("ENERG_LO", "D", unit=energy_unit, array=e_low),
            fits.Column("ENERG_HI", "D", unit=energy_unit, array=e_high),
            fits.Column("SPECRESP", "D", unit=unit, array=area),
        ],
        name=name,
    )
    return write(path, table)


# Three energy bins onto the channels 10 to 13: the middle bin reaches no channel.
GAPS = dict(
    channels=[10, 11, 12, 13],
    n_grp=[2, 0, 1],
    f_chan=[[11, 13], [], [10]],
    n_chan=[[2, 1], [], [1]],
    matrix=[[0.25, 0.5, 0.125], [], [0.75]],
)
# The same matrix on channels that EBOUNDS numbers 10, 12, 13 and 20, which OGIP does not do.
SCATTERED = GAPS | dict(channels=[10, 12, 13, 20], f_chan=[[12, 20], [], [10]])
GAPS_MATRIX = [[0, 0, 0.75], [0.25, 0, 0], [0.5, 0, 0], [0.125, 0, 0]]  # (channels, energies)
GAPS_EDGES = np.linspace(1.0, 2.0, 4)


def test_rmf_rows_follow_n_grp(tmp_path):
    """A row with no group reads nothing, whatever is left in its other columns."""
    matrix = [np.array([0.5, 0.5]), np.array([0.3, 0.7])]
    path = rmf(tmp_path / "rmf.fits", [1, 0], [0, 1], [2, 2], matrix)

    np.testing.assert_array_equal(
        OGIP_RMF.from_file(path).sparse_matrix.toarray(), [[0.5, 0.0], [0.5, 0.0], [0, 0], [0, 0]]
    )


@pytest.mark.parametrize("storage", ["variable", "fixed"])
def test_rmf_groups_count_their_channels_from_tlmin(tmp_path, storage):
    """F_CHAN gives channel numbers counted from its TLMIN, as EBOUNDS lists them: they need
    not start at 0 nor at 1. A fixed-width column reads its first N_GRP groups."""
    data = OGIP_RMF.from_file(rmf(tmp_path / "rmf.fits", storage=storage, **GAPS))

    np.testing.assert_array_equal(data.sparse_matrix.toarray(), GAPS_MATRIX)
    np.testing.assert_array_equal(data.channel, [10, 11, 12, 13])
    assert not data.includes_area


def test_an_ebounds_that_skips_numbers_is_read_by_number(tmp_path):
    """OGIP has EBOUNDS list every channel, from TLMIN to TLMAX. Where it skips numbers, the
    channels of the matrix can only be found by number."""
    path = rmf(tmp_path / "rmf.fits", **SCATTERED)
    with pytest.warns(OGIPWarning, match="does not number its channels consecutively"):
        data = OGIP_RMF.from_file(path)

    np.testing.assert_array_equal(data.sparse_matrix.toarray(), GAPS_MATRIX)
    np.testing.assert_array_equal(data.channel, [10, 12, 13, 20])


def test_a_matrix_without_tlmin_takes_the_numbering_of_its_ebounds(tmp_path):
    """TLMIN is mandatory for F_CHAN. Without it the numbers are those of EBOUNDS when they
    fit there, and the warning tells where XSPEC, which takes 1, would differ."""
    path = rmf(tmp_path / "rmf.fits", tlmin=False, **GAPS)
    with pytest.warns(OGIPWarning, match=r"no TLMIN keyword.*from 10\. XSPEC counts them from 1"):
        data = OGIP_RMF.from_file(path)

    np.testing.assert_array_equal(data.sparse_matrix.toarray(), GAPS_MATRIX)


@pytest.mark.parametrize("channels", [4, [0, 1, 2, 3, 5]], ids=["in sequence", "skipping"])
def test_a_matrix_whose_tlmin_is_not_the_first_channel_of_ebounds_is_matched_by_rank(
    tmp_path, channels
):
    """A matrix that counts from 1 over an EBOUNDS that starts at 0: channel n is on row
    n − TLMIN of EBOUNDS, as Sherpa and XSPEC read it, whatever EBOUNDS numbers it."""
    rows = dict(n_grp=[1], f_chan=[[1]], n_chan=[[3]], matrix=[[1.0, 2.0, 3.0]])
    path = rmf(tmp_path / "rmf.fits", **rows, channels=channels, tlmin=1)

    with pytest.warns(OGIPWarning, match=r"from 1 \(TLMIN of F_CHAN\) and EBOUNDS from 0"):
        data = OGIP_RMF.from_file(path)

    np.testing.assert_array_equal(data.sparse_matrix.toarray()[:4, 0], [1.0, 2.0, 3.0, 0.0])


def test_columns_of_one_value_may_be_keywords(tmp_path):
    """A column that holds the same value in every row can be a keyword instead, which OGIP
    looks for first: here one group of four channels from channel 0 in every row. A keyword
    has no TLMIN: its numbers are those of EBOUNDS. XSPEC does not read these keywords."""
    matrix = np.array([[0.5, 0.25, 0.125, 0.0625], [1.0, 2.0, 3.0, 4.0]])
    edges = np.linspace(1.0, 2.0, 3)
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column("ENERG_LO", "D", array=edges[:-1]),
            fits.Column("ENERG_HI", "D", array=edges[1:]),
            fits.Column("MATRIX", "4D", array=matrix),
        ],
        name="MATRIX",
    )
    table.header.update(N_GRP=1, F_CHAN=0, N_CHAN=4)
    with fits.open(rmf(tmp_path / "rmf.fits", [1, 1], [[0], [0]], [[4], [4]], matrix)) as hdul:
        path = write(tmp_path / "keywords.fits", table, hdul["EBOUNDS"].copy())

    data = OGIP_RMF.from_file(path)
    np.testing.assert_array_equal(data.sparse_matrix.toarray(), matrix.T)


def test_rmf_scalar_columns(tmp_path):
    path = rmf(
        tmp_path / "rmf.fits",
        [1, 1],
        [8, 7],
        [1, 1],
        [0.25, 0.75],
        channels=[7, 8],
        storage="scalar",
    )

    np.testing.assert_array_equal(
        OGIP_RMF.from_file(path).sparse_matrix.toarray(), [[0, 0.75], [0.25, 0]]
    )


@pytest.mark.parametrize("first, width", [(11, 2), (10, 2), (20, 2), (9, 1)])
def test_rmf_channels_missing_from_ebounds_are_refused(tmp_path, first, width):
    """A group spanning a channel EBOUNDS does not number is wrong, not to be shifted."""
    path = rmf(
        tmp_path / "rmf.fits",
        [1],
        [[first]],
        [[width]],
        [np.ones(width)],
        channels=[10, 12, 13, 20],
    )

    with pytest.raises(ValueError, match="not in EBOUNDS"):
        OGIP_RMF.from_file(path)


def test_a_matrix_without_tlmin_that_names_channels_ebounds_lacks_is_refused(tmp_path):
    """As Fermi/GBM writes its responses: EBOUNDS numbers the channels from 0, and the matrix
    from 1 without TLMIN, which OGIP requires. Refused, not counted from 1 as XSPEC does."""
    rows = dict(n_grp=[1], f_chan=[[1]], n_chan=[[4]], matrix=[[1.0, 2.0, 3.0, 4.0]])
    with pytest.raises(ValueError, match="not in EBOUNDS"):
        OGIP_RMF.from_file(rmf(tmp_path / "rmf.fits", **rows, tlmin=False))


def test_a_file_of_several_matrices_is_read_one_matrix_at_a_time(tmp_path):
    """Its matrices write the channels of its EBOUNDS, here one for both: one is chosen by
    its rank, and `load_response`, which gives one response, sends to `load_responses`."""
    path = rmf(tmp_path / "rmf.fits", extra_matrix=True, **GAPS)

    assert OGIP_RMF.n_matrices(path) == 2
    np.testing.assert_array_equal(
        OGIP_RMF.from_file(path, matrix=1).sparse_matrix.toarray(), GAPS_MATRIX
    )
    with pytest.raises(ValueError, match="holds 2 matrices"):
        OGIP_RMF.from_file(path)
    with pytest.raises(ValueError, match="load_responses"):
        load_response(path)


def test_energies_and_areas_are_converted_to_kev_and_cm2(tmp_path):
    """Columns in eV and m² are converted, so the RMF and ARF energies compare."""
    path = rmf(tmp_path / "rmf.fits", energy_unit="eV", **GAPS)
    data = OGIP_RMF.from_file(path)
    np.testing.assert_allclose(data.energ_lo, GAPS_EDGES[:-1], rtol=1e-15)

    area = arf(
        tmp_path / "arf.fits", GAPS_EDGES[:-1], GAPS_EDGES[1:], [0.01, 0.02, 0.03], unit="m2"
    )
    instrument = load_response(path, area)

    # The middle bin reaches no channel and is dropped.
    np.testing.assert_allclose(instrument.grid.e_low, GAPS_EDGES[[0, 2]], rtol=1e-15)
    np.testing.assert_allclose(instrument.arf.area, [100.0, 300.0], rtol=1e-15)


def test_an_rsp_has_its_matrix_in_cm2(tmp_path):
    """A MATRIX in units of area is a complete response: its values are converted to cm²."""
    data = OGIP_RMF.from_file(rmf(tmp_path / "rsp.fits", matrix_unit="m2", **GAPS))

    assert data.includes_area
    np.testing.assert_allclose(data.sparse_matrix.toarray(), np.array(GAPS_MATRIX) * 1e4)


@pytest.mark.parametrize("kwargs", [dict(matrix_unit="cm2"), dict(full=True)], ids=["cm2", "FULL"])
def test_an_rsp_refuses_an_arf(tmp_path, kwargs):
    """An ARF on top of a response that includes the area would count it twice."""
    path = rmf(tmp_path / "rsp.fits", **GAPS, **kwargs)
    area = arf(tmp_path / "arf.fits", GAPS_EDGES[:-1], GAPS_EDGES[1:], [1.0, 1.0, 1.0])

    assert load_response(path).arf is None
    with pytest.raises(ValueError, match="already includes the effective area"):
        load_response(path, area)


def test_an_arf_on_other_energy_bins_is_refused(tmp_path):
    path = rmf(tmp_path / "rmf.fits", **GAPS)
    area = arf(tmp_path / "arf.fits", [1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [1.0, 1.0, 1.0])

    with pytest.raises(ValueError, match="energy bins of the ARF"):
        load_response(path, area)


# The extra-large response of XRISM/Resolve in miniature, one file of two matrices as
# rslmkrmf writes it with splitrmf=yes splitcomb=yes: the core on fine energies, then the
# electron-loss continuum (ELC) on bins ELCBINFAC times wider, one group per row, each
# matrix followed by its EBOUNDS (the same). Both grids start at 0 keV, as Resolve's do, the
# channels have the bins of the core, and the values are in single precision.
ELCBINFAC = 4
XL_EDGES = np.arange(49) * 0.125  # keV: the 48 bins of the core, and the 48 channels
ELC_EDGES = XL_EDGES[::ELCBINFAC]  # the 12 bins of the ELC
XL_AREA = np.linspace(100.0, 200.0, 48)  # cm², on the bins of the core


def xl_matrices():
    """The core and the ELC (channels, energies): a peak on the channel of each energy and
    its neighbours, with an escape peak 8 channels lower; a flat continuum below each
    energy from channel 1, none for the first bin of the ELC."""
    n = len(XL_EDGES) - 1
    core = np.zeros((n, n), dtype=np.float32)
    for j in range(n):
        for channel, share in ((j - 1, 0.15), (j, 0.5), (j + 1, 0.15), (j - 8, 0.05)):
            if 0 <= channel < n:
                core[channel, j] = share
    elc = np.zeros((n, len(ELC_EDGES) - 1), dtype=np.float32)
    for k in range(1, elc.shape[1]):
        elc[1 : ELCBINFAC * k, k] = 0.1 / (ELCBINFAC * k - 1)
    return core, elc


def matrix_extension(matrix, edges, version):
    """A MATRIX extension of ``matrix`` (channels, energies) on the bins between ``edges``:
    each row holds the runs of non-zero channels of its energy."""
    n_grp, f_chan, n_chan, values = [], [], [], []
    for column in matrix.T:
        steps = np.diff(np.concatenate([[0], column != 0, [0]]).astype(int))
        starts, stops = np.flatnonzero(steps == 1), np.flatnonzero(steps == -1)
        n_grp.append(starts.size)
        f_chan.append(starts.astype(np.int32))
        n_chan.append((stops - starts).astype(np.int32))
        values.append(column[column != 0])
    hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column("ENERG_LO", "E", unit="keV", array=edges[:-1]),
            fits.Column("ENERG_HI", "E", unit="keV", array=edges[1:]),
            fits.Column("N_GRP", "I", array=n_grp),
            fits.Column("F_CHAN", "PJ()", array=ragged(f_chan)),
            fits.Column("N_CHAN", "PJ()", array=ragged(n_chan)),
            fits.Column("MATRIX", "PE()", array=ragged(values)),
        ],
        name="MATRIX",
    )
    hdu.header.update(EXTVER=version, HDUCLAS2="RSP_MATRIX", HDUCLAS3="REDIST", TLMIN4=0)
    return hdu


def ebounds_extension(version):
    """The EBOUNDS of the channels, on the bins of the core."""
    hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column("CHANNEL", "J", array=np.arange(len(XL_EDGES) - 1)),
            fits.Column("E_MIN", "E", unit="keV", array=XL_EDGES[:-1]),
            fits.Column("E_MAX", "E", unit="keV", array=XL_EDGES[1:]),
        ],
        name="EBOUNDS",
    )
    hdu.header["EXTVER"] = version
    return hdu


def xl_files(directory):
    """The two-matrix RMF, each matrix followed by its EBOUNDS (the same), and the ARF."""
    core, elc = xl_matrices()
    response_file = write(
        directory / "xl.rmf",
        matrix_extension(core, XL_EDGES, 1),
        ebounds_extension(1),
        matrix_extension(elc, ELC_EDGES, 2),
        ebounds_extension(2),
    )
    return response_file, arf(directory / "xl.arf", XL_EDGES[:-1], XL_EDGES[1:], XL_AREA)


def test_an_extra_large_response_is_read_matrix_by_matrix(tmp_path):
    """Each matrix on its own energies, with the channels of the EBOUNDS that follows it."""
    path, _ = xl_files(tmp_path)

    assert OGIP_RMF.n_matrices(path) == 2
    for matrix, dense, edges in zip((0, 1), xl_matrices(), (XL_EDGES, ELC_EDGES)):
        data = OGIP_RMF.from_file(path, matrix=matrix)
        np.testing.assert_array_equal(data.energ_lo, edges[:-1])
        np.testing.assert_array_equal(data.energ_hi, edges[1:])
        np.testing.assert_array_equal(data.sparse_matrix.toarray(), dense)
        np.testing.assert_array_equal(data.channel, np.arange(48))
        assert not data.includes_area


def test_load_responses_gives_a_response_per_matrix_sharing_the_arf(tmp_path):
    """The ARF has the energies of the first matrix, the core, and stays on them in front of
    the ELC; each matrix drops its bin from 0 keV, which the ELC reads no channel from."""
    rmf_path, arf_path = xl_files(tmp_path)
    core, elc = load_responses(rmf_path, arf_path, name="xl")

    assert elc.arf is core.arf and core.arf.name == "xl_arf"
    assert (core.rmf.name, elc.rmf.name) == ("xl_rmf_0", "xl_rmf_1")
    assert elc.rmf.channels is core.rmf.channels
    np.testing.assert_array_equal(core.rmf.grid.e_low, XL_EDGES[1:-1])
    np.testing.assert_array_equal(elc.rmf.grid.e_low, ELC_EDGES[1:-1])
    np.testing.assert_array_equal(core.arf.area, XL_AREA[1:])
    assert core.grid is elc.grid is core.rmf.grid  # those of the ARF, where a source starts

    on_elc_bins = arf(tmp_path / "elc.arf", ELC_EDGES[:-1], ELC_EDGES[1:], np.ones(12))
    with pytest.raises(ValueError, match="not those of the first matrix"):
        load_responses(rmf_path, on_elc_bins)
    (single,) = load_responses(rmf(tmp_path / "rmf.fits", **GAPS), name="pn")
    assert (single.arf, single.rmf.name) == (None, "pn_rmf")


def test_a_source_reaches_a_spectrum_through_the_core_and_the_continuum(tmp_path):
    """The counts through (arf, core) plus those through (arf, ELC), from the photons of the
    bins of the core, which the ELC reads summed in its own bins: as a dense sum by hand."""
    xl_files(tmp_path)
    pha = write(
        tmp_path / "xl.pha", spectrum(np.zeros(48, int), RESPFILE="xl.rmf", ANCRFILE="xl.arf")
    )
    with pytest.raises(ValueError, match="load_responses"):
        Observation.from_file(pha)

    core, elc = load_responses(tmp_path / "xl.rmf", tmp_path / "xl.arf", name="xl")
    obs = Observation.from_file(pha, response=core, name="obs")
    src = Powerlaw(alpha=1.7, norm=1e-2).named("src")
    model = Model().add(obs, src).add(obs, src, instrument=elc, label="obs/src/elc")

    # The photons of each bin of the core (none from the first, which starts at 0 keV and
    # is dropped) times the area, then the dense matrices; 1000 s of exposure.
    s = 1 - 1.7
    low, high = XL_EDGES[1:-1], XL_EDGES[2:]
    rate = np.concatenate([[0.0], XL_AREA[1:] * 1e-2 * (high**s - low**s) / s])
    dense_core, dense_elc = (matrix.astype(np.float64) for matrix in xl_matrices())
    through_core = 1e3 * dense_core @ rate
    through_elc = 1e3 * dense_elc @ rate.reshape(-1, ELCBINFAC).sum(axis=1)

    parts = model.forward(components=True)["obs"]
    np.testing.assert_allclose(parts["obs/src/powerlaw_1"], through_core, rtol=1e-12)
    np.testing.assert_allclose(parts["obs/src/elc/powerlaw_1"], through_elc, rtol=1e-12)
    np.testing.assert_allclose(model.forward()["obs"], through_core + through_elc, rtol=1e-12)


@pytest.mark.parametrize("column", ["COUNTS", "RATE"])
def test_stat_err_is_read_in_counts(tmp_path, column):
    """STAT_ERR is in the unit of the data: counts, or counts per second for a rate."""
    exposure = 500.0
    unit = exposure if column == "RATE" else 1.0
    errors = np.sqrt(TOTAL + 1.0)
    columns = [fits.Column("STAT_ERR", "D", array=errors / unit)]
    hdu = spectrum(TOTAL / unit, column, "D", columns=columns, EXPOSURE=exposure)

    pha = OGIP_PHA.from_file(write(tmp_path / "pha.fits", hdu))

    np.testing.assert_allclose(pha.counts, TOTAL, rtol=1e-12)
    np.testing.assert_allclose(pha.stat_err, errors, rtol=1e-12)
    assert OGIP_PHA.from_file(write(tmp_path / "plain.fits", spectrum(TOTAL))).stat_err is None


@pytest.mark.parametrize("exposure", [0.0, -1.0, np.nan, np.inf])
def test_the_exposure_is_a_positive_time(exposure):
    with pytest.raises(ValueError, match="exposure"):
        OGIP_PHA(TOTAL, exposure)
    with pytest.raises(ValueError, match="exposure"):
        Observation(TOTAL, response().rmf.channels, exposure=exposure)


def test_the_files_named_in_the_header_are_found_next_to_the_spectrum(tmp_path):
    """Exactly the name or its .gz, not a backup sharing the prefix; a name ending in .gz as
    is; a blank or 'none' keyword names no file."""
    path = write(
        tmp_path / "pha.fits",
        spectrum(TOTAL, RESPFILE="pn.rmf", ANCRFILE="pn.arf.gz", BACKFILE=" NONE "),
    )
    for name in ("pn.rmf.backup", "pn.rmf.gz", "pn.arf.gz"):
        (tmp_path / name).touch()

    found = (str(tmp_path / "pn.arf.gz"), str(tmp_path / "pn.rmf.gz"), None)
    assert data_path_finder(path) == found
    # Not required, the files are still looked for: only a miss no longer raises.
    assert data_path_finder(path, require_arf=False, require_rmf=False) == found


def test_an_absolute_name_in_the_header_is_kept(tmp_path):
    response_file = tmp_path / "calibration" / "pn.rmf"
    response_file.parent.mkdir()
    response_file.touch()
    (tmp_path / "spectra").mkdir()
    path = write(
        tmp_path / "spectra" / "pha.fits", spectrum(TOTAL, RESPFILE=str(response_file), ANCRFILE="")
    )

    assert data_path_finder(path) == (None, str(response_file), None)


def test_a_missing_file_names_the_paths_tried(tmp_path):
    path = write(tmp_path / "pha.fits", spectrum(TOTAL, RESPFILE="moved.rmf", ANCRFILE="none"))

    with pytest.raises(FileNotFoundError, match=r"moved\.rmf, .*moved\.rmf\.gz"):
        data_path_finder(path)
    assert data_path_finder(path, require_rmf=False) == (None, None, None)


def test_quality_column_wins_over_a_stale_keyword():
    """The ULX-4 spectra flag their bad channels in the QUALITY column but keep a stale
    ``QUALITY = 0`` keyword: the column must win."""
    pha = example_files("NGC7793_ULX4_ALL")["MOS1"]["pha"]
    assert fits.getheader(pha, "SPECTRUM")["QUALITY"] == 0

    bad = np.r_[0:22, 1998:2400]  # below 0.11 keV and above 9.99 keV
    with pytest.warns(OGIPWarning, match="QUALITY is given both as a keyword"):
        np.testing.assert_array_equal(np.flatnonzero(OGIP_PHA.from_file(pha).quality), bad)
        obs = Observation.from_file(pha, band=(0.3, 10.0))
    assert not obs.grouping.sparse.toarray()[:, bad].any()
    # The last group was channel 1998 alone, [9.99, 9.995] keV.
    assert obs.groups.e_max[-1] == pytest.approx(9.99)


# --- type II files: a spectrum per row, refused ---------------------------------------------


def test_a_type_ii_file_is_refused(tmp_path):
    """A file of a spectrum per row is not read: it says so (HDUCLAS4), or its counts are
    vectors, as in the files of Fermi/GBM, which write HDUCLAS4 = 'TYPEII'."""
    said = write(tmp_path / "said.pha", spectrum(TOTAL, HDUCLAS4="TYPE:II"))
    rows = spectrum(np.tile(TOTAL, (3, 1)), fmt=f"{N}J", channel=False, HDUCLAS4="TYPEII")
    vectors = write(tmp_path / "rows.pha", rows)

    for path in (said, vectors):
        with pytest.raises(ValueError, match="a spectrum per row"):
            Observation.from_file(path, response=response())


# --- departures from OGIP: read all the same, with a warning -------------------------------


def test_an_extension_named_otherwise_is_found_by_its_columns(tmp_path):
    """OGIP names the extensions SPECTRUM, MATRIX (or SPECRESP MATRIX), EBOUNDS and SPECRESP.
    A file that names them otherwise is read by the tables that hold their columns."""
    renamed = spectrum(TOTAL[:4], first=10)
    renamed.name = "PHA"
    pha = write(tmp_path / "pha.fits", renamed)
    matrix = rmf(tmp_path / "rmf.fits", names=("RSP", "CHANNELS"), **GAPS)
    area = arf(tmp_path / "arf.fits", GAPS_EDGES[:-1], GAPS_EDGES[1:], [1.0, 2.0, 3.0], name="AREA")

    with pytest.warns(OGIPWarning) as caught:
        obs = Observation.from_file(pha, response=load_response(matrix, area))

    said = "\n".join(str(w.message) for w in caught)
    for name in ("SPECTRUM", "MATRIX or SPECRESP MATRIX", "EBOUNDS", "SPECRESP"):
        assert f"no extension is named {name}, as OGIP names it" in said
    np.testing.assert_array_equal(obs.counts, TOTAL[:4])
    np.testing.assert_array_equal(obs.response.arf.area, [1.0, 3.0])


def test_a_file_without_the_extension_is_refused(tmp_path):
    other = fits.BinTableHDU.from_columns([fits.Column("START", "D", array=[0.0])], name="GTI")
    path = write(tmp_path / "gti.fits", other)
    matrix = rmf(
        tmp_path / "rmf.fits", [1, 1], [8, 7], [1, 1], [0.25, 0.75], [7, 8], storage="scalar"
    )
    with fits.open(matrix) as hdul:
        alone = write(tmp_path / "alone.fits", hdul["MATRIX"].copy())

    with pytest.raises(ValueError, match="holds 0 source spectra"):
        OGIP_PHA.from_file(path)
    with pytest.raises(ValueError, match="holds no MATRIX extension"):
        OGIP_RMF.from_file(path)
    with pytest.raises(ValueError, match="holds no EBOUNDS extension"):
        OGIP_RMF.from_file(alone)
    with pytest.raises(ValueError, match="holds no SPECRESP extension"):
        OGIP_ARF.from_file(path)


def test_an_arf_of_several_areas_is_refused(tmp_path):
    """A type II ARF holds an area per row, which the reader does not read."""
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column("ENERG_LO", "3D", array=np.tile(GAPS_EDGES[:-1], (2, 1))),
            fits.Column("ENERG_HI", "3D", array=np.tile(GAPS_EDGES[1:], (2, 1))),
            fits.Column("SPECRESP", "3D", array=np.ones((2, 3))),
        ],
        name="SPECRESP",
    )

    with pytest.raises(ValueError, match="type II ARF"):
        OGIP_ARF.from_file(write(tmp_path / "arf2.fits", table))


@pytest.mark.parametrize("named, read", [(None, "COUNTS"), ("COUNT", "COUNTS"), ("RATE", "RATE")])
def test_a_file_of_counts_and_rates_reads_what_hduclas3_names(tmp_path, named, read):
    """OGIP has the data as counts or as a rate. With both, HDUCLAS3 tells which are the
    data, the counts without it (XSPEC reads the rate)."""
    rate = fits.Column("RATE", "D", array=2 * TOTAL / 1e3)  # twice the counts, to tell
    path = write(tmp_path / "both.fits", spectrum(TOTAL, columns=[rate], HDUCLAS3=named))

    with pytest.warns(OGIPWarning, match=f"a COUNTS and a RATE column.*{read} is read"):
        pha = OGIP_PHA.from_file(path)

    np.testing.assert_allclose(pha.counts, TOTAL * (2 if read == "RATE" else 1), rtol=1e-12)


def test_hduclas3_that_contradicts_the_data_column_is_not_followed(tmp_path):
    path = write(tmp_path / "pha.fits", spectrum(TOTAL, HDUCLAS3="RATE"))

    with pytest.warns(OGIPWarning, match="HDUCLAS3 = 'RATE' while the data are in a COUNTS"):
        np.testing.assert_array_equal(OGIP_PHA.from_file(path).counts, TOTAL)


def test_a_spectrum_without_channel_column_takes_the_channels_of_the_response(tmp_path):
    """Where OGIP has a CHANNEL column, the values are taken in the order of the response."""
    path = write(tmp_path / "pha.fits", spectrum(TOTAL, channel=False))

    with pytest.warns(OGIPWarning, match="no CHANNEL column"):
        obs = Observation.from_file(path, response=response())

    np.testing.assert_array_equal(obs.counts, TOTAL)


def test_channels_are_numbered_from_one_unless_tlmin_says_otherwise(tmp_path):
    """OGIP numbers the channels from 1 without a TLMIN for CHANNEL. A file that holds a
    channel 0 without it is read from 0, as XSPEC reads it."""
    from_one = spectrum(TOTAL, first=1, TLMIN1=None, TLMAX1=None)
    from_zero = spectrum(TOTAL, TLMIN1=None, TLMAX1=None)

    assert OGIP_PHA.from_file(write(tmp_path / "one.fits", from_one)).first_channel == 1
    with pytest.warns(OGIPWarning, match="numbered from 0 without a TLMIN keyword"):
        assert OGIP_PHA.from_file(write(tmp_path / "zero.fits", from_zero)).first_channel == 0


def test_a_spectrum_and_a_response_numbered_differently_are_matched_by_rank(tmp_path):
    """A spectrum whose channels start at 1 on a response whose channels start at 0: the
    first channel of one is the first channel of the other, as in XSPEC."""
    path = write(tmp_path / "pha.fits", spectrum(TOTAL, first=1))

    with pytest.warns(OGIPWarning, match="counted from 1 and those of the response from 0"):
        obs = Observation.from_file(path, response=response())

    np.testing.assert_array_equal(obs.counts, TOTAL)


def test_a_real_spectrum_counted_from_another_channel_than_its_response():
    """The Crab seen by the LECS of BeppoSAX, a calibration spectrum of HEASARC
    (sax/cal/crab/Crab_lecs_8_Sep97.pha): channels 0 to 1023, where its response
    (sax/cal/responses/98_11/lecs_sep97.rmf) counts them from 1 to 1024."""
    pha = OGIP_PHA.from_file(FILES / "Crab_lecs_8_Sep97.pha")
    assert (pha.first_channel, pha.detchans) == (0, 1024)

    with pytest.warns(OGIPWarning, match="counted from 0 and those of the response from 1"):
        pha.check_channels(np.arange(1, 1025))


def test_a_spectrum_that_holds_part_of_the_channels_is_refused(tmp_path):
    """A spectrum holds every channel of its detector, as Sherpa asks. The Crab seen by the
    WFC2 of BeppoSAX, a calibration spectrum of HEASARC
    (sax/cal/crab/Crab_wfc2_onaxis_Dec97.pha), holds channels 1 to 18 of the 31 of its
    detector (TLMIN1 = 1, TLMAX1 = 31, DETCHANS = 31)."""
    pha = OGIP_PHA.from_file(FILES / "Crab_wfc2_onaxis_Dec97.pha")
    part = spectrum(TOTAL[:16], TLMAX1=N - 1, DETCHANS=N)

    with pytest.raises(ValueError, match="holds 18 channels, and the response has 31"):
        pha.check_channels(np.arange(1, 32))
    with pytest.raises(ValueError, match="holds 16 channels, and the response has 64"):
        Observation.from_file(write(tmp_path / "part.fits", part), response=response())


def test_a_spectrum_and_a_response_of_other_channels_are_refused(tmp_path):
    """DETCHANS counts the channels of the detector, as the rows of EBOUNDS do."""
    path = write(tmp_path / "pha.fits", spectrum(TOTAL[:32]))

    with pytest.raises(ValueError, match=r"32 channels \(DETCHANS\), and the response has 64"):
        Observation.from_file(path, response=response())


@pytest.mark.parametrize("key", ["QUALITY", "GROUPING"])
def test_a_column_of_flags_wins_over_a_keyword_that_says_otherwise(tmp_path, key):
    """Grouping tools add the column and leave the keyword of 0 behind."""
    odd = np.arange(N) % 2
    flags = fits.Column(key, "I", array=np.where(odd, -1, 1) if key == "GROUPING" else odd)
    path = write(tmp_path / "pha.fits", spectrum(TOTAL, columns=[flags], **{key: 0}))

    with pytest.warns(OGIPWarning, match=f"{key} is given both as a keyword"):
        pha = OGIP_PHA.from_file(path)

    assert pha.grouping.shape[0] == N // 2 if key == "GROUPING" else pha.quality.sum() == N // 2
    # A column that says what the keyword says departs from nothing.
    zeros = fits.Column(key, "I", array=np.zeros(N, dtype=int))
    OGIP_PHA.from_file(write(tmp_path / "same.fits", spectrum(TOTAL, columns=[zeros], **{key: 0})))


def test_flags_that_are_missing_are_taken_as_zero(tmp_path):
    path = write(tmp_path / "pha.fits", spectrum(TOTAL, QUALITY=None, GROUPING=None))

    with pytest.warns(OGIPWarning) as caught:
        pha = OGIP_PHA.from_file(path)

    said = sorted(str(w.message).partition(": ")[2][:25] for w in caught)
    assert said == ["neither a GROUPING column", "neither a QUALITY column "]
    assert not pha.quality.any() and pha.grouping.shape == (N, N)


def test_one_flag_for_the_whole_spectrum(tmp_path):
    """A keyword stands for a column of zeros. Another number is not OGIP's: a QUALITY flags
    every channel, a GROUPING groups none, as XSPEC reads them."""
    bad = write(tmp_path / "bad.fits", spectrum(TOTAL, QUALITY=5))
    grouped = write(tmp_path / "grouped.fits", spectrum(TOTAL, GROUPING=1))

    with pytest.warns(OGIPWarning, match="QUALITY = 5 for the whole.*Every channel is flagged"):
        assert OGIP_PHA.from_file(bad).quality.all()
    with pytest.warns(OGIPWarning, match="GROUPING = 1 for the whole.*No channel is grouped"):
        assert OGIP_PHA.from_file(grouped).grouping.shape == (N, N)


@pytest.mark.parametrize("key", ["EXPOSURE", "BACKSCAL", "AREASCAL"])
def test_a_spectrum_needs_its_exposure_and_its_scalings(tmp_path, key):
    """The keywords without which no count can be predicted, and XSPEC refuses the file."""
    path = write(tmp_path / "pha.fits", spectrum(TOTAL, **{key: None}))

    with pytest.raises(ValueError, match=f"has no {key}, which OGIP requires"):
        OGIP_PHA.from_file(path)


@pytest.mark.parametrize("key", ["BACKSCAL", "AREASCAL"])
def test_a_scaling_column_wins_over_a_keyword_that_says_otherwise(tmp_path, key):
    values = np.linspace(0.5, 1.0, N)
    column = fits.Column(key, "D", array=values)
    path = write(tmp_path / "pha.fits", spectrum(TOTAL, columns=[column], **{key: 1.0}))

    with pytest.warns(OGIPWarning, match=f"{key} is given both as a keyword"):
        np.testing.assert_array_equal(getattr(OGIP_PHA.from_file(path), key.lower()), values)

    # A column that says what the keyword says is the keyword.
    column = fits.Column(key, "D", array=np.full(N, 2.0))
    same = write(tmp_path / "same.fits", spectrum(TOTAL, columns=[column], **{key: 2.0}))
    assert getattr(OGIP_PHA.from_file(same), key.lower()) == 2.0


@pytest.mark.parametrize("key", ["BACKSCAL", "AREASCAL"])
def test_a_scaling_of_zero_is_read_as_one(tmp_path, key):
    """As XSPEC reads it. Not on a flagged channel, where nothing is read: the RGS spectra
    of XMM-Newton hold 0 there."""
    values, quality = np.ones(N), np.zeros(N, dtype=int)
    values[:4], quality[:2] = 0.0, 1
    flags = fits.Column("QUALITY", "I", array=quality)
    path = write(
        tmp_path / "pha.fits", spectrum(TOTAL, columns=[fits.Column(key, "D", array=values), flags])
    )
    keyword = write(tmp_path / "keyword.fits", spectrum(TOTAL, **{key: 0.0}))

    with pytest.warns(OGIPWarning, match=f"{key} is 0 on channels that are not flagged"):
        read = getattr(OGIP_PHA.from_file(path), key.lower())
    np.testing.assert_array_equal(read[:4], [0.0, 0.0, 1.0, 1.0])
    with pytest.warns(OGIPWarning, match=f"{key} is 0 on channels that are not flagged"):
        assert getattr(OGIP_PHA.from_file(keyword), key.lower()) == 1.0

    values[2:4] = 1.0  # zeros on the flagged channels only: nothing to say
    flagged = spectrum(TOTAL, columns=[fits.Column(key, "D", array=values), flags])
    OGIP_PHA.from_file(write(tmp_path / "flagged.fits", flagged))


def test_what_the_file_asks_for_and_is_not_applied_is_said(tmp_path):
    path = write(tmp_path / "pha.fits", spectrum(TOTAL, SYS_ERR=0.03, CORRFILE="corr.pha"))

    with pytest.warns(OGIPWarning) as caught:
        OGIP_PHA.from_file(path)

    said = "\n".join(str(w.message) for w in caught)
    assert "SYS_ERR gives a systematic error" in said
    assert "CORRFILE names a correction file (corr.pha)" in said


def test_a_quality_that_ogip_does_not_define_flags_its_channel(tmp_path):
    """0 is a good channel, 1, 2 and 5 say why one is not. Any other number is left out too,
    where XSPEC takes a number above 5 for a good channel."""
    flags = fits.Column("QUALITY", "I", array=np.r_[0, 1, 2, 5, 3, 7, np.zeros(N - 6, int)])
    path = write(tmp_path / "pha.fits", spectrum(TOTAL, columns=[flags]))

    with pytest.warns(OGIPWarning, match=r"QUALITY holds \[3, 7\], which OGIP does not define"):
        obs = Observation.from_file(path, response=response())

    assert len(obs.groups) == N - 5


@pytest.mark.parametrize(
    "numbers",
    [np.r_[8:N, 0:8], np.r_[0:8, 9:N, 9], np.arange(4, N + 4)],
    ids=["reordered", "twice", "from another TLMIN"],
)
def test_channels_that_are_not_in_sequence_are_refused(tmp_path, numbers):
    """OGIP has the channels in sequence from the TLMIN of CHANNEL. XSPEC refuses a file
    that reorders them, and Sherpa reads it by rank, misplacing its channels."""
    path = write(tmp_path / "pha.fits", spectrum(TOTAL, numbers=numbers))

    with pytest.raises(ValueError, match="does not number its channels in sequence from 0"):
        OGIP_PHA.from_file(path)


def test_the_keywords_a_spectrum_lacks_are_said(tmp_path):
    """OGIP requires DETCHANS, and BACKFILE, RESPFILE and ANCRFILE even to say 'none': XSPEC
    refuses a spectrum without them. They are read as a file that holds every channel of
    its detector, and names no other file."""
    alone = spectrum(TOTAL, DETCHANS=None, BACKFILE=None, RESPFILE=None, ANCRFILE=None)
    path = write(tmp_path / "pha.fits", alone)

    with pytest.warns(OGIPWarning) as caught:
        obs = Observation.from_file(path, response=response())

    said = "\n".join(str(w.message) for w in caught)
    assert "no DETCHANS keyword, which OGIP requires" in said
    assert "no BACKFILE nor RESPFILE nor ANCRFILE keyword, which OGIP requires" in said
    assert obs.background_file is None
    np.testing.assert_array_equal(obs.counts, TOTAL)


# --- the background of an observation -------------------------------------------------------


def test_the_background_of_an_observation_is_not_asked_for_the_files_it_names(tmp_path):
    """A background takes the response and the groups of its source and has no background
    of its own: its BACKFILE, RESPFILE and ANCRFILE are not read, as XSPEC does not read
    them. The background spectra of XMM-Newton have none of the three."""
    grouping = fits.Column("GROUPING", "I", array=np.where(np.arange(N) % 4 == 0, 1, -1))
    lacking = spectrum(BACKGROUND, BACKSCAL=10.0, BACKFILE=None, RESPFILE=None, ANCRFILE=None)
    write(tmp_path / "bkg.fits", lacking)
    path = write(tmp_path / "pha.fits", spectrum(TOTAL, columns=[grouping], BACKFILE="bkg.fits"))
    obs = Observation.from_file(path, response=response(), band=(2.0, 8.0), name="src")

    bkg = obs.background()  # without a word: in this module a warning is an error

    assert (bkg.name, bkg.background_file) == ("src_bkg", None)
    assert bkg.response is obs.response and bkg.groups == obs.groups
    np.testing.assert_array_equal(bkg.counts, BACKGROUND)
    np.testing.assert_allclose(obs.background_scale(bkg).factor, 0.1, rtol=1e-12)
    # Read as a spectrum of its own, the same file is asked for them.
    with pytest.warns(OGIPWarning, match="no BACKFILE nor RESPFILE nor ANCRFILE keyword"):
        alone = Observation.from_file(
            obs.background_file, response=obs.response, grouping=obs.grouping
        )
    np.testing.assert_array_equal(alone.grouped_counts, bkg.grouped_counts)


def test_a_background_that_the_header_does_not_name_is_given(tmp_path):
    path = write(tmp_path / "pha.fits", spectrum(TOTAL))
    other = write(tmp_path / "other.fits", spectrum(BACKGROUND))
    obs = Observation.from_file(path, response=response(), name="src")

    with pytest.raises(ValueError, match="src names no background file"):
        obs.background()
    bkg = obs.background(other, name="far")
    assert bkg.name == "far"
    np.testing.assert_array_equal(bkg.counts, BACKGROUND)


def test_a_background_is_the_spectrum_of_the_same_detector(tmp_path):
    """As for a spectrum and its response, and as XSPEC asks of a background."""
    write(tmp_path / "bkg.fits", spectrum(BACKGROUND[:32]))
    path = write(tmp_path / "pha.fits", spectrum(TOTAL, BACKFILE="bkg.fits"))
    obs = Observation.from_file(path, response=response())

    with pytest.raises(ValueError, match=r"32 channels \(DETCHANS\), and the response has 64"):
        obs.background()


def test_a_background_takes_the_quality_of_its_source(tmp_path):
    """As in XSPEC: the QUALITY of a background file is not read, and a BACKSCAL of 0 on a
    channel its source reads is taken as 1."""
    obs = Observation.from_file(write(tmp_path / "s.pha", spectrum(TOTAL)), response=response())
    flagged = np.isin(np.arange(N), (3, 5))
    columns = [
        fits.Column("QUALITY", "I", array=flagged.astype(int)),
        fits.Column("BACKSCAL", "E", array=np.where(np.arange(N) == 5, 0.0, 1.0)),
    ]
    path = write(tmp_path / "b.pha", spectrum(BACKGROUND, columns=columns))

    with pytest.warns(OGIPWarning, match="BACKSCAL is 0 on channels its source reads"):
        bkg = obs.background(path)

    expected = Model().add_background(obs, bkg).forward()[obs.name]
    np.testing.assert_allclose(expected, np.maximum(BACKGROUND, 1e-6), rtol=1e-6)
    np.testing.assert_allclose(obs.background_scale(bkg).factor, 1.0)


def test_negative_matrix_elements_are_kept(tmp_path):
    """The matrix is kept as read, as XSPEC keeps it: only its zeros are dropped."""
    gaps = GAPS | dict(matrix=[[0.25, -0.5, 0.125], [], [0.75]])
    matrix = OGIP_RMF.from_file(rmf(tmp_path / "negative.rmf", **gaps)).sparse_matrix
    assert matrix.min() == -0.5 and matrix.nnz == 4
