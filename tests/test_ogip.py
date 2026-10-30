"""OGIP readers and ``Observation.from_file`` on small synthetic files."""

import gzip
import warnings

import astropy.units as u
import numpy as np
import pytest
import scipy.sparse

from astropy.io import fits

from jaxspec.data.ogip import DataPHA, DataRMF
from jaxspec.data.util import data_path_finder
from jaxspec.forward import RMF, Channels, EnergyGrid, Instrument, Model, Observation, fakeit
from jaxspec.forward.response import load_response
from jaxspec.model.additive import Powerlaw

N = 64
RNG = np.random.default_rng(0)
TOTAL = RNG.poisson(20, N)
BACKGROUND = RNG.poisson(30, N)


def response(n=N):
    """An identity redistribution on ``n`` channels, without effective area."""
    grid = EnergyGrid.from_edges(np.linspace(1.0, 9.0, n + 1))
    channels = Channels(np.arange(n), grid.e_low, grid.e_high)
    matrix = scipy.sparse.eye_array(n, format="csr")
    return Instrument((grid, RMF(grid=grid, channels=channels, redistribution=matrix)))


def spectrum(values, column="COUNTS", fmt="J", columns=(), **header):
    """A SPECTRUM extension of a type I PHA file, ungrouped and of good quality."""
    hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column("CHANNEL", "J", array=np.arange(len(values))),
            fits.Column(column, fmt, array=values),
            *columns,
        ],
        name="SPECTRUM",
    )
    keywords = dict(EXPOSURE=1e3, BACKSCAL=1.0, AREASCAL=1.0, GROUPING=0, QUALITY=0)
    hdu.header.update(HDUCLAS1="SPECTRUM", HDUCLAS2="TOTAL", BACKFILE="none")
    hdu.header.update({**keywords, **header})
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
    np.testing.assert_allclose(obs.background_ratio(bkg), 0.025, rtol=1e-12)


def test_a_spectrum_that_names_no_response_needs_one(tmp_path):
    """As the background stored in a pha3 file, whose RESPFILE is 'none'."""
    path = write(tmp_path / "bkg.fits", spectrum(BACKGROUND, RESPFILE="none"))

    with pytest.raises(ValueError, match="RESPFILE"):
        Observation.from_file(path)


def test_several_spectra_of_one_kind_are_refused(tmp_path):
    path = write(tmp_path / "two.fits", spectrum(TOTAL), spectrum(BACKGROUND))

    with pytest.raises(ValueError, match="2 source spectra"):
        DataPHA.from_file(path)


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


def test_a_rate_column_that_holds_no_counts_is_refused(tmp_path):
    path = write(tmp_path / "rate.fits", spectrum((TOTAL + 0.4) / 1e3, "RATE", "D"))

    with pytest.raises(ValueError, match="not a whole number of counts"):
        DataPHA.from_file(path)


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
    column = fits.Column("GROUPING", "I", array=np.array(grouping))
    path = write(tmp_path / "grouped.fits", spectrum(TOTAL[:8], columns=[column]))

    obs = Observation.from_file(path, response=response(8))

    assert [list(np.flatnonzero(row)) for row in obs.grouping.toarray()] == groups


def test_data_pha_defaults_to_good_channels_ungrouped():
    pha = DataPHA(np.ones(8), 100.0)

    assert not pha.quality.any()
    assert (pha.grouping != scipy.sparse.eye_array(8)).nnz == 0


def test_areascal_scales_the_counts_of_the_source():
    """AREASCAL multiplies the expected counts of the sources (a factor on the effective
    area), whether the path is added by ``add`` or by hand, and whatever the exposure."""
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
    model.add_path(source, instrument, by_hand.exposure, by_hand)

    counts = model.forward()

    assert model.parameters["scaled_exposure.factor"].value == scaled.exposure_time == 1e3
    np.testing.assert_allclose(counts["scaled"], areascal * counts["full"], rtol=1e-12)
    np.testing.assert_allclose(counts["by_hand"], counts["scaled"], rtol=1e-12)
    np.testing.assert_array_equal(
        fakeit(model, {"scaled_exposure.factor": scaled.exposure_time}, apply_stat=False)["scaled"],
        counts["scaled"],
    )

    model.parameters.fix("full_exposure.factor", "scaled_exposure.factor", value=2e3)
    counts = model.forward()
    np.testing.assert_allclose(counts["scaled"], areascal * counts["full"], rtol=1e-12)


def test_the_areascal_of_a_modelled_background_cancels():
    """The AREASCAL of a background with its own model scales its expected counts and
    divides its ratio to the source: what enters the source does not depend on it."""
    instrument = response()

    def background_counts(areascal):
        obs = observation(instrument, "obs")
        bkg = observation(instrument, "bkg", backscal=10.0, areascal=areascal)
        model = Model()
        model.add(bkg, Powerlaw().named("particles"))
        model.add_background(obs, bkg, "own")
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
):
    """An RMF of ``len(n_grp)`` energy bins between 1 and 2 keV. ``channels`` is their
    number, or the channel numbers of EBOUNDS. F_CHAN, N_CHAN and MATRIX are variable-length
    columns, fixed-width ones padded with junk past the N_GRP groups (``"fixed"``), or
    scalars (``"scalar"``: one group of one channel per row)."""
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
        name="MATRIX",
    )
    if tlmin:
        table.header["TLMIN4"] = int(channels.min())
    if full:
        table.header["HDUCLAS3"] = "FULL"
    bounds = np.linspace(1.0, 2.0, len(channels) + 1)
    ebounds = fits.BinTableHDU.from_columns(
        [
            fits.Column("CHANNEL", "J", array=channels),
            fits.Column("E_MIN", "D", array=bounds[:-1]),
            fits.Column("E_MAX", "D", array=bounds[1:]),
        ],
        name="EBOUNDS",
    )
    return write(path, table, ebounds, *([table.copy()] if extra_matrix else []))


def arf(path, e_low, e_high, area, unit="cm2", energy_unit="keV"):
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column("ENERG_LO", "D", unit=energy_unit, array=e_low),
            fits.Column("ENERG_HI", "D", unit=energy_unit, array=e_high),
            fits.Column("SPECRESP", "D", unit=unit, array=area),
        ],
        name="SPECRESP",
    )
    return write(path, table)


# Three energy bins onto channels 10, 12, 13 and 20: the middle bin reaches no channel.
GAPS = dict(
    channels=[10, 12, 13, 20],
    n_grp=[2, 0, 1],
    f_chan=[[12, 20], [], [10]],
    n_chan=[[2, 1], [], [1]],
    matrix=[[0.25, 0.5, 0.125], [], [0.75]],
)
GAPS_MATRIX = [[0, 0, 0.75], [0.25, 0, 0], [0.5, 0, 0], [0.125, 0, 0]]  # (channels, energies)
GAPS_EDGES = np.linspace(1.0, 2.0, 4)


def test_rmf_rows_follow_n_grp(tmp_path):
    """A row with no group reads nothing, whatever is left in its other columns."""
    matrix = [np.array([0.5, 0.5]), np.array([0.3, 0.7])]
    path = rmf(tmp_path / "rmf.fits", [1, 0], [0, 1], [2, 2], matrix)

    np.testing.assert_array_equal(
        DataRMF.from_file(path).sparse_matrix.toarray(), [[0.5, 0.0], [0.5, 0.0], [0, 0], [0, 0]]
    )


@pytest.mark.parametrize("storage", ["variable", "fixed"])
@pytest.mark.parametrize("tlmin", [True, False], ids=["TLMIN", "no TLMIN"])
def test_rmf_groups_number_channels_as_ebounds_does(tmp_path, storage, tlmin):
    """F_CHAN gives channel numbers, those of EBOUNDS, which need not start at 0 nor be
    contiguous; TLMIN is not needed. A fixed-width column reads its first N_GRP groups."""
    data = DataRMF.from_file(rmf(tmp_path / "rmf.fits", storage=storage, tlmin=tlmin, **GAPS))

    np.testing.assert_array_equal(data.sparse_matrix.toarray(), GAPS_MATRIX)
    np.testing.assert_array_equal(data.channel, [10, 12, 13, 20])
    assert not data.includes_area


def test_rmf_scalar_columns(tmp_path):
    path = rmf(
        tmp_path / "rmf.fits",
        [1, 1],
        [9, 7],
        [1, 1],
        [0.25, 0.75],
        channels=[7, 9],
        storage="scalar",
    )

    np.testing.assert_array_equal(
        DataRMF.from_file(path).sparse_matrix.toarray(), [[0, 0.75], [0.25, 0]]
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
        DataRMF.from_file(path)


def test_rmf_with_several_matrix_extensions_is_refused(tmp_path):
    path = rmf(tmp_path / "rmf.fits", extra_matrix=True, **GAPS)

    with pytest.raises(ValueError, match="2 MATRIX extensions"):
        DataRMF.from_file(path)


def test_energies_and_areas_are_converted_to_kev_and_cm2(tmp_path):
    """Columns in eV and m² are converted, so the RMF and ARF energies compare."""
    path = rmf(tmp_path / "rmf.fits", energy_unit="eV", **GAPS)
    data = DataRMF.from_file(path)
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
    data = DataRMF.from_file(rmf(tmp_path / "rsp.fits", matrix_unit="m2", **GAPS))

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


@pytest.mark.parametrize(
    "poisserr, stat_err, warns",
    [(None, False, False), (True, True, False), (None, True, True), (False, False, True)],
    ids=["plain", "POISSERR=T", "STAT_ERR", "POISSERR=F"],
)
def test_supplied_errors_are_ignored_with_a_warning(tmp_path, poisserr, stat_err, warns):
    """STAT_ERR without POISSERR = T, or POISSERR = F (CIAO's Gehrels errors): the counts
    are read, the errors are not used."""
    columns = [fits.Column("STAT_ERR", "D", array=np.sqrt(TOTAL))] if stat_err else []
    header = {} if poisserr is None else {"POISSERR": poisserr}
    path = write(tmp_path / "pha.fits", spectrum(TOTAL, columns=columns, **header))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pha = DataPHA.from_file(path)

    assert any("ignores the statistical errors" in str(w.message) for w in caught) == warns
    np.testing.assert_array_equal(pha.counts, TOTAL)


@pytest.mark.parametrize("exposure", [0.0, -1.0, np.nan, np.inf])
def test_the_exposure_is_a_positive_time(exposure):
    with pytest.raises(ValueError, match="exposure"):
        DataPHA(TOTAL, exposure)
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

    assert data_path_finder(path) == (
        str(tmp_path / "pn.arf.gz"),
        str(tmp_path / "pn.rmf.gz"),
        None,
    )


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
