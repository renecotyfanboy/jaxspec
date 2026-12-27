"""Readers of OGIP files: spectra (PHA), effective areas (ARF) and redistribution matrices
(RMF, or RSP when they include the area)."""

import os
import warnings

import astropy.units as u
import numpy as np
import scipy.sparse

from astropy.io import fits
from astropy.table import Table
from numpy.typing import ArrayLike

# Suffix of a path naming the background spectrum stored in a PHA file.
_BACKGROUND = "[BKG]"

# The names of the extension of a redistribution matrix: in an RMF, and in an RSP.
_MATRICES = ("MATRIX", "SPECRESP MATRIX")


class OGIPWarning(UserWarning):
    """Warning raised when a file departs from the OGIP standards but can still be read.

    The readers follow the OGIP standards: OGIP/92-007 for spectra, and CAL/GEN/92-002 for
    responses. A file can leave out or contradict an element that the readers need. When
    the meaning of the file is still clear, the readers read it, and this warning states
    the assumption that they made. A file that follows the standards raises no warning.

    This warning can be filtered like any other warning.
    ``warnings.simplefilter("error", OGIPWarning)`` turns every departure into an error, and
    ``"ignore"`` reads these files without any warning.
    """


def _tolerate(source, message: str) -> None:
    """Warn that the file ``source`` departs from OGIP, and say how it is read."""
    warnings.warn(f"{source}: {message}", OGIPWarning, stacklevel=3)


def _extensions(hdul, names: tuple[str, ...], columns: tuple[str, ...], source) -> list[int]:
    """The indices of the extensions of one kind in a file. These extensions are the ones that
    have the name that OGIP gives to this kind (``EXTNAME``).

    A file that names these extensions differently is still read, with an `OGIPWarning`.
    The function then returns the indices of the tables that hold one of ``columns``, since only an
    extension of this kind has these columns. XSPEC finds these extensions by their
    ``HDUCLAS`` keywords.
    """
    found = [i for i, hdu in enumerate(hdul) if hdu.name in names]
    if not found:
        tables = [i for i, hdu in enumerate(hdul) if isinstance(hdu, fits.BinTableHDU)]
        found = [i for i in tables if set(columns) & set(hdul[i].columns.names)]
        if found:
            held = next(c for c in columns if c in hdul[found[0]].columns.names)
            _tolerate(
                source,
                f"no extension is named {' or '.join(names)}, as OGIP names it. Its extension "
                f"{hdul[found[0]].name!r} is read, the one that holds the {held} column.",
            )
    return found


def _values(column, unit) -> np.ndarray:
    """Return a column as a float array in ``unit``.

    A column read from a file carries the unit of its ``TUNIT`` keyword and is converted
    (energies in eV, areas in m²), a column without one, or a plain array, is taken in
    ``unit``, the one the OGIP standards recommend (keV, cm²).
    """
    stored = getattr(column, "unit", None)
    if isinstance(stored, u.UnitBase) and not isinstance(stored, u.UnrecognizedUnit):
        try:
            return u.Quantity(column, dtype=np.float64).to_value(unit)
        except u.UnitConversionError:
            name = getattr(column, "name", None) or "column"
            raise ValueError(f"The {name} column is in {stored}, not in {unit}.") from None
    return np.asarray(column, dtype=np.float64)


def _area_factor(column) -> float | None:
    """The factor that converts a column in units of area to cm². The factor is None for a
    column without a unit, or in any other unit: such a column is taken as it is."""
    unit = getattr(column, "unit", None)
    if isinstance(unit, u.UnitBase) and unit.is_equivalent(u.cm**2):
        return float(unit.to(u.cm**2))
    return None


def _positions(
    channel: np.ndarray, numbers: np.ndarray, first_channel: int | None, source
) -> np.ndarray:
    """The row of EBOUNDS that holds each channel named by a matrix.

    ``numbers`` are the channels named by the matrix. ``channel`` is the CHANNEL column of
    EBOUNDS. ``first_channel`` is the TLMIN of F_CHAN, or None when the file has no TLMIN.

    OGIP numbers the channels of a matrix from TLMIN. In EBOUNDS, OGIP has one row per
    channel, in order, starting from the same number. As a result, channel n is on row
    n − TLMIN, which is the row that EBOUNDS numbers n.

    Three departures from the standard are read with an `OGIPWarning`:

    - The file has no TLMIN: the channels are numbered as EBOUNDS numbers them.
    - TLMIN is not the first channel of EBOUNDS: channel n is on row n − TLMIN, by rank, as
      Sherpa and XSPEC read it.
    - EBOUNDS does not number its rows consecutively: each channel is found by its number.

    The function refuses a channel that EBOUNDS does not have. XSPEC shifts the channels
    instead when the file has no TLMIN, because it then counts them from 1, or from 0 when
    the matrix names a channel 0.
    """
    count, lowest = channel.size, int(channel.min())
    shifted = first_channel is not None and int(first_channel) != lowest
    consecutive = np.array_equal(channel, lowest + np.arange(count))
    if shifted or consecutive:  # by rank: the rows the search below finds when consecutive
        places = numbers - (int(first_channel) if shifted else lowest)
        absent = (places < 0) | (places >= count)
    else:
        order = np.argsort(channel)
        found = np.minimum(np.searchsorted(channel[order], numbers), count - 1)
        places, absent = order[found], channel[order][found] != numbers
    if absent.any():
        raise ValueError(
            "The MATRIX extension names channels that are not in EBOUNDS: "
            f"{np.unique(numbers[absent])[:10].tolist()}."
        )

    if shifted:
        _tolerate(
            source,
            f"the matrix counts its channels from {first_channel} (TLMIN of F_CHAN) and "
            f"EBOUNDS from {lowest}, where OGIP has one first channel. They are matched by "
            "rank, as Sherpa and XSPEC do.",
        )
    elif not consecutive:
        _tolerate(
            source,
            "EBOUNDS does not number its channels consecutively, as OGIP has it (a row per "
            "channel, from TLMIN to TLMAX). The channels of the matrix are found by number.",
        )
    if first_channel is None:
        xspec = 0 if (numbers == 0).any() else 1  # where XSPEC counts from without TLMIN
        _tolerate(
            source,
            "the matrix has no TLMIN keyword for F_CHAN, which OGIP requires. Its channels "
            f"are numbered as EBOUNDS does, from {lowest}."
            + ("" if xspec == lowest else f" XSPEC counts them from {xspec}."),
        )
    return places


def _column(source, header, data, key: str, dtype=None):
    """The column ``key`` and the keyword ``key``. Each of them is None when the file does not
    have it.

    OGIP has either the column or the keyword. A file with a column and a keyword that give
    different values is still read, with an `OGIPWarning`: the column is used, as in XSPEC.
    """
    keyword = header.get(key)
    if key not in data.colnames:
        return None, keyword
    column = np.asarray(data[key], dtype=dtype)
    if keyword is not None and np.any(column != keyword):
        _tolerate(
            source,
            f"{key} is given both as a keyword ({keyword}) and as a column that says "
            "otherwise, where OGIP has one or the other. The column is read.",
        )
    return column, keyword


def _flags(source, header, data, key: str):
    """The GROUPING or the QUALITY flags of the channels. OGIP gives these flags either as a
    column, or as a keyword of 0 when no channel is grouped or flagged.

    Three departures from the standard are read with an `OGIPWarning`:

    - A column next to a keyword with a different value: the column is used, as in XSPEC.
      Grouping tools add the column and leave an outdated ``= 0`` keyword behind.
    - Neither a column nor a keyword: the flags are taken as 0.
    - A keyword that is not 0: a QUALITY keyword flags every channel, and a GROUPING keyword
      groups no channel.
    """
    column, keyword = _column(source, header, data, key)
    if column is not None:
        return column
    flagged = key == "QUALITY"
    if keyword is None:
        _tolerate(
            source,
            f"neither a {key} column nor a {key} keyword, where OGIP has one or the other. "
            f"It is taken as 0: {'no channel is flagged' if flagged else 'no channel is grouped'}.",
        )
    elif keyword != 0:
        _tolerate(
            source,
            f"{key} = {keyword} for the whole spectrum, where OGIP has a flag per channel, "
            f"or a keyword of 0. {'Every channel is flagged' if flagged else 'No channel is grouped'}.",
        )
        return keyword if flagged else None
    return None


def _scaling(source, header, data, key: str):
    """The BACKSCAL or the AREASCAL of a spectrum: the column when the file has one, and the
    keyword otherwise. A column that is equal to the keyword on all the channels gives the
    keyword. OGIP requires one of the two. A spectrum that has
    neither is refused, as in XSPEC.

    A column next to a keyword with a different value is still read, with an `OGIPWarning`:
    the column is used, as in XSPEC.
    """
    column, keyword = _column(source, header, data, key, np.float64)
    if column is not None:
        return keyword if keyword is not None and np.all(column == keyword) else column
    if keyword is None:
        raise ValueError(f"{source} has no {key}, which OGIP requires.")
    return keyword


def _spectrum_extension(pha_file: str | os.PathLike) -> tuple[str, int, fits.Header]:
    """The file, the index and the header of the SPECTRUM extension named by a PHA path.

    The path ``<file>[BKG]`` names the background spectrum stored in ``<file>``: the
    extension with ``HDUCLAS2 = 'BKG'``, as in a Chandra Source Catalog pha3 file. The path
    ``<file>`` names the spectrum of the file. When the file also holds a background
    spectrum, ``<file>`` names the other spectrum.
    """
    path = str(pha_file)
    background = path.endswith(_BACKGROUND)
    path = path.removesuffix(_BACKGROUND)
    with fits.open(path) as hdul:
        spectra = _extensions(hdul, ("SPECTRUM",), ("COUNTS", "RATE"), path)
        found = spectra
        if background or len(spectra) > 1:
            found = [i for i in spectra if (hdul[i].header.get("HDUCLAS2") == "BKG") == background]
        if len(found) != 1:
            kind = "background" if background else "source"
            raise ValueError(f"{path} holds {len(found)} {kind} spectra (SPECTRUM extensions).")
        return path, found[0], hdul[found[0]].header


def _background(pha_file: str | os.PathLike) -> str:
    """The path to use to read ``pha_file`` as a background. This path is ``<file>[BKG]`` when
    the file stores a background beside a spectrum: an extension with ``HDUCLAS2 = 'BKG'``
    beside another extension, as in a pha3 file. Otherwise, the path is the file itself."""
    path = str(pha_file)
    if path.endswith(_BACKGROUND):
        return path
    with fits.open(path) as hdul:
        spectra = _extensions(hdul, ("SPECTRUM",), ("COUNTS", "RATE"), path)
        beside = len(spectra) > 1 and any(hdul[i].header.get("HDUCLAS2") == "BKG" for i in spectra)
    return path + _BACKGROUND if beside else path


def _response_extensions(rmf_file: str | os.PathLike) -> tuple[list[int], int]:
    """The indices of the matrices of a response file (its MATRIX or SPECRESP MATRIX
    extensions), and the index of its first EBOUNDS extension. This EBOUNDS extension gives
    the channels of all the matrices, since they are all defined on the channels of one
    detector."""
    with fits.open(rmf_file) as hdul:
        matrices = _extensions(hdul, _MATRICES, ("MATRIX",), rmf_file)
        ebounds = _extensions(hdul, ("EBOUNDS",), ("E_MIN",), rmf_file)
    for found, name in ((matrices, "MATRIX"), (ebounds, "EBOUNDS")):
        if not found:
            raise ValueError(f"{rmf_file} holds no {name} extension.")
    return matrices, ebounds[0]


def _positive_exposure(exposure) -> float:
    exposure = float(exposure)
    if not np.isfinite(exposure) or exposure <= 0:
        raise ValueError(f"The exposure must be a positive time in seconds, not {exposure}.")
    return exposure


class OGIP_PHA:
    """A spectrum, as stored in an OGIP PHA file: the counts in each channel of a detector,
    and the data that come with these counts.

    [`from_file`][jaxspec.data.ogip.OGIP_PHA.from_file] reads a file.
    [`Observation.from_file`][jaxspec.forward.observation.Observation.from_file] uses it to
    read the spectrum of an observation.

    Attributes:
        counts (np.ndarray): Counts per channel, as floats, as they are read from the file:
            the ``COUNTS`` column, or the ``RATE`` column times the exposure.
        exposure (float): Exposure time, in s (``EXPOSURE``).
        stat_err (np.ndarray | None): Statistical error per channel, in counts
            (``STAT_ERR``), or None.
        quality (np.ndarray): Quality flag per channel (``QUALITY``): 0 for a good channel,
            and any other value for a channel that is left out.
        grouping (scipy.sparse.csr_array): Grouping matrix, of shape
            ``(n_groups, n_channels)``. Channel ``j`` is in group ``i`` when the element
            ``(i, j)`` is True. The channels before the first group are in no group.
        backscal (np.ndarray): Scaling of the extraction region (``BACKSCAL``): a single
            number, or one number per channel.
        areascal (np.ndarray): Scaling of the area (``AREASCAL``): a single number, or one
            number per channel.
        net (bool): Whether the background was subtracted from the counts
            (``HDUCLAS2 = 'NET'``).
        first_channel (int | None): Number of the first channel: the ``TLMIN`` of
            ``CHANNEL``. Without this keyword, it is 1, or the lowest channel number when this
            number is below 1. It is None for a file without a
            ``CHANNEL`` column: the values of such a file are taken as the channels of its
            response, in their order.
        detchans (int): Number of channels of the detector (``DETCHANS``). Without this
            keyword, it is the number of channels of the file.
        source (str | os.PathLike): The origin of the spectrum (its file), used in
            messages.

    !!! info "References"
        * [The OGIP standard PHA file format](https://heasarc.gsfc.nasa.gov/docs/heasarc/ofwg/docs/spectra/ogip_92_007/node5.html)
    """

    def __init__(
        self,
        counts: ArrayLike,
        exposure: float,
        grouping: ArrayLike | None = None,
        quality: ArrayLike | None = None,
        backscal: ArrayLike = 1.0,
        areascal: ArrayLike = 1.0,
        net: bool = False,
        stat_err: ArrayLike | None = None,
        first_channel: int | None = None,
        detchans: int | None = None,
        source: str | os.PathLike = "The spectrum",
    ):
        """Build a spectrum from its values. The defaults are the values used for a file
        that leaves these elements out.

        Parameters:
            counts: Counts per channel.
            exposure: Exposure time, in s.
            grouping: The ``GROUPING`` flag of each channel: 1 opens a group, -1 continues
                the group, and any other value also opens a group. A single value applies to
                every channel. None groups no channel.
            quality: The ``QUALITY`` flag of each channel, 0 for a good channel. A single
                value applies to every channel. None flags no channel.
            backscal: Scaling of the extraction region: a single number, or one number per
                channel.
            areascal: Scaling of the area: a single number, or one number per channel.
            net: Whether the background was subtracted from the counts.
            stat_err: Statistical error per channel, in counts, if any.
            first_channel: Number of the first channel. It is None when the values are the
                channels of the response, in their order.
            detchans: Number of channels of the detector. When it is None, it is the number
                of values in ``counts``.
            source: The origin of the spectrum (its file), used in messages.

        Raises:
            ValueError: When the exposure is not a positive number of seconds.
        """
        self.counts = np.asarray(counts, dtype=np.float64)
        self.exposure = _positive_exposure(exposure)
        self.stat_err = None if stat_err is None else np.asarray(stat_err, dtype=np.float64)
        n = self.counts.size

        quality = 0 if quality is None else quality
        self.quality = np.broadcast_to(np.asarray(quality, dtype=int), (n,))
        self.backscal = np.asarray(backscal, dtype=float)
        self.areascal = np.asarray(areascal, dtype=float)
        self.net = net
        self.first_channel = None if first_channel is None else int(first_channel)
        self.detchans = n if detchans is None else int(detchans)
        self.source = source

        # GROUPING is 1 on a channel that opens a group and -1 on one that continues the
        # group of the previous one. Any other value opens a group too (0 where a tool
        # leaves a channel ungrouped). Channels before the first group belong to none.
        grouping = 1 if grouping is None else grouping
        is_start = np.broadcast_to(np.asarray(grouping), (n,)) != -1
        group = np.cumsum(is_start) - 1
        cols = np.flatnonzero(group >= 0)
        self.grouping = scipy.sparse.coo_array(
            (np.ones(cols.size, dtype=bool), (group[cols], cols)),
            shape=(np.count_nonzero(is_start), n),
        ).tocsr()

    @classmethod
    def from_file(cls, pha_file: str | os.PathLike) -> "OGIP_PHA":
        """Read a spectrum from a PHA file.

        The method reads the file according to the OGIP/92-007 standard. When the file departs
        from the standard and can still be read, an
        [`OGIPWarning`][jaxspec.data.ogip.OGIPWarning] states the assumption that was made.

        Parameters:
            pha_file: The PHA file path. The path ``<file>[BKG]`` reads the background
                spectrum stored in the file: its extension with ``HDUCLAS2 = 'BKG'``, as in a
                Chandra Source Catalog pha3 file.

        Returns:
            The spectrum of the file.

        Raises:
            ValueError: When the file holds no spectrum, or several spectra (a type II file,
                with one spectrum per row). Also when the file lacks an element that OGIP
                requires and that the method needs to read it: ``EXPOSURE``, a ``COUNTS`` or
                ``RATE`` column, ``BACKSCAL``, ``AREASCAL``. Also when the ``CHANNEL`` column does
                not number the channels in sequence from the first channel.
        """

        path, index, header = _spectrum_extension(pha_file)
        data = Table.read(path, hdu=index)
        # A spectrum per row: the file says so (HDUCLAS4), or its counts are vectors.
        vectors = any(
            data[name].ndim > 1 or data[name].dtype == object
            for name in ("COUNTS", "RATE")
            if name in data.colnames
        )
        if vectors or header.get("HDUCLAS4") == "TYPE:II":
            raise ValueError(
                f"{path} holds a spectrum per row (a type II file), which is not read."
            )

        if "EXPOSURE" not in header:
            raise ValueError(f"{path} has no EXPOSURE, which OGIP requires.")
        exposure = header["EXPOSURE"]

        # The counts, or the rate times the exposure: the column HDUCLAS3 names when the
        # file holds both. STAT_ERR is in the unit of the data.
        columns = {"COUNT": "COUNTS", "RATE": "RATE"}
        found = [name for name in columns.values() if name in data.colnames]
        if not found:
            raise ValueError(f"{path} has no COUNTS or RATE column.")
        said = columns.get(header.get("HDUCLAS3"))
        stored = said if said in found else found[0]
        if len(found) > 1:
            _tolerate(
                path,
                "a COUNTS and a RATE column, where OGIP has one or the other. "
                f"{stored} is read{', which HDUCLAS3 names' if said else ''}.",
            )
        elif said not in (None, stored):
            _tolerate(
                path,
                f"HDUCLAS3 = {header['HDUCLAS3']!r} while the data are in a {stored} column. "
                "The column is read.",
            )
        unit = exposure if stored == "RATE" else 1.0
        counts = np.asarray(data[stored], dtype=np.float64) * unit
        stat_err = None
        if "STAT_ERR" in data.colnames:
            stat_err = np.asarray(data["STAT_ERR"], dtype=np.float64) * unit

        grouping = _flags(path, header, data, "GROUPING")
        if grouping is not None and np.ndim(grouping) and np.any(grouping):
            odd = np.setdiff1d(grouping, (1, -1))
            if odd.size:
                _tolerate(
                    path,
                    f"GROUPING holds {odd.tolist()[:5]} next to the 1 and -1 of grouped "
                    "channels, which OGIP does not define. Each of these channels opens a "
                    "group.",
                )
        quality = _flags(path, header, data, "QUALITY")
        if quality is not None:
            odd = np.setdiff1d(quality, (0, 1, 2, 5))
            if odd.size:
                _tolerate(
                    path,
                    f"QUALITY holds {odd.tolist()[:5]}, which OGIP does not define (0 for a "
                    "good channel, 1, 2 or 5 for one that is not). These channels are left "
                    "out, as all those whose quality is not 0.",
                )

        # A scaling of 0 scales nothing: 1 is read instead, as XSPEC does. Not where a
        # channel is flagged, which is not read (the RGS spectra of XMM-Newton hold 0 there).
        good = np.broadcast_to(np.asarray(0 if quality is None else quality) == 0, counts.shape)

        def scaling(key):
            value = np.asarray(_scaling(path, header, data, key), dtype=np.float64)
            zero = (value == 0) & good
            if zero.any():
                _tolerate(
                    path,
                    f"{key} is 0 on channels that are not flagged, which scales nothing. It "
                    "is taken as 1 there, as XSPEC does.",
                )
                value = np.where(zero, 1.0, value) if value.ndim else np.float64(1.0)
            return value

        backscal, areascal = scaling("BACKSCAL"), scaling("AREASCAL")

        # What the file asks for and jaxspec does not apply.
        systematic = data["SYS_ERR"] if "SYS_ERR" in data.colnames else header.get("SYS_ERR", 0)
        if np.any(np.asarray(systematic) != 0):
            _tolerate(path, "SYS_ERR gives a systematic error, which jaxspec does not apply.")
        if str(header.get("CORRFILE", "none")).strip().lower() not in ("none", ""):
            _tolerate(
                path,
                f"CORRFILE names a correction file ({header['CORRFILE']}), which jaxspec does not apply.",
            )

        # The channels, in sequence from the TLMIN of CHANNEL (1 without it).
        first_channel = None
        if "CHANNEL" in data.colnames:
            channel = np.asarray(data["CHANNEL"], dtype=np.int64)
            first_channel = header.get(f"TLMIN{data.colnames.index('CHANNEL') + 1}")
            if first_channel is None:
                first_channel = min(1, int(channel.min()))
                if first_channel != 1:
                    _tolerate(
                        path,
                        f"its channels are numbered from {int(channel.min())} without a "
                        "TLMIN keyword for CHANNEL, which OGIP requires when they do not "
                        f"start at 1. They are counted from {first_channel}.",
                    )
            first_channel = int(first_channel)
            if not np.array_equal(channel, first_channel + np.arange(channel.size)):
                raise ValueError(
                    f"{path}: its CHANNEL column does not number its channels in sequence "
                    f"from {first_channel}, as OGIP has them."
                )
        else:
            _tolerate(
                path,
                "no CHANNEL column, which OGIP has. Its values are taken as the channels "
                "of the response, in their order.",
            )
        if "DETCHANS" not in header:
            _tolerate(
                path,
                "no DETCHANS keyword, which OGIP requires. The file is taken to hold every "
                "channel of its detector.",
            )

        return cls(
            counts,
            exposure,
            grouping=grouping,
            quality=quality,
            backscal=backscal,
            areascal=areascal,
            net=header.get("HDUCLAS2") == "NET",
            stat_err=stat_err,
            first_channel=first_channel,
            detchans=header.get("DETCHANS"),
            source=path,
        )

    def check_channels(self, numbers: ArrayLike) -> None:
        """Check that this spectrum can be read with a response. ``numbers`` are the channel
        numbers given by the EBOUNDS extension of this response.

        A spectrum must hold every channel of its detector, so it must have as many channels
        as its response. Sherpa has the same requirement. The spectrum and the response can
        count their channels from a different first channel, 0 or 1 (``TLMIN``). In this case,
        the channels are matched by rank, as XSPEC and Sherpa do, with an `OGIPWarning`.

        Parameters:
            numbers: The ``CHANNEL`` column of the EBOUNDS of the response.

        Raises:
            ValueError: When the spectrum and the response do not belong to the same
                detector: ``DETCHANS``, or the number of channels of the spectrum, differs
                from the number of channels of the response.
        """
        numbers = np.asarray(numbers)
        n, m = numbers.size, self.counts.size
        if self.detchans != n:
            raise ValueError(
                f"{self.source} holds the spectrum of a detector of {self.detchans} channels "
                f"(DETCHANS), and the response has {n}."
            )
        if m != n:
            raise ValueError(
                f"{self.source} holds {m} channels, and the response has {n}: a spectrum "
                "holds every channel of its detector."
            )
        if self.first_channel is not None and self.first_channel != numbers[0]:
            _tolerate(
                self.source,
                f"its channels are counted from {self.first_channel} and those of the "
                f"response from {numbers[0]}. They are matched by rank.",
            )


class OGIP_ARF:
    r"""An effective area, as stored in an OGIP ARF file: the area of the instrument in each
    bin of photon energy.

    [`from_file`][jaxspec.data.ogip.OGIP_ARF.from_file] reads a file.
    [`load_response`][jaxspec.forward.response.load_response] uses it to read the area of a
    response.

    Attributes:
        energ_lo (np.ndarray): Lower bound of each energy bin, in keV (``ENERG_LO``).
        energ_hi (np.ndarray): Upper bound of each energy bin, in keV (``ENERG_HI``).
        specresp (np.ndarray): Effective area of each bin, in $\text{cm}^2$ (``SPECRESP``).

    !!! info "References"
        * [The Calibration Requirements for Spectral Analysis (Definition of RMF and ARF file formats)](https://heasarc.gsfc.nasa.gov/docs/heasarc/caldb/docs/memos/cal_gen_92_002/cal_gen_92_002.html)
        * [The Calibration Requirements for Spectral Analysis Addendum: Changes log](https://heasarc.gsfc.nasa.gov/docs/heasarc/caldb/docs/memos/cal_gen_92_002a/cal_gen_92_002a.html)
    """

    def __init__(self, energ_lo: ArrayLike, energ_hi: ArrayLike, specresp: ArrayLike):
        r"""Build an effective area from its columns.

        Parameters:
            energ_lo: Lower bound of each energy bin, in keV, unless it carries a unit.
            energ_hi: Upper bound of each energy bin, in keV, unless it carries a unit.
            specresp: Effective area of each bin, in $\text{cm}^2$, unless it carries a unit.

        Raises:
            ValueError: When a column carries a unit that is not a unit of energy, or not a
                unit of area for ``specresp``.
        """
        self.energ_lo = _values(energ_lo, u.keV)
        self.energ_hi = _values(energ_hi, u.keV)
        self.specresp = _values(specresp, u.cm**2)

    @classmethod
    def from_file(cls, arf_file: str | os.PathLike) -> "OGIP_ARF":
        """Read an effective area from the SPECRESP extension of an ARF file.

        The method reads the file according to the CAL/GEN/92-002 standard. When the file
        departs from the standard and can still be read, an
        [`OGIPWarning`][jaxspec.data.ogip.OGIPWarning] states the assumption that was made.

        Parameters:
            arf_file: The ARF file path.

        Returns:
            The effective area of the file.

        Raises:
            ValueError: When the file holds no effective area, or several areas (a type II
                ARF, with one area per row).
        """
        with fits.open(arf_file) as hdul:
            found = _extensions(hdul, ("SPECRESP",), ("SPECRESP",), arf_file)
        if not found:
            raise ValueError(f"{arf_file} holds no SPECRESP extension.")
        table = Table.read(arf_file, hdu=found[0])
        if table["SPECRESP"].ndim > 1:
            raise ValueError(
                f"{arf_file} holds {len(table)} effective areas, one per row (a type II "
                "ARF), which is not read."
            )
        return cls(table["ENERG_LO"], table["ENERG_HI"], table["SPECRESP"])


class OGIP_RMF:
    r"""A redistribution matrix, as stored in an OGIP RMF (or RSP) file. For each bin of photon
    energy, the matrix gives the probability that a photon is recorded in each channel of
    the detector.

    [`from_file`][jaxspec.data.ogip.OGIP_RMF.from_file] reads a file.
    [`load_response`][jaxspec.forward.response.load_response] uses it to read the matrix of
    a response.

    Attributes:
        energ_lo (np.ndarray): Lower bound of each bin of photon energy, in keV. There is
            one bin per row of the matrix extension.
        energ_hi (np.ndarray): Upper bound of each bin of photon energy, in keV.
        channel (np.ndarray): Number of each channel, in the order of EBOUNDS.
        e_min (np.ndarray): Lower energy bound of each channel, in keV. These bounds are
            not always increasing: a grating numbers its channels by wavelength.
        e_max (np.ndarray): Upper energy bound of each channel, in keV.
        sparse_matrix (scipy.sparse.csr_array): The matrix, of shape
            ``(n_channels, n_energies)``. Its values are kept as they are read (float32 for
            most files). A matrix in units of area is converted to $\text{cm}^2$.
        includes_area (bool): Whether the matrix includes the effective area (an RSP). This
            is the case with ``HDUCLAS3 = 'FULL'``, or for a matrix in units of area.

    !!! info "References"
        * [The Calibration Requirements for Spectral Analysis (Definition of RMF and ARF file formats)](https://heasarc.gsfc.nasa.gov/docs/heasarc/caldb/docs/memos/cal_gen_92_002/cal_gen_92_002.html)
        * [The Calibration Requirements for Spectral Analysis Addendum: Changes log](https://heasarc.gsfc.nasa.gov/docs/heasarc/caldb/docs/memos/cal_gen_92_002a/cal_gen_92_002a.html)
    """

    def __init__(
        self,
        energ_lo: ArrayLike,
        energ_hi: ArrayLike,
        n_grp: ArrayLike,
        f_chan: ArrayLike,
        n_chan: ArrayLike,
        matrix: ArrayLike,
        channel: ArrayLike,
        e_min: ArrayLike,
        e_max: ArrayLike,
        *,
        includes_area: bool = False,
        first_channel: int | None = None,
        source: str | os.PathLike = "The response",
    ):
        r"""Build a matrix from the columns of its MATRIX and EBOUNDS extensions. The matrix is
        given in the compressed form in which OGIP stores it. The energies are in keV, unless
        they carry a unit.

        Parameters:
            energ_lo: The ``ENERG_LO`` column of the MATRIX extension.
            energ_hi: The ``ENERG_HI`` column of the MATRIX extension.
            n_grp: The ``N_GRP`` column: the number of groups of channels of each row.
            f_chan: The ``F_CHAN`` column: the first channel of each group.
            n_chan: The ``N_CHAN`` column: the number of channels of each group.
            matrix: The ``MATRIX`` column: the values of the channels of the groups, in
                order. A matrix in units of area is converted to $\text{cm}^2$.
            channel: The ``CHANNEL`` column of EBOUNDS.
            e_min: The ``E_MIN`` column of EBOUNDS.
            e_max: The ``E_MAX`` column of EBOUNDS.
            includes_area: Whether the matrix includes the effective area
                (``HDUCLAS3 = 'FULL'``).
            first_channel: The number that ``F_CHAN`` gives to the first channel (its
                ``TLMIN``). It is None when the file has no ``TLMIN``.
            source: The origin of the matrix (its file), used in messages.

        Raises:
            ValueError: When a row holds fewer values than the channels of its groups, or
                names a channel that EBOUNDS does not have.
        """
        self.energ_lo = _values(energ_lo, u.keV)
        self.energ_hi = _values(energ_hi, u.keV)

        self.channel = np.asarray(channel, dtype=np.int64)
        self.e_min = _values(e_min, u.keV)
        self.e_max = _values(e_max, u.keV)

        scale = _area_factor(matrix)
        self.includes_area = bool(includes_area or scale is not None)

        # Row i holds its first N_GRP groups of channels, group j covering N_CHAN[j]
        # channels from the channel numbered F_CHAN[j], and their MATRIX elements in the
        # same order. Channels are counted from ``first_channel``, the TLMIN of F_CHAN, as
        # EBOUNDS lists them (`_positions`). Anything past the N_GRP groups is padding.
        rows, numbers, data = [], [], []
        for i, groups in enumerate(np.asarray(n_grp, dtype=np.int64)):
            first = np.atleast_1d(f_chan[i])[:groups].astype(np.int64)
            width = np.atleast_1d(n_chan[i])[:groups].astype(np.int64)
            row = [np.arange(f, f + n) for f, n in zip(first, width)]
            row = np.concatenate(row) if row else np.empty(0, dtype=np.int64)
            values = np.atleast_1d(matrix[i])[: row.size]
            if values.size < row.size:
                raise ValueError(
                    f"Row {i} of the MATRIX extension holds {values.size} values for the "
                    f"{row.size} channels of its groups."
                )
            rows.append(np.full(row.size, i))
            numbers.append(row)
            data.append(values)
        rows, numbers, data = map(np.concatenate, (rows, numbers, data))
        cols = _positions(self.channel, numbers, first_channel, source)
        if scale is not None and scale != 1:
            data = data * scale

        # Some files list zero elements (3.9 million in NICER's): the others are kept as
        # read, the negative ones too, as XSPEC keeps them.
        keep = data != 0
        coo = scipy.sparse.coo_array(
            (data[keep], (rows[keep], cols[keep])), shape=(self.energ_lo.size, self.channel.size)
        )
        self.sparse_matrix = coo.T.tocsr()

    @classmethod
    def from_file(cls, rmf_file: str | os.PathLike, matrix: int | None = None) -> "OGIP_RMF":
        """Read a redistribution matrix from an RMF (or RSP) file. The method reads one of the
        matrices of the file, which is a MATRIX (or SPECRESP MATRIX) extension, and the EBOUNDS
        extension that gives its channels.

        A file can hold several matrices. Each matrix has its own photon energies, and all the
        matrices are defined on the same channels. You can read them one at a time with
        ``matrix``, or all at once with
        [`load_responses`][jaxspec.forward.response.load_responses].

        The method reads the file according to the CAL/GEN/92-002 standard. When the file
        departs from the standard and can still be read, an
        [`OGIPWarning`][jaxspec.data.ogip.OGIPWarning] states the assumption that was made.

        Parameters:
            rmf_file: The RMF file path.
            matrix: The matrix to read, given by its rank among the MATRIX extensions of the
                file (0 for the first one). It is required when the file holds several
                matrices.

        Returns:
            The redistribution matrix of the file.

        Raises:
            ValueError: When the file has no MATRIX or no EBOUNDS extension, when it holds
                several matrices and ``matrix`` is not given, or when the matrix names a
                channel that EBOUNDS does not have.
        """
        matrices, ebounds = _response_extensions(rmf_file)
        if matrix is None:
            if len(matrices) > 1:
                raise ValueError(
                    f"{rmf_file} holds {len(matrices)} matrices, each on its own energies: "
                    "load_responses reads them all, a Response each (OGIP_RMF.from_file(..., "
                    "matrix=i) one of them)."
                )
            matrix = 0

        table = Table.read(rmf_file, hdu=matrices[matrix])
        bounds = Table.read(rmf_file, hdu=ebounds)
        full = table.meta.get("HDUCLAS3") == "FULL"

        def column(name):
            # A column that holds one value in every row may be a keyword instead, which
            # OGIP looks for first.
            return np.full(len(table), table.meta[name]) if name in table.meta else table[name]

        # The matrix counts its channels from the TLMIN of the F_CHAN column. A keyword has
        # none: its number is one of EBOUNDS.
        if "F_CHAN" in table.meta:
            first_channel = int(bounds["CHANNEL"].min())
        else:
            first_channel = table.meta.get(f"TLMIN{table.colnames.index('F_CHAN') + 1}")

        return cls(
            table["ENERG_LO"],
            table["ENERG_HI"],
            column("N_GRP"),
            column("F_CHAN"),
            column("N_CHAN"),
            table["MATRIX"],
            bounds["CHANNEL"],
            bounds["E_MIN"],
            bounds["E_MAX"],
            includes_area=full,
            first_channel=first_channel,
            source=rmf_file,
        )

    @staticmethod
    def n_matrices(rmf_file: str | os.PathLike) -> int:
        """Count the matrices of an RMF (or RSP) file, its MATRIX extensions.

        For example, the XRISM Resolve responses made with ``splitcomb=yes`` hold
        the core of the line spread function and the electron loss continuum (ELC)
        apart. Use it to know whether [`from_file`][jaxspec.data.ogip.OGIP_RMF.from_file]
        needs ``matrix``, or to read the matrices one by one with ``matrix=i`` for ``i``
        in ``range(n)``, as [`load_responses`][jaxspec.forward.response.load_responses] does.

        Parameters:
            rmf_file: The RMF file path.

        Returns:
            The number of MATRIX extensions of the file.

        Raises:
            ValueError: When the file has no MATRIX or no EBOUNDS extension.
        """
        return len(_response_extensions(rmf_file)[0])
