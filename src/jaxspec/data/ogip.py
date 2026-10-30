"""Readers of OGIP files: spectra (PHA), effective areas (ARF) and redistribution matrices
(RMF, or RSP when they include the area)."""

import os
import warnings

import astropy.units as u
import numpy as np
import scipy.sparse

from astropy.io import fits
from astropy.table import Table

# Suffix of a path naming the background spectrum stored in a PHA file.
_BACKGROUND = "[BKG]"


def _values(column, unit) -> np.ndarray:
    """A column as a float array in ``unit``.

    A column read from a file carries the unit of its ``TUNIT`` keyword and is converted
    (energies in eV, areas in m²); a column without one, or a plain array, is taken in
    ``unit``, the one the OGIP standards prescribe (keV, cm²).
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
    """The factor to cm² of a column in units of area; None for a column without unit or in
    any other unit, taken as it is."""
    unit = getattr(column, "unit", None)
    if isinstance(unit, u.UnitBase) and unit.is_equivalent(u.cm**2):
        return float(unit.to(u.cm**2))
    return None


def _positions(channel: np.ndarray, numbers: np.ndarray) -> np.ndarray:
    """The positions in ``channel`` of the channels ``numbers``, which must all be there."""
    order = np.argsort(channel)
    found = np.minimum(np.searchsorted(channel[order], numbers), channel.size - 1)
    missing = channel[order][found] != numbers
    if missing.any():
        raise ValueError(
            "The MATRIX extension names channels that are not in EBOUNDS: "
            f"{np.unique(numbers[missing])[:10].tolist()}."
        )
    return order[found]


def _from_header_or_column(header, data, key):
    if key in header:
        return header[key]
    if key in data.colnames:
        return data[key]
    else:
        raise ValueError(f"No {key} found in the PHA file.")


def _column_or_none(header, data, key):
    """The column ``key``, or None when the header sets ``key = 0``. A column wins over its
    keyword: grouping tools can add the column and leave a stale ``= 0`` keyword behind
    (Sherpa and XSPEC read the column too)."""
    if key in data.colnames:
        return data[key]
    if header.get(key) == 0:
        return None
    raise ValueError(f"No {key} column found in the PHA file.")


def _reject_unsupported_hduclas(header, key, bad_value):
    if header.get(key) == bad_value:
        raise ValueError(
            f"The {key}={bad_value} keyword in the PHA file is not supported."
            f"Please open an issue if this is required."
        )


def _spectrum_extension(pha_file: str | os.PathLike) -> tuple[str, int, fits.Header]:
    """The file, the index and the header of the SPECTRUM extension a PHA path names.

    ``<file>[BKG]`` names the background spectrum stored in ``<file>`` (``HDUCLAS2 =
    'BKG'``), as in a Chandra Source Catalog pha3 file; ``<file>`` names its spectrum, or
    its other one when it holds a background spectrum too.
    """
    path = str(pha_file)
    background = path.endswith(_BACKGROUND)
    path = path.removesuffix(_BACKGROUND)
    with fits.open(path) as hdul:
        found = [i for i, hdu in enumerate(hdul) if hdu.name == "SPECTRUM"]
        if background or len(found) > 1:
            found = [i for i in found if (hdul[i].header.get("HDUCLAS2") == "BKG") == background]
        if len(found) != 1:
            kind = "background" if background else "source"
            raise ValueError(f"{path} holds {len(found)} {kind} spectra (SPECTRUM extensions).")
        return path, found[0], hdul[found[0]].header


def _positive_exposure(exposure) -> float:
    exposure = float(exposure)
    if not np.isfinite(exposure) or exposure <= 0:
        raise ValueError(f"The exposure must be a positive time in seconds, not {exposure}.")
    return exposure


class DataPHA:
    r"""
    Class to handle PHA data defined with OGIP standards.
    ??? info "References"
        * [The OGIP standard PHA file format](https://heasarc.gsfc.nasa.gov/docs/heasarc/ofwg/docs/spectra/ogip_92_007/node5.html)
    """

    def __init__(
        self,
        counts,
        exposure,
        grouping=None,
        quality=None,
        backscal=1.0,
        areascal=1.0,
        net=False,
    ):
        #: Counts per channel, as read (floats).
        self.counts = np.asarray(counts, dtype=np.float64)
        #: Exposure time, in s.
        self.exposure = _positive_exposure(exposure)
        n = self.counts.size

        self.quality = np.zeros(n, dtype=int) if quality is None else np.asarray(quality, dtype=int)
        self.backscal = np.asarray(backscal, dtype=float)
        self.areascal = np.asarray(areascal, dtype=float)
        #: Whether the background was subtracted from the counts (``HDUCLAS2 = 'NET'``).
        self.net = net

        # GROUPING is -1 on a channel that continues the group of the previous one; any
        # other value opens a group (1, or 0 for "no grouping": a group of its own).
        # Channels before the first group belong to none.
        is_start = np.ones(n, dtype=bool) if grouping is None else np.asarray(grouping) != -1
        group = np.cumsum(is_start) - 1
        cols = np.flatnonzero(group >= 0)
        #: Grouping matrix (n_groups, n_channels): channel ``j`` belongs to group ``i``.
        self.grouping = scipy.sparse.coo_array(
            (np.ones(cols.size, dtype=bool), (group[cols], cols)),
            shape=(np.count_nonzero(is_start), n),
        ).tocsr()

    @classmethod
    def from_file(cls, pha_file: str | os.PathLike):
        """
        Load the data from a PHA file.

        Parameters:
            pha_file: The PHA file path; ``<file>[BKG]`` reads the background spectrum
                stored in the file (``HDUCLAS2 = 'BKG'``), as in a Chandra Source Catalog
                pha3 file.
        """

        path, index, header = _spectrum_extension(pha_file)
        data = Table.read(path, hdu=index)

        _reject_unsupported_hduclas(header, "HDUCLAS3", "RATE")
        _reject_unsupported_hduclas(header, "HDUCLAS4", "TYPE:II")

        grouping = _column_or_none(header, data, "GROUPING")
        quality = _column_or_none(header, data, "QUALITY")

        backscal = _from_header_or_column(header, data, "BACKSCAL")
        backscal = np.where(backscal == 0, 1.0, backscal)

        areascal = _from_header_or_column(header, data, "AREASCAL")

        net = header.get("HDUCLAS2") == "NET"

        # Errors computed by a pipeline (CIAO's Gehrels errors, POISSERR = F) are not used:
        # the likelihood is Poisson on the counts.
        if header.get("POISSERR") is False or (
            "STAT_ERR" in data.colnames and header.get("POISSERR") is not True
        ):
            warnings.warn(
                f"{path}: the Poisson likelihood ignores the statistical errors the file "
                "supplies (STAT_ERR, POISSERR = F) and uses its counts.",
                UserWarning,
                stacklevel=2,
            )

        if "COUNTS" in data.colnames:
            counts = data["COUNTS"]
        elif "RATE" in data.colnames:
            rate = data["RATE"]
            counts = np.asarray(rate, dtype=np.float64) * header["EXPOSURE"]
            # A stored rate is off by up to eps / 2 of its value: in single precision, more
            # than 1e-3 count from ~1e4 counts per channel.
            tolerance = 1e-3 + 4 * np.finfo(rate.dtype).eps * np.abs(counts)
            if not net and not np.allclose(counts, np.rint(counts), rtol=0, atol=tolerance):
                raise ValueError(
                    f"{pha_file}: RATE * EXPOSURE is not a whole number of counts (a "
                    "background-subtracted spectrum?); the Poisson likelihood needs counts."
                )
        else:
            raise ValueError("No COUNTS or RATE column found in the PHA file.")

        return cls(
            counts,
            header["EXPOSURE"],
            grouping=grouping,
            quality=quality,
            backscal=backscal,
            areascal=areascal,
            net=net,
        )


class DataARF:
    r"""
    Class to handle ARF data defined with OGIP standards.

    ??? info "References"
        * [The Calibration Requirements for Spectral Analysis (Definition of RMF and ARF file formats)](https://heasarc.gsfc.nasa.gov/docs/heasarc/caldb/docs/memos/cal_gen_92_002/cal_gen_92_002.html)
        * [The Calibration Requirements for Spectral Analysis Addendum: Changes log](https://heasarc.gsfc.nasa.gov/docs/heasarc/caldb/docs/memos/cal_gen_92_002a/cal_gen_92_002a.html)
    """

    def __init__(self, energ_lo, energ_hi, specresp):
        #: Energy bins of the area, in keV (those of the RMF).
        self.energ_lo = _values(energ_lo, u.keV)
        self.energ_hi = _values(energ_hi, u.keV)
        #: Effective area per energy bin, in cm².
        self.specresp = _values(specresp, u.cm**2)

    @classmethod
    def from_file(cls, arf_file: str | os.PathLike):
        """
        Load the data from an ARF file.

        Parameters:
            arf_file: The ARF file path.
        """
        table = Table.read(arf_file)
        return cls(table["ENERG_LO"], table["ENERG_HI"], table["SPECRESP"])


class DataRMF:
    r"""
    Class to handle RMF data defined with OGIP standards.
    ??? info "References"
        * [The Calibration Requirements for Spectral Analysis (Definition of RMF and ARF file formats)](https://heasarc.gsfc.nasa.gov/docs/heasarc/caldb/docs/memos/cal_gen_92_002/cal_gen_92_002.html)
        * [The Calibration Requirements for Spectral Analysis Addendum: Changes log](https://heasarc.gsfc.nasa.gov/docs/heasarc/caldb/docs/memos/cal_gen_92_002a/cal_gen_92_002a.html)
    """

    def __init__(
        self,
        energ_lo,
        energ_hi,
        n_grp,
        f_chan,
        n_chan,
        matrix,
        channel,
        e_min,
        e_max,
        *,
        includes_area: bool = False,
    ):
        #: Photon energy bins, in keV, one per row of the MATRIX extension.
        self.energ_lo = _values(energ_lo, u.keV)
        self.energ_hi = _values(energ_hi, u.keV)

        #: Detector channels: their numbers and energy bounds, in keV, in the order of
        #: EBOUNDS (not always increasing in energy: gratings number by wavelength).
        self.channel = np.asarray(channel, dtype=np.int64)
        self.e_min = _values(e_min, u.keV)
        self.e_max = _values(e_max, u.keV)

        scale = _area_factor(matrix)
        #: Whether the matrix includes the effective area (an RSP): ``HDUCLAS3 = 'FULL'``,
        #: or a MATRIX column in units of area, converted to cm².
        self.includes_area = bool(includes_area or scale is not None)

        # Row i holds its first N_GRP groups of channels, group j covering N_CHAN[j]
        # channels from the channel numbered F_CHAN[j], and their MATRIX elements in the
        # same order. Channels are numbered as in EBOUNDS, which need not start at 0 (or 1)
        # nor be contiguous; anything past the N_GRP groups is padding.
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
        cols = _positions(self.channel, numbers)
        if scale is not None and scale != 1:
            data = data * scale

        # Some files list zero elements (3.9 million in NICER's): keep the positive ones.
        keep = data > 0
        coo = scipy.sparse.coo_array(
            (data[keep], (rows[keep], cols[keep])), shape=(self.energ_lo.size, self.channel.size)
        )
        #: Redistribution matrix (n_channels, n_energies), as read (float32 for most files).
        self.sparse_matrix = coo.T.tocsr()

    @classmethod
    def from_file(cls, rmf_file: str | os.PathLike):
        """
        Load the data from an RMF (or RSP) file: its MATRIX (or SPECRESP MATRIX) extension
        and its EBOUNDS, one of each.

        Parameters:
            rmf_file: The RMF file path.
        """
        with fits.open(rmf_file) as hdul:
            matrices = [
                i for i, hdu in enumerate(hdul) if hdu.name in ("MATRIX", "SPECRESP MATRIX")
            ]
            ebounds = [i for i, hdu in enumerate(hdul) if hdu.name == "EBOUNDS"]
            for found, kind in ((matrices, "MATRIX"), (ebounds, "EBOUNDS")):
                if len(found) != 1:
                    raise ValueError(
                        f"{rmf_file} holds {len(found)} {kind} extensions; a response file "
                        "needs exactly one."
                    )
            full = hdul[matrices[0]].header.get("HDUCLAS3") == "FULL"

        matrix = Table.read(rmf_file, hdu=matrices[0])
        bounds = Table.read(rmf_file, hdu=ebounds[0])

        return cls(
            matrix["ENERG_LO"],
            matrix["ENERG_HI"],
            matrix["N_GRP"],
            matrix["F_CHAN"],
            matrix["N_CHAN"],
            matrix["MATRIX"],
            bounds["CHANNEL"],
            bounds["E_MIN"],
            bounds["E_MAX"],
            includes_area=full,
        )
