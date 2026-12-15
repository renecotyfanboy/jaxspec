from pathlib import Path
from typing import Literal

import pooch

from ..util.online_storage import table_manager
from .ogip import _background, _spectrum_extension, _tolerate

EXAMPLES = {
    "PN": ("PN_spectrum_grp20.fits", "PN.rmf", "PN.arf", "PNbackground_spectrum.fits"),
    "MOS1": ("MOS1_spectrum_grp.fits", "MOS1.rmf", "MOS1.arf", "MOS1background_spectrum.fits"),
    "MOS2": ("MOS2_spectrum_grp.fits", "MOS2.rmf", "MOS2.arf", "MOS2background_spectrum.fits"),
}


def _unzipped(archive: str) -> dict[str, str]:
    """The files of an example archive, by name."""
    return {Path(p).name: p for p in table_manager.fetch(archive, processor=pooch.Unzip())}


def example_files(
    source: Literal["NGC7793_ULX4_PN", "NGC7793_ULX4_ALL", "4U1538_52_PULSES", "PERSEUS_RESOLVE"],
) -> dict[str, dict[str, str]]:
    """
    Fetch example files and return their local paths.

    The following sources are available:

    - ``"NGC7793_ULX4_PN"``: the files of the XMM-Newton PN camera for NGC 7793 ULX-4.
    - ``"NGC7793_ULX4_ALL"``: the files of the PN, MOS1 and MOS2 cameras for the same
      source.
    - ``"4U1538_52_PULSES"``: 99 EPIC-pn spectra of 4U 1538-52, one for each spin period of
      the neutron star (526 s). The spectra share one response, and each spectrum comes
      with the spectrum of its background.
    - ``"PERSEUS_RESOLVE"``: the XRISM/Resolve spectrum of the core of the Perseus cluster
      (observation 000154000), with the response of its non-X-ray background.

    Parameters:
        source: The source to fetch, among the sources listed above.

    Returns:
        A dictionary ``{name: {"pha": path, "rmf": path, "arf": path}}``. Each entry also
        has a ``"bkg"`` path for NGC 7793 ULX-4 and for the pulses of 4U 1538-52, and a
        ``"nxb_rmf"`` path for Perseus. The names are the names of the cameras
        (``"Resolve"`` for Perseus), or ``pulse_00`` to ``pulse_98`` for the pulses.
    """
    if source == "PERSEUS_RESOLVE":
        files = _unzipped("example_data/Perseus_XRISM/Perseus_resolve.zip")
        kinds = {
            "pha": "Perseus_resolve.pha",
            "rmf": "Perseus_resolve.rmf",
            "arf": "Perseus_resolve_ptsrc.arf",
            "nxb_rmf": "Perseus_resolve_nxb.rmf",
        }
        return {"Resolve": {kind: files[name] for kind, name in kinds.items()}}

    if source == "4U1538_52_PULSES":
        files = _unzipped("example_data/4U1538_52/PN_pulses.zip")
        response = {"rmf": files["PN.rmf"], "arf": files["PN.arf"]}
        pulses = sorted(n for n in files if n.startswith("PN_pulse_"))
        return {
            f"pulse_{i:02d}": {
                "pha": files[n],
                **response,
                "bkg": files[n.replace("PN_pulse_", "PN_bkg_")],
            }
            for i, n in enumerate(pulses)
        }

    cameras = {"NGC7793_ULX4_PN": ["PN"], "NGC7793_ULX4_ALL": list(EXAMPLES)}
    if source not in cameras:
        raise ValueError(f"{source} not recognized.")

    return {
        camera: {
            kind: table_manager.fetch(f"example_data/NGC7793_ULX4/{name}")
            for kind, name in zip(("pha", "rmf", "arf", "bkg"), EXAMPLES[camera])
        }
        for camera in cameras[source]
    }


def data_path_finder(
    pha_path: str,
    require_arf: bool = True,
    require_rmf: bool = True,
    require_bkg: bool = False,
) -> tuple[str | None, str | None, str | None]:
    """
    Find the ARF, RMF and background files named in the header of a PHA file, under the
    keywords ``ANCRFILE``, ``RESPFILE`` and ``BACKFILE``.

    The function looks for each file in the directory of the PHA file, and uses an absolute
    name as it is. It accepts the exact name, or the name with a ``.gz`` suffix. A keyword
    that is empty or ``"none"`` gives ``None``. A missing keyword also gives ``None``, with
    an [`OGIPWarning`][jaxspec.data.ogip.OGIPWarning], since OGIP requires the three
    keywords. When a named file is not found and this file is required, the function raises
    an error. A ``BACKFILE`` can name a file that stores a background beside a spectrum:
    this is the case of a Chandra Source Catalog pha3 file, whose ``BACKFILE`` names the
    file itself. The function then returns ``<file>[BKG]``, which is the background
    spectrum stored in this file.

    Parameters:
        pha_path: The PHA file path.
        require_arf: Whether to raise an error if the ARF file is not found.
        require_rmf: Whether to raise an error if the RMF file is not found.
        require_bkg: Whether to raise an error if the BKG file is not found.

    Returns:
        arf_path: The ARF file path.
        rmf_path: The RMF file path.
        bkg_path: The BKG file path.
    """
    path, _, header = _spectrum_extension(pha_path)
    directory = Path(path).parent
    absent = [key for key in ("BACKFILE", "RESPFILE", "ANCRFILE") if key not in header]
    if absent:
        _tolerate(
            path,
            f"no {' nor '.join(absent)} keyword, which OGIP requires, 'none' where there is "
            f"no such file. {'It is' if len(absent) == 1 else 'They are'} read as 'none'.",
        )

    def find_path(keyword: str, required: bool) -> str | None:
        name = str(header.get(keyword, "none")).strip()
        if name.lower() in ("none", ""):
            return None
        # Only the exact ``.gz`` sibling represents the same file (not a backup sharing the
        # prefix). A relative name is next to the spectrum, an absolute one is kept as is.
        candidates = [directory / name]
        if not name.endswith(".gz"):
            candidates.append(directory / f"{name}.gz")
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
        if required:
            tried = ", ".join(str(c) for c in candidates)
            raise FileNotFoundError(f"Can't find the {keyword} of {path} (tried: {tried}).")
        return None

    arf_path = find_path("ANCRFILE", require_arf)
    rmf_path = find_path("RESPFILE", require_rmf)
    bkg_path = find_path("BACKFILE", require_bkg)
    if bkg_path is not None:
        bkg_path = _background(bkg_path)  # the background it stores, if it holds one

    return arf_path, rmf_path, bkg_path
