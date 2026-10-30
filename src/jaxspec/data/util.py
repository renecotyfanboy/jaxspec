from pathlib import Path
from typing import Literal

import pooch

from ..util.online_storage import table_manager
from .ogip import _BACKGROUND, _spectrum_extension

EXAMPLES = {
    "PN": ("PN_spectrum_grp20.fits", "PN.rmf", "PN.arf", "PNbackground_spectrum.fits"),
    "MOS1": ("MOS1_spectrum_grp.fits", "MOS1.rmf", "MOS1.arf", "MOS1background_spectrum.fits"),
    "MOS2": ("MOS2_spectrum_grp.fits", "MOS2.rmf", "MOS2.arf", "MOS2background_spectrum.fits"),
}


def _unzipped(archive: str) -> dict[str, str]:
    """The files of an example archive, by name."""
    return {Path(p).name: p for p in table_manager.fetch(archive, processor=pooch.Unzip())}


def example_files(
    source: Literal["NGC7793_ULX4_PN", "NGC7793_ULX4_ALL", "4U1538_52_PULSES", "A85_RESOLVE"],
) -> dict[str, dict[str, str]]:
    """
    Fetch example files and return their local paths.

    Parameters:
        source: ``"NGC7793_ULX4_PN"`` for the XMM-Newton PN camera of NGC 7793 ULX-4,
            ``"NGC7793_ULX4_ALL"`` for its PN, MOS1 and MOS2 cameras,
            ``"4U1538_52_PULSES"`` for 99 EPIC-pn spectra of 4U 1538-52, one per spin
            period of the neutron star (526 s), which share one response, or
            ``"A85_RESOLVE"`` for the XRISM/Resolve spectrum of the core of Abell 85
            (observation 201099010), with the response of its non-X-ray background.

    Returns:
        ``{name: {"pha": path, "rmf": path, "arf": path}}``, with ``"bkg"`` too for NGC
        7793 ULX-4 and ``"nxb_rmf"`` for Abell 85; names are the cameras (``"Resolve"``),
        or ``pulse_00`` to ``pulse_98``.
    """
    if source == "A85_RESOLVE":
        files = _unzipped("example_data/A85_XRISM/A85_resolve.zip")
        kinds = {
            "pha": "A85_resolve.pha",
            "rmf": "A85_resolve.rmf",
            "arf": "A85_resolve_ptsrc.arf",
            "nxb_rmf": "A85_resolve_nxb.rmf",
        }
        return {"Resolve": {kind: files[name] for kind, name in kinds.items()}}

    if source == "4U1538_52_PULSES":
        files = _unzipped("example_data/4U1538_52/PN_pulses.zip")
        response = {"rmf": files["PN.rmf"], "arf": files["PN.arf"]}
        pulses = sorted(n for n in files if n.startswith("PN_pulse_"))
        return {f"pulse_{i:02d}": {"pha": files[n], **response} for i, n in enumerate(pulses)}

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
    pha_path: str, require_arf: bool = True, require_rmf: bool = True, require_bkg: bool = False
) -> tuple[str | None, str | None, str | None]:
    """
    Find the ARF, RMF and background files named in the header of a PHA file
    (``ANCRFILE``, ``RESPFILE`` and ``BACKFILE``).

    Names are resolved relative to the directory of the PHA file (an absolute name as is),
    exactly or with a ``.gz`` suffix. A keyword that is missing, empty or ``"none"`` gives
    ``None``; a named file that is missing raises when required. A ``BACKFILE``
    naming the PHA file itself (a Chandra Source Catalog pha3 file) gives
    ``<file>[BKG]``, the background spectrum stored in it.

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
    # Named after the file read, compressed or not: its own background, even with a copy of
    # the other kind beside it.
    own = Path(path).name
    if str(header.get("BACKFILE", "")).strip() in (own, own.removesuffix(".gz")):
        bkg_path = path + _BACKGROUND
    else:
        bkg_path = find_path("BACKFILE", require_bkg)

    return arf_path, rmf_path, bkg_path
