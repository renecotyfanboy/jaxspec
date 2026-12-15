import astropy.units as u

from .ogip import OGIP_ARF, OGIP_PHA, OGIP_RMF, OGIPWarning
from .util import data_path_finder, example_files

# Unit strings found in OGIP files that astropy does not parse ("ADU" appears in SIXTE
# outputs).
u.add_enabled_aliases(
    {"counts": u.count, "channel": u.dimensionless_unscaled, "ADU": u.dimensionless_unscaled}
)
