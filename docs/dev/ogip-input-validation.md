# Reading OGIP files

What the readers of `jaxspec.data` check and convert, so that a model is folded through
the calibration as the files describe it.

## Units

Energies are in keV, effective areas in cm², exposures in seconds. A column whose `TUNIT`
keyword gives another unit (eV, m²) is converted; a column without unit is taken in the
OGIP unit. A column in an incompatible unit is refused by name.

## Responses

- `F_CHAN` numbers channels as the `CHANNEL` column of `EBOUNDS` does. Channels need not
  start at 0 or 1, nor be contiguous, and `TLMIN` is not needed. A group spanning a
  channel absent from `EBOUNDS` is refused rather than shifted.
- A row reads its first `N_GRP` groups only: the padding of fixed-width columns is ignored
  and a row with `N_GRP = 0` reads nothing. Scalar and variable-length columns read alike.
  Zero elements are dropped; the matrix is kept as read, never renormalised.
- A file with several `MATRIX` extensions is refused rather than read in part.
- A complete response (RSP) includes the area: `HDUCLAS3 = 'FULL'`, or a `MATRIX` column
  in units of area, converted to cm². `load_response` refuses an ARF on top of it, which
  would count the area twice. A unitless, unclassified file is an RMF when an ARF is given
  and an RSP otherwise.
- `load_response` checks that the ARF has the energy bins of the RMF (to 1e-6 relative).
- The energy bounds of the channels are read in channel order, which need not increase
  with energy (gratings number channels by wavelength).

## Spectra

- The `GROUPING` and `QUALITY` columns win over `= 0` keywords left behind by grouping
  tools. `GROUPING = 0` on a channel makes a group of its own. Channels of bad quality
  count neither in the data nor in the model.
- Counts come from `COUNTS`, or from `RATE × EXPOSURE` when it is a whole number of
  counts to the precision of the stored rate. A NET spectrum is rebuilt from its
  background file, which it must name.
- `STAT_ERR` without `POISSERR = T`, or `POISSERR = F` (errors computed by a pipeline, as
  CIAO's Gehrels errors), are read with a warning: the likelihood is Poisson on the counts.
- `BACKSCAL` and `AREASCAL` are read from the header or per channel. `AREASCAL`
  multiplies, with the exposure time, every contribution to an observation, after the
  response and before grouping. The ratio of the `BACKSCAL` of an observation to that of
  its background is applied per channel, so a group never averages different ratios.
- The exposure must be a positive number of seconds.
- The files a header names (`RESPFILE`, `ANCRFILE`, `BACKFILE`) are looked for next to
  the spectrum, by their exact name or its `.gz`, never a backup sharing the prefix; an
  absolute name is kept as is; `none` or a blank keyword names no file. A `BACKFILE`
  naming the spectrum itself reads the background stored in it (Chandra Source Catalog).

The tests are in `tests/test_ogip.py`. The 0.4 tests of pull requests #285 and #296,
written against `ObsConfiguration` and `Instrument.from_matrix`, are parked in
`tests/_deferred/ogip_0.4/`.
