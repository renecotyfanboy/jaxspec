# Reading OGIP files

The readers of `jaxspec.data` follow the OGIP standards:
[OGIP/92-007](https://heasarc.gsfc.nasa.gov/docs/heasarc/ofwg/docs/spectra/ogip_92_007/ogip_92_007.html)
for spectra,
[CAL/GEN/92-002](https://heasarc.gsfc.nasa.gov/docs/heasarc/caldb/docs/memos/cal_gen_92_002/cal_gen_92_002.html)
and [its addendum](https://heasarc.gsfc.nasa.gov/docs/heasarc/caldb/docs/memos/cal_gen_92_002a/cal_gen_92_002a.html)
for responses. The readers handle a file in one of three ways:

- If the file follows the standard, it is read without any warning.
- If the file departs from the standard but its meaning is still clear, it is read with
  an [`OGIPWarning`][jaxspec.data.ogip.OGIPWarning]. This warning says which assumption
  the reader made.
- If the file lacks information that is required to read it, the reader raises an error.
  In this page, we say that such a file is refused.

The readers emit a warning in three cases: when two readings of the file are possible
and the reader had to choose one, when the reader uses a default value for something that
OGIP requires, and when the reader ignores something that the file asks for. The message
starts with the name of the file and ends with the way the file was read.

```python
import warnings

from jaxspec.data import OGIPWarning

warnings.simplefilter("error", OGIPWarning)  # refuse every departure
warnings.simplefilter("ignore", OGIPWarning)  # or read them without a word
```

XSPEC and Sherpa also depart from the standard, in both directions. They read some files
that the standard does not describe, and they do not read some files that the standard
describes. The tables of this page compare the three codes. Each row gives a rule of
OGIP, a file that departs from this rule, and what `jaxspec`, XSPEC and Sherpa do with
this file. The behaviour of XSPEC was read in its sources (HEASoft 6.34). It was then
checked with XSPEC 13.0.1 on small files that each contain a single departure, except for
the lines marked *sources*. The behaviour of Sherpa was checked on the same files with
Sherpa 4.18 and its pyfits backend. The readers of Sherpa 4.19 are the same.

`jaxspec` follows Sherpa in two cases. First, it refuses a spectrum that contains only a
part of the channels of its detector. Second, it reads a matrix whose `TLMIN` is not the
first channel of `EBOUNDS` in the same way as Sherpa. However, Sherpa also reads some
files without any warning and gets a wrong result: energies in eV are taken as keV, an
ARF is applied on top of a response that already includes the area, and reordered
channels are placed by rank. In these cases, `jaxspec` keeps its own reading.

## Spectra

`jaxspec` reads the following files with a warning:

| What OGIP has | The file | `jaxspec` | XSPEC | Sherpa |
|---|---|---|---|---|
| An extension named `SPECTRUM` | names it otherwise | reads the table that holds `COUNTS` or `RATE` | reads it when `HDUCLAS1 = 'SPECTRUM'`, refuses it otherwise | the same, for the first extension only |
| A `CHANNEL` column | has none | takes the values as the channels of the response, in their order | numbers them from 1 | refuses the file |
| Channels numbered from 1, or from the `TLMIN` of `CHANNEL` | holds a channel 0 without `TLMIN` | counts them from 0 | the same | the same |
| `DETCHANS`, the channels of the detector | has none | takes the file to hold them all | refuses the file | never reads `DETCHANS` |
| One numbering for a spectrum and its response | counts from 1, the response from 0 | matches them by rank | the same, and never compares | the same; from 0 over a response from 1, loses the last channel once filtered |
| `COUNTS` or `RATE` | holds both | reads the one `HDUCLAS3` names, `COUNTS` without it | reads `RATE` | reads `COUNTS` |
| `HDUCLAS3` says how the data are stored | says `RATE` over a `COUNTS` column | reads the column | the same | the same |
| `BACKSCAL` and `AREASCAL`, a keyword or a column | holds both, which differ | reads the column | the same | the same |
| | holds a 0 on a good channel | reads 1 | the same, with a warning | keeps 0, which zeroes the model for `AREASCAL`, and takes 1 to scale a background |
| `QUALITY`: 0 for a good channel, 1, 2 or 5 for a bad one | holds another number | leaves the channel out | takes a number above 5 for a good channel | leaves out every channel whose quality is not 0, at `ignore_bad` |
| `QUALITY`, a column or a keyword of 0 | holds a keyword that is not 0 | flags every channel | gives every channel that quality | ignores the keyword |
| | holds both, which differ | reads the column | the same | the same |
| | holds neither | flags no channel | the same | the same |
| `GROUPING`: 1 opens a group, -1 continues it | holds 0 among them | opens a group there | the same, with a warning | opens a group there |
| `GROUPING`, a column or a keyword of 0 | holds a keyword that is not 0 | groups no channel | the same, with a warning | ignores the keyword |
| | holds both, which differ | reads the column | the same | the same |
| | holds neither | groups no channel | the same | the same |
| `BACKFILE`, `RESPFILE` and `ANCRFILE`, `'none'` for no file | lacks one | reads `'none'` | refuses a spectrum without `BACKFILE` or `ANCRFILE`, warns without `RESPFILE`, and asks none of a background | reads `'none'` |
| `SYS_ERR`, a systematic error | gives one that is not 0 | does not apply it | applies it (*sources*) | applies it as an absolute error, with `use_errors=True` |
| `CORRFILE`, a correction file | names one | does not apply it | applies it (*sources*) | does not apply it |

`jaxspec` refuses the following spectra, as XSPEC does:

- a spectrum without `EXPOSURE`, or whose exposure is not a positive number of seconds,
- a spectrum without `BACKSCAL` or `AREASCAL`, either as a keyword or as a column,
- a spectrum whose `DETCHANS` is not the number of channels of the response,
- a spectrum whose `CHANNEL` column does not number its channels in sequence from its
  `TLMIN`, because it skips, reorders or repeats some channels.

Sherpa only refuses the third case, because it compares the number of channels of a
spectrum with the number of channels of its response. It reads the three other cases. A
spectrum without `EXPOSURE` is not scaled by time. A spectrum without `BACKSCAL` or
`AREASCAL` is scaled by 1. Channels out of sequence are matched by rank, which misplaces
the reordered channels.

`jaxspec` also refuses a type II file, which contains one spectrum per row
(`HDUCLAS4 = 'TYPE:II'`, or counts stored in vectors). XSPEC reads the rows of such a file
one at a time, and Sherpa reads each row as a separate data set.

Other rules:

- A spectrum must contain every channel of its detector, and its response must have the
  same number of channels. A spectrum that contains only a part of them is refused, as in
  Sherpa. Such a spectrum has fewer rows than `DETCHANS`, which OGIP allows, and XSPEC
  reads it.
- When a spectrum is read as the background of another spectrum with `obs.background()`,
  the files named in its header are not read. Indeed, a background uses the response of
  its source and has no background of its own, so its `BACKFILE`, `RESPFILE` and
  `ANCRFILE` keywords are ignored. XSPEC does the same, and it requires everything else
  from a background as from a spectrum (`EXPOSURE`, `BACKSCAL`, `AREASCAL`, `DETCHANS`).
- A background uses the grouping and the quality of its source, as in XSPEC. Its own
  `QUALITY` is not read. If its `BACKSCAL` is 0 on a channel that its source uses, this
  value is replaced by 1 with a warning. The same applies to `AREASCAL`, which XSPEC
  leaves at 0.
- The counts are read from the `COUNTS` column, or computed as `RATE` $\times$ `EXPOSURE`.
  With a Poisson likelihood, which is the default, the counts are rounded to whole numbers.
  In this case, a NET spectrum is rebuilt from its background file, which must be named in
  its header.
- The likelihood is chosen when the file is loaded, with the `likelihood` argument, and
  `POISSERR` is not read. With a Gaussian likelihood, `STAT_ERR` gives the $1\sigma$ error
  of each channel, in the unit of the data. The errors of the channels of a group are added
  in quadrature, as in XSPEC. A group whose error is zero contains no measurement and is
  left out. With this likelihood, a NET spectrum is fitted as it is.
- `AREASCAL` and the exposure time multiply every contribution to an observation. They
  are applied after the response and before the grouping. The ratio between the
  `BACKSCAL` of an observation and the `BACKSCAL` of its background is applied channel by
  channel. As a result, a group never averages different ratios.
- The files named in a header are searched next to the spectrum, under their exact name
  or under this name followed by `.gz`. A backup file that only shares the same prefix is
  never used. An absolute path is kept as it is. Some files store a background next to
  their spectrum, such as a Chandra Source Catalog file, which has an `HDUCLAS2 = 'BKG'`
  extension and whose `BACKFILE` names the file itself. When such a file is read as a
  background, the reader returns the stored background. This also works when the file was
  renamed, and when the file is given to `Observation.background`. XSPEC compares the
  names instead, and reads the spectrum when the file is a renamed copy.

## Responses

`jaxspec` reads the following files with a warning:

| What OGIP has | The file | `jaxspec` | XSPEC | Sherpa |
|---|---|---|---|---|
| Extensions named `MATRIX` (or `SPECRESP MATRIX`) and `EBOUNDS` | names them otherwise | reads the tables that hold `MATRIX` and `E_MIN` | reads them when `HDUCLAS2` says so, cannot read the response otherwise | finds the matrix by its `HDUCLAS`, `EBOUNDS` by its name only, and fails otherwise |
| `TLMIN` of `F_CHAN`, the first channel of the matrix (since `HDUVERS` 1.2.0) | has none, and its numbers are those of `EBOUNDS` | counts as `EBOUNDS` does | counts from 1, or from 0 when a group starts at channel 0 | counts from the `TLMIN` of `CHANNEL` in `EBOUNDS`, else from 1 with an error message |
| | is not the first channel of `EBOUNDS` | matches them by rank | the same | the same |
| A row of `EBOUNDS` per channel, in sequence | skips numbers | finds the channels of the matrix by number | never reads these numbers, and misplaces the matrix | the same |

`jaxspec` refuses the following files:

- A matrix that uses a channel number missing from `EBOUNDS`. `jaxspec` never shifts the
  channel numbers of such a matrix, even without `TLMIN`. In this case, XSPEC counts the
  channels from 1, which the responses of Fermi/GBM need, and Sherpa counts them from the
  `TLMIN` of `EBOUNDS`.
- A file without a `MATRIX` table or without an `EBOUNDS` table.
- A file with several matrices that is read without the `matrix` argument. This also
  applies to `load_response`. Sherpa reads the first matrix with an error message.
- An ARF given on top of a response that already includes the area. Sherpa applies this
  ARF, and therefore counts the area twice.

Other rules:

- A column with the same value in every row can be stored as a keyword instead, and OGIP
  asks the readers to look for this keyword first. `N_GRP`, `F_CHAN` and `N_CHAN` are
  read this way. A keyword has no `TLMIN`, so a channel number given by a keyword is read
  with the numbering of `EBOUNDS`. XSPEC does not read these keywords, and Sherpa refuses
  the file.
- The energies are in keV and the areas are in $\text{cm}^2$, which are the units
  recommended by OGIP. A column whose `TUNIT` gives another unit (eV, $\text{m}^2$) is
  converted. A column without unit is assumed to be in the OGIP unit. A column with an
  incompatible unit is refused, and the error names this column. XSPEC and Sherpa do not
  read the units: they take energies in eV as keV, and areas in $\text{m}^2$ as
  $\text{cm}^2$.
- Only the first `N_GRP` groups of a row are read. The padding of fixed-width columns is
  therefore ignored, and nothing is read from a row with `N_GRP = 0`. Scalar columns and
  variable-length columns are read in the same way. The elements equal to zero are
  dropped. The matrix is kept as it is read, and is never renormalised.
- A file can contain several `MATRIX` extensions, each with its own energy bins. For
  instance, the extra-large response of XRISM/Resolve contains a matrix for the core and
  a matrix for the electron-loss continuum. All these matrices use the channels of the
  same detector, which are read from the first `EBOUNDS`.
  `OGIP_RMF.from_file(..., matrix=n)` reads the matrix of rank `n`, and `load_responses`
  returns one response per matrix. XSPEC sums all the matrices unless you ask for a
  single one (*sources*).
- A complete response (RSP) includes the area. Such a file has `HDUCLAS3 = 'FULL'`, or a
  `MATRIX` column in units of area, which is converted to $\text{cm}^2$. XSPEC still
  applies an ARF on top of it. A file without unit and without class is read as an RMF when
  an ARF is given, and as an RSP otherwise.
- The energy bounds of the channels are read in the order of the channels. This order
  does not always increase with energy, since gratings number their channels by
  wavelength.

## Effective areas

| What OGIP has | The file | `jaxspec` | XSPEC | Sherpa |
|---|---|---|---|---|
| An extension named `SPECRESP` | names it otherwise | reads the table that holds `SPECRESP`, with a warning | reads it when `HDUCLAS2 = 'SPECRESP'`, and fits without area otherwise | reads it when `HDUCLAS2 = 'SPECRESP'` and it is the first extension, refuses it otherwise |
| The energy bins of the matrix | has other bins | refuses it | reads it when it has as many bins, and fits without area otherwise | reads it bin by bin when it has as many, fails when it has fewer |
| One area, or one per row (type II) | holds several | refuses it | reads the one asked for (*sources*) | fails |

`load_response` compares the bins of the ARF with the bins of the RMF, with a relative
tolerance of $10^{-6}$. `load_responses` compares them with the bins of the first matrix.
The ARF is kept on these bins for the other matrices too, and the graph reprojects the flux
onto the bins of each matrix.

## Where a conforming file reads differently in XSPEC

Sherpa reads the files of this section like `jaxspec`, once its `ignore_bad` has removed
the channels whose quality is not 0. There is one exception: when a group starts with a
bad channel, Sherpa joins this group to the previous one, as XSPEC does.

- `jaxspec` leaves out every channel whose `QUALITY` is not 0, as the standard says.
  XSPEC removes the channels of quality 1, and keeps the other channels until you run
  `ignore bad`. For instance, the Hitomi/SXS spectrum of the curated files has channels
  of quality 2.
- A group keeps its good channels. When the first channel of a group is bad, XSPEC adds
  the rest of this group to the previous group.
- The file names given by `RESPFILE`, `ANCRFILE` and `BACKFILE` are relative to the
  directory of the spectrum. XSPEC reads them from the working directory (*sources*).
- Without `TLMIN`, a matrix whose channel numbers all exist in `EBOUNDS` is read with the
  numbering of `EBOUNDS`. XSPEC counts the channels from 1 when no group starts at
  channel 0. If `EBOUNDS` starts at 0, the matrix read by XSPEC is then shifted by one
  channel. The warning mentions this difference.
- The exposure stored in a keyword is read in double precision, while XSPEC reads it in
  single precision. With XSPEC, 12345.678901234 s becomes 12345.6787109375 s.

## What the files at hand say

We read all the curated files of `tests/data` and all the example files. The readers
report the following points:

- The grouped EPIC spectra of XMM-Newton have a `QUALITY = 0` keyword in addition to
  their `QUALITY` column.
- The EPIC background spectra have no `BACKFILE`, `RESPFILE` or `ANCRFILE` keyword. This
  is only reported when these spectra are read on their own, and not when they are read
  as backgrounds.
- The NICER spectrum has a `SYS_ERR` column.
- The LETG spectra of Chandra are stored in a type II file, which is refused.

The other files (Chandra, NuSTAR, XMM-Newton/RGS, XRISM, Hitomi and Lynx) are read
without any warning.

The tests are in `tests/test_ogip.py`. In these tests, an unexpected warning is an error.
The 0.4 tests of pull requests #285 and #296 were written for `ObsConfiguration` and
`Instrument.from_matrix`, which 0.5 no longer has. They are not part of the test suite.
