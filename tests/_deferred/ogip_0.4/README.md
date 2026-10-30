# Tests of the 0.4 readers (PR #285 and #296)

Written against `ObsConfiguration`, `Observation.from_matrix` and `Instrument.from_matrix`,
removed in 0.5, so they are not collected. What concerns the readers themselves is ported
in `tests/test_ogip.py`: `F_CHAN` as channel numbers of `EBOUNDS`, fixed-width padding,
units of energies and areas, RSP against ARF, several `MATRIX` extensions, `STAT_ERR` and
`POISSERR`, the exposure, and the files named in a PHA header.

The rest checks validations the 0.5 nodes do not perform: fractional, masked or
overflowing counts (0.5 rounds counts), groups split where the background ratio changes
(0.5 applies the ratio per channel, before grouping), `Instrument.attrs` provenance.
