# Tests waiting for a feature

Not collected (`collect_ignore` in `tests/conftest.py`). Each file comes back, rewritten for
the graph of `jaxspec.graph`, when what it tests comes back.

| File | What it tests | Comes back with |
|---|---|---|
| `test_effects.py` | `Instrument`, `InstrumentEffect`, `ConstantGain`, `ConstantShift`, `Scale`, `Pileup` (Davis 2001, `golden/pileup.npz`) | the instrument models, as nodes of a path |
| `test_golden_forward_effects.py` | the cases C2 (gain and shift), C3 (a user grid and a shift), C5a (fixed background), C5b (latent background) and C6 (a link) of the parity with 0.4 | each of these features; C1 runs in `tests/test_golden_forward.py` |
| `test_parameters.py` | the 0.5 parameter table: canonical names and aliases, `set_priors`, `fix`, `link`, `share` | links between parameters; the rest is `set_parameters` now |
| `test_xspec*.py`, `*_xspec.py`, `xspec_utils.py` | live comparisons with XSPEC, on the 0.4 API | a working PyXSPEC environment |
| `ogip_0.4/` | the tests of the 0.4 readers (see its README) | nothing: what concerns the readers is in `tests/test_ogip.py` |

They are written against the 0.5 API (or 0.4 for the last two): read them for what they
check, not for how.
