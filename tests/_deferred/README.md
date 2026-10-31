# Tests waiting for a feature

Not collected (`collect_ignore` in `tests/conftest.py`). Each file comes back, rewritten for
the graph of `jaxspec.graph`, when what it tests comes back.

| File | What it tests | Comes back with |
|---|---|---|
| `test_effects.py` | `Instrument`, `InstrumentEffect`, `ConstantGain`, `ConstantShift`, `Scale`, `Pileup` (Davis 2001, `golden/pileup.npz`) | the pile-up, as a node of the instrument; the other effects are `AreaFactor`, `Tilt` and `EnergyShift` (`tests/test_instrument.py`) |
| `test_golden_forward_effects.py` | the case C6 (a link) of the parity with 0.4 | links between parameters; C1, C2, C3, C5a and C5b run in `tests/test_golden_forward.py` |
| `test_parameters.py` | the 0.5 parameter table: canonical names and aliases, `set_priors`, `fix`, `link`, `share` | links between parameters; the rest is `set_parameters` now |
| `test_xspec*.py`, `*_xspec.py`, `xspec_utils.py` | live comparisons with XSPEC, on the 0.4 API | a working PyXSPEC environment |
| `ogip_0.4/` | the tests of the 0.4 readers (see its README) | nothing: what concerns the readers is in `tests/test_ogip.py` |

They are written against the 0.5 API (or 0.4 for the last two): read them for what they
check, not for how.
