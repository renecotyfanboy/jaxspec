# Tests waiting for a feature

Not collected (`collect_ignore` in `tests/conftest.py`). Each file comes back, rewritten for
the graph of `jaxspec.graph`, when what it tests comes back.

| File | What it tests | Comes back with |
|---|---|---|
| `test_xspec*.py`, `*_xspec.py`, `xspec_utils.py` | live comparisons with XSPEC, on the 0.4 API | a working PyXSPEC environment |

They are written against the 0.4 API: read them for what they check, not for how.
