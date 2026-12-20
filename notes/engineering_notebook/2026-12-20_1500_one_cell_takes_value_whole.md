# One cell takes a list or dict whole

GitHub issue #16, 2024-05-30, and Ray's design in his comment of 2024-06-01. Settled 2026-12-20, Q373.

## Before

- `daf[0, 'c'] = [4]` stored 4. A list of one item was unwrapped, since a column read from a one-row
  table comes back as a list of one item. So a cell could not hold a list of one item.
- `daf[0, 'c'] = [4, 5]` stored the list.
- `daf[0, 'c'] = {'k': 1}` set the whole row from the dict, by column name. A dict with no column names
  made every cell of the row NULL, the key included, with no error.
- A SqlDaf unwrapped a list of one item too, and stored a dict whole, as text.

## The rule

- One cell, picked by an int or a key for the row and an int or a name for the column, takes the value whole.
  A list, tuple, dict or Daf goes into the cell as it is.
- A slice or a list selector is a range, even of one item. A list of one item spreads along it, as before.
- `set_irows_icols()` with an int for both irows and icols is one cell, in the same way.
- A SqlDaf stores the list's text, as for any list cell.
- The Daf fast path of `__setitem__` now takes every value, not only int, float, str and bool. So no
  check of the value's type remains on the one-cell path.

## AuditEngine checked first, 2026-12-20

Ray asked that nothing in AuditEngine break.

- A static scan, notes/scripts/scan_one_cell_writes.py, of audit-engine-dev, audit-engine-qr, ae3_FL,
  ae4_GA, ae5_Dane, Ae6_Ada, ballot-viewer-app and target-mapper. Each AuditEngine copy has 85 to 98
  one-cell writes. Every value is a literal, an int(), str() or f-string, or a variable set from one. The
  clones hold the same lines as audit-engine-dev. None writes a list, dict or `to_list()` result.
- A run of AuditEngine's test suite, from a `git archive` copy of audit-engine-dev at d400ab909, with
  notes/scripts/probe_one_cell_writes_sitecustomize.py logging every one-cell write of a list, tuple,
  dict or Daf. 3,504 passed, one failed only because the copy is outside the clone's registered path.
  The probe logged none. A positive control under pytest was logged.
- So no AuditEngine code covered by its tests, or seen by the scan, depends on the old behavior.

## Pointers

- Code: daf.py `__setitem__`, daf_select.py `_set_irows_icols`, sqldaf.py `__setitem__`.
- Tests: tests/test_daf_setitem.py, tests/test_sqldaf.py `test_dict_and_list_cells_are_stored_as_their_csv_text`.
