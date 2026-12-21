# A list written to a range must have its size

Follows the notebook entry on one cell, 2026-12-20_1500_one_cell_takes_value_whole.md. Settled 2026-12-21, Q374.

## Before

Run 2026-12-20 on a table of 3 rows, with the columns id, a, b and c.

    daf[0:3, 'a'] = [70, 80]               a is 70, 80, 7. The rest is left.
    daf[0:2, 'a'] = [70, 80, 90]           the 90 is dropped.
    daf[0:2, 1:3] = [70, 80, 90]           each row gets 70, 80.
    daf[0:2, 1:3] = [[70, 80], [90, 99]]   each inner list went into a cell of each row.
    daf[0:2] = ['x', 70]                   rows became 2 cells in a 4-column table.

- A list of lists did not fill rows and columns, against Ray's design of 2024-06-01 in issue #16.
- A short list for whole rows made rows shorter than the columns.
- A Daf was copied as a block from its top left, of any shape.
- A SqlDaf column write left the rows past a short list, and cut a long one. A whole-row list was padded with NULL.

## The rule

- A list or a Daf must have the size of the range, as in numpy. Any other size raises ValueError before any cell changes.
- Along one column, or along one row, a list has one item per cell. Its items are cell values, so a cell can hold a list.
- A whole row takes a list with one item per column. A tuple is spread too, as for several rows.
- Several rows take a list of lists, one per row, each as long as a row of the range.
  They also take one flat list as long as a row, which each row gets.
- A list is a list of lists when every item is a list. The test is one pass over the rows.
- A Daf must have the shape of the range. A Daf into a range of one cell copies its one value.
  It was stored whole there before.
- An empty selection takes an empty list.
- A single value and a dict are not checked. One cell takes the value whole, as Q373 set.
- A SqlDaf raises for a column list of another length than its rows, and for a whole-row list of another length than its columns.

## AuditEngine checked, 2026-12-21

- notes/scripts/probe_range_writes_sitecustomize.py ran under AuditEngine's test suite, from a `git archive`
  copy of audit-engine-dev at 3aaadcbeb. 3,606 passed. One failed only because the copy is outside the clone's
  registered path. A test_edge case failed once and passed on the rerun, without the probe and with it.
- The probe saw 48 writes of a list to a range, all whole columns of the right length, at 9 call sites. It
  refused none. No test wrote a list to a SqlDaf range.
- notes/scripts/scan_range_writes.py over every AuditEngine clone, ballot-viewer-app and target-mapper.
  audit-engine-dev has 78 range writes. Every line in the other clones is also in audit-engine-dev. Each list
  value was read in context. All have the right length but one.
- parse_utils.py line 927, `contest_matches_daf[:, 'options_range'] = options_lor`. In partial-page recovery,
  `det_ranges_gaps()` gives one gap fewer than the contests when the last matched contest ends on its page's
  last line, and the step that appends the missing range is skipped. Today the last contest keeps its
  `range(0, 0)` placeholder, and lines 936 to 947 fill an empty range. Under the rule the write raises.
  The fix in AuditEngine pads the list with `range(0, 0)` to the table's length.
- The probe had a flaw found here. It dropped frames whose path held `/daffodil/`, which the copy's path
  under thread_work/daffodil does. So it showed pytest as the call site. The counts were right. The Q373 probe
  had the same filter, so its sites would have been wrong too. It logged none, so nothing was lost.

## Pointers

- Code: daf_select.py `_set_irows_icols` and `_check_range_size`, sqldaf.py `__setitem__`.
- Tests: tests/test_daf_coverage_a.py, the size tests after `test_setitem_block_from_daf`.
  tests/test_sqldaf.py `test_setitem_list_of_another_size_raises_and_changes_nothing_as_in_a_daf`.
