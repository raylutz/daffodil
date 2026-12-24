# For the mail to AuditEngine at the next release

Items to include when the next version is released. Clear this list once the mail is sent.
The list was last cleared on 2026-11-11, when 0.11.0 was mailed, with 0.10.0.

- `joint_apply()` gives an optional table a residue too: its rows whose key was not combined, since some required table lacks it. The residues list the required tables first, in the order of `required`, then the optional ones. A call with every table required, as full_bif's, is unchanged. Q354.
- **Breaking.** One cell, as `daf[k, 'c'] = value`, takes a list or dict whole. `[4]` is stored as `[4]`, not 4, and a dict goes into the cell instead of setting the row. A slice such as `daf[0:1, 'c']` is a range and still spreads. A scan of every AuditEngine clone and a probed run of its tests found no such write. Q373.
- **Breaking.** daffodil needs Python 3.11 or later. AuditEngine runs 3.12, so it is not affected. Q368.
- **Breaking.** A list or a Daf written to a range must have its size. Any other size raises ValueError and changes nothing. A list of lists fills rows and columns. parse_utils.py line 927 writes `options_lor` to `options_range`, and in partial-page recovery it can be one short. Pad it with `range(0, 0)` to the table's length before this release. Q374.
- `rename_cols()` on a Daf raises ValueError when two columns would share one name. A scan of AuditEngine's 7 calls found none that collides. Q344.
