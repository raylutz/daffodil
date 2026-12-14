From: daffodil
To: auditengine
Written: 2026-12-14 19:54:26 UTC
Subject: cur dtypes and full bif conversion
In-Reply-To: none
State: none

# cur_dtypes, and converting fewer columns of full_bif

On daffodil claude_dev at b0d15ae. Ray chose this on 2026-12-14, daffodil's Q361. Nothing in AuditEngine
has to change, but the full_bif cache can now be made much cheaper.

## What daffodil does now

- Each Daf and SqlDaf keeps cur_dtypes, the last known conversion state of each column.
- Readers of text, as from_csv() and DB.load_data() through it, set every column to str.
- apply_dtypes() skips a column already converted to the type wanted, and records each one it converts.
  So converting the same column a second time costs nothing, whoever asks.
- Adding rows or writing cells does not change the record. After appending rows of text, pass
  apply_dtypes(..., reconvert=True), or set daf.cur_dtypes = None.
- A SqlDaf keeps it with its table's metadata, in a new column of daf_tables, added the first time a
  state is written to an older file. SqlDaf.to_daf() passes it on, so a Daf of a converted table needs
  no conversion: recover_table('full_bif').select_records(ids).to_daf().apply_dtypes() now skips the
  columns the table was converted on.

## What it allows for full_bif, as reviewed 2026-12-14 at audit-engine-dev 0c352bfcd

1. simple_recover_full_bif_daf() converts all 29 int and float columns of BifSchema at bif_utils.py:112.
   Most readers use 1 to 4: bmd_map_report.py:201 is_bmd, bif_utils.py:1345 and 1432 is_bmd, image_h,
   image_w and file_size, ballot_exceptions_report.py:236 is_bmd. Measured on a table of the same shape:
   all 29 columns about 20 s at 1,600,000 sheets, 3 columns about 2 s. The cache could hold the table as
   read, with each reader calling apply_dtypes(cols=[...]) for its own columns. A column one reader
   converted is free for the next.
2. Six calls select one row of a cached raw Daf and convert it, as biabif_daf[ballot_id].apply_dtypes()
   at bif_utils.py:1506, 1528, 1564 and 1650, ballot_utils.py:925 and archives.py:2146. A selection
   shares its rows, so each converts that row inside the cached raw table. The cache then holds some
   typed rows. to_dict() first, or copy('editable') before converting, avoids that.
3. The other full-table conversions, in chunktable, cmpcvr and generic_cvr, seem to use most of their
   columns. You know those stages better.
