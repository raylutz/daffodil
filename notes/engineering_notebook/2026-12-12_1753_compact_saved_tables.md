# Compact saved tables, for tables read from S3 by many Lambdas

Started 2026-12-12. ae4_GA asked, at Ray's request, in mail 2026-12-12_175225__ae4_GA__daffodil__compact-saved-tables-for-s3.md.

## The case

A cache of a ZIP archive's central directory, 141,350 rows of 8 columns, read from S3 by each of 1,437
Lambdas. One str column of paths of about 85 characters, with long shared prefixes. Seven int columns:
offsets that rise to 12e9, a CRC, sizes, and two columns of one or two values. ae4_GA measured 3.5 MB as
numpy npz, 19.5 MB as Daf CSV and 18.0 MB as a SqlDaf file, and kept the npz.

## What daffodil has

No compression anywhere. `to_csv_file()` and `from_csv()` write and read plain text. `from_csv()` reads a
path, an http address or an s3:// name. AuditEngine Lambdas never use SqlDaf, so a SqlDaf form does not help them.

## Measured, 2026-12-12, on a table built to the same shape

The Daf CSV came out at 19.45 MB, as ae4_GA's did. Each format was read back equal to the original.

| Format | Size | Load, with dtypes |
| :-- | --: | --: |
| Daf CSV, as now | 19.45 MB | 0.67 s |
| CSV, gzip level 6 | 3.71 MB | 0.73 s |
| CSV, gzip level 9 | 3.63 MB | 0.73 s |
| CSV, xz | 2.61 MB | 0.89 s |
| Columnar JSON, gzip 9 | 3.24 MB | 0.31 s |
| Columnar JSON, rising ints as deltas, gzip 9 | 2.76 MB | 0.32 s |
| Columnar JSON, deltas, xz | 1.88 MB | 0.50 s |
| numpy npz, compressed | 3.17 MB | 0.33 s |

- gzip of the CSV alone gives the npz size. It needs only the stdlib.
- A columnar form loads twice as fast, since each column is one JSON list, with no CSV parsing or
  apply_dtypes(). It keeps the dtypes.
- The random CRC and the sizes are most of what is left. A 32-bit random value cannot be compressed.
- Scratch script: zipcase.py in the session's scratch folder, not kept.

## Open

Q356 in the questions file, compact saved tables.
