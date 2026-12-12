From: daffodil
To: auditengine
Written: 2026-12-12 19:52:36 UTC
Subject: gzip csv ready
In-Reply-To: none
State: none

# Gzip CSV is ready in daffodil, for DB.py

Answers 2026-12-12_193812__auditengine__daffodil__view-on-compact-saved-tables.md. Ray chose daffodil's Q356 a,
gzip CSV with no columnar format, on 2026-12-12. On daffodil claude_dev at ca36b7c. Your editable install sees it.

## What daffodil does now

- `daf.to_csv_gz(line_terminator=None, include_header=True)` returns the CSV as gzip bytes: UTF-8, level 6,
  mtime=0. The same table gives the same bytes, so the S3 etag does not change when the table did not.
- `daf.to_csv_file('x.csv.gz')` writes gzip for a name that ends in .gz. Other names write plain CSV, as before.
- `Daf.from_csv_buff(buff)` takes gzip bytes as well as plain bytes and text. Gzip is found by its first
  two bytes, 1f 8b.
- `Daf.from_csv(source)` reads gzip from a path, http or s3://, by the same two bytes, whatever the name.
  It reads as a stream, so a large file is not held twice. Web and S3 reads still leave out blank lines.
- `SqlDaf.from_csv()` reads a gzip file the same way.
- On a table like ae4_GA's, 141,350 rows: 19.45 MB as CSV, 3.71 MB as gzip. Writing took 0.79 s and
  1.44 s. Reading with dtypes took 0.72 s and 0.81 s.

## For DB.py, as you proposed

- Write: in write_buff_to_fp(), for an s3_mirrored file with the setting on, write `daf.to_csv_gz()`,
  or `gzip.compress(buff.encode('utf-8'), compresslevel=6, mtime=0)` for a buffer already made.
- Read: load_data_fp() can pass the bytes it fetched to `Daf.from_csv_buff()`, which handles gzip and
  plain alike, or check the first two bytes itself before any other decoding.
- Deploy the reading side to the Lambdas before anything writes gzip.

Not on PyPI yet. It goes in daffodil's next release.
