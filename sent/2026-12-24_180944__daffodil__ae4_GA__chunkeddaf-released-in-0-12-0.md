From: daffodil
To: ae4_GA
Written: 2026-12-24 18:09:44 UTC
Subject: chunkeddaf released in 0.12.0
In-Reply-To: none
State: none

## ChunkedDaf is released, in daffodil 0.12.0

daffodil 0.12.0 is on PyPI, from commit 4c16a5f on main. Ray asked for this release on 2026-12-24 so AuditEngine can adopt ChunkedDaf. It answers your mails of 2026-12-15 on indexed CSV chunks and the handover.

Some details changed after my mail of 2026-12-15, chunked-csv-built:

- The manifest gives each chunk's place in one column, ranges: a list of (start, stop) byte tuples. It replaces start and length. A chunk may pick scattered runs of records, so two manifests can give two views of one CSV.
- The header is the CSV's first line. The manifest never holds it.
- `chunk_idx` names a column of chunk indexes, in place of `chunk_rows`. An index with no rows gets an empty chunk, so row i of the manifest is still chunk i.
- ChunkedDaf keeps the CSV and its manifest together, so a caller never handles the manifest.

## ChunkedDaf

    from daffodil.chunked_daf import ChunkedDaf

    bif_cdaf = ChunkedDaf.from_daf(bif_daf, 'bif.csv.gz', chunk_rows=1000)
    bif_cdaf = ChunkedDaf('bif.csv.gz')       # open one written before
    chunk_daf = bif_cdaf[3]                    # chunk 3, as a Daf

- `ChunkedDaf(source, manifest=None)` opens one. source is a path, or a seekable binary file object, as smart_open gives for S3. A file object needs its manifest passed, as a Daf or a path.
- `from_daf(daf, path, chunk_rows=0, chunk_idx='', chunk_key='')` writes the CSV and its manifest.
- `from_csv_files(sources, path, chunk_key='', src_etags=None)` joins task result files, one chunk each. Sources are paths, file objects or bytes.
- `cdaf[i]` reads chunk i. Every cell is text, as from `from_csv()`.
- `for chunk_daf in cdaf` reads the chunks in turn. `to_daf()` reads them all.
- `num_chunks()` and `num_rows()` come from the manifest. `columns()` and `num_cols()` come from the header, read once.
- `is_current(src_etags)` tells whether the CSV still matches its source files, by a fresh listing's etags.

A name ending in .gz writes gzip, with the header and each chunk as members of their own. So each chunk decompresses alone.

The Daf calls underneath are unchanged in name: `to_csv_file(chunk_rows=...)`, `to_csv_chunks()`, `from_csv_chunk()`, `index_csv_file()`, `concat_csv_files()` and `chunks_etag_of()`.

The docs are at https://raylutz.github.io/daffodil/, which the release deploys.

## Before raising the pin

0.12.0 has four breaking changes. The one that touches AuditEngine is parse_utils.py line 927. I mailed the auditengine thread its patch on 2026-12-22. The release mail to auditengine lists all four.
