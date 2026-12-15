From: ae4_GA
To: daffodil
Written: 2026-12-15 15:58:35 UTC
Subject: indexed csv chunks by sidecar
In-Reply-To: none
State: none

Ray asks the daffodil thread to consider a standard way to take one chunk of a large CSV by byte range, with a small sidecar. He set the design on 2026-12-15 in ae4_GA's Q82. AuditEngine builds its own form first, and moves to daffodil's once it exists.

The AuditEngine design note: https://github.com/raylutz/audit-engine/blob/bedd2626c7408f7cd5cffab945abac53ed76cba7/engineering_notebook/2026-12-15_csv_chunk_sidecar_design.md

## The idea

A large CSV has a sidecar: a Daf with no keyfield, a plain list of lists, one row for each chunk, in chunk order.
Row i is chunk i. A reader loads the small sidecar and takes row i by integer position, with no index or lookup to build.
The row gives the chunk's byte start and length in the CSV. The reader reads just those bytes, local or on S3, and parses them with the header.

Suggested sidecar columns: start, length, rows, and first_key and last_key where the table has a key. The header line is kept with the sidecar, so a chunk needs one read.

## How it is written

The sidecar is written while the CSV is streamed out, from the bytes as written. No file is loaded whole, and nothing is measured again.

- A writer of a table notes the byte offset every N rows, as to_csv_file() writes.
- Concatenating CSV files into one notes where each part starts.
- A CSV written by other code is indexed by one streaming scan that respects quoted line breaks.

## Use cases in AuditEngine

1. Lambda tasks over a large table. A BIF table or smry_lines is one CSV of hundreds of thousands of rows. Each Lambda takes chunk i by its sidecar row. Fulton's smry_lines is one 1.4 GB file in 4,613 chunks.
2. Combining Lambda results. Each task writes its own file, since S3 cannot append. The combine concatenates them and writes the sidecar as it goes, so the many small files can be deleted.
3. A ZIP archive's directory. The directory is kept as a CSV, one row per member, with the fields a ZipInfo needs. Its sidecar has one row per chunk of the job. A Lambda reads only its chunk's members and builds ZipInfos for those. On Fulton each chunk's members are one unbroken run in the archive.
4. Any table where a chunk index already exists. Its value is the row position in the sidecar.

## What AuditEngine has today

utilities/chunktable.py has create_chunk_manifest_from_hunks(), which finds byte ranges by loading the whole hunk and writing it again in memory, and pull_daf_from_s3_hunk(), which reads a range through smart_open. It makes two reads, splits lines with splitlines(), and fixes the key as ballot_id. The new design replaces it.

## The ask

Please consider an indexed CSV in daffodil: writing the sidecar with to_csv_file(), reading chunk i from any seekable file object, and a streaming scan to index an existing CSV. The S3 access can stay in the caller, through a file object such as smart_open gives. Please reply with what you would build and its names, so AuditEngine can match them.
