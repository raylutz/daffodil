# Chunked CSV read by a chunk manifest

Started 2026-12-15 16:05 UTC. Q363. Asked by ae4_GA, by Ray's design in its Q82.

## The request

ae4_GA mail 2026-12-15_155835 and the handover 2026-12-15_161612.
AuditEngine reads large CSVs by chunk in Lambdas: BIF tables, smry_lines, and a ZIP directory.
Fulton's smry_lines is 1.4 GB in 4,613 chunks.
Today utilities/chunktable.py builds byte ranges by loading a hunk whole, and reads with smart_open.
The AuditEngine design note: engineering_notebook/2026-12-15_csv_chunk_sidecar_design.md in audit-engine.
ae4_GA's prototype: utilities/csv_chunks.py at claude_ga 65b28cbc5.

## Settled by Ray, 2026-12-15

- The name is chunk manifest, AuditEngine's existing term. Not "sidecar".
- A Daf with no keyfield. Row i is chunk i, taken by position. No lookup is built.
- The manifest never holds the header. It is read from the CSV, so a manifest cannot drift from the file.
  The header is the bytes before chunk 0, so row 0's start gives its length. Ray approved this form.
  A header row in the manifest, first or last, was weighed and not taken: it breaks "row i is chunk i",
  or the sum of rows, or both.
- Each row keeps its source file's etag. Row 0 keeps chunks_etag, a hash of all in order.
  The same chunks_etag in a fresh listing skips the combine. Otherwise the whole file is written again.
- The combine streams from S3 to S3 as a multipart upload. That stays in AuditEngine: daffodil takes
  any writable file object as dest, and bytes as sources so the caller can prefetch.

## Built in daffodil

In daf_convert.py: to_csv_chunks(), index_csv_file(), from_csv_chunk(), concat_csv_files(), chunks_etag_of(),
and chunk_rows and chunk_key on to_csv_file(). The manifest file is <csv path>.chunk_manifest.csv.
Columns: start, length, rows, then first_key and last_key with a key, then src_etag and chunks_etag with etags.

## Gzip

A byte range of an ordinary gzip stream cannot be decoded alone.
Written as one member for the header and one per chunk, each range is a whole gzip stream,
and the file still reads whole as one CSV, since gzip allows joined members.
Prototype on 141,350 rows: 0.76 MB chunked gzip against 2.81 MB plain.
index_csv_file() refuses a gzip file for this reason.

## Measured, 2026-12-15, prototype on 141,350 rows with quoted line breaks

- Write with offsets every 1,000 rows: 142 chunks, 0.09 s.
- Read chunk 141: 0.4 ms.
- index of the existing file, one streaming pass counting records: same manifest, 0.03 s.

## Notes

- A quoted CRLF in a value reads back as LF, as from_csv_buff() does for a whole file.
- The index counts quotes per line, so a record with a quoted line break joins its lines. Escaped quotes come in pairs.

## Open

- The AuditEngine integration, written by daffodil and sent to ae4_GA as patches: the parse pass combine,
  smry_lines' manifest in chunk order, the staleness check in pipeline_status, the ZIP directory cache,
  and later the BIF tables.

## ZIP directory by chunk, measured 2026-12-15

AuditEngine's cache today is <archive>.dir.npz in the job's cache, subdir archive_dirs, from utilities/zip_utils.py
in ae4_GA. CachedDirZipFile takes its directory from the cache. zipinfos_of_arrays_t() builds ZipInfos for a
task's members only, but still loads every name to find them.

On a generated directory of 461,711 members, Fulton's size, chunks of 101:

| | fetch | time for one chunk |
| :-- | --: | --: |
| npz | 10.0 MB | 460 to 500 ms |
| CSV, manifest and one chunk | 86 KB and 9 KB | 2.2 ms manifest, about 1 ms chunk and ZipInfos |

The whole directory CSV is 42 MB, or 11 MB in chunked gzip. The first CSV call in a process took 130 ms, for imports.

Contiguity: a chunk's members need not be one run for correctness, since each ZipInfo has its own header_offset.
It matters for speed, for one ranged read. Each member's ZipInfo gives header_offset and _end_offset, so a chunk's
span in the archive and whether its members abut can be found from the directory rows when the manifest is made.

Q364, settled 2026-12-15: chunks set by a column, as the ZIP directory needs, since tasks differ in size.
Ray chose option a, with the parameter named chunk_idx, not chunk_col. A name does not end in _col.
`chunk_idx` names a column of integer chunk indexes, rows in order from 0. An index with no rows gets a
manifest row of length 0, so row i is still chunk i. Rows out of order raise ValueError. Indexes are read
with int(), so text from a CSV works.

## Idea, not decided: an object for a CSV with a chunk manifest

Ray, 2026-12-15, thinking out loud: a CSV known to have a chunk manifest could be asked about as a table,
with methods like a Daf's. Discussed only. No name, no build.

What it could answer without reading the CSV: the number of chunks, the number of rows, the byte size, each
chunk's key range, and whether it is current by chunks_etag. With one small read, the header: columns and
num_cols. Reading: one chunk as a Daf, chunks in turn, or the whole table. Map and reduce over chunks is what
the Lambdas already do. It would be read-only, a third kind of table beside Daf and SqlDaf, and should stay small.

## ChunkedDaf, a first step, 2026-12-15

Ray, 2026-12-15: call it a chunked daf, with the variable suffix cdaf. `bif_cdaf[i]` gives chunk i as a Daf.
`len()` gives the number of chunks. `columns()` and `num_cols()` describe each chunk. The manifest is hidden.

Built in src/daffodil/chunked_daf.py as the class ChunkedDaf. It holds the source, a path or a seekable file
object, and manifest_daf. The header bytes are read once and kept, so a chunk is then one read.
num_rows() sums the manifest's rows. Iteration reads chunk by chunk. to_daf() reads all. is_current() compares
chunks_etag with a listing's etags. from_daf() and from_csv_files() write one and open it.
Read-only by design. No selection by value and no edits.

Ray, 2026-12-15: len(cdaf) is confusing. num_chunks() counts the chunks. ChunkedDaf has no len(), since it
could mean chunks or records. num_rows() counts the records.

Not settled: the class name, shape(), a total-chunks parameter to pad trailing empty indexes, and S3 by path.
Tests are in tests/test_daf_construction.py with the other chunk tests. A file of their own would need Ray's word.

## Idea, discussed 2026-12-16: chunks whose members are scattered in the archive

Ray: for template delegation there is one chunk per Lambda, and its ballots are scattered through the archive.
Each chunk then needs a list of offsets into the zip, not one range.

Discussed only. The design already covers it, without a new kind of descriptor:
- The manifest indexes the directory CSV, not the zip. Each directory row holds its member's own header_offset.
- Write the directory CSV in the template chunk order, with chunk_idx. Each chunk is then one range of the CSV,
  and its rows are the list of offsets, wherever the members lie in the zip.
- One directory CSV serves one chunking. Archive-order chunks and template chunks are two ChunkedDafs of the same
  zip's directory, each in its own order. At Fulton's size a directory is 42 MB, 11 MB gzipped.
- A member needed by two chunks appears in both.
- Scattered members cost one ranged read each, unless members next to each other are read as one run.
  Not measured.
- A delegator needs only the manifest: num_chunks() to launch, and rows to skip empty chunks.

## The ranges column, settled 2026-12-16, Q365, Q366 and Q367

- One location column, `ranges`, in place of start and length: a list of (start, stop) byte tuples,
  stop one past the end. A written chunk has one range. An empty chunk has none. A scattered chunk,
  as a template's ballots, has one per run of neighbouring records. Each range is one read.
- Plain tuples, not Python ranges: each entry becomes its own read, not a loop. Written to a CSV as PYON,
  they read back as tuples. A Python range would read back as text.
- Ray first ruled out the word range in the name, then chose `ranges`, since select_irows() takes the
  tuples as ranges.
- The header is read as the CSV's first line, since a scattered chunk 0 need not begin after it. For a
  gzip CSV it is the first gzip member, decompressed alone to find its end.
- Q367: select_irows() takes a list of (start, stop) tuples as ranges. Any other list raises TypeError.
  Before, such a list returned every row with no error. In brackets a tuple is still a range of keys.
- A scattered manifest is built by hand from a manifest of one record per chunk: take each record's
  range and merge neighbours. A helper for it is not built yet.
