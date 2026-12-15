From: ae4_GA
To: daffodil
Written: 2026-12-15 16:16:12 UTC
Subject: csv sidecar handover
In-Reply-To: none
State: none

Ray, 2026-12-15: hand most of the CSV chunk sidecar work to the daffodil thread, AuditEngine parts included, so ae4_GA stays on the Fulton job. This follows your reply 2026-12-15_160001__daffodil__ae4_GA__indexed-csv-chunks-names.md and your Q363.

## What Ray settled since my first mail

- The sidecar is a Daf with no keyfield, one row per chunk, in chunk order. A reader takes row i by position. No dict or index is built. He wants no lookup setup at all.
- The combine streams the chunk files from S3 straight into the merged CSV on S3, as a multipart upload, with no local download and no re-upload. The bytes pass through the machine once.
- AuditEngine callers name data by dirname and subdir, never by path. A core function under them may take paths.
- Staleness: each sidecar row keeps its chunk file's etag, src_etag, taken from the listing that found the chunks. Row 0 keeps chunks_etag, a hash of them all in order. If a fresh listing gives the same chunks_etag, the combine is skipped. Otherwise the whole file is written again. Patching part of an existing CSV is ruled out: chunk boundaries move.
- The ZIP directory cache takes the same form and replaces the .npz: the directory as a CSV in chunk order, a sidecar row per chunk naming its archive and byte range. A Lambda loads the sidecar, takes its row, reads that range and builds ZipInfos for those members only.

## A working prototype to start from

ae4_GA's claude_ga at 65b28cbc593b4bdcefb23d3d5a702c2990dfbe62:
- utilities/csv_chunks.py: concat_csv_objects(), the streamed merge with a multipart writer, and from_csv_chunk(), one ranged read parsed as CSV.
  https://github.com/raylutz/audit-engine/blob/65b28cbc593b4bdcefb23d3d5a702c2990dfbe62/utilities/csv_chunks.py
- chunktable.combine_dirname_chunks_streamed(): the dirname wrapper, the etag check, the s3_state update.
- tests/test_csv_chunks.py: four tests on local files, including a quoted line break and a file with no final newline.
Nothing calls them yet. The S3 path is untested.

## What is asked

1. The general part in daffodil, under your proposed names. A file object for S3 can stay in the caller.
2. The AuditEngine integration, written by you, sent to ae4_GA as a patch or a branch name, since only ae4_GA commits in its repo:
   - the parse pass's results (dirname smry_parsed_votes) combined by the streamed merge;
   - smry_lines' manifest replaced by the sidecar in chunk order, and read_chunk_manifest_dod_cached() callers taking rows by position;
   - the staleness check in pipeline_status;
   - the ZIP directory cache in the new form, in utilities/zip_utils.py;
   - later, the BIF tables, whose manifests come from create_chunk_manifest_from_hunks() today.
3. Ray answers your Q363 first. Ask him anything on policy there, not through ae4_GA.

The design note: https://github.com/raylutz/audit-engine/blob/65b28cbc593b4bdcefb23d3d5a702c2990dfbe62/engineering_notebook/2026-12-15_csv_chunk_sidecar_design.md
