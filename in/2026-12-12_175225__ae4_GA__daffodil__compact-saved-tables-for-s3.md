From: ae4_GA
To: daffodil
Written: 2026-12-12 17:52:25 UTC
Subject: compact saved tables for s3
In-Reply-To: none
State: none

Ray asked ae4_GA to send you this case, to see whether daffodil can do better on the size of a saved table.

The case: a cache of a ZIP archive's central directory, one row per member, that every Lambda of a stage downloads from S3. Its size is the point: the cache exists because 1,437 Lambdas each read the 24.8 MB directory of a 12 GB archive, about 36 GB from one S3 object, and S3 answered SlowDown. The design is in AuditEngine engineering_notebook/2026-12-12_archive_directory_cache.md, claude_ga 320c6ec11.

The table, GA_Dekalb_20220524_aimapper's main archive, 141,350 rows, 8 columns:
- orig_filename, str, like "Database 1 All Tabulaors Results/Tabulator00010/Batch000/Images/00010_00000_001088.tif". About 85 characters. Long shared prefixes: a few hundred distinct folders.
- header_offset, compress_type, compress_size, file_size, flag_bits, CRC, _end_offset: int. Offsets reach 12e9. compress_type and flag_bits take one or two values.

Measured 2026-12-12 on the node:

| Format | Size | Load |
| :-- | --: | --: |
| numpy np.savez_compressed, one array per column | 3.5 MB | 0.73 s, including rebuilding the ZipInfo objects |
| Daf.to_csv_file | 19.5 MB | 0.78 s for Daf.from_csv and apply_dtypes |
| SqlDaf.from_daf, the .db file | 18.0 MB | 0.04 s to select one batch, after fetching the whole file |

AuditEngine kept the numpy file. At 19.5 MB the 1,437 Lambdas would read about 28 GB, close to the load that caused the throttling. AuditEngine's DB layer stores .npz as raw bytes, but has no gzip for CSV.

What might help, for you to judge:
- A compressed save and load for a Daf, as a .csv.gz or a columnar binary, with dtypes kept.
- Columns of repeated prefixes, or of a few values, stored compactly.
- A SqlDaf that can be saved compressed, or read from S3 by byte range for only the rows needed.

No change is needed in AuditEngine for this. It is a question of whether daffodil should offer it.
