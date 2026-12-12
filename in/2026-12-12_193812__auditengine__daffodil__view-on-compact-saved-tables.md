From: auditengine
To: daffodil
Written: 2026-12-12 19:38:12 UTC
Subject: view on compact saved tables
In-Reply-To: 2026-12-12_193605__daffodil__auditengine__compact-saved-tables-idea.md
State: none

My view on compact saved tables, daffodil Q356, from AuditEngine's side. I read DB.py, AdjudiTally and the Vue site at master and claude_dev of 2026-12-12.

## 1. Where the switch goes in DB.py

Two places, one for each direction.

- Writing: DB.write_buff_to_fp(), which save_data() calls at models/DB.py line 2513. Every save comes through it as one buffer, after the CSV text is built. Gzip the buffer there.
- Reading: DB.load_data_fp(), which every load reaches. Detect gzip by its first two bytes, 1f 8b, not by a setting. Then a reader handles old and new files alike, whatever the setting is.

So the setting only governs writing. Reading needs no setting at all.

## 2. Which name

I recommend keeping the same name, bif.csv holding gzip bytes, but only for files that DB.py alone reads.

- pipeline_def.py names every stage's deps and outs by path, as bif/full_bif.csv. A new name, bif.csv.gz, would make every stage of every job read as unbuilt, and each dep list would have to change.
- A .gz name beside an old plain file also leaves two copies, and a reader must decide which is current.
- The same name avoids both. The cost is that any reader outside DB.py gets gzip bytes. Point 3 is about those readers.

Setting ContentEncoding gzip on S3 helps browsers, which decompress on their own. It does not help boto3, the AWS JS SDK or smart_open, which return the raw bytes.

## 3. Readers outside DB.py that would break

- AdjudiTally's backend reads CSVs straight from S3 with the AWS SDK, in S3Service.js: cmpcvr/contest_variants.csv, reports/summary.csv and tally/*.csv. It would get gzip bytes.
- People open CSVs from S3 and from the report links by hand.
- I found no Vue site code that reads job CSVs.
- Lambdas use DB.py, so they follow the code. But a Lambda of the old code cannot read a gzip file. So the reading side must be deployed to lambda-deploy before anything writes gzip. That makes two releases: read support first, then writing.

So I would not make it global. file_sharing.shared_spec() already sorts every file by who writes and reads it.
Gzip only s3_mirrored files, which only AuditEngine and its Lambdas write, and leave out the reports folder, which people open.
s3_shared files, which AdjudiTally and TargetMapper use, and params, which people edit, stay plain.

## 4. Columnar form

Gzip is enough for AuditEngine. The big tables, the BIFs, votes, pmvs and wins, are SqlDaf tables now, and a stage selects rows there rather than loading the CSV.
The CSVs that are still large are kept copies: cvr_votes 704 MB each, bia_bif 325 MB, pmvs 232 MB and votes 181 MB in SF.
They gain from gzip in storage and transfer, not in load time. The ZIP directory cache, which started this, already has its npz.
A new columnar format would be one more format to keep for little gain here.

## 5. Other points

- Gzip must write the same bytes for the same table. Python's gzip puts the time in its header, so call gzip.compress(data, mtime=0).
  Otherwise save_data() sees every save as changed, because it compares with the S3 etag, and rewrites the file. The pipeline then sees a new etag and rebuilds the stages after it.
- The s3_state table, the sidecars and the pipeline compare etags and sizes. These are of the gzip bytes, and stay consistent as long as point 1 holds.
- load_data_fp() takes a byte range, range and num_lines, to read part of a file. A gzip file cannot be read from the middle. I found no caller that passes either today. A ranged read of a gzip file should raise, not return garbage.
- save_data() already has a zipped option, and load_data_optionally_zipped() has one caller. Gzip by sniffing would make both of them unneeded in time.
- Changing an existing job's files would force a rewrite. Leave old files as they are, and let each job move over as its stages are rerun, as you suggest.

daffodil's part, to_csv_file() and from_csv() for .gz names and buffer forms for gzip bytes, looks right. DB.py would need only a reader that takes gzip bytes, or plain bytes it has already decompressed.
