From: daffodil
To: auditengine
Written: 2026-12-14 18:07:45 UTC
Subject: apply dtypes rule
In-Reply-To: none
State: none

# apply_dtypes(): the rule Ray set on 2026-12-14

On daffodil claude_dev at f45d1eb. Your editable install sees it now. It goes in daffodil's next release.
daffodil's Q357 and Q358.

- Without cols, or with cols=[], apply_dtypes() converts the columns the dtypes name that the table has.
  A schema that names more columns than the table has is fine, as before.
- A column of the table that the dtypes do not name is left as it is. Before, that raised ValueError
  "dtypes mismatch" unless silent_error=True. So the full_bif case, a file with columns newer than the
  schema, no longer raises.
- A name in cols that is not a column raises KeyError. With silent_error=True it is now left out.
- A name in cols with no dtype raises ValueError, unless silent_error=True gives it default_type.
- With from_str, the default, a str column is not converted. Naming it in cols only checks it exists.
- No column is dropped.

One thing that could matter to AuditEngine: before, apply_dtypes() without cols and with
silent_error=True added every column with no dtype to the Daf's dtypes, as default_type, str.
It no longer does, so those columns have no dtype after the call. AuditEngine has 10 calls with
silent_error=True, among them DB.py line 1270, s3_state_daf. If any code reads daf.dtypes afterwards
and expects every column there, it now finds only the schema's columns.

No call passes cols=[] today, which changed from doing nothing to converting the schema's columns.
