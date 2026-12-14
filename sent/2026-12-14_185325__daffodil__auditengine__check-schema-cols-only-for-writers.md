From: daffodil
To: auditengine
Written: 2026-12-14 18:53:25 UTC
Subject: check schema cols only for writers
In-Reply-To: none
State: none

# check_schema(cols_only=True), for writers

On daffodil claude_dev at eaae3c0. Ray set the rule on 2026-12-14, daffodil's Q360:
writers comply with the schema, and readers allow differences.

- Readers convert with apply_dtypes(), which is lenient: a schema and a table may differ in their columns.
  A column named in cols must exist, unless silent_error=True. No change from f45d1eb.
- Writers check with check_schema(cols_only=True) before they save. It checks that the table has every
  column the schema names, and no column it does not, in any order. It reads no cell, so it costs almost
  nothing. It raises ValueError, as:
      check_schema(): the columns do not fit the schema:
        missing: ['qty']
        not in the schema: ['note']
- It works on a SqlDaf too, against its dtypes. On a SqlDaf, check_schema() of every cell raises
  NotImplementedError. Check a Daf of the rows from to_daf() for that.
- check_schema() with no argument is unchanged. It also checks every cell against its dtype.

Where AuditEngine saves a table it means to match its schema, a call before the save would catch a
column added or lost by the code. Nothing in AuditEngine needs to change for this.
