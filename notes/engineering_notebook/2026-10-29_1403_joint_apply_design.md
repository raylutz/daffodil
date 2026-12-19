# joint_apply(): one function over several tables matched by key

Started 2026-10-29. Ray proposed it as a general form of `join()` with its translator, of
`join_with_residue()`, Q314, and of the comparison stages of find_variants in AuditEngine.
This entry is the design, before any code. Q315.

## The idea, in Ray's words, shortened

It takes a keyed list of tables, or names of tables in the open database, and a function. The
tables are associated, as by their keyfields. It goes over them and makes a list of output tables.

## Research

- `join()` on a Daf loops over this table's rows, finds each key in the other, and builds the row
  with `join_records()` and a translator Daf of column names. On a SqlDaf it is one SQL join, set-based.
- `join_with_residue()` is `join(how='inner')` plus two inverse `select_records_daf()` calls.
- AuditEngine `utilities/sdaf_variants.py`, steps 3 to 11, splits the ballots of the audit and the
  CVR into residue, variants and nonvariants for each side, in nine set operations. The decision per
  ballot is one rule: residue if one side lacks it, a variant if flagged on either side, in the
  modified CVR, or its votes differ, else a nonvariant. Step 5 exists only to make the two sides agree.
- Steps 13 and 14 do the same at the contest level, keyed by contest_key, with a combined row for
  each contest that disagrees. Step 12 is an `apply()` from one row to many. Step 15 is
  `groupby_aggregate()`. Steps 16 and 17 are selections.

## Prototype timings, scratch code

On three SQLite tables, 200,000 keys: the union of the keys, a left join of each table by key,
read in batches, a Python function per key, and the output keys written: 1.08 s. The same two
counts by set-based SQL: 0.17 s. So about 5 us a key in Python. At 1,600,000 keys, about 9 s.
find_variants on pilot d05 takes 31 s in all today.

## Design

    outputs_klist = Daf.joint_apply(tables_klist, func)

- tables: a KeyedList of name to Daf or SqlDaf. A str in place of a table is the SqlDaf of that
  name in the open file.
- The keys are the union of the keys of all the tables, by each table's keyfield. Order: the first
  table's order, then the keys new in each later table, in its order.
- func(key, rows_klist) is called once for each key. rows_klist maps each table's name to its row as
  a dict, or None where that table lacks the key.
- func returns a dict of output name to a row, a list of rows, or None. None means no output.
- The outputs are a KeyedList of name to table, in the order first written. Each takes its columns
  from its first row, as `apply()` does.
- Outputs are SqlDaf TEMP tables on the first SqlDaf's connection if any input is a SqlDaf,
  otherwise Daf objects. Tables in other files are read in place, as Q312 brings them in.
- `cols=` limits the columns read from each table.

## How the cases map onto it

- join_with_residue: both rows give joined, one row gives that side's residue.
- join with a translator: the function builds the joined row and names its columns itself. The
  translator can stay as a helper that gives the renaming.
- find_variants steps 3 to 11: one function over audit, cvr and modi gives six outputs.
- Steps 13 and 14: the same over the contest tables, with the combined row built in the function.

## Recommendation

- Add `joint_apply()` as the general form, on Daf and SqlDaf, with this one behavior.
- Keep `join()` and `join_with_residue()`. They are set-based in SQL, about 5 times faster per key.
- AuditEngine could replace steps 3 to 11 with one call, and decide by measuring on d05.

## Open

- Q315: build it as above?
- Several rows for one key in a table, as for one-to-many matching, are not covered.
  A SqlDaf keeps keys unique, so a row per key is the rule there.

## Revised, 2026-10-29: the function may be SQL

Ray: the function need not be Python. It can be a SQL function, as joins are done in SQL.

Prototype on the same three tables, 200,000 keys, whole rows written to six outputs:

| Form | Time |
| :--- | ---: |
| Python function per key, keys only written | 1.08 s |
| Six SQL conditions, each over the key-union view | 2.45 s |
| One CASE per key into a TEMP route table, then one INSERT per output | 0.79 s |
| One output, with a registered Python function inside the SQL condition | 0.62 s |

Six separate conditions recompute the union of keys and the joins six times. The route computed
once is the fast form.

Revised shape, for a SqlDaf:

- route: a SQL expression over the tables, named by their names in the KeyedList, giving the
  route of each key, as a CASE. It is computed once, for every key.
- outputs: for each output table, the route it takes, and its SELECT list. `audit.*` copies the
  audit row. `audit.*, cvr.precinct` makes a joined row. Column names given with AS are the
  translator, in SQL.
- A rule SQL cannot say, as normalized JSON votes, is a Python function registered on the
  connection and called inside the SQL, as `select_where()` does now.
- A Python callable per key stays as the general form, and as the form for a Daf.

## Ideas discussed with Ray, 2026-10-29, not decided

These are ideas being tossed around. Nothing here is decided or scheduled.

- The function is the caller's. joint_apply() does not prescribe SQL routes or SELECT lists. It
  resolves the inputs, puts them on one connection, calls the function, and cleans up. The SQL route
  form above is one function a caller might write.
- Inputs and outputs could both be parameters, named and specified by the caller, as
  `joint_apply(inputs, outputs, func)`. The function fills the outputs, so it knows their names.
  An output could be a name, or a spec with columns, keyfield and file.
- join_with_residue() is one instance of joint_apply() with a residue function, not a kind for kind
  replacement, as `sum()` is to `reduce()`. If joint_apply() exists, join_with_residue() could call it.
- A wider weakness of SqlDaf: a method that makes tables cannot let the caller name them through a
  return value. Most make up names, as daf_tmp_items_v3. Outputs passed as parameters would let the
  caller name them. Only copy(), join(), save() and the loaders take a name today.

## Built, 2026-11-19, Q348

AuditEngine asked for it, with Ray's form of required and optional tables, AuditEngine's Q1048 a.
Ray approved the build on 2026-11-19, Q348. Q349 and Q350 took the recommended forms, open to rename before release.

    outputs_klodaf, residues_klodaf = Daf.joint_apply(required_klodaf, func, optional_klodaf=None)

- Names end in `_klodaf`, as Ray asked: a KeyedList of Daf. The rows passed to the function are `rows_klod`.
- A key is combined only if every required table has it, in the first required table's order.
  An optional table adds its row, or None, and has no residue.
- func(key, rows_klod) returns a dict of output name to a row, a list of rows, or None.
  Every rows_klod shares one index of the names. Building a KeyedList per key from a dict cost 0.9 s
  on 200,000 keys.
- Outputs have the union of the names their rows use, in the order first seen, as from_lod() gives.
  A SqlDaf output adds a column first seen in a later batch.
- Residues: Daf uses select_records() of the combined keys, inverse. SqlDaf writes the combined keys
  to a TEMP table in one INSERT ... SELECT over the joined required tables, then each residue is
  select_records(keys_sdaf, inverse=True), in SQL, as find_variants makes its residues. Ray asked for that.
- A SqlDaf reads every table in one query: the required tables JOINed, the optional ones LEFT JOINed,
  by key, ORDER BY the first table's order, fetched 10,000 rows at a time.
  A table in another file, or a Daf, is copied to a TEMP table first, and the copy is dropped at the end.
- Any SqlDaf among the tables makes Daf.joint_apply() run as SqlDaf.joint_apply().

Timing, 2026-11-19, three tables of 200,000 rows, two required, one optional, 199,000 combined keys:
Daf 1.69 s, SqlDaf 2.86 s, so about 14 us a key on a SqlDaf. At 1,600,000 keys, about 23 s.
The SqlDaf time is about 1.2 s reading and writing SQL, 0.7 s collecting outputs, and the function itself.

Tests: test_daf_transform.py and test_sqldaf.py, the joint_apply tests.

## rows_daf, 2026-11-21, Q351

Ray: the function gets a Daf, not a KeyedList of dicts. A Daf is a KeyedList of rows whose values are
lists that share one index. One row for each table is a tiny Daf, so the cost does not matter, and a
name shared by two tables is the same issue in either form.

- rows_daf has a first column, `table`, its keyfield, then the columns of all the tables, in the order first seen.
- A column a table lacks is NULL in its row. So a comparison of a column only some tables have leaves NULL out.
- An optional table without the key has no row: `'notes' in rows_daf`.
- A table with a column named `table` raises ValueError.
- `_RowsDafMaker` in daf_join.py builds it, for Daf and SqlDaf alike.

Timing, the same three tables of 200,000 rows: Daf 2.34 s, SqlDaf 3.50 s. About 18 us a key, so about
28 s at 1,600,000 keys. A small Daf costs 2.1 us to build, against 0.37 us for the KeyedList.

Q349 is still open: residues and the empty required list. Q350, the SQL route form, waits too.

## One rows_daf per call, 2026-11-21, Q352 a

Ray agreed: one Daf per call, refilled with set_lol() for each key. The columns are fixed for the call,
and set_lol() rebuilds the key index from the rows given, so a key with fewer tables finds the right rows.
Per key: a new Daf 2.06 us, set_lol() 0.17 us, the KeyedList of dicts 0.37 us.
rows_daf is valid only during the call. To keep it, the function keeps rows_daf.copy('editable').
Timing on the same three tables of 200,000 rows: Daf 1.94 s, SqlDaf 2.91 s. About 15 us a key on a SqlDaf.

## rows_klokla, 2026-11-21, Q353 a

Ray: a KeyedList of KeyedLists, so tables with very different columns, or one name used for different
things, stay apart, and nothing is laid out again. Each table's KeyedList shares its parent Daf's name
index and is made once for each call. For each key it is pointed at the table's next row with
set_values(), a reference, with no copy. The outer KeyedList is made once too. This replaces rows_daf.

- Per key, three tables: refill by set_values() 0.68 us, a refilled rows_daf 1.85 us, new KeyedLists 1.84 us.
- On a Daf input, a row is the table's own row list, so a write by the function reaches the table.
  On a SqlDaf input, it reaches only the copy read.
- No column name is reserved. A shared column is compared by reading it from each row.
- Timing, three tables of 200,000 rows: Daf 1.41 s, SqlDaf 2.59 s. About 13 us a key, about 21 s at 1,600,000.
- `_RowsKlokla` in daf_join.py builds it, for Daf and SqlDaf alike.

## One table list and a required list, 2026-12-02, Q355 a

Ray agreed: the call matches rows_klokla.

    outputs_klodaf, residues_klodaf = Daf.joint_apply(tables_klodaf, func, required=None)

- One KeyedList of tables, in the order the function gets their rows. rows_klokla has the same names.
- required=None makes every table required. A list makes those required and the others optional.
  The keys come in the order of the first name in the list.
- required=[] is the general form: every key of every table, in the order of the first table it is in,
  with no residues. On a SqlDaf the keys are a UNION ALL of each table's keys, grouped, ordered by
  table index times 10**12 plus the row's order, then every table is left joined to them.
- A name in required that is not a table raises ValueError.
- Q349 is superseded by Q355. Q354, unmatched rows of an optional table, is still open.

## A residue for each optional table, 2026-12-19, Q354 a

Ray: an optional table's rows that match no combined key go to its own residue, so each table has one.
The signature is unchanged, since residues_klodaf is already keyed by table name. What a residue means
is the caller's choice. A caller who wants the function to decide for every row gives required=[].

- The residues list the required tables in the order of required, then the optional tables in the order
  of tables_klodaf. `_residue_names()` in daf_join.py gives the list to both forms.
- A Daf selects the optional table's rows by the combined key list, as for the required ones. A SqlDaf
  selects them by the TEMP table of combined keys it already builds. One more selection per optional table.
- required=[] still has no residues, since every row reaches the function.
- AuditEngine's full_bif call makes every table required, so its result is unchanged.

## The SQL route form, measured per key, 2026-12-19, Q350

Ray: the earlier comparison set a whole run against a per-key figure, on different work. Measure both
forms on the same task and the same tables, per key, on a large table.

Script: notes/scripts/bench_joint_apply_route.py. The task, as find_variants decides a ballot: audit and
cvr required, flags optional. A key is a variant if its votes differ or flags has it, else a nonvariant.
Each output row is the joined row. Each table's residue is counted. Both forms give the same counts.

| Keys in audit | Python function per key | SQL CASE route |
| ------------: | ----------------------: | -------------: |
|       195,979 |      2.20 s, 11.2 us a key |  0.68 s, 3.5 us a key |
|     1,568,281 |     21.39 s, 13.6 us a key | 10.09 s, 6.4 us a key |

- The Python form stays near 13 us a key at any size.
- The SQL form grows per key with size, likely as its route table and indexes outgrow the cache.
  At 1.6 million keys it is about twice as fast, and saves about 11 s.
- The SQL form needs the rule written in SQL. A rule SQL cannot say, as normalized JSON votes,
  needs a Python function registered on the connection, which slows it.
- Its interface, a route expression and a SELECT list per output, is not designed. Q371.
