# Tables larger than memory

A [SqlDaf][daffodil.sqldaf.SqlDaf] stores a table in a SQLite database file, so its rows stay
out of Python memory. It supports tables larger than the memory available, and many
operations run directly in SQLite. It has many of the Daf methods, under the same names. Some
of them behave differently, because the data is in a database. [Differences from
Daf](#differences-from-daf) lists them.

Prefer an ordinary Daf when the table, and any copies you make of it, fit comfortably in
memory. A Daf is faster. Use SqlDaf when memory becomes the limit.
[Performance](#performance) gives timings.

## SQLite version

SqlDaf needs SQLite 3.48 or later. It uses Python's own `sqlite3` module, and the SQLite in it
depends on how that Python was built. For example, the system Python 3.11 of Ubuntu 22.04 has
SQLite 3.37.2, and the Python 3.12 of Ubuntu 24.04 has 3.45. Check yours with
`python -c "import sqlite3; print(sqlite3.sqlite_version)"`.

An older SQLite raises RuntimeError when SqlDaf first opens a file. Then use a Python with a newer
one. Every Python that uv installs has SQLite 3.53, from 3.10 to 3.13, as in `uv python install 3.12`.

SQLite must not be loaded twice in one process with the same file open in both, or file locks
can be lost. So code that opens SqlDaf's files should use Python's own `sqlite3` too, not a
second build such as pysqlite3. `daffodil.lib.daf_sql` gives the module SqlDaf uses:

```python
from daffodil.lib.daf_sql import sqlite3
```

## Making and opening a table

Every SqlDaf opens the database file named by `SqlDaf.db_path`. Set it once, at the start.
Here it is a new file in a temporary folder, so the examples can run anywhere.

```pycon
>>> import os, tempfile
>>> from daffodil.daf import Daf
>>> from daffodil.sqldaf import SqlDaf
>>> SqlDaf.db_path = tempfile.mkdtemp() + '/job.db'
```

Make a table as a Daf is made: give its name, its columns and its rows. The name must not be
in use in the file yet, or the constructor raises ValueError.

```pycon
>>> items_sdaf = SqlDaf('items', cols=['id', 'grp', 'qty'], keyfield='id',
...                     lol=[['a1', 'x', 3], ['a2', 'x', 12], ['a3', 'y', 7]])
>>> items_sdaf
<BLANKLINE>
| id | grp | qty |
| -: | --: | --: |
| a1 |   x |   3 |
| a2 |   x |  12 |
| a3 |   y |   7 |
<BLANKLINE>
%% sdaf rows=3; cols=3; keyfield='id'; name='items'
<BLANKLINE>
>>> len(items_sdaf)
3
```

A table in the file opens again by its name alone. Its keyfield and dtypes come back with it,
from a record that SqlDaf keeps in the same file. [`from_daf()`][daffodil.sqldaf.SqlDaf.from_daf] makes a table from a Daf.

```pycon
>>> SqlDaf('items').keyfield
'id'
```

## Three kinds of result

Methods give one of three kinds of result. Knowing which one you have tells you what a change
to it does.

| Result | Where its rows are | Replacing an existing cell |
| :----- | :----------------- | :------------------------- |
| A selection | in its parent's table | changes the parent's row |
| An independent SqlDaf | in a table of its own | changes only it |
| A Daf | in Python memory | changes only it |

Other changes to a selection, such as adding rows, are in the table under
[Changing rows and values](#changing-rows-and-values).

- Indexing by rows alone, as in `sdaf['a1']` or `sdaf[0:2]`, and the select methods give a
  selection.
- Indexing with a column part, as in `sdaf[:, ['id', 'qty']]` or `sdaf['a1', 'qty']`, gives an
  independent SqlDaf of new rows, as does [`select_cols()`][daffodil.sqldaf_select._select_cols].
- [`copy()`][daffodil.sqldaf.SqlDaf.copy], a sort and a join give an independent SqlDaf.
- [`to_daf()`][daffodil.sqldaf_read._to_daf], [`sql()`][daffodil.sqldaf.SqlDaf.sql], [`groupsum_daf()`][daffodil.sqldaf_apply._groupsum_daf] and [`value_counts_daf()`][daffodil.sqldaf_apply._value_counts_daf] give a Daf.
  [`sum()`][daffodil.sqldaf_apply._sum] and the `valuecounts_for_*` methods give a dict.

Whether a table lasts is a separate matter. A table made by the constructor, a loader or
[`save()`][daffodil.sqldaf.SqlDaf.save] is permanent: it stays in the file. A table made by `copy()`, a sort or a join is a
TEMP table: it is removed when the file is closed. See [Keeping tables](#keeping-tables).

## Loading a CSV file

[`from_csv()`][daffodil.sqldaf.SqlDaf.from_csv] reads a file one row at a time, so the file is never all in memory. The table is
named after the file. CSV values are loaded as text, as `Daf.from_csv()` reads them without
dtypes.

Convert the number columns before filtering, sorting or adding them up. Until then, '12' is
text, not the number 12, and a condition such as `age < 30` finds nothing. [`apply_dtypes()`][daffodil.sqldaf.SqlDaf.apply_dtypes]
converts a column in the table itself. As with a Daf, name the columns to convert with
`cols=`, or give a dtype for every column.

```pycon
>>> # Write a small CSV file of people, and load it into a SqlDaf table.
>>> csv_path = os.path.join(os.path.dirname(SqlDaf.db_path), 'people.csv')
>>> open(csv_path, 'w').write('id,age\np1,34\np2,52\np3,27\n')
25
>>> people_sdaf = SqlDaf.from_csv(csv_path, keyfield='id')
>>> people_sdaf
<BLANKLINE>
| id | age |
| -: | --: |
| p1 |  34 |
| p2 |  52 |
| p3 |  27 |
<BLANKLINE>
%% sdaf rows=3; cols=2; keyfield='id'; name='people'
<BLANKLINE>
>>> # The ages are text, so a condition on numbers finds nothing.
>>> people_sdaf.select_where_sql('age < ?', [30])
<BLANKLINE>
<BLANKLINE>
%% sdaf rows=0; cols=2; keyfield='id'; name='daf_tmp_people_v1'
<BLANKLINE>
>>> # Convert the ages to numbers, in the table itself. Then the condition works.
>>> people_sdaf.apply_dtypes(dtypes={'age': int}, cols='age')
<BLANKLINE>
| id | age |
| -: | --: |
| p1 |  34 |
| p2 |  52 |
| p3 |  27 |
<BLANKLINE>
%% sdaf rows=3; cols=2; keyfield='id'; name='people'
<BLANKLINE>
>>> people_sdaf.select_where_sql('age < ?', [30])
<BLANKLINE>
| id | age |
| -: | --: |
| p3 |  27 |
<BLANKLINE>
%% sdaf rows=1; cols=2; keyfield='id'; name='daf_tmp_people_v2'
<BLANKLINE>
```

The dtypes are kept with the table, so they come back when it is opened again. A value that
does not convert, such as 'abc' in an int column, stays as it is. So a converted column can
still hold some text.

### Many files into one table

[`from_csv()`][daffodil.sqldaf.SqlDaf.from_csv] also takes a glob pattern, such as `chunks/people_*.csv`, or a list of files, and
loads them all into one table. By default every file must have the first file's header, or
ValueError names both files. With `strict_header=False`, each value goes into the column of
its name in the file's header. So files whose columns come in another order, or that lack a
column, load safely. A missing column is Python NULL. A name that only a later file has
becomes a new column, after the first file's.

```pycon
>>> # Write two files of people, whose columns differ, and load them into one table by column name.
>>> chunk_dir = os.path.dirname(SqlDaf.db_path)
>>> open(chunk_dir + '/p_0.csv', 'w').write('id,age\np1,34\n')
13
>>> open(chunk_dir + '/p_1.csv', 'w').write('age,id,city\n52,p2,Denver\n')
25
>>> SqlDaf.from_csv(chunk_dir + '/p_*.csv', name='chunked', strict_header=False)
<BLANKLINE>
| id | age |  city  |
| -: | --: | -----: |
| p1 |  34 |        |
| p2 |  52 | Denver |
<BLANKLINE>
%% sdaf rows=2; cols=3; keyfield=''; name='chunked'
<BLANKLINE>
```

Placing by name never puts a value in the wrong column. But a misspelled name, or a file of
another kind, becomes a new column, with no error. The strict default stops both.

### A large CSV read by chunk

A table too large for one task can stay a CSV file, read one chunk at a time, as many Lambda
tasks each reading their own part of a table on S3 do. The file is written in chunks of a set
number of records, with a chunk manifest: a small Daf with one row per chunk, in chunk order.
Row i is chunk i, so a reader takes it by position, with nothing to build. Its column `ranges`
gives where the chunk's records lie, as a list of (start, stop) byte tuples, stop one past the end.
It also gives their count, and with `chunk_key`, the first and last key.

[`to_csv_file()`][daffodil.daf_convert._to_csv_file] with `chunk_rows` writes the manifest beside the file.
[`from_csv_chunk()`][daffodil.daf_convert._from_csv_chunk] reads one chunk, from a path or any seekable file
object, as smart_open gives for S3.

The manifest never holds the header line. The reader takes it from the CSV itself, its first
line, so the columns always match the file. A chunk is then two small reads.

A written chunk is one run of records, so it has one range. A manifest built another way may give
a chunk several ranges, one for each run of records it picks from anywhere in the CSV, as the
ballots of one template. Each range is one read. So two manifests can give two views of one CSV,
with no copy of it.

```pycon
>>> # Write a table of orders in chunks of 2 records, then read chunk 1 alone.
>>> orders = Daf(cols=['id', 'item', 'amount'], lol=[['o1', 'pen', 34], ['o2', 'ink', 52], ['o3', 'pad', 27]])
>>> orders_path = os.path.dirname(SqlDaf.db_path) + '/orders.csv'
>>> orders.to_csv_file(orders_path, chunk_rows=2, chunk_key='id') == orders_path
True
>>> manifest = Daf.from_csv(orders_path + '.chunk_manifest.csv')
>>> Daf.from_csv_chunk(orders_path, manifest, 1)
<BLANKLINE>
| id | item | amount |
| -: | ---: | -----: |
| o3 |  pad |     27 |
<BLANKLINE>
%% daf rows=1; cols=3; keyfield=''; name=''
<BLANKLINE>
```

A name that ends in `.gz` writes the header and each chunk as gzip members of their own. Each
byte range then decompresses alone, and the whole file still reads as one CSV. A byte range of
an ordinary gzip file cannot be decompressed alone.

A [ChunkedDaf][daffodil.chunked_daf.ChunkedDaf] keeps the CSV and its manifest together, so the
manifest stays out of sight. `cdaf[i]` reads chunk i as a Daf. `num_chunks()` counts the chunks,
`num_rows()` the records, and `columns()` gives the header's names. It has no `len()`, since that
could mean either.

```pycon
>>> # Open the orders written above by the CSV's path, and read its last chunk.
>>> from daffodil.chunked_daf import ChunkedDaf
>>> orders_cdaf = ChunkedDaf(orders_path)
>>> orders_cdaf.num_chunks(), orders_cdaf.num_rows(), orders_cdaf.columns()
(2, 3, ['id', 'item', 'amount'])
>>> orders_cdaf[-1]
<BLANKLINE>
| id | item | amount |
| -: | ---: | -----: |
| o3 |  pad |     27 |
<BLANKLINE>
%% daf rows=1; cols=3; keyfield=''; name=''
<BLANKLINE>
```

[`concat_csv_files()`][daffodil.daf_convert._concat_csv_files] joins the result files of many tasks into one
CSV, each file a chunk, and gives the manifest. With the files' etags, row 0 also keeps one hash of
them all, so a fresh listing shows whether the joined file is current. A CSV written without a
manifest gets one from [`index_csv_file()`][daffodil.daf_convert._index_csv_file], in one streaming pass.

## Selections

Indexing and the select methods give a selection. It refers to rows of its parent table.

A selection fixes its rows the first time it is read whole: by [`to_daf()`][daffodil.sqldaf_read._to_daf], [`len()`][daffodil.sqldaf.SqlDaf.len], `bool()`,
[`to_list()`][daffodil.sqldaf_read._to_list] or the like. A change to the parent before then can change which rows it gets.
After that, its rows are fixed. A change to the values in those rows still shows in it.

Reading one row does not fix the rows. [`select_record()`][daffodil.sqldaf_read._select_record] and [`iloc()`][daffodil.sqldaf_read._iloc] query the selection as it
stands, each time. A negative position in `iloc()` is the exception, since it counts with
`len()` first.

```pycon
>>> big_sdaf = items_sdaf.select_where_sql('qty > ?', [5])
>>> items_sdaf['a1', 'qty'] = 9
>>> big_sdaf
<BLANKLINE>
| id | grp | qty |
| -: | --: | --: |
| a1 |   x |   9 |
| a2 |   x |  12 |
| a3 |   y |   7 |
<BLANKLINE>
%% sdaf rows=3; cols=3; keyfield='id'; name='daf_tmp_items_v3'
<BLANKLINE>
>>> items_sdaf['a1', 'qty'] = 1
>>> big_sdaf
<BLANKLINE>
| id | grp | qty |
| -: | --: | --: |
| a1 |   x |   1 |
| a2 |   x |  12 |
| a3 |   y |   7 |
<BLANKLINE>
%% sdaf rows=3; cols=3; keyfield='id'; name='daf_tmp_items_v3'
<BLANKLINE>
```

Here a1 joined the selection, since its value changed before the first read. When it changed
again after the read, a1 stayed in, with its new value.

A selection made from a selection not read yet carries that one's query inside its own. A loop
that selects from its own last result, with no read in between, nests one query per step.
SQLite stops at about 400 levels with OperationalError "Recursion limit". It raises at once.
Read the selection every so often, as with `len()`, and the next one starts a fresh query.

[`select_where_sql()`][daffodil.sqldaf_select._select_where_sql] is the fastest way to select, since SQLite does all the work.
[`select_where()`][daffodil.sqldaf_select._select_where] takes a Python function of a row, as on a Daf, and calls it for every row.

### One row

To read one row, use [`select_record()`][daffodil.sqldaf_read._select_record] by key, or [`iloc()`][daffodil.sqldaf_read._iloc] by position. Each is one query,
returns a dict and makes no selection. On a selection, they see only the selection's rows.

```pycon
>>> items_sdaf.select_record('a3')
{'id': 'a3', 'grp': 'y', 'qty': 7}
>>> items_sdaf.select_where_sql('grp = ?', ['y']).select_record('a1')
{}
```

An int in brackets is always a position, even when the keyfield holds ints. Look up an int
key with `select_record()`.

## Changing rows and values

Rows are added and values set as on a Daf. Each change is written to the file at once.

```pycon
>>> items_sdaf.append({'id': 'a4', 'grp': 'y', 'qty': 2})
<BLANKLINE>
| id | grp | qty |
| -: | --: | --: |
| a1 |   x |   1 |
| a2 |   x |  12 |
| a3 |   y |   7 |
| a4 |   y |   2 |
<BLANKLINE>
%% sdaf rows=4; cols=3; keyfield='id'; name='items'
<BLANKLINE>
>>> items_sdaf['a2', 'qty'] = 13
>>> items_sdaf
<BLANKLINE>
| id | grp | qty |
| -: | --: | --: |
| a1 |   x |   1 |
| a2 |   x |  13 |
| a3 |   y |   7 |
| a4 |   y |   2 |
<BLANKLINE>
%% sdaf rows=4; cols=3; keyfield='id'; name='items'
<BLANKLINE>
```

A change made through a selection depends on the operation:

| Operation on a selection | Effect |
| :----------------------- | :----- |
| `sel[key, col] = v`, `update_record_krow()`, `update_by_keylist()`, `assign_col()` | changes the parent's rows |
| `copy()` | gives an independent SqlDaf |
| `copy(inplace=True)` | the selection becomes independent |
| `append()`, `concat()` | copies the selection, then adds rows to the copy |
| `apply_dtypes()` | copies the selection, then converts the copy |
| a sort | copies the selection, then sorts the copy |
| `delete_records(keys, inplace=True)` | drops those rows from the selection only |

So copy a selection first when you want to change it without touching its parent.

Assigning with brackets needs a str key, as in `sdaf['a2', 'qty'] = 13`. An int in brackets
raises NotImplementedError, since it would be a position in a Daf. To change some cells of the
row with a key, of any type, use [`update_record_krow()`][daffodil.sqldaf_modify._update_record_krow].

```pycon
>>> items_sdaf.update_record_krow('a3', {'grp': 'z'})
<BLANKLINE>
| id | grp | qty |
| -: | --: | --: |
| a1 |   x |   1 |
| a2 |   x |  13 |
| a3 |   z |   7 |
| a4 |   y |   2 |
<BLANKLINE>
%% sdaf rows=4; cols=3; keyfield='id'; name='items'
<BLANKLINE>
```

### Many small writes

Each write is one statement. For many small writes, put them in one [`transaction()`][daffodil.sqldaf.SqlDaf.transaction]. Then the
file is locked once for the block, and the writes are committed together, or undone together
if the block raises.

```pycon
>>> with items_sdaf.transaction():
...     for item_id in ('a1', 'a3'):
...         items_sdaf[item_id, 'qty'] = 0
>>> items_sdaf
<BLANKLINE>
| id | grp | qty |
| -: | --: | --: |
| a1 |   x |   0 |
| a2 |   x |  13 |
| a3 |   z |   0 |
| a4 |   y |   2 |
<BLANKLINE>
%% sdaf rows=4; cols=3; keyfield='id'; name='items'
<BLANKLINE>
```

### Removing rows

To leave rows out without changing the table, use [`delete_records(keys)`][daffodil.sqldaf_modify._delete_records]. By default it
returns a selection of the other rows, and the table is unchanged.

```pycon
>>> rest_sdaf = items_sdaf.delete_records(['a4'])
>>> rest_sdaf
<BLANKLINE>
| id | grp | qty |
| -: | --: | --: |
| a1 |   x |   0 |
| a2 |   x |  13 |
| a3 |   z |   0 |
<BLANKLINE>
%% sdaf rows=3; cols=3; keyfield='id'; name='daf_tmp_items_v6'
<BLANKLINE>
>>> items_sdaf
<BLANKLINE>
| id | grp | qty |
| -: | --: | --: |
| a1 |   x |   0 |
| a2 |   x |  13 |
| a3 |   z |   0 |
| a4 |   y |   2 |
<BLANKLINE>
%% sdaf rows=4; cols=3; keyfield='id'; name='items'
<BLANKLINE>
```

`delete_records(keys, inplace=True)` on a parent deletes the rows from the table. Avoid it
while selections refer to that table. A selection made before the delete can then show a row
added later, which it never selected. A table that has had rows deleted also cannot be read by
position, so [`iloc()`][daffodil.sqldaf_read._iloc] and `sdaf[n]` raise ValueError on it.

## Dict cells and reductions

A dict cell stays as the text that a CSV file holds, its [PYON](types.md#pyon). Nothing converts
it when it is stored. A reduction by `sparse_row` reads the text of each cell as it goes.

```pycon
>>> # Create a table of shopping carts. Each cart maps an item to how many were bought.
>>> carts_sdaf = SqlDaf('carts', cols=['id', 'city', 'cart'], keyfield='id',
...                     lol=[['c1', 'Denver', "{'apples': 3}"], ['c2', 'Denver', "{'apples': 5, 'pears': 2}"],
...                          ['c3', 'Austin', "{'pears': 4}"]])
>>> carts_sdaf
<BLANKLINE>
| id |  city  |           cart            |
| -: | -----: | ------------------------: |
| c1 | Denver |             {'apples': 3} |
| c2 | Denver | {'apples': 5, 'pears': 2} |
| c3 | Austin |              {'pears': 4} |
<BLANKLINE>
%% sdaf rows=3; cols=3; keyfield='id'; name='carts'
<BLANKLINE>
>>> # Total the items in all the carts. Each cart is a sparse row.
>>> carts_sdaf.reduce(Daf.sum_da, indirect_col='cart')
{'apples': 8, 'pears': 6}
```

A reduction reads the rows in batches, so the table is never all in memory. Memory use still
depends on the result your function builds.

## Groups

[`groupby()`][daffodil.sqldaf_apply._groupby] gives a selection for each value of a column. It makes an index on that column,
so each group is found without a full scan of the table. The index stays with the table.

```pycon
>>> # Group the carts by city, and read the keys of one group.
>>> groups_klodaf = carts_sdaf.groupby('city')
>>> list(groups_klodaf.keys())
['Denver', 'Austin']
>>> groups_klodaf['Denver'].col('id')
['c1', 'c2']
```

[`groupsum_daf()`][daffodil.sqldaf_apply._groupsum_daf] and the count methods do the work in SQLite and give a Daf with one row per
group. That Daf is small only when the groups are few.

## Joins

[`join()`][daffodil.sqldaf_apply._join] joins two tables on their keyfields, in SQL. The other table may be in another file. It
is brought in for the join, as [Tables in other files](#tables-in-other-files) shows. The columns
and the rows come as `Daf.join()` gives them. A cell with no match is Python NULL.

```pycon
>>> # Create a table of email addresses, and join it to the people, keeping every person.
>>> emails_sdaf = SqlDaf('emails', cols=['id', 'email'], keyfield='id',
...                      lol=[['p1', 'ana@example.com'], ['p2', 'ben@example.com']])
>>> emails_sdaf
<BLANKLINE>
| id |      email      |
| -: | --------------: |
| p1 | ana@example.com |
| p2 | ben@example.com |
<BLANKLINE>
%% sdaf rows=2; cols=2; keyfield='id'; name='emails'
<BLANKLINE>
>>> people_sdaf.join(emails_sdaf, how='left')
<BLANKLINE>
| id | age |      email      |
| -: | --: | --------------: |
| p1 |  34 | ana@example.com |
| p2 |  52 | ben@example.com |
| p3 |  27 |                 |
<BLANKLINE>
%% sdaf rows=3; cols=3; keyfield='id'; name='daf_tmp_people_join_emails_v9'
<BLANKLINE>
```

## Keeping tables

A sort changes which table the SqlDaf refers to. It makes a sorted TEMP table, and the table in
the file keeps its order. [`save()`][daffodil.sqldaf.SqlDaf.save] keeps the sorted copy under a name not in use. [`close()`][daffodil.sqldaf.SqlDaf.close]
removes TEMP tables, so save what you want to keep first.

```pycon
>>> items_sdaf.sort_by_colname('qty', reverse=True)
<BLANKLINE>
| id | grp | qty |
| -: | --: | --: |
| a2 |   x |  13 |
| a4 |   y |   2 |
| a1 |   x |   0 |
| a3 |   z |   0 |
<BLANKLINE>
%% sdaf rows=4; cols=3; keyfield='id'; name='daf_tmp_items_v10'
<BLANKLINE>
>>> items_sdaf
<BLANKLINE>
| id | grp | qty |
| -: | --: | --: |
| a2 |   x |  13 |
| a4 |   y |   2 |
| a1 |   x |   0 |
| a3 |   z |   0 |
<BLANKLINE>
%% sdaf rows=4; cols=3; keyfield='id'; name='daf_tmp_items_v10'
<BLANKLINE>
>>> items_sdaf.save('items_by_qty')
<BLANKLINE>
| id | grp | qty |
| -: | --: | --: |
| a2 |   x |  13 |
| a4 |   y |   2 |
| a1 |   x |   0 |
| a3 |   z |   0 |
<BLANKLINE>
%% sdaf rows=4; cols=3; keyfield='id'; name='items_by_qty'
<BLANKLINE>
>>> SqlDaf.close()
>>> SqlDaf('items_by_qty')
<BLANKLINE>
| id | grp | qty |
| -: | --: | --: |
| a2 |   x |  13 |
| a4 |   y |   2 |
| a1 |   x |   0 |
| a3 |   z |   0 |
<BLANKLINE>
%% sdaf rows=4; cols=3; keyfield='id'; name='items_by_qty'
<BLANKLINE>
>>> SqlDaf('items')
<BLANKLINE>
| id | grp | qty |
| -: | --: | --: |
| a1 |   x |   0 |
| a2 |   x |  13 |
| a3 |   z |   0 |
| a4 |   y |   2 |
<BLANKLINE>
%% sdaf rows=4; cols=3; keyfield='id'; name='items'
<BLANKLINE>
```

`save()` raises ValueError for a name in use. To replace a table with its sorted copy, delete
the old table first, as in [`SqlDaf('items').delete()`][daffodil.sqldaf.SqlDaf], then save the copy under that name.

`SqlDaf.close()` closes the file for every SqlDaf on it. Permanent tables keep every committed
change. A SqlDaf made before the close can no longer be used. Open the table again by name.

## Read-only tables

A Daf changes only memory. Its file changes only when the Daf is written out. A SqlDaf writes
to its file at once, and nothing in the file shows later that it changed. So a table that other
work depends on can be opened read-only:

```pycon
>>> SqlDaf('items_ro', cols=['id', 'qty'], lol=[['a1', 3], ['a2', 12]], keyfield='id')
<BLANKLINE>
| id | qty |
| -: | --: |
| a1 |   3 |
| a2 |  12 |
<BLANKLINE>
%% sdaf rows=2; cols=2; keyfield='id'; name='items_ro'
<BLANKLINE>
>>> ro_sdaf = SqlDaf('items_ro', read_only=True)
>>> ro_sdaf
<BLANKLINE>
| id | qty |
| -: | --: |
| a1 |   3 |
| a2 |  12 |
<BLANKLINE>
%% sdaf rows=2; cols=2; keyfield='id'; name='items_ro'
<BLANKLINE>
>>> ro_sdaf.update_record_krow('a1', {'qty': 4})
Traceback (most recent call last):
...
daffodil.sqldaf.ReadOnlyTableError: A table opened with read_only=True cannot have its data changed. copy() it, and change the copy.
>>> work_sdaf = ro_sdaf.copy()
>>> work_sdaf.update_record_krow('a1', {'qty': 4})
<BLANKLINE>
| id | qty |
| -: | --: |
| a1 |   4 |
| a2 |  12 |
<BLANKLINE>
%% sdaf rows=2; cols=2; keyfield='id'; name='daf_tmp_items_ro_v1'
<BLANKLINE>
```

Writing a cell, adding or removing rows or columns, renaming a column, converting with
[`apply_dtypes()`][daffodil.sqldaf.SqlDaf.apply_dtypes] and dropping the table raise ReadOnlyTableError. Nothing is changed.
Selections, sorts, joins, [`groupby()`][daffodil.sqldaf_apply._groupby], an index and the keyfield work, since they leave the data
as it is. An index does change the file, but not its rows. SQLite itself refuses the change, so
no method can slip past it, [`sql()`][daffodil.sqldaf.SqlDaf.sql] included.

Read-only holds for the SqlDaf that asked for it, and for its selections. Another SqlDaf opened
on the same table without `read_only` can change it. The read-only one then reads the change:

```pycon
>>> rw_sdaf = SqlDaf('items_ro')
>>> rw_sdaf.read_only, ro_sdaf.read_only
(False, True)
>>> rw_sdaf.update_record_krow('a2', {'qty': 13})
<BLANKLINE>
| id | qty |
| -: | --: |
| a1 |   3 |
| a2 |  13 |
<BLANKLINE>
%% sdaf rows=2; cols=2; keyfield='id'; name='items_ro'
<BLANKLINE>
>>> ro_sdaf
<BLANKLINE>
| id | qty |
| -: | --: |
| a1 |   3 |
| a2 |  13 |
<BLANKLINE>
%% sdaf rows=2; cols=2; keyfield='id'; name='items_ro'
<BLANKLINE>
>>> ro_sdaf.sql("UPDATE items_ro SET qty = 0")
Traceback (most recent call last):
...
daffodil.sqldaf.ReadOnlyTableError: A table opened with read_only=True cannot have its data changed. copy() it, and change the copy.
```

So a stage that only reads opens a shared table read-only, and a stage that must change the
table in its own file opens it without `read_only`. Neither has to close the file first.

## Tables in other files

A job may keep each large table in a file of its own. That makes it plain which tables are
built, and a table is dropped by deleting its file.

**A join with a table in another file** is written as for a Daf. The other table is copied into a
TEMP table on this table's connection, with its key index, and joined there. A TEMP table is in no
database file, so neither file changes. The copy lives until the join is first read, and is then
deleted. A join never read loses its copy when it is gone, or when the file is closed. A chain of
joins works the same way. The result is kept in a file of its own with [`save(db_path=)`][daffodil.sqldaf.SqlDaf.save]:

```pycon
>>> # Create a table of staff here, and a table of pay in a file of its own.
>>> job_dir = os.path.dirname(SqlDaf.db_path)
>>> staff_sdaf = SqlDaf('staff', cols=['id', 'name'], keyfield='id',
...                     lol=[['s1', 'Ana Lopez'], ['s2', 'Ben Okafor'], ['s3', 'Chen Wu']])
>>> pay_sdaf = SqlDaf('pay', db_path=job_dir + '/pay.db', keyfield='id',
...                   cols=['id', 'salary'], lol=[['s1', 72000], ['s3', 58000]])
>>> # Join them, and keep the result in a file of its own.
>>> staff_pay_sdaf = staff_sdaf.join(pay_sdaf, how='left')
>>> staff_pay_sdaf.save('staff_pay', db_path=job_dir + '/staff_pay.db')
<BLANKLINE>
| id |    name    | salary |
| -: | ---------: | -----: |
| s1 |  Ana Lopez |  72000 |
| s2 | Ben Okafor |        |
| s3 |    Chen Wu |  58000 |
<BLANKLINE>
%% sdaf rows=3; cols=3; keyfield='id'; name='staff_pay'
<BLANKLINE>
>>> # No copy of the pay table is left on the connection.
>>> [row_t[0] for row_t in staff_sdaf.conn.execute("SELECT name FROM sqlite_temp_master WHERE name LIKE '%pay%'")]
[]
```

[`concat()`][daffodil.sqldaf_modify._concat] and keys from a SqlDaf in another file, as in [`select_records()`][daffodil.sqldaf_select._select_records], bring it in the
same way. For keys, only the key column is copied. A permanent table is copied in SQL, which took
0.7 s for 1,000,000 rows of 5 columns, with its key index. The join then took as long as in one
file. A selection or a TEMP table of another connection is copied through Python, which is slower.
Inside a transaction, where SQLite cannot attach a file, the copy also goes through Python.

**[`from_db()`][daffodil.sqldaf.SqlDaf.from_db]** copies a table into the working file, `SqlDaf.db_path`, as a permanent table, as
[`from_csv()`][daffodil.sqldaf.SqlDaf.from_csv] loads a CSV file. Use it to build a file named for the table a stage makes, with each
input copied into it. Its rows keep their order, and its keyfield and dtypes come with it.

The other file is only read. It is attached for the copy alone, which is one SQL statement, and
then detached. So any number of files can be copied in, and a change to the copy never reaches
the file it came from.

To keep a result in a file of its own, give `save()` that file. The table is written there,
and the SqlDaf then refers to it there.

```pycon
>>> job_dir = os.path.dirname(SqlDaf.db_path)
>>> SqlDaf('items_by_qty').save('items', db_path=job_dir + '/items.db')
<BLANKLINE>
| id | grp | qty |
| -: | --: | --: |
| a2 |   x |  13 |
| a4 |   y |   2 |
| a1 |   x |   0 |
| a3 |   z |   0 |
<BLANKLINE>
%% sdaf rows=4; cols=3; keyfield='id'; name='items'
<BLANKLINE>
>>> SqlDaf('items', db_path=job_dir + '/items.db')
<BLANKLINE>
| id | grp | qty |
| -: | --: | --: |
| a2 |   x |  13 |
| a4 |   y |   2 |
| a1 |   x |   0 |
| a3 |   z |   0 |
<BLANKLINE>
%% sdaf rows=4; cols=3; keyfield='id'; name='items'
<BLANKLINE>
>>> back_sdaf = SqlDaf.from_db(job_dir + '/items.db', 'items', new_name='items_back')
>>> back_sdaf.db_path == SqlDaf.db_path
True
>>> back_sdaf
<BLANKLINE>
| id | grp | qty |
| -: | --: | --: |
| a2 |   x |  13 |
| a4 |   y |   2 |
| a1 |   x |   0 |
| a3 |   z |   0 |
<BLANKLINE>
%% sdaf rows=4; cols=3; keyfield='id'; name='items_back'
<BLANKLINE>
```

Neither works inside a transaction. SQLite cannot detach a file used in an open transaction,
so both raise ValueError there, and nothing is attached.

## How cells are stored

A SqlDaf stores each cell as SQLite holds it: an int as an integer, a float as a real, and a str
as text. A bool is stored as 0 or 1, as daffodil writes bools. A missing value, NULL, is stored as
SQL NULL, and reads and prints as NULL again. A dict or a list is stored as its text, the
[PYON](types.md#pyon) that [`to_csv_file()`][daffodil.sqldaf_read._to_csv_file] writes for it.

```pycon
>>> # Create a Daf with a cell of each kind: int, float, bool, text, dict and list. The second row is mostly missing.
>>> kinds_daf = Daf(cols=['id', 'age', 'height_m', 'member', 'city', 'prefs', 'tags'], keyfield='id', lol=[
...     ['p1', 34, 1.68, 1, 'Denver', {'news': 1, 'phone': ''}, [7, 'blue']],
...     ['p2', '', '', 0, '', {}, []]])
>>> kinds_daf
<BLANKLINE>
| id | age | height_m | member |  city  |          prefs           |    tags     |
| -: | --: | -------: | -----: | -----: | -----------------------: | ----------: |
| p1 |  34 |     1.68 |      1 | Denver | {'news': 1, 'phone': ''} | [7, 'blue'] |
| p2 |     |          |      0 |        |                       {} |          [] |
<BLANKLINE>
%% daf rows=2; cols=7; keyfield='id'; name=''
<BLANKLINE>
>>> # Write it into a SqlDaf table. It prints the same.
>>> kinds_sdaf = SqlDaf.from_daf(kinds_daf, name='kinds')
>>> kinds_sdaf
<BLANKLINE>
| id | age | height_m | member |  city  |          prefs           |    tags     |
| -: | --: | -------: | -----: | -----: | -----------------------: | ----------: |
| p1 |  34 |     1.68 |      1 | Denver | {'news': 1, 'phone': ''} | [7, 'blue'] |
| p2 |     |          |      0 |        |                       {} |          [] |
<BLANKLINE>
%% sdaf rows=2; cols=7; keyfield='id'; name='kinds'
<BLANKLINE>
>>> # Ask SQLite what it holds in each cell.
>>> kinds_sdaf.sql('SELECT id, typeof(age), typeof(height_m), typeof(member), typeof(city), typeof(prefs), typeof(tags) FROM kinds')
<BLANKLINE>
| id | typeof(age) | typeof(height_m) | typeof(member) | typeof(city) | typeof(prefs) | typeof(tags) |
| -: | ----------: | ---------------: | -------------: | -----------: | ------------: | -----------: |
| p1 |     integer |             real |        integer |         text |          text |         text |
| p2 |        null |             null |        integer |         null |          text |         text |
<BLANKLINE>
%% daf rows=2; cols=7; keyfield=''; name=''
<BLANKLINE>
```

The table prints the same as the Daf. `typeof()` shows what SQLite holds. A NULL is SQL NULL, and
the dict and list are text. Reading a row gives that text back:

```pycon
>>> kinds_sdaf.select_record('p1')
{'id': 'p1', 'age': 34, 'height_m': 1.68, 'member': 1, 'city': 'Denver', 'prefs': "{'news': 1, 'phone': ''}", 'tags': "[7, 'blue']"}
```

With NULL stored as SQL NULL, SQL's own sums and counts skip it, as the Daf methods do:

```pycon
>>> kinds_sdaf.sql('SELECT SUM(age) AS sum_age, COUNT(age) AS count_age, AVG(height_m) AS avg_height FROM kinds')
<BLANKLINE>
| sum_age | count_age | avg_height |
| ------: | --------: | ---------: |
|      34 |         1 |       1.68 |
<BLANKLINE>
%% daf rows=1; cols=3; keyfield=''; name=''
<BLANKLINE>
```

The text of a dict or list is daffodil's own form, with bools as 0 and 1 and missing values as
''. SQLite's JSON functions read it, so a condition or a query can look inside it. A Python
function in [`select_where()`][daffodil.sqldaf_select._select_where] or [`apply()`][daffodil.sqldaf_apply._apply] gets it as text, and decodes it if it needs to:

```pycon
>>> # Select by a value inside the dict, and read a value inside the dict and the list.
>>> kinds_sdaf.select_where_sql("json_extract(prefs, '$.news') = ?", [1]).keys()
['p1']
>>> kinds_sdaf.sql("SELECT id, json_extract(prefs, '$.news') AS news, json_extract(tags, '$[1]') AS tag1 FROM kinds")
<BLANKLINE>
| id | news | tag1 |
| -: | ---: | ---: |
| p1 |    1 | blue |
| p2 |      |      |
<BLANKLINE>
%% daf rows=2; cols=3; keyfield=''; name=''
<BLANKLINE>
```

A table loaded from a CSV file starts as text, as a Daf read with [`from_csv()`][daffodil.sqldaf.SqlDaf.from_csv] does. An empty
field is stored as SQL NULL. [`apply_dtypes()`][daffodil.sqldaf.SqlDaf.apply_dtypes] then converts the columns once, in SQL. A dict or
list dtype is recorded and converts nothing, since the text is the value. After it, the table
holds exactly what the direct write stored:

```pycon
>>> # Write the Daf to a CSV file, and load the file into a SqlDaf table. Every cell starts as text.
>>> csv_path = os.path.join(os.path.dirname(SqlDaf.db_path), 'kinds.csv')
>>> kinds_daf.to_csv_file(csv_path)
'.../kinds.csv'
>>> print(open(csv_path).read())
id,age,height_m,member,city,prefs,tags
p1,34,1.68,1,Denver,"{'news': 1, 'phone': ''}","[7, 'blue']"
p2,,,0,,{},[]
<BLANKLINE>
>>> loaded_sdaf = SqlDaf.from_csv(csv_path, name='kinds_csv', keyfield='id')
>>> loaded_sdaf.sql('SELECT id, typeof(age), typeof(height_m), typeof(member), typeof(city), typeof(prefs), typeof(tags) FROM kinds_csv')
<BLANKLINE>
| id | typeof(age) | typeof(height_m) | typeof(member) | typeof(city) | typeof(prefs) | typeof(tags) |
| -: | ----------: | ---------------: | -------------: | -----------: | ------------: | -----------: |
| p1 |        text |             text |           text |         text |          text |         text |
| p2 |        null |             null |           text |         null |          text |         text |
<BLANKLINE>
%% daf rows=2; cols=7; keyfield=''; name=''
<BLANKLINE>
>>> # Convert the columns once. Then the table holds what the direct write stored.
>>> loaded_sdaf.apply_dtypes(dtypes={'age': int, 'height_m': float, 'member': bool, 'prefs': dict, 'tags': list}, cols=['age', 'height_m', 'member', 'prefs', 'tags'])
<BLANKLINE>
| id | age | height_m | member |  city  |          prefs           |    tags     |
| -: | --: | -------: | -----: | -----: | -----------------------: | ----------: |
| p1 |  34 |     1.68 |      1 | Denver | {'news': 1, 'phone': ''} | [7, 'blue'] |
| p2 |     |          |      0 |        |                       {} |          [] |
<BLANKLINE>
%% sdaf rows=2; cols=7; keyfield='id'; name='kinds_csv'
<BLANKLINE>
>>> loaded_sdaf.sql('SELECT id, typeof(age), typeof(height_m), typeof(member), typeof(city), typeof(prefs), typeof(tags) FROM kinds_csv')
<BLANKLINE>
| id | typeof(age) | typeof(height_m) | typeof(member) | typeof(city) | typeof(prefs) | typeof(tags) |
| -: | ----------: | ---------------: | -------------: | -----------: | ------------: | -----------: |
| p1 |     integer |             real |        integer |         text |          text |         text |
| p2 |        null |             null |        integer |         null |          text |         text |
<BLANKLINE>
%% daf rows=2; cols=7; keyfield=''; name=''
<BLANKLINE>
>>> loaded_sdaf.to_daf().lol == kinds_sdaf.to_daf().lol
True
```

In memory, a Daf decodes the dict and list text. [`to_daf()`][daffodil.sqldaf_read._to_daf] carries the dtypes, and the Daf's
`apply_dtypes()` turns the text back into a dict and a list, so the round trip gives back the
Daf it started from:

```pycon
>>> back_daf = loaded_sdaf.to_daf().apply_dtypes(cols=['prefs', 'tags'])
>>> back_daf.select_record('p1')
{'id': 'p1', 'age': 34, 'height_m': 1.68, 'member': 1, 'city': 'Denver', 'prefs': {'news': 1, 'phone': ''}, 'tags': [7, 'blue']}
>>> back_daf.lol == kinds_daf.lol
True
```

Writing a dict or list cell from Python, as with [`append()`][daffodil.sqldaf_modify._append] or [`update_record_krow()`][daffodil.sqldaf_modify._update_record_krow], stores its
text too. Only a dict or a list itself is turned into text. A tuple, or a subclass of dict such as
OrderedDict, is refused by SQLite, with sqlite3.ProgrammingError or InterfaceError:

```pycon
>>> kinds_sdaf.append({'id': 'p3', 'age': 27, 'height_m': 1.75, 'member': 1, 'city': 'Boston', 'prefs': {'sms': 1}, 'tags': ['red']}).select_record('p3')
{'id': 'p3', 'age': 27, 'height_m': 1.75, 'member': 1, 'city': 'Boston', 'prefs': "{'sms': 1}", 'tags': "['red']"}
```

## Missing values

There are two kinds of NULL. Python NULL is daffodil's missing value: the empty string '',
which daffodil names NULL, as in `from daffodil.daf import NULL`. SQL NULL is the database's.
SqlDaf writes Python NULL as SQL NULL, and reads SQL NULL back as Python NULL. A Python None
is stored as SQL NULL too, so it also reads back as Python NULL.

The methods that group, count or select by value treat SQL NULL and the text '' as one value,
as a Daf does. In Python, test a value with `val is NULL`. In your own SQL, test for both, as
`(col IS NULL OR col = '')`.

## Methods a SqlDaf does not have

A SqlDaf has the most common Daf methods, under the same names. Every other Daf method raises
NotImplementedError, which names it. So nothing quietly loads a large table into memory.

```pycon
>>> people_sdaf = SqlDaf('people')
>>> people_sdaf.transpose()
Traceback (most recent call last):
...
NotImplementedError: transpose() is not supported on a SqlDaf yet. Use sql(), or to_daf() on a few rows.
```

For anything not covered, [`sql()`][daffodil.sqldaf.SqlDaf.sql] runs a statement of your own. It gives the whole result as a
Daf, so select only what you need.

```pycon
>>> people_sdaf.sql("SELECT COUNT(*) AS n FROM people WHERE age > 30").lol
[[2]]
```

A change to a table's columns made with `sql()` is not seen by a SqlDaf already open on it.
Use [`insert_col()`][daffodil.sqldaf_modify._insert_col], [`drop_cols()`][daffodil.sqldaf_modify._drop_cols] and [`rename_cols()`][daffodil.sqldaf_modify._rename_cols] for that.

## Code that runs on a Daf or a SqlDaf

A SqlDaf is a Daf, so code written for a Daf calls the SqlDaf methods when given one. Some ways
of writing it are fast on both, and some fill memory or fail on a SqlDaf. These patterns give the
same rows on both. On a SqlDaf they run in SQL and read only the rows they return.

- **Compare two tables by selecting rows.** [`select_records(other, inverse=True)`][daffodil.sqldaf_select._select_records] gives the
  rows of this table whose keys the other lacks. On a SqlDaf it is a join, so no key comes into
  Python. Pass `silent_error=True`, or a key of the other table that this one lacks raises
  KeyError, on both. Avoid making key lists of both and comparing them.
- **Use [`keys()`][daffodil.sqldaf.SqlDaf.keys] only where a list of keys is the result you want.** It reads every key into
  memory. It takes `astype='view'` and `silent_error`, as a Daf's does, so Daf code runs
  unchanged, but on a SqlDaf the view is built from all the keys. Better ways read no key:
  give the table itself as the keys, as in `b.select_records(a)`; test one key with
  `key in table`; read one row with [`table.select_record(key)`][daffodil.sqldaf_read._select_record].
- **Sample from the first rows.** `daf[0:3].keys()` reads 3 rows. `daf.keys()[0:3]` reads every key first.
- **Count with [`len()`][daffodil.sqldaf.SqlDaf.len] of a selection.** Avoid a list made only to take its length.
- **Split a table with [`select_by_dict()`][daffodil.sqldaf_select._select_by_dict] and `inverse=True`.** No row is copied, and the rows
  stay in table order. A row with Python NULL in the column falls on the inverse side.
  Avoid [`groupby()`][daffodil.sqldaf_apply._groupby] and then [`append()`][daffodil.sqldaf_modify._append] of the groups: an empty Daf that appends a SqlDaf fails.
- **Select first, then [`to_daf()`][daffodil.sqldaf_read._to_daf].** `to_daf()` reads every row into memory. On a Daf it gives
  the Daf itself, so `select_records(keys).to_daf().apply_dtypes()` reads either kind.
- **Summarize each group with grouped counts, not a loop over the groups.**
  [`valuecounts_for_colname1_groupedby_colname2('is_bmd', 'batchid')`][daffodil.sqldaf_apply._valuecounts_for_colname1_groupedby_colname2] counts the values of one
  column in every group at once. A group's size is the sum of its counts, and its distinct
  values are the keys. A loop over `groupby()` reads each group: on a SqlDaf that is a query per
  group. On AuditEngine's pilot d05, 133,422 rows in 11,157 batches, the loop took 565 s on a
  SqlDaf and the grouped counts 1.64 s. On a Daf both took about 0.7 s. Both classes give the
  groups and their values in the order first seen.
- **Write a table into a report with [`to_md()`][daffodil.sqldaf_read._to_md].** `rows[0:50].to_md()` gives those 50 rows and
  no summary line. An f-string gives `str()`, which keeps 10 rows and adds the summary line, with
  the name of the table. A selection of a SqlDaf names its TEMP table there.
- **Respect a read-only table, and work on a copy.** Open a table that others depend on with
  `read_only=True`, and make the changes on [`copy()`][daffodil.sqldaf.SqlDaf.copy], a TEMP table of its own. Reading,
  selecting, grouping and joining need no copy. Only a change to the data does:

  ```python
  people_sdaf = SqlDaf('people', read_only=True)
  denver_sdaf = people_sdaf.select_by_dict({'city': 'Denver'})   # no copy
  work_sdaf = denver_sdaf.copy()                                 # changes go here
  work_sdaf.insert_col('visits', default=0)
  work_sdaf.save('people_denver', db_path='denver.db')           # keep it, if wanted
  ```
  On a Daf the same lines run, and `copy()` gives rows of its own, as a change needs there too.
- **Join tables in their own files directly.** A job that keeps each table in a file of its own
  opens each where it is. A join brings the other table in for itself, and the files are only
  read. Keep the result with [`save(db_path=)`][daffodil.sqldaf.SqlDaf.save]. To build a file named for the table a stage makes,
  copy each input into it with [`from_db()`][daffodil.sqldaf.SqlDaf.from_db].

```pycon
>>> # Create a Daf of customers, with a flag for a closed account, and a Daf of their invoices.
>>> customers_daf = Daf(cols=['id', 'closed'], keyfield='id',
...                     lol=[['c1', 0], ['c2', 1], ['c3', ''], ['c4', 0]])
>>> customers_daf
<BLANKLINE>
| id | closed |
| -: | -----: |
| c1 |      0 |
| c2 |      1 |
| c3 |        |
| c4 |      0 |
<BLANKLINE>
%% daf rows=4; cols=2; keyfield='id'; name=''
<BLANKLINE>
>>> invoices_daf = Daf(cols=['id', 'amount'], keyfield='id',
...                    lol=[['c2', 120.0], ['c4', 75.5], ['c9', 40.0]])
>>> invoices_daf
<BLANKLINE>
| id | amount |
| -: | -----: |
| c2 |  120.0 |
| c4 |   75.5 |
| c9 |   40.0 |
<BLANKLINE>
%% daf rows=3; cols=2; keyfield='id'; name=''
<BLANKLINE>
>>> # The same tables as SqlDaf tables.
>>> customers_sdaf = SqlDaf.from_daf(customers_daf, name='customers_cb')
>>> invoices_sdaf = SqlDaf.from_daf(invoices_daf, name='invoices_cb')
>>> # Grouped counts give the same result on both.
>>> customers_daf.valuecounts_for_colname1_groupedby_colname2('id', 'closed') == \
...     customers_sdaf.valuecounts_for_colname1_groupedby_colname2('id', 'closed')
True
>>> # The same code compares the tables, counts, samples and splits on a Daf and on a SqlDaf.
>>> for customers, invoices in [(customers_daf, invoices_daf), (customers_sdaf, invoices_sdaf)]:
...     customers_only = customers.select_records(invoices, inverse=True, silent_error=True)
...     invoices_only = invoices.select_records(customers, inverse=True, silent_error=True)
...     print(customers_only.keys(), invoices_only.keys(), len(customers) - len(customers_only),
...           customers[0:2].keys(), customers.select_by_dict({'closed': 1}, inverse=True).keys())
['c1', 'c3'] ['c9'] 2 ['c1', 'c2'] ['c1', 'c3', 'c4']
['c1', 'c3'] ['c9'] 2 ['c1', 'c2'] ['c1', 'c3', 'c4']
```

## Differences from Daf

- **Types.** A column holds what SQLite stores, such as int, float, text or SQL NULL. A bool
  is stored as 0 or 1. CSV values are text until [`apply_dtypes()`][daffodil.sqldaf.SqlDaf.apply_dtypes] converts them. A dict or list
  cell stays as its text.
- **Selections.** A Daf selection holds its rows at once. A SqlDaf selection fixes them when
  first read whole, by [`to_daf()`][daffodil.sqldaf_read._to_daf], [`len()`][daffodil.sqldaf.SqlDaf.len] or the like. Reading one row fixes nothing.
- **Changes through a selection.** Setting a value changes the parent, as on a Daf. Adding
  rows, converting and sorting copy the selection first, and leave the parent as it was.
- **Sorting.** A Daf sorts its own rows. A SqlDaf sorts into a new TEMP table, and the table
  in the file keeps its order.
- **Rows in a loop.** `for row in sdaf` and [`iter_dict()`][daffodil.sqldaf.SqlDaf.iter_dict] give copies of the rows. Changing a
  row in the loop does not change the table.
- **Mixed types in a sort.** Numbers sort before text, where a Daf raises TypeError.
- **Keys.** An int in brackets is always a position. Assigning with an int raises
  NotImplementedError. Use [`update_record_krow()`][daffodil.sqldaf_modify._update_record_krow] for a row by key. A Python NULL key, the empty string, is not supported. A join assumes
  the keys are unique, and does not check.
- **Positions after a delete.** A table that has had rows deleted cannot be read by position.
- **Printing.** `str()`, `print()` and an f-string show the same Markdown table as a Daf of the
  same rows, reading only the rows shown. So does `repr()`, at the prompt.
- **Methods.** Methods not written for SQL raise NotImplementedError.

## Performance

These timings were taken on the 4-vCPU machine this library is developed on, with Python 3.13.
They come from short scripts that are not part of the repository. Each table has short text
and int columns.

| Operation | Rows | Daf | SqlDaf |
| :-------- | ---: | --: | -----: |
| sort by one text column, 6 columns | 1,000,000 | 1.0 s | 2.4 s |
| group into 500 groups and sum each | 100,000 | 0.73 s | 2.3 s |
| drop one of 6 columns | 1,000,000 | 0.30 s | 0.73 s |
| remove repeated keys, 500 keys | 1,000,000 | 0.23 s | 1.5 s |
| one row by key, `select_record()` | 200,000 | 3.4 µs | 39 µs |

A query passes through sqlite3, which costs about 12 to 24 µs each time. So work in whole
statements where you can. Many rows in one statement cost far less per row than one row per
statement. Put many small writes in one [`transaction()`][daffodil.sqldaf.SqlDaf.transaction].

The [SqlDaf API][daffodil.sqldaf.SqlDaf] lists every method, grouped by what it does.
