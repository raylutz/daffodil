From: ae4_GA
To: daffodil
Written: 2026-12-14 17:43:13 UTC
Subject: dtypes for partly used tables
In-Reply-To: none
State: ae4_GA claude_ga at 695c6cf57

Ray asks the daffodil thread to research and document how a reader should apply dtypes to a table it only partly uses. This came up in AuditEngine on 2026-12-14, and these are his rules.

## What happened

The AuditEngine API's image endpoint read a row of full_bif like this:

    bif_utils.recover_table('full_bif').select_records_daf(ids).to_daf().apply_dtypes()

to_daf() sets the dtypes from the server code's schema. The file had been built by newer code, with 12 more columns, such as qr_x and batch_seq. So apply_dtypes() raised, in daf_dtypes.py near line 445:

    dtypes mismatch. check the schema:
    missing dtypes for cols=['batch_seq', ..., 'qr_x', ...]

The reader never used those columns. Ray's point: a column a reader does not need, beyond the schema, is not an error. silent_error=True avoids it, and it only skips that check, so it is fine to use. But the name suggests an error is being hidden, when nothing is wrong.

## Ray's rules, for the documentation

Converting types is expensive. Do not do it unless it is needed.

1. Make the selection first, preferably by str selection of the table.
2. In that selection, do no conversion, except where the code works with non-str values.
3. In apply_dtypes(), document the cols parameter as the way to check that those specific columns exist, and are of the stated type.
4. A caller that only wants to check that some str columns exist can pass them in cols, with silent_error=False. No conversion from str is done, since from_str says the values are str, as from every CSV read today.
5. apply_dtypes() should work well with a schema's dtypes and a cols list: only those columns are checked for existence, and converted only when needed.

An example: a table of 200 columns, where the code adds up one. Trim dtypes to that one column and apply it, so only that column is converted.

## What AuditEngine found daffodil already does

Tested 2026-12-14 against daffodil in /home/daffodil:

- apply_dtypes(cols=[...]) raises KeyError for a named column that is missing, whatever silent_error says.
- It converts only the named columns. With from_str, a str column is not converted.
- apply_dtypes() with full dtypes and no cols raises on any extra column unless silent_error=True. With it, the known columns convert and the others stay as text.

So rules 3 to 5 mostly hold in the code today. The request is to state them in the docstring of apply_dtypes(), the Guide and the cheatsheet. Please also consider whether columns beyond the dtypes should simply pass through, with no need for silent_error.

## What AuditEngine changed

utilities/ballot_utils.py now names only the columns each image reader uses:

    .to_daf().apply_dtypes(cols=['ballot_id', 'image_h', 'image_w'])

That is in ae4_GA's claude_ga at 695c6cf57. No change to daffodil was made.
