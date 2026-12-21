# Scratch scripts worth keeping

Saved on 2026-10-06 from a cloud session whose files do not survive. They are one-off tools, not part of the library. Paths inside them point at the old session and may need editing.

- regen_doctest_tables.py: reruns every doctest, takes the real output of table examples and rewrites the docstring, with `<BLANKLINE>` for blank lines. Run it without arguments for a dry run and with `apply` to edit files. It finds each example by its text, because the line numbers from doctest are unreliable for some methods.
- survey_doctests.py: counts doctests and how many print tables.
- build_cheatsheet.py and cheatsheet_content.py: build docsite/cheatsheet.md, with tables made by Daf.to_md(). Edit the content file, then run the build. tests/test_cheatsheet.py runs every snippet and checks the file is current.
- check_before_push.sh: the checks that CI runs, run locally before a push to main: the tests and the doctests on Python 3.10 to 3.13, and the strict docs build. A push to main runs nothing on GitHub.
- mem_by_string_share.py: kept memory of a 1000 x 1000 table in Daffodil and pandas, for 1 to 1000 string columns, with small and large ints.
- bench_build_rows.py: builds a table of 1 str column and some int columns, the pandas way and the Daffodil way, and prints time and memory. The default is 200,000 rows of 10 columns; the Home page uses BENCH_ROWS=1000 BENCH_INTS=999. Its results are on the docs Home page.
- perf_select_by_dict.py and loda_probe.py: timing probes for `select_by_dict()` with a list of dicts.
- mkdocs_rendered_tables.yml: a copy of mkdocs.yml that loads the griffe extension in notes/griffe_blankline_extension.py, so the docs render tables. The extension is not enabled in the real mkdocs.yml.

About 230 other scratch files from the session were not kept. They were probes for single questions, and their results are in the CHANGELOG and in notes/docstring_pass_issues.md.
- build_docs_review.py: writes notes/docs_review/daffodil_docs_for_review.md, all the user docs in one file for a review by another model. It holds a review prompt, the README, and every page of the docs site in nav order, with each API directive replaced by its signature and docstring. Rerun it after the docs change.
- bench_joint_apply_route.py: times `joint_apply()` with a Python function per key against one SQL CASE route per key, on the same task and tables, and prints the time per key. Q350.
- scan_one_cell_writes.py: lists the writes to one cell, `daf[a, b] = value`, in the .py files of given repos, and prints those whose value may be a list or dict. Q373.
- probe_one_cell_writes_sitecustomize.py: a sitecustomize that logs each write of a list, tuple, dict or Daf into one cell, with a count per call site, to the file named by Q373_LOG. Put a copy named sitecustomize.py on PYTHONPATH while another project's tests run. It changes no behavior. Q373.
- scan_range_writes.py: lists the writes to a range, `daf[rows, cols] = value` with a slice or list selector, in the .py files of given repos, and prints those whose value is not a plain literal. Q374.
- probe_range_writes_sitecustomize.py: a sitecustomize that logs each write of a list or Daf to a range of a Daf or a SqlDaf, and each one whose size the Q374 rule refuses, to the file named by Q374_LOG. Put a copy named sitecustomize.py on PYTHONPATH while another project's tests run. It changes no behavior. Q374.
