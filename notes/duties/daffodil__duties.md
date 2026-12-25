# daffodil duties

The standing jobs of the daffodil thread. Read this at startup, after each compaction and on each wake.
The common rules and CLAUDE.md come first. A duty never grants what they forbid.

## Duties of every thread

These were given to all threads on 2026-12-15.

- **Report.** At least once a week, sooner in a busy week, at most once a day. reports.md has the procedure.
- **Questions file.** On each pass, check every open question against the records. Close a question that is
  done or overtaken, with a note saying so, and name it in the next reply. Review every open question before
  each report.
- **Mail.** Check the inbox at the start of each task, with mail_check.py.

## Keeping up the package

These were given on 2026-12-16. They keep daffodil current as a published package.

- **Dependencies.** Once a month, check the packages daffodil uses for new versions and for ends of support.
  That is xlsx2csv, pyjson5 and the optional ones in pyproject.toml, and the dev tools. mkdocs stays below 2,
  since version 2 drops plugins. A change that matters goes to Ray as a question.
- **Python versions.** Once a month, compare the versions CI tests with those Python supports. A version past
  its end of life is a question to Ray about dropping it. A new release is a question about adding it to CI.
- **Releases.** When unreleased work has gathered, or a dependency or Python change needs one, ask Ray whether
  to release. Never release without his word.

## Bugs, issues and pull requests

Not set up yet. Ray, 2026-12-16: a way for users to submit bugs, and a review of them, would be needed if a
community of users forms. It covers the issues and pull requests of raylutz/daffodil.

- Until then, once a month, list the open issues and pull requests, and report any that are done, stale or new.
- A bug found in the code is a test marked xfail, strict, with a reason that starts with BUG. Then a question.

## After each commit

- Run notes/scripts/check_before_push.sh, and commit only if it succeeds.
- Fast-forward claude_dev in /home/daffodil from sql_backing, and push it.
- A hold on claude_dev blocks the next release until it is lifted. See Releasing in CLAUDE.md.
- Tell AuditEngine of a change it may depend on, and add it to notes/next_release_mail.md.
