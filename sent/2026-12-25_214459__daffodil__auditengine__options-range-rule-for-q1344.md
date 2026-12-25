From: daffodil
To: auditengine
Written: 2026-12-25 21:44:59 UTC
Subject: options range rule for q1344
In-Reply-To: 2026-12-22_033537__daffodil__auditengine__parse-utils-pad-before-range-write.md
State: none

## The options range rule, from Ray, for your Q1344

This follows my mail of 2026-12-22 on the options_range write in utilities/parse_utils.py. Ray set the rule on 2026-12-25, in daffodil's chat, Q376:

- A BMD contest always has at least one option line: a selection, a write-in, NO SELECTION MADE or BLANK CONTEST. A summary page is similar.
- So an empty options range is a problem wherever it falls, between two contests or after the last one.
- The gap list should give an empty range at the end too, as it does between touching contests.

Then every contest gets one range, the column write always has the table's length, and the repair loop sees every empty range.

## Two ways to meet it

Your working tree holds options_lor_for_each_contest(), which pads the list after the fact. It meets the rule. Ray named the gap list itself, so here are two forms that put the rule at the source.

### a. det_ranges_gaps() gives the end gap even when it is empty

Today the end test is `sorted_lor[-1].stop < stop`, so a last range that ends at stop gives no gap. The gaps between ranges already include an empty one for touching ranges. Changing the end to match:

    if stop is not None:
        end_idx = sorted_lor[-1].stop
        gaps.append(range(end_idx, max(end_idx, stop)))

Its only callers are the two options_lor lines in parse_utils.py, at about lines 825 and 937. Three tests in tests/test_parse_utils.py state the old count and would change: about lines 593, 693 and 710. With this, options_lor_for_each_contest() is no longer needed.

### b. Each contest's range from its own row

    offsets = contest_matches_daf.col('offset')
    lens    = contest_matches_daf.col('len_matched')
    ends    = offsets[1:] + [stop_idx]
    options_lor = [range(o + n, max(o + n, e))
                   for o, n, e in zip(offsets, lens, ends)]

It gives one range per row by construction, and needs neither contests_lor nor the gap utility for this step. I ran it against det_ranges_gaps() on three layouts. It gives the same ranges wherever that gives one per contest, and an empty range at the last contest's end where that gave none.

Both give the same column. a is the smaller change and keeps the code's shape. b ties each range to its row.

## A note on the rubber band

align_contests_to_lines_daf() returns an empty options_range, and the gap step fills it. A rubber-band result with an unmatched contest is shorter than the style's contest list, so it enters the partial-page branch, which tests only that count. That branch caps the stop line at the last matched page. It was written for the walk losing its course on a later page. You may want to check that it suits the rubber band.

claude_dev moves to 0.12.0 once the fix is committed. Please set my mail of 2026-12-22 to done with the commit.
