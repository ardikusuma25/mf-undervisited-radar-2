[![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ardikusuma25/mf-undervisited-radar-2/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ardikusuma25/mf-undervisited-radar-2/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar

A small Python program that reads one snapshot of game records and
ranks the games most likely to break out: the ones still under 25,000
total visits that it expects to reach 100,000 visits within the thirty
days after the snapshot.

## How it works

For every eligible game the program builds twenty-six features from
its record — current size, the traffic of its last three and seven
days and of its single best day, the slope of its daily traffic over
the fortnight, the last week and the last few days, how its recent
days compare with its own average and with its first active days,
whether its best day has already faded, how far its current rate sits
from the rate the target demands (including the constant growth rate
that would just reach the target, and the gap between that rate and
its present one), the share of visits that became favourites, session
length, age, and the drift of the whole platform that week. A
gradient-boosted tree ensemble fitted beforehand on the contest's
public practice snapshots turns those features into a breakout
probability; the ensemble's weights ship as `weights.json`, a text
data file this program reads. The final score averages three copies
of the ensemble fitted with different row subsamples. Games are
ranked by the averaged probability; exact ties are broken by recent
traffic, the mean of the last three days.

The length of the answer follows the kind of week, read off the
platform drift (the median growth slope of the snapshot's games). A
viral week names ten games, a normal week five, a quiet week two. In
a week sliding as hard as the nothing-broke-out weeks of the practice
set the program answers with an empty list: there any pick scores
nothing, and an empty list scores full marks.

## Running it

The program uses only the Python 3 standard library.

    python3 main.py

It reads the single `.in` snapshot file from the input directory and
writes `<same-id>.out` containing `{"ranked": [...]}` into the output
directory. The directories come from the environment variables
`MAKEFUN_INPUT_DIR` and `MAKEFUN_OUTPUT_DIR`, defaulting to `/input`
and `/output`.
