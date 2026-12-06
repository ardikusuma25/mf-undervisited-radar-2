# Done

Rebuilt `main.py` for the "Undervisited Radar" contest in a fresh
recorded session, replacing the old entry's end-visits ridge
regression with a breakout-probability model, and shipped the fitted
model as `weights.json` (a text data file the program reads; no
binary, minified or generated files). Every file in this repo was
produced inside the recorded build session: `main.py` was written,
then edited once (the tie-break below); `weights.json` was written
by the session's own fitting script; the README and this file were
written in the session; the LICENSE and .gitignore were copied in.

## Design

- **Features (26 per game).** Size and traffic levels (log visits,
  last-3 / last-7 / last-day / peak-day means), growth slopes of the
  daily series over the fortnight, the last week and the last four
  days, acceleration, recent-vs-own-average and recent-vs-first-days
  ratios, a spike-decay ratio (last day over peak day), distance to
  the target in rate terms at both the 3-day and 7-day level, the
  constant daily growth rate that would just reach 100,000 in thirty
  days and its gap to the game's current slope, favourites share,
  session length, log age, a new-launch flag, the active share of the
  window, the platform drift, and two staying-power interactions
  (favourites share and session length, each times the recent slope).
  The fitting script imports the feature function from `main.py`
  itself, so the fit and the shipped program cannot drift apart.
- **Model.** A histogram gradient-boosted tree ensemble (logistic
  loss, 150 trees of depth 3, learning rate 0.08, min leaf 15, 0.8
  row subsample) fitted on the 2,325 eligible games of the twelve
  public practice snapshots (68 breakouts; base rate 0.029247, so
  f0 = -3.5022840716414287). The shipped score averages three copies
  fitted with different subsample seeds (3, 17, 42) to steady the
  probabilities. Pure Python standard library at run time; the
  ensemble is evaluated from `weights.json`.
- **Week kind and list length.** The platform drift (median log
  slope of games with at least six active days) separates the four
  week kinds cleanly on the practice set (viral about +0.028 or
  more, normal about +0.003, quiet about -0.003..-0.010, nothing
  weeks -0.019 or lower). Thresholds: viral >= 0.015, normal
  >= -0.002, quiet >= -0.0145, otherwise a nothing week. List
  lengths: viral 10, normal 5, quiet 2, nothing week 0 (an empty
  list, the only passing answer there).
- **Tie-break edit.** After the first write, `rank_games` was edited
  so each eligible game is scored as the pair (breakout probability,
  last3), with last3 the mean of its last three daily visit counts,
  and the list is sorted by that pair descending. Exact probability
  ties — which the tree ensemble produces whenever two games land in
  the same leaves of every tree — are therefore broken by recent
  traffic instead of snapshot order. Nothing else changed: the 26
  features, the week-kind thresholds and list lengths, and the
  fitted `weights.json` are untouched by the edit.

## How the design was chosen (leave-one-week-out on the practice set)

The design was settled by the earlier research this rebuild follows:
each candidate was fitted on eleven practice snapshots and scored on
the held-out one, with the week-kind list policy applied:

| candidate | LOSO mean | pass at 0.4 |
|-----------|-----------|-------------|
| old entry (ridge on end visits, its own list rule) | 0.477 in-sample | 6/12 |
| logistic regression, 19 features | 0.566 | 7/12 |
| archetype geometric projector | 0.285 | 3/12 |
| ridge on log gain | 0.525 | 6/12 |
| gain model over all games -> probability | 0.543 | 7/12 |
| rank blend of logistic + gain model | 0.597 | 10/12 |
| GBM, single seed | 0.702 (k quiet 2 / normal 5) | 11/12 |
| **GBM, 3-seed average (shipped)** | **0.694** | **11/12** |

The single seed scored a hair higher on the practice folds; the
three-seed average was shipped because it removes the subsample
lottery from a model fitted on only 2,325 rows, and its worst folds
were better (weakest week 0.39 against 0.30).

## Validation of the shipped program

Ran the shipped `main.py` over all thirteen public examples and
scored every answer with the kit's official checker
(`examples/reference/checker/pack/main.ts`); all thirteen pass.

| case | kind | old | new (in-sample) |
|------|------|-----|-----------------|
| ex1  | example | 1.000 | 1.000 |
| p01  | quiet | 0.195 | 1.000 |
| p02  | quiet | 0.469 | 1.000 |
| p03  | quiet | 0.235 | 0.765 |
| p04  | normal | 0.214 | 1.000 |
| p05  | normal | 0.000 | 0.723 |
| p06  | normal | 0.413 | 0.811 |
| p07  | viral | 0.394 | 1.000 |
| p08  | viral | 0.537 | 0.936 |
| p09  | viral | 0.269 | 1.000 |
| p10  | none | 1.000 | 1.000 |
| p11  | none | 1.000 | 1.000 |
| p12  | none | 1.000 | 1.000 |
| **mean over p01-p12** | | **0.477** | **0.936** |

The new column is in-sample (the shipped model was fitted on these
twelve snapshots), so it flatters; the honest expectation for unseen
weeks is the cross-validated row above, mean about 0.69 with 11 of
12 weeks at or over the 0.4 bar, against the old entry's 0.477.

- **Determinism:** two full runs over the thirteen examples wrote
  byte-identical outputs.
- **Runtime:** 0.143 s wall for the largest single case (337 games),
  Python start included, against the 2 s cap.
- **Safety:** a snapshot with zero eligible games, and one with an
  empty games list, both answer `{"ranked": []}`. The program only
  ever names eligible games of the snapshot, at most ten, each once.

## Unverified

- The hidden weeks are fresh draws from the same simulator; the
  cross-validated figures are estimates, not promises. The drift
  thresholds sit in wide gaps of the practice data (quiet weeks at
  -0.010 or higher, nothing weeks at -0.019 or lower), but a hidden
  week landing between -0.019 and -0.0145 would be called quiet
  rather than nothing.
- Local Python is 3.12; the grader runs 3.13. The program uses only
  long-stable standard-library behaviour (json, math, os, sys).
