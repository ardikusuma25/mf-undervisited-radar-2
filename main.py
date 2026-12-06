#!/usr/bin/env python3
"""Undervisited Radar: rank the small games most likely to break out.

The program reads one snapshot of game records (current visits, a
fortnight of daily visit counts, favourites, average session length and
age) and answers with the eligible games -- those still under 25,000
visits -- that it expects to reach 100,000 total visits within the
thirty days after the snapshot, likeliest first.

The ranking model is a small gradient-boosted tree ensemble fitted
beforehand on the contest's public practice snapshots; its weights
ship beside this file as weights.json (a text data file).  For every
eligible game the program builds twenty-six features out of the raw
record: its size and recent traffic levels, the slope of its daily
traffic over the fortnight, the last week and the last few days, how
its recent days compare with its own average and its first days,
whether its best day has already faded, how far its current rate sits
from the rate the target demands (including the constant growth rate
that would just reach the target), the share of visits that became
favourites, session length, age, and the drift of the whole platform
that week.  The ensemble turns those features into a breakout
probability; the games are ranked by that probability, exact ties
broken by recent traffic -- the mean of the last three days.

The list length follows the kind of week, read off the platform
drift (the median growth slope of the snapshot's games): in a viral
week up to ten games are named, in a normal week five, in a quiet
week two, and in a week sliding as hard as the nothing-broke-out
weeks of the practice set the honest answer is an empty list --
there, any pick scores nothing and an empty list scores full marks.
The ensemble averages three copies of the same model fitted with
different row subsamples, which steadies its probabilities.
"""

import json
import math
import os
import sys

ELIGIBLE_BELOW = 25000

# Week-kind thresholds on the platform drift, and the list length for
# each kind, both settled on the public practice snapshots.
DRIFT_NONE = -0.0145
DRIFT_VIRAL = 0.015
DRIFT_NORMAL = -0.002
PICKS = {"viral": 10, "normal": 5, "quiet": 2, "none": 0}


def log_slope(daily, start=0):
    """Least-squares slope of log daily visits against the day index
    over the days from `start` that saw any visits; None when fewer
    than two such days."""
    points = [(i, math.log(c)) for i, c in enumerate(daily)
              if c > 0 and i >= start]
    if len(points) < 2:
        return None
    n = len(points)
    mean_x = sum(p[0] for p in points) / n
    mean_y = sum(p[1] for p in points) / n
    den = sum((x - mean_x) ** 2 for x, _ in points)
    if den == 0:
        return None
    return sum((x - mean_x) * (y - mean_y) for x, y in points) / den


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def platform_drift(games):
    """Median growth slope across every game in the snapshot with at
    least six active days; zero when no game qualifies."""
    slopes = []
    for game in games:
        daily = game["daily_visits"]
        if sum(1 for c in daily if c > 0) >= 6:
            slope = log_slope(daily)
            if slope is not None:
                slopes.append(slope)
    return median(slopes) if slopes else 0.0


def implied_growth(level, need):
    """The constant daily growth rate at which a game running at
    `level` visits a day would just collect `need` visits over the
    next thirty days."""
    if level <= 0:
        return 1.0
    lo, hi = -0.09, 1.5
    for _ in range(40):
        mid = (lo + hi) / 2.0
        total = sum(level * (1.0 + mid) ** t for t in range(1, 31))
        if total < need:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def game_features(game, drift):
    """The twenty-six model features for one game, in model order."""
    daily = game["daily_visits"]
    n = len(daily)
    visits = game["visits"]
    active = [c for c in daily if c > 0]
    last = daily[-1]
    last3 = sum(daily[-3:]) / 3.0
    last7 = sum(daily[-7:]) / min(7, n)
    whole = sum(daily) / n
    first3 = sum(active[:3]) / len(active[:3]) if active else 0.0

    slope_all = log_slope(daily)
    slope_7 = log_slope(daily, start=n - 7)
    slope_3 = log_slope(daily, start=n - 4)
    if slope_all is None:
        slope_all = 0.0
    if slope_7 is None:
        slope_7 = slope_all
    if slope_3 is None:
        slope_3 = slope_7
    slope_all = max(-0.35, min(0.40, slope_all))
    slope_7 = max(-0.35, min(0.40, slope_7))
    slope_3 = max(-0.35, min(0.40, slope_3))

    peak = max(daily) if daily else 0
    decay = last / peak if peak > 0 else 0.0
    need = 100000 - visits
    need_rate = need / 30.0
    fav_share = game["favorites"] / max(1, visits)
    sess = game["avg_session_min"]
    age = game["days_since_release"]
    implied = implied_growth(max(1.0, last3), need) if need > 0 else -1.0

    return [
        math.log1p(visits),
        math.log1p(last3),
        math.log1p(last7),
        math.log1p(last),
        slope_all,
        slope_7,
        slope_3,
        slope_7 - slope_all,
        math.log(max(0.05, last3 / max(1.0, whole))),
        math.log(max(0.05, last3 / max(1.0, first3))),
        decay,
        math.log(max(0.02, need_rate / max(1.0, last3))),
        fav_share,
        sess,
        math.log(age),
        1.0 if age <= 14 else 0.0,
        len(active) / float(n),
        drift,
        slope_7 * drift * 100.0,
        math.log1p(peak),
        implied,
        implied - slope_7,
        fav_share * slope_7 * 10.0,
        sess * slope_7,
        (last3 / max(1.0, last7)) - 1.0,
        math.log(max(0.02, need_rate / max(1.0, last7))),
    ]


def bin_of(edges, value):
    lo, hi = 0, len(edges)
    while lo < hi:
        mid = (lo + hi) // 2
        if edges[mid] < value:
            lo = mid + 1
        else:
            hi = mid
    return lo


def tree_value(bins, tree):
    node = tree
    while node[0] == "split":
        node = node[3] if bins[node[1]] <= node[2] else node[4]
    return node[1]


def breakout_probability(model, feats):
    """Average breakout probability over the ensemble's models."""
    total = 0.0
    for sub in model["models"]:
        bins = [bin_of(sub["edges"][j], feats[j])
                for j in range(len(feats))]
        score = sub["f0"]
        for tree in sub["trees"]:
            score += sub["lr"] * tree_value(bins, tree)
        total += 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, score))))
    return total / len(model["models"])


def week_kind(drift):
    if drift < DRIFT_NONE:
        return "none"
    if drift >= DRIFT_VIRAL:
        return "viral"
    if drift >= DRIFT_NORMAL:
        return "normal"
    return "quiet"


def rank_games(snapshot, model):
    games = snapshot["games"]
    drift = platform_drift(games)
    scored = []
    for game in games:
        if game["visits"] < ELIGIBLE_BELOW:
            prob = breakout_probability(model,
                                         game_features(game, drift))
            daily = game["daily_visits"]
            last3 = sum(daily[-3:]) / 3.0
            scored.append((prob, last3, game["id"]))
    scored.sort(key=lambda triple: (triple[0], triple[1]), reverse=True)
    count = PICKS[week_kind(drift)]
    return [game_id for _, _, game_id in scored[:count]]


def load_model():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "weights.json"), "r",
              encoding="utf-8") as handle:
        return json.load(handle)


def solve_file(in_path, out_path, model):
    with open(in_path, "r", encoding="utf-8") as handle:
        snapshot = json.load(handle)
    answer = {"ranked": rank_games(snapshot, model)}
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(answer, handle)
        handle.write("\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(name for name in os.listdir(in_dir)
                   if name.endswith(".in"))
    if not names:
        print("no .in file found in %s" % in_dir, file=sys.stderr)
        return 1
    model = load_model()
    for name in names:
        out_name = name[:-len(".in")] + ".out"
        solve_file(os.path.join(in_dir, name),
                   os.path.join(out_dir, out_name), model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
