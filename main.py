#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot (JSON) per input file and writes a ranked shortlist of at
most 10 eligible game ids (visits < 25,000) most likely to pass 100,000 total
visits within 30 days after the snapshot.

Usage (as the grader runs it):  python3 main.py
    reads every /input/*.in and writes /output/<id>.out for each.
Local testing:  python3 main.py <input-dir-or-file> <output-dir>

Method
------
For every eligible game we extract 12 features from its 14 daily visit
counts plus its totals (see `game_features`): a spike-robust recent level
(trimmed median of the last 7 non-zero days, top 2 values dropped), a
Theil-Sen log-slope over the whole history, a robust week-over-week growth
ratio, favorites share, session length, age, total visits, history length,
spike ratio, last-day ratio, the platform's week-over-week drift, and the
last day's level.  A small gradient-boosted tree ensemble (20 depth-2
trees, fitted on the kit's 12 public practice snapshots, stored in
weights.json) turns the features into a breakout probability.  Games are
ranked by that probability.

List-length policy (tuned on the practice snapshots, leave-one-week-out):
a week is called "no breakout" -- and answered with an empty list -- when
the best candidate's probability is below 0.30, or when the established
games' median log growth is below -0.115 (a platform drifting down that
far never produced a breakout in practice).  Otherwise we take every game
with probability >= 0.25, at most 10, most likely first.

Everything is deterministic: no randomness, no clock, no network, no
environment dependence.  Standard library only.
"""

import json
import math
import os
import statistics
import sys

# --------------------------------------------------------------------------
# Tunables (chosen on the 12 public practice snapshots, leave-one-week-out)
# --------------------------------------------------------------------------
ELIGIBLE_VISITS = 25000        # a game is eligible when visits < this
MAX_PICKS = 10
EMPTY_MAX_P = 0.30             # best candidate below this -> empty list
PICK_P = 0.25                  # include every game with P >= this
NO_BREAKOUT_MEDLOG = -0.115    # established games' median log growth below
                               # this -> empty list (needs >= 5 such games)

WEIGHTS_FILE = "weights.json"


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
def _median(values):
    return statistics.median(values) if values else 0.0


def _theil_sen_log(nz):
    """Median pairwise slope of log(daily) over the non-zero days."""
    pts = [(i, math.log(v)) for i, v in enumerate(nz)]
    if len(pts) < 2:
        return 0.0
    slopes = []
    for a in range(len(pts)):
        for b in range(a + 1, len(pts)):
            slopes.append((pts[b][1] - pts[a][1]) / (pts[b][0] - pts[a][0]))
    return _median(slopes)


def game_features(game, platform_drift):
    """12 features, in the order the model in weights.json expects."""
    daily = [int(v) for v in game.get("daily_visits") or []]
    visits = int(game.get("visits") or 0)
    nz = [v for v in daily if v > 0]
    n = len(nz)
    if n == 0:
        return [0.0] * 12

    # Spike-robust recent level: median of the last 7 non-zero days with
    # the top values dropped (a one-day spike decays within days and must
    # not inflate the level).
    recent = nz[-7:]
    drop = 2 if len(recent) >= 5 else (1 if len(recent) >= 3 else 0)
    ordered = sorted(recent)
    if drop and len(ordered) > drop:
        ordered = ordered[:-drop]
    core = _median(ordered)

    # Robust growth: recent core level vs the earlier part of the history.
    early = nz[:-7] if n > 7 else nz[:max(1, n // 2)]
    if len(early) >= 3:
        early_core = _median(sorted(early)[:-1])
    else:
        early_core = _median(early)
    growth = core / max(1.0, early_core) if early_core > 0 else 1.0

    # Theil-Sen log-slope over the whole history; short histories are
    # noisy, so shrink the slope towards zero when few days exist.
    slope = _theil_sen_log(nz)
    if n < 5:
        slope *= n / 5.0

    favorites = int(game.get("favorites") or 0)
    fav_ratio = favorites / visits if visits > 0 else 0.0
    session = float(game.get("avg_session_min") or 0.0)
    age = max(1, int(game.get("days_since_release") or 1))
    last_day = daily[-1] if daily else 0
    spike = max(daily) / core if core > 0 else 0.0
    last_ratio = last_day / core if core > 0 else 0.0

    return [
        math.log(core + 1.0),          # 0 log core level
        slope,                         # 1 Theil-Sen log-slope
        math.log(growth),              # 2 log growth ratio
        fav_ratio,                     # 3 favorites share
        session,                       # 4 avg session minutes
        math.log(age),                 # 5 log age
        math.log(visits + 1.0),        # 6 log total visits
        float(n),                      # 7 days of history
        spike,                         # 8 max day / core level
        last_ratio,                    # 9 last day / core level
        platform_drift,                # 10 platform week-over-week drift
        math.log(max(1, last_day) + 1.0),  # 11 log last day
    ]


def platform_drift(games):
    """Total daily visits, second week over first week, over games with a
    full 14-day history.  Falls back to 1.0 (flat) when unmeasurable."""
    first = 0
    second = 0
    for game in games:
        daily = game.get("daily_visits") or []
        if len(daily) < 8:
            continue
        first += sum(daily[:7])
        second += sum(daily[7:])
    if first <= 0:
        return 1.0
    return second / first


def established_medlog(games):
    """Median log growth of established games (visits >= 25,000) with a
    full history; None when too few such games exist to judge the week."""
    values = []
    for game in games:
        if int(game.get("visits") or 0) < ELIGIBLE_VISITS:
            continue
        daily = game.get("daily_visits") or []
        if len(daily) < 8:
            continue
        first = sum(daily[:7])
        second = sum(daily[7:])
        values.append(math.log((second + 1.0) / (first + 1.0)))
    if len(values) < 5:
        return None
    return _median(values)


# --------------------------------------------------------------------------
# Model: small gradient-boosted tree ensemble (weights.json)
# --------------------------------------------------------------------------
def load_model():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, WEIGHTS_FILE)
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data


def model_probability(features, model):
    raw = float(model["init_log_odds"])
    lr = float(model["learning_rate"])
    for tree in model["trees"]:
        node = 0
        while True:
            feat, threshold, left, right, value = tree[node]
            if feat is None:
                raw += lr * float(value)
                break
            node = left if features[feat] <= threshold else right
    if raw >= 0.0:
        return 1.0 / (1.0 + math.exp(-raw))
    exp_raw = math.exp(raw)
    return exp_raw / (1.0 + exp_raw)


def fallback_score(game, platform_drift_value):
    """Simple projection used only if weights.json cannot be loaded:
    visits plus 30 days at the spike-robust core level, grown by the
    Theil-Sen slope.  Returns a projected 30-day total."""
    feats = game_features(game, platform_drift_value)
    core = math.exp(feats[0]) - 1.0
    slope = feats[1]
    if slope > 0.005:
        mult = (math.exp(30.0 * slope) - 1.0) / (30.0 * slope)
    else:
        mult = 1.0
    return int(game.get("visits") or 0) + 30.0 * core * mult


# --------------------------------------------------------------------------
# Ranking
# --------------------------------------------------------------------------
def rank_snapshot(snapshot, model):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    medlog = established_medlog(games)

    eligible = [g for g in games if int(g.get("visits") or 0) < ELIGIBLE_VISITS]
    if not eligible:
        return []

    if model is not None:
        scored = []
        for game in eligible:
            feats = game_features(game, drift)
            scored.append((model_probability(feats, model), str(game.get("id"))))
        scored.sort(key=lambda item: (-item[0], item[1]))
        best_p = scored[0][0]
        if best_p < EMPTY_MAX_P:
            return []
        if medlog is not None and medlog < NO_BREAKOUT_MEDLOG:
            return []
        picks = [gid for p, gid in scored if p >= PICK_P]
        return picks[:MAX_PICKS]

    # Fallback path (weights.json missing): rank by projected total.
    scored = []
    for game in eligible:
        scored.append((fallback_score(game, drift), str(game.get("id"))))
    scored.sort(key=lambda item: (-item[0], item[1]))
    picks = [gid for total, gid in scored if total >= 100000]
    return picks[:MAX_PICKS]


# --------------------------------------------------------------------------
# I/O: /input/<id>.in -> /output/<id>.out
# --------------------------------------------------------------------------
def process_file(in_path, out_path, model):
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_snapshot(snapshot, model)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


def main(argv):
    if len(argv) >= 3:
        in_arg, out_arg = argv[1], argv[2]
    elif len(argv) == 2:
        in_arg, out_arg = argv[1], "/output"
    else:
        in_arg, out_arg = "/input", "/output"

    try:
        model = load_model()
    except Exception as exc:  # weights missing/corrupt: use the fallback
        sys.stderr.write("warning: weights.json unusable (%s); "
                         "using fallback scorer\n" % exc)
        model = None

    if os.path.isfile(in_arg):
        stem = os.path.basename(in_arg)
        if stem.endswith(".in"):
            stem = stem[:-3]
        if out_arg.endswith(".out"):
            jobs = [(in_arg, out_arg)]
            os.makedirs(os.path.dirname(out_arg) or ".", exist_ok=True)
        else:
            jobs = [(in_arg, os.path.join(out_arg, stem + ".out"))]
            os.makedirs(out_arg, exist_ok=True)
    else:
        names = sorted(fn for fn in os.listdir(in_arg) if fn.endswith(".in"))
        jobs = [(os.path.join(in_arg, fn),
                 os.path.join(out_arg, fn[:-3] + ".out")) for fn in names]
        os.makedirs(out_arg, exist_ok=True)

    for in_path, out_path in jobs:
        process_file(in_path, out_path, model)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
