#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100,000
total visits within 30 days after the snapshot.

Usage: python3 main.py [input_dir] [output_dir]
  - With two args: read every *.in in input_dir, write *.out to output_dir.
  - With one arg (a case id): read /input/<id>.in, write /output/<id>.out.
  - With no args: read /input, write /output (the grader's layout).

Offline, stdlib only, fully deterministic: no randomness, no clock, no
network. A small random-forest model (100 trees, fitted on the 12 public
practice snapshots, chosen by leave-one-week-out scoring with the shipped
ranking code) turns 16 per-game features into a breakout probability; the
snapshot-level platform drift decides when the week is too weak to pick
anything at all (an empty list is the only way to pass a no-breakout week).
"""

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(HERE, "weights.json")

FEATURE_NAMES = [
    "log_level", "req_ratio", "last3_ratio", "last7_log_slope",
    "theil_sen", "wow_ratio", "last_day_ratio", "spike_ratio",
    "fav_share", "session", "log_age", "log_visits",
    "platform_drift", "log_last", "cv", "days_active",
]


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return float(s[m])
    return (s[m - 1] + s[m]) / 2.0


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _lin_slope(ys):
    """Least-squares slope of ys against x = 0..len-1."""
    n = len(ys)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = _mean(ys)
    num = 0.0
    den = 0.0
    for i, y in enumerate(ys):
        dx = i - mx
        num += dx * (y - my)
        den += dx * dx
    return num / den if den else 0.0


def _theil_sen_log_slope(active):
    """Median pairwise slope of log1p(daily visits): robust growth trend."""
    ys = [math.log1p(max(0, v)) for v in active]
    n = len(ys)
    if n < 2:
        return 0.0
    slopes = []
    for i in range(n):
        yi = ys[i]
        for j in range(i + 1, n):
            slopes.append((ys[j] - yi) / (j - i))
    return _median(slopes)


def platform_drift(games):
    """Median log growth (last week vs first week) of established games:
    full 14-day history and >= 25,000 visits. Positive = viral-leaning
    platform, negative = quiet/no-breakout-leaning platform."""
    vals = []
    for g in games:
        d = g.get("daily_visits") or []
        if len(d) < 14 or g.get("visits", 0) < 25000:
            continue
        first = _mean(d[:7])
        last = _mean(d[7:])
        if first > 0 and last > 0:
            vals.append(math.log(last / first))
    return _median(vals) if vals else 0.0


def count_established(games):
    n = 0
    for g in games:
        d = g.get("daily_visits") or []
        if len(d) >= 14 and g.get("visits", 0) >= 25000:
            n += 1
    return n


def game_features(game, drift):
    """16 features for one game. `drift` is the snapshot-level value."""
    d = list(game.get("daily_visits") or [])
    age = max(1, int(game.get("days_since_release", 1)))
    # Days before release are 0; only the last `age` entries are real history.
    active = d[-min(len(d), age):] if d else []
    if not active:
        active = [0]
    visits = max(0, int(game.get("visits", 0)))

    level = _median(active)
    req_rate = (100000.0 - visits) / 30.0
    req_ratio = level / req_rate if req_rate > 0 else 0.0

    k3 = active[-3:]
    last3_ratio = (_mean(k3) / level) if level > 0 else 0.0
    last7 = active[-7:]
    last7_slope = _lin_slope([math.log1p(max(0, v)) for v in last7])
    ts = _theil_sen_log_slope(active)

    half = len(active) // 2
    first_half = active[:half] if half else active
    second_half = active[half:] if half else active
    m_first = _mean(first_half)
    m_second = _mean(second_half)
    wow = (m_second / m_first) if m_first > 0 else 0.0

    last_day_ratio = (active[-1] / level) if level > 0 else 0.0
    spike_ratio = (max(active) / level) if level > 0 else 0.0
    fav_share = game.get("favorites", 0) / visits if visits > 0 else 0.0
    session = float(game.get("avg_session_min", 0.0))
    mean_active = _mean(active)
    cv = 0.0
    if mean_active > 0 and len(active) > 1:
        var = _mean([(v - mean_active) ** 2 for v in active])
        cv = math.sqrt(var) / mean_active

    return [
        math.log1p(level),          # 0 log_level
        req_ratio,                  # 1 required-rate ratio
        last3_ratio,                # 2 last-3-days ratio
        last7_slope,                # 3 last-7-days log slope
        ts,                         # 4 Theil-Sen log slope
        wow,                        # 5 week-over-week ratio
        last_day_ratio,             # 6 last-day ratio
        spike_ratio,                # 7 spike ratio (penalises 1-day spikes)
        fav_share,                  # 8 favorites share (staying power)
        session,                    # 9 avg session minutes
        math.log(age),              # 10 log age
        math.log1p(visits),         # 11 log visits
        drift,                      # 12 platform drift
        math.log1p(active[-1]),     # 13 log last-day visits
        cv,                         # 14 coefficient of variation
        float(len(active)),         # 15 days of real history
    ]


def load_weights():
    with open(WEIGHTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def predict_proba(feats, w):
    """Model probability. Two kinds are supported, named by weights.json:
    - "rf": RandomForest — mean of the trees' leaf class-1 fractions.
    - "gbm": gradient boosting — init + lr * sum(tree values), sigmoid."""
    kind = w.get("kind", "gbm")
    if kind == "rf":
        total = 0.0
        for tree in w["trees"]:
            feat = tree["feature"]
            thr = tree["threshold"]
            left = tree["left"]
            right = tree["right"]
            val = tree["value"]
            node = 0
            while left[node] != -1:
                if feats[feat[node]] <= thr[node]:
                    node = left[node]
                else:
                    node = right[node]
            total += val[node]
        return total / len(w["trees"]) if w["trees"] else 0.0
    raw = float(w["init"])
    lr = float(w.get("learning_rate", 0.1))
    for tree in w["trees"]:
        feat = tree["feature"]
        thr = tree["threshold"]
        left = tree["left"]
        right = tree["right"]
        val = tree["value"]
        node = 0
        while left[node] != -1:
            if feats[feat[node]] <= thr[node]:
                node = left[node]
            else:
                node = right[node]
        raw += lr * val[node]
    if raw >= 0:
        return 1.0 / (1.0 + math.exp(-raw))
    e = math.exp(raw)
    return e / (1.0 + e)


def rank_snapshot(snapshot, w):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    n_est = count_established(games)
    floor = float(w.get("floor", 0.20))
    drift_thr = float(w.get("drift_threshold", -0.115))
    drift_min = int(w.get("drift_min_established", 20))

    scored = []
    for g in games:
        if int(g.get("visits", 0)) >= 25000:
            continue
        feats = game_features(g, drift)
        scored.append((predict_proba(feats, w), str(g["id"])))
    if not scored:
        return []
    scored.sort(key=lambda t: (-t[0], t[1]))
    best = scored[0][0]
    # No convincing candidate, or a clearly weakening platform: an empty
    # list is the only answer that passes a no-breakout week.
    if best < floor:
        return []
    if n_est >= drift_min and drift < drift_thr:
        return []
    return [gid for p, gid in scored if p >= floor][:10]


def process(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        snapshot = json.load(f)
    w = load_weights()
    ranked = rank_snapshot(snapshot, w)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}) + "\n")


def main(argv):
    if len(argv) >= 3:
        in_dir, out_dir = argv[1], argv[2]
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
        for name in names:
            case = name[:-3]
            process(os.path.join(in_dir, name),
                    os.path.join(out_dir, case + ".out"))
    elif len(argv) == 2:
        case = argv[1]
        process(os.path.join("/input", case + ".in"),
                os.path.join("/output", case + ".out"))
    else:
        names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
        for name in names:
            case = name[:-3]
            process(os.path.join("/input", name),
                    os.path.join("/output", case + ".out"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
