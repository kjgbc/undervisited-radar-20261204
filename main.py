#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games under 25k visits most likely
to pass 100k visits in the next 30 days.

Offline, stdlib only, deterministic. Reads one JSON snapshot per input
file from $MAKEFUN_INPUT_DIR (default /input) and writes a ranked
shortlist of at most 10 eligible game ids as JSON {"ranked": [...]} to
$MAKEFUN_OUTPUT_DIR (default /output).

Model: a small gradient-boosted tree ensemble (depth-3 trees, logistic
loss, histogram binning) fitted on the 12 public practice snapshots.
Its weights live in model.json next to this file. A calibrated
probability threshold decides how many games to list; on quiet weeks
every game's probability sits below it and the answer is an empty list.
"""

import json
import math
import os
import sys

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "model.json")
INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
MAX_VISITS = 25000
TARGET_VISITS = 100000
MAX_PICKS = 10


def _log(x):
    return math.log(x + 1.0)


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _slope(ys):
    """Least-squares slope of ys against 0..n-1."""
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


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def game_features(game, ctx):
    """Feature vector for one game. ctx holds the snapshot-level
    week-context medians (filled in by the caller); entries that the
    context revision adds live at the end of the list."""
    dv = [max(0, int(v)) for v in game.get("daily_visits") or []]
    n = len(dv)
    if n == 0:
        dv = [0]
        n = 1
    lv = [_log(v) for v in dv]
    visits = max(0, int(game.get("visits", 0)))
    favorites = max(0, int(game.get("favorites", 0)))
    session = float(game.get("avg_session_min", 0.0) or 0.0)
    age = max(1, int(game.get("days_since_release", 1)))

    slope_all = _slope(lv)
    slope10 = _slope(lv[-10:])
    slope7 = _slope(lv[-7:])
    pace3 = _mean(lv[-3:])
    pace7 = _mean(lv[-7:])
    first7 = _mean(lv[:7])
    last7 = _mean(lv[-7:])
    early_late = last7 - first7

    fav_share = favorites / visits if visits > 0 else 0.0
    age_log = math.log(age)

    total = sum(dv)
    max_share = (max(dv) / total) if total > 0 else 0.0

    # Residual scatter of the log series around its linear fit.
    mx = (n - 1) / 2.0
    my = _mean(lv)
    resid = 0.0
    for i, y in enumerate(lv):
        fit = my + slope_all * (i - mx)
        resid += (y - fit) ** 2
    resid_rmse = math.sqrt(resid / n)

    nonzero = sum(1 for v in dv if v > 0) / n
    mean_daily = total / n
    last_ratio = dv[-1] / mean_daily if mean_daily > 0 else 0.0

    imax = 0
    for i, v in enumerate(dv):
        if v > dv[imax]:
            imax = i
    days_since_max = (n - 1) - imax

    up_days = 0
    start = max(1, n - 7)
    for i in range(start, n):
        if dv[i] > dv[i - 1]:
            up_days += 1

    gap = TARGET_VISITS - visits
    log_gap = math.log(gap) if gap > 0 else 0.0
    pace3_raw = _mean(dv[-3:])
    reach = math.log(gap / (pace3_raw * 30.0 + 1.0)) if gap > 0 else -9.0

    log_visits = _log(visits)
    last3_share = sum(dv[-3:]) / total if total > 0 else 0.0
    log_last = _log(dv[-1])
    var = _mean([(v - mean_daily) ** 2 for v in dv])
    cv = math.sqrt(var) / mean_daily if mean_daily > 0 else 0.0
    growth_log = _log(dv[-1]) - _log(dv[0])

    # Acceleration: how much faster the last week grows than the whole
    # fortnight. A one-day spike that is already fading has a high
    # slope7 but a flat or falling slope_all, so this turns negative.
    accel = slope7 - slope_all

    feats = [
        slope_all,      # 0
        slope10,        # 1
        slope7,         # 2
        pace3,          # 3
        pace7,          # 4
        early_late,     # 5
        fav_share,      # 6
        session,        # 7
        age_log,        # 8
        max_share,      # 9
        resid_rmse,     # 10
        nonzero,        # 11
        last_ratio,     # 12
        days_since_max, # 13
        float(up_days), # 14
        log_gap,        # 15
        reach,          # 16
        log_visits,     # 17
        last3_share,    # 18
        log_last,       # 19
        cv,             # 20
        growth_log,     # 21
        accel,          # 22
    ]
    # Week-context features: the platform medians across all eligible
    # games in this snapshot. In a viral week the medians drift up and
    # growing games grow faster; in a quiet week they drift down. The
    # trees use them to raise or lower every game's probability at
    # once, which is what makes an empty list the right answer on a
    # week where nothing breaks out.
    if ctx is not None:
        feats.extend([ctx[0], ctx[1], ctx[2]])  # 23, 24, 25
    else:
        feats.extend([0.0, 0.0, 0.0])
    return feats


def snapshot_features(games):
    """Per-game features plus the week-context medians computed across
    all eligible games in this snapshot."""
    eligible = [g for g in games
                if isinstance(g, dict)
                and isinstance(g.get("visits"), (int, float))
                and g["visits"] < MAX_VISITS]
    base = {}
    for g in eligible:
        base[g["id"]] = game_features(g, None)
    if base:
        med_slope = _median([f[0] for f in base.values()])
        med_growth = _median([f[5] for f in base.values()])
        med_pace = _median([f[4] for f in base.values()])
    else:
        med_slope = med_growth = med_pace = 0.0
    ctx = (med_slope, med_growth, med_pace)
    out = {}
    for g in eligible:
        out[g["id"]] = game_features(g, ctx)
    return out, ctx


def load_model():
    with open(MODEL_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _bin_value(value, edges):
    """Bin index of value under the fitted quantile edges."""
    lo, hi = 0, len(edges)
    while lo < hi:
        mid = (lo + hi) // 2
        if value <= edges[mid]:
            hi = mid
        else:
            lo = mid + 1
    return lo


def predict_proba(feats, model):
    edges = model["bin_edges"]
    binned = [_bin_value(feats[i], edges[i]) for i in range(len(feats))]
    total = model["base_score"]
    for tree in model["trees"]:
        node = tree
        while True:
            if isinstance(node[0], float):
                total += node[0]
                break
            _, feat, thr, left, right = node
            if binned[feat] <= thr:
                node = left
            else:
                node = right
    prob = 1.0 / (1.0 + math.exp(-total)) if total > -700 else 0.0
    return prob


def rank_snapshot(data, model):
    games = data.get("games") if isinstance(data, dict) else None
    if not isinstance(games, list):
        return []
    feats, _ctx = snapshot_features(games)
    scored = []
    for gid, f in feats.items():
        p = predict_proba(f, model)
        scored.append((p, gid))
    scored.sort(key=lambda t: (-t[0], t[1]))
    threshold = model.get("threshold", 0.30)
    ranked = [gid for p, gid in scored if p >= threshold][:MAX_PICKS]
    return ranked


def process_file(in_path, out_path, model):
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        ranked = rank_snapshot(data, model)
    except Exception:
        ranked = []
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked},
                            separators=(",", ":")) + "\n")


def main():
    try:
        model = load_model()
    except Exception:
        model = None
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    try:
        names = sorted(os.listdir(INPUT_DIR))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(INPUT_DIR, name)
        out_path = os.path.join(OUTPUT_DIR, name[:-3] + ".out")
        if model is None:
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write('{"ranked":[]}\n')
            continue
        process_file(in_path, out_path, model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
