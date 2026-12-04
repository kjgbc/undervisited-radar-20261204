#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one JSON snapshot of Roblox game records per input file
($MAKEFUN_INPUT_DIR/<id>.in, default /input) and writes a ranked
shortlist of at most 10 eligible game ids per output file
($MAKEFUN_OUTPUT_DIR/<id>.out, default /output).

A game is eligible when its total visits are under 25,000.  The ranker
scores each eligible game with a gradient-boosted tree ensemble
(fitted weights in model.json, trained on the kit's 12 public practice
snapshots) over features of its 14-day visit history, favorites share,
session length and age, and keeps only games whose breakout
probability clears a calibrated threshold -- so a week where nothing
is genuinely on the way up yields an empty list instead of guesses.

Standard library only, no network, fully deterministic: ties break by
game id, and the same input always produces the same bytes.
"""

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ELIGIBLE_MAX_VISITS = 25000
MAX_PICKS = 10


def _ols_slope(values):
    """Least-squares slope of log(value + 1) against day index."""
    n = len(values)
    if n < 2:
        return 0.0
    xs = list(range(n))
    mx = sum(xs) / n
    my = sum(values) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, values)) / den


def _resid_std(values):
    """Residual std of the log-linear fit (population std)."""
    n = len(values)
    if n < 2:
        return 0.0
    xs = list(range(n))
    mx = sum(xs) / n
    my = sum(values) / n
    den = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, values)) / den if den else 0.0
    a = my - slope * mx
    return math.sqrt(sum((y - (a + slope * x)) ** 2 for x, y in zip(xs, values)) / n)


def features(game, week_med_slope, week_p90_slope):
    """Feature vector for one game, in the model's feature order."""
    d = [float(x) for x in game.get("daily_visits", [])]
    n = len(d)
    if n == 0:
        d = [0.0]
        n = 1
    ly = [math.log(x + 1.0) for x in d]
    s14 = _ols_slope(ly)
    s7 = _ols_slope(ly[-7:])
    s10 = _ols_slope(ly[-10:])
    last3 = sum(d[-3:]) / 3.0
    last7 = sum(d[-7:]) / 7.0
    first7 = sum(d[:7]) / 7.0
    tot = sum(d)
    mx = max(d)
    wts = [0.5 ** ((n - 1 - i) / 3.0) for i in range(n)]
    ew = sum(w * x for w, x in zip(wts, d)) / sum(wts)
    upd = sum(1 for i in range(n - 6, n) if 0 < i < n and d[i] > d[i - 1])
    visits = float(game.get("visits", 0))
    fav = float(game.get("favorites", 0)) / max(1.0, visits)
    age = int(game.get("days_since_release", 1))
    return {
        "log_last3": math.log(last3 + 1.0),
        "log_last7": math.log(last7 + 1.0),
        "log_ew": math.log(ew + 1.0),
        "slope14": s14,
        "slope7": s7,
        "slope10": s10,
        "log_ratio": math.log((last7 + 1.0) / (first7 + 1.0)),
        "fav": fav,
        "sess": float(game.get("avg_session_min", 0.0)),
        "log_age": math.log(age + 1.0),
        "log_visits": math.log(visits + 1.0),
        "spike": mx / max(1.0, tot),
        "resid": _resid_std(ly),
        "resid7": _resid_std(ly[-7:]),
        "log_tot14": math.log(tot + 1.0),
        "nz": sum(1 for x in d if x > 0) / n,
        "last_ratio": d[-1] / max(1.0, last3),
        "max_ago": (n - 1 - d.index(mx)) / max(1, n - 1),
        "upd7": upd / 6.0,
        "ew_ratio": ew / max(1.0, last7),
        "week_med_slope": week_med_slope,
        "week_p90_slope": week_p90_slope,
        "need": math.log(max(1.0, 100000.0 - visits)),
        "log_need_ratio": math.log(max(1.0, 100000.0 - visits) / max(1.0, last3)),
        "slope_shrunk": s14 * math.sqrt(tot) / (math.sqrt(tot) + 30.0),
        "slope7_shrunk": s7 * math.sqrt(last7 * 7.0) / (math.sqrt(last7 * 7.0) + 20.0),
        "is_new": 1.0 if age <= 5 else 0.0,
        "launch_level": math.log(last3 + 1.0) if age <= 5 else 0.0,
        "near_cap": 1.0 if visits >= 20000 else 0.0,
    }


def week_stats(games):
    """Median and 90th-percentile log-slope across every game in the snapshot."""
    slopes = []
    for game in games:
        d = [math.log(float(x) + 1.0) for x in game.get("daily_visits", [])]
        slopes.append(_ols_slope(d))
    slopes.sort()
    if not slopes:
        return 0.0, 0.0
    return slopes[len(slopes) // 2], slopes[int(0.9 * len(slopes))]


def load_model():
    with open(os.path.join(HERE, "model.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


def predict(model, feat):
    """Tree-ensemble probability: baseline log-odds plus leaf values."""
    x = [feat[name] for name in model["features"]]
    score = model["baseline"]
    for nodes in model["trees"]:
        i = 0
        while True:
            nd = nodes[i]
            if nd["leaf"]:
                score += nd["v"]
                break
            xv = x[nd["f"]]
            if isinstance(xv, float) and math.isnan(xv):
                go_left = nd["mgl"]
            else:
                go_left = xv <= nd["t"]
            i = nd["l"] if go_left else nd["r"]
    return 1.0 / (1.0 + math.exp(-score))


def rank_snapshot(snapshot, model):
    games = snapshot.get("games", []) if isinstance(snapshot, dict) else []
    med, p90 = week_stats(games)
    scored = []
    for game in games:
        try:
            visits = float(game.get("visits", 0))
        except (TypeError, ValueError):
            continue
        if visits >= ELIGIBLE_MAX_VISITS:
            continue
        gid = game.get("id")
        if not isinstance(gid, str):
            continue
        feat = features(game, med, p90)
        scored.append((predict(model, feat), gid))
    # Highest probability first; game id breaks ties deterministically.
    scored.sort(key=lambda item: (-item[0], item[1]))
    threshold = float(model.get("threshold", 0.25))
    return [gid for prob, gid in scored[:MAX_PICKS] if prob >= threshold]


def process(in_path, out_path, model):
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot, model)
    except Exception:
        # Never crash a case: an unreadable snapshot yields an empty list.
        ranked = []
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    model = load_model()
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        process(os.path.join(in_dir, name), os.path.join(out_dir, stem + ".out"), model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
