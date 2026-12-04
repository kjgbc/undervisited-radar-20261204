#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one JSON snapshot of Roblox game records per input file
($MAKEFUN_INPUT_DIR/<id>.in, default /input) and writes a ranked
shortlist of at most 10 eligible game ids per output file
($MAKEFUN_OUTPUT_DIR/<id>.out, default /output) as {"ranked": [...]}.

Only games with fewer than 25,000 total visits are eligible. The
ranking comes from a small gradient-boosted tree ensemble (model.json,
fitted offline on the 12 public practice snapshots) over features of
each game's 14-day visit history, favorites share, session length and
age. Games whose calibrated breakout probability clears the model's
threshold are ranked likeliest-first; when none clears it the answer
is an empty list, which is the only correct answer on a week where
nothing breaks out.

Stdlib only, no network, no randomness: the same input always yields
the same bytes. A bad snapshot never crashes the run; it yields an
empty list for that file.
"""

import json
import math
import os
import sys

ELIGIBLE_VISITS = 25000
MAX_PICKS = 10
BREAKOUT_TARGET = 100000


def _safe_num(value, default=0.0):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if out != out or out in (float("inf"), float("-inf")):
        return default
    return out


def _mean(values):
    if not values:
        return 0.0
    return sum(values) / len(values)


def _median(values):
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _slope(xs, ys):
    """Least-squares slope of ys against xs (both same length)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = _mean(xs)
    my = _mean(ys)
    num = 0.0
    den = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        num += dx * (y - my)
        den += dx * dx
    if den <= 0.0:
        return 0.0
    return num / den


def features(game):
    """Feature vector for one game record. Order matches model.json."""
    visits = _safe_num(game.get("visits"), 0.0)
    favorites = _safe_num(game.get("favorites"), 0.0)
    session = _safe_num(game.get("avg_session_min"), 0.0)
    age = _safe_num(game.get("days_since_release"), 1.0)
    raw_daily = game.get("daily_visits") or []
    daily = [_safe_num(v, 0.0) for v in raw_daily]
    n = len(daily)
    if n == 0:
        daily = [0.0]
        n = 1

    half = max(1, n // 2)
    first = daily[:half]
    second = daily[half:]
    last3 = daily[-3:]
    last7 = daily[-7:]
    prev3 = daily[-6:-3] if n >= 6 else daily[: max(1, n - 3)]

    mean_all = _mean(daily)
    mean_first = _mean(first)
    mean_second = _mean(second)
    mean_last3 = _mean(last3)
    mean_last7 = _mean(last7)
    mean_prev3 = _mean(prev3)
    last_day = daily[-1]

    log_daily = [math.log1p(v) for v in daily]
    growth_slope = _slope(list(range(n)), log_daily)

    nonzero = sum(1 for v in daily if v > 0)
    first_active = n
    for i, v in enumerate(daily):
        if v > 0:
            first_active = i
            break
    active_days = n - first_active

    ups = 0
    for i in range(1, n):
        if daily[i] > daily[i - 1]:
            ups += 1
    up_frac = ups / (n - 1) if n > 1 else 0.0

    variance = _mean([(v - mean_all) ** 2 for v in daily])
    std = math.sqrt(variance)
    cv = std / (mean_all + 1.0)

    pace30 = 30.0 * mean_last3
    need = (BREAKOUT_TARGET - visits) / (pace30 + 1.0)
    if need < 1.0:
        need = 1.0

    accel = math.log((mean_last3 + 1.0) / (mean_last7 + 1.0))

    return [
        math.log1p(visits),                                  # 0 log visits
        favorites / visits if visits > 0 else 0.0,           # 1 favorites share
        session,                                              # 2 avg session minutes
        math.log1p(age),                                      # 3 log days since release
        math.log1p(last_day),                                 # 4 log last-day visits
        math.log1p(mean_last3),                               # 5 log mean last 3 days
        math.log1p(mean_last7),                               # 6 log mean last 7 days
        math.log1p(mean_first),                               # 7 log mean first half
        math.log((mean_last3 + 1.0) / (mean_first + 1.0)),    # 8 recent vs early growth
        math.log((mean_second + 1.0) / (mean_first + 1.0)),   # 9 second-half vs first-half
        math.log((mean_last3 + 1.0) / (mean_prev3 + 1.0)),    # 10 last 3 vs previous 3
        growth_slope,                                         # 11 log-visit slope per day
        math.log(max(daily) / (_median(daily) + 1.0)),        # 12 spike vs median
        math.log((last_day + 1.0) / (mean_last7 + 1.0)),      # 13 last day vs last week
        nonzero / n,                                          # 14 fraction of active days
        cv,                                                   # 15 day-to-day volatility
        up_frac,                                              # 16 fraction of rising days
        math.log1p(visits + pace30),                          # 17 projected total at flat pace
        math.log(need),                                       # 18 log pace-multiple needed
        math.log1p(active_days),                              # 19 log days since first visit
        math.log((mean_second + 1.0) / (mean_last7 + 1.0)),   # 20 second half vs last week
        accel,                                                # 21 last-3-days acceleration
    ]


def snapshot_context(per_game_feats):
    """Week-level context shared by every game in a snapshot: the
    platform's median growth. In a viral week the whole platform drifts
    up and growing games grow faster; in a week where nothing breaks
    out the platform drifts down. The same three numbers are appended
    to every game's feature vector so the trees can gate their
    confidence on the kind of week they are looking at."""
    if not per_game_feats:
        return [0.0, 0.0, 0.0]
    med_slope = _median([f[11] for f in per_game_feats])
    med_growth = _median([f[9] for f in per_game_feats])
    med_pace = _median([f[5] for f in per_game_feats])
    return [med_slope, med_growth, med_pace]


FEATURE_NAMES = [
    "log_visits",
    "fav_share",
    "session_min",
    "log_age",
    "log_last_day",
    "log_last3",
    "log_last7",
    "log_first_half",
    "growth_recent_early",
    "growth_second_first",
    "growth_last3_prev3",
    "log_slope",
    "log_spike_ratio",
    "log_last_vs_week",
    "nonzero_frac",
    "cv",
    "up_frac",
    "log_projected_flat",
    "log_need_multiple",
    "log_active_days",
    "log_second_vs_week",
    "accel_last3_vs_week",
    "ctx_med_slope",
    "ctx_med_growth",
    "ctx_med_pace",
]


def _sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def _tree_predict(tree, feats):
    node = tree
    while isinstance(node, list):
        # Split convention (matches fit.py's quantile bins): a value goes
        # left only when strictly below the threshold, so a value exactly
        # on a bin edge goes right, as it did during training.
        if feats[node[0]] < node[1]:
            node = node[2]
        else:
            node = node[3]
    return float(node)


def load_model():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "model.json")
    with open(path, "r", encoding="utf-8") as handle:
        model = json.load(handle)
    if model.get("features") != FEATURE_NAMES:
        raise ValueError("model.json features do not match main.py")
    return model


def fallback_score(feats):
    """Heuristic used only if model.json cannot be loaded: rank by how
    close the game's recent pace gets it to 100k visits, tempered by
    favorites share and session length."""
    log_need = feats[18]
    fav = feats[1]
    session = feats[2]
    slope = feats[11]
    return -log_need + 2.0 * fav + 0.05 * session + 2.0 * slope


def rank_snapshot(snapshot, model):
    games = snapshot.get("games")
    if not isinstance(games, list):
        return []
    scored = []
    if model is not None:
        baseline = float(model["baseline"])
        trees = model["trees"]
        rate = float(model.get("learning_rate", 1.0))
        threshold = float(model["threshold"])
        # First pass: per-game features for every eligible game, so the
        # week-level context can be computed from the whole snapshot.
        rows = []
        for game in games:
            try:
                if not isinstance(game, dict):
                    continue
                visits = _safe_num(game.get("visits"), 0.0)
                if visits >= ELIGIBLE_VISITS:
                    continue
                rows.append((str(game.get("id", "")), features(game)))
            except Exception:
                continue
        context = snapshot_context([feats for _, feats in rows])
        for gid, feats in rows:
            try:
                full = feats + context
                raw = baseline
                for tree in trees:
                    raw += rate * _tree_predict(tree, full)
                prob = _sigmoid(raw)
                if prob >= threshold:
                    scored.append((prob, gid))
            except Exception:
                continue
    else:
        for game in games:
            try:
                if not isinstance(game, dict):
                    continue
                visits = _safe_num(game.get("visits"), 0.0)
                if visits >= ELIGIBLE_VISITS:
                    continue
                feats = features(game)
                scored.append((fallback_score(feats), str(game.get("id", ""))))
            except Exception:
                continue
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [gid for _, gid in scored[:MAX_PICKS]]
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in scored[:MAX_PICKS]]


def process_file(in_path, out_path, model):
    try:
        with open(in_path, "r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        ranked = rank_snapshot(snapshot, model)
    except Exception:
        ranked = []
    try:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
    except Exception:
        pass
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"ranked": ranked}, separators=(",", ":")))
        handle.write("\n")


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        model = load_model()
    except Exception:
        model = None
    try:
        names = sorted(os.listdir(input_dir))
    except Exception:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(input_dir, name)
        out_path = os.path.join(output_dir, name[:-3] + ".out")
        try:
            process_file(in_path, out_path, model)
        except Exception:
            try:
                with open(out_path, "w", encoding="utf-8") as handle:
                    handle.write('{"ranked":[]}\n')
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
