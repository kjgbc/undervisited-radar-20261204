# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=undervisited-radar-20261204)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kjgbc/undervisited-radar-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=undervisited-radar-20261204)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kjgbc/undervisited-radar-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=undervisited-radar-20261204)

An offline program that reads one JSON snapshot of Roblox game records
and ranks the under-visited games (under 25,000 total visits) most
likely to pass 100,000 visits within the following 30 days.

## The problem

Each snapshot holds 240–340 games with 14 days of daily visits,
favorites, average session length and age. Only games under 25,000
visits may be picked, at most 10, likeliest first. Scoring is
rank-discounted: a correct pick earns more the higher it sits, and
every wrong pick costs — listing extra games dilutes the score. Weeks
where nothing breaks out are passed **only** by an empty list, so a
program that ranks everything high loses points. The snapshots are
simulated weeks of four kinds (quiet, normal, viral, nothing broke
out), and the kind of week is not written in the data — it has to be
read from the platform-wide drift.

## Approach

A gradient-boosted tree ensemble (120 depth-3 trees, logistic loss,
fitted in pure Python on the 12 public practice snapshots) over 25
features per game:

- **Trajectory:** log daily-visit slope, recent-vs-early growth, last-3
  vs previous-3 days, second-half vs first-half, last-day vs last-week
  mean, and last-3-day acceleration.
- **Staying power:** favorites share and average session length — the
  signals the simulation gives for a game that keeps its players.
- **Shape:** spike-vs-median ratio (one-day spikes fade), day-to-day
  volatility, fraction of rising days, fraction of active days, and
  days since first visit.
- **Reachability:** log visits, log age, projected total at the recent
  pace, and the log multiple of the current pace still needed to reach
  100,000 visits.
- **Week context:** the snapshot's median slope, median growth and
  median recent pace across all eligible games. This is what lets the
  model tell a quiet week from a week where nothing breaks out: in the
  practice data the no-breakout weeks sit at a negative median growth
  while quiet weeks sit clearly positive, so the trees gate their
  confidence on the kind of week they are looking at.

Games are ranked by calibrated breakout probability; only games at or
above the threshold (0.30) are listed, so a quiet week yields an empty
list. Ties break by game id, so the output is fully deterministic.

## Verification (kit checker, all 13 public examples)

| example | score | bar | result |
|---|---|---|---|
| ex1 | 1.0000 | 1 | pass — `{"ranked": ["g114"]}` |
| p01 | 0.6131 | 0.4 | pass |
| p02 | 0.6131 | 0.4 | pass |
| p03 | 1.0000 | 0.4 | pass |
| p04 | 0.7227 | 0.4 | pass |
| p05 | 0.8319 | 0.4 | pass |
| p06 | 0.8626 | 0.4 | pass |
| p07 | 1.0000 | 0.4 | pass |
| p08 | 0.9216 | 0.4 | pass |
| p09 | 0.9364 | 0.4 | pass |
| p10 | 1.0000 | 0.4 | pass — empty list |
| p11 | 1.0000 | 0.4 | pass — empty list |
| p12 | 1.0000 | 0.4 | pass — empty list |

**13/13 pass.** Mean score over the nine breakout weeks: 0.8335.
The threshold sits in the middle of a flat plateau (0.25–0.34 all give
the same in-sample result), and on the no-breakout weeks the highest
game probability is 0.042 — far below the 0.30 threshold, so the empty
list there is not a knife-edge call. Leave-one-snapshot-out
cross-validation (train on 11 weeks, test the held-out week) passes
10/12 at the 0.4 bar, which is the honest out-of-sample expectation
for the hidden weeks; the hidden bars are 0.2/0.4/0.6 mixed, so the
lower bars are easier than the 0.4 used here.

Two runs over the same input produce byte-identical output.

## How to run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

For each `<id>.in` in the input directory it writes `<id>.out`
containing `{"ranked": [...]}`. Python 3.13, standard library only,
no network, no randomness. A malformed snapshot yields an empty list
for that file instead of crashing the run. `model.json` holds the
fitted ensemble (baseline, feature list, threshold, trees) and is read
from the same directory as `main.py`.

## Files

- `main.py` — the entrypoint: features, ensemble scoring, ranking.
- `model.json` — fitted weights and threshold (generated by `fit.py`
  during the build; the build script itself is not shipped).
- `README.md` — this file.
- `LICENSE` — MIT.
