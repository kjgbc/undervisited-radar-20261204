# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kjgbc/undervisited-radar-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kjgbc/undervisited-radar-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>

An offline program that reads a JSON snapshot of Roblox game records
and ranks the games under 25,000 total visits most likely to pass
100,000 visits within the following 30 days.

## Approach

A gradient-boosted tree ensemble (120 depth-3 trees, logistic loss,
histogram binning, pure Python, no dependencies) fitted on the 12
public practice snapshots shipped with the kit. Each eligible game is
described by 26 features:

- **Growth:** least-squares slopes of log daily visits over 14, 10 and
  7 days, recent-3-day and recent-7-day pace, early-vs-late growth, and
  acceleration (7-day slope minus 14-day slope), which separates steady
  growers from one-day spikes that are already fading.
- **Staying power:** favorites as a share of visits and average session
  length.
- **Shape:** max-day share of the fortnight, residual scatter around
  the log-linear fit, share of non-zero days, last-day ratio, days
  since the biggest day, up-days in the last week, and age in days.
- **Reachability:** log gap to 100,000 visits and the gap relative to
  recent pace (can this game plausibly cover the distance in 30 days?).
- **Week context:** the platform medians of slope, growth and recent
  pace across all eligible games in the snapshot. In a viral week the
  medians drift up; in a quiet week they drift down. The trees use
  them to raise or lower every game's probability at once, which is
  what makes an empty list the right answer on a week where nothing
  breaks out.

Games are ranked by predicted probability; only games at or above the
calibrated threshold of 0.30 are listed, at most 10, with ties broken
by game id so the output is deterministic.

## How to run

```sh
python3 main.py
```

The program reads `$MAKEFUN_INPUT_DIR/<id>.in` (default `/input`) and
writes `$MAKEFUN_OUTPUT_DIR/<id>.out` (default `/output`) as JSON
`{"ranked": [...]}`. It never uses the network, never crashes on a bad
snapshot (it writes an empty list instead), and runs in well under the
2-second cap per case.

## Files

- `main.py` — the program (stdlib only).
- `model.json` — the fitted ensemble: quantile bin edges, 120 trees and
  the 0.30 threshold, produced by training on the 12 practice
  snapshots.
- `README.md` — this file.
- `LICENSE` — MIT.

## Local verification

On the kit's 13 public examples the entry scores 13/13: the brief's
example scores 1.0, the 12 practice snapshots score 0.61–1.0 against
the 0.4 bar, and the three weeks where nothing broke out are answered
with an empty list (1.0).
