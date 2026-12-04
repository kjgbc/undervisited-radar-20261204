# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=undervisited-radar-20261204)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kjgbc/undervisited-radar-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=undervisited-radar-20261204)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kjgbc/undervisited-radar-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=undervisited-radar-20261204)

A deterministic, standard-library-only Python ranker for the make.fun
bounty **“Undervisited Radar: Rank the Next Roblox Breakout”**
(`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`).
Given a snapshot of Roblox game records, it ranks the games under
25,000 total visits most likely to pass 100,000 visits within the
following 30 days.

## The problem

Each case is one JSON snapshot, `{"snapshot_date": ..., "games": [...]}`,
with 240–340 games. Each game carries `id`, `name`, `creator`,
`visits` (total), `favorites`, `avg_session_min`, `days_since_release`
and `daily_visits` (the last 14 days, oldest first). Only games under
25,000 visits may be picked. The answer is a ranked shortlist of at
most 10 game ids, most likely breakout first — or an empty list when
nothing in the week is genuinely on the way up. Scoring is
rank-discounted partial credit per correct pick, with bars of 0.2 /
0.4 / 0.6 on breakout weeks and an empty list required on weeks where
nothing broke out. The program runs isolated, no network, 2 s per
case, and must write byte-identical output across two runs.

## How it works

1. **Features.** For every eligible game: recent level (last-3-day,
   last-7-day and exponentially weighted means), log-linear growth
   slopes over 14 / 10 / 7 days, first-week vs last-week ratio,
   favorites share, session length, age, total visits, spike share,
   smoothness of the log-linear fit (residual std), up-days, recency
   of the peak, and the visits still needed to reach 100,000 relative
   to the recent level. Slopes are shrunk by the game's total volume,
   so a steep slope drawn from a handful of tiny counts counts for
   less than the same slope on hundreds of daily visits. Two
   snapshot-level features (median and 90th-percentile growth slope
   across all games) tell the model what kind of week it is.
2. **Model.** A gradient-boosted tree ensemble (100 depth-2 trees)
   trained on the kit's 12 public practice snapshots — 2,325 eligible
   games, 68 breakouts — whose fitted weights ship as `model.json`
   and are evaluated by a small hand-written tree walker in `main.py`.
   The features that matter most are smooth sustained growth at a
   real volume, a high recent level relative to the visits still
   needed, favorites share and session length; single-day spikes and
   noisy high slopes are discounted.
3. **Selectivity.** Only games whose breakout probability clears a
   calibrated 0.25 threshold are listed, at most 10, best first. On
   the practice snapshots this keeps the list short (typically 0–7
   picks) and returns an empty list on all three no-breakout weeks —
   a program that ranks everything high loses those cases outright.

## Run it

```bash
MAKEFUN_INPUT_DIR=/path/to/inputs MAKEFUN_OUTPUT_DIR=/path/to/outputs python3 main.py
```

Requires Python 3.13, standard library only — no dependencies, no
network. `main.py` reads every `*.in` file from `$MAKEFUN_INPUT_DIR`
(default `/input`) and writes one `{"ranked": [...]}` JSON line per
case with the same stem to `$MAKEFUN_OUTPUT_DIR` (default `/output`).

## Verification

- **Official dev examples, kit checker: 13/13 pass** — ex1 plus all
  12 practice snapshots at their bars (in-sample mean score 0.84;
  leave-one-week-out cross-validation mean 0.63, with all three
  no-breakout weeks correctly empty).
- **Determinism:** two runs over all 13 examples produce
  byte-identical output.
- **Performance:** all 13 examples process in well under a second
  total, far inside the 2 s per-case cap.

## Bounty

- Bounty: https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4
- Prize: $500 USDC (15 paid places), $0 entry fee
- Deadline: 2026-12-07 04:00 CST (2026-12-06T20:00:00Z)

## License

MIT — see [LICENSE](LICENSE).
