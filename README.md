# Roblox Radar — Rank the Next Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kaamuhdi/roblox-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kaamuhdi/roblox-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A make.fun entry for **"Undervisited Radar: Rank the Next Roblox Breakout"**:
given one snapshot of Roblox games, rank the under-25,000-visit games most
likely to pass 100,000 total visits within the next 30 days.

## How it works

`main.py` (Python 3.13, stdlib only) scores every eligible game with 16
features and a random forest (100 trees, depth 8) fitted on the 12 public
practice snapshots:

- **Growth:** robust level (median daily visits), last-3-days ratio,
  last-7-days log slope, Theil–Sen log slope, week-over-week ratio,
  last-day ratio — a real breakout grows steadily, not in one spike.
- **Feasibility:** the ratio of the current level to the daily rate still
  needed to reach 100k in 30 days (a tiny game needs an extreme rate).
- **Staying power:** favorites share and average session length.
- **Spike guard:** max/median daily visits penalises one-day spikes that
  fade within days.
- **Week type:** the snapshot-level platform drift (median log growth of
  established ≥25k-visit games) tells viral weeks from quiet ones.

**List policy.** Rank games with breakout probability ≥ 0.20, at most 10.
Return an empty list when no game clears the floor, or when the platform
drift is clearly negative (drift < −0.115 with ≥ 20 established games) —
an empty list is the only answer that passes a no-breakout week.

## Practice results (kit checker, in-sample)

| case | score | bar | case | score | bar |
|------|------:|----:|------|------:|----:|
| ex1  | 1.0000 | 1.0 | p07 | 0.8512 | 0.4 |
| p01  | 0.6131 | 0.4 | p08 | 0.9364 | 0.4 |
| p02  | 1.0000 | 0.4 | p09 | 0.9364 | 0.4 |
| p03  | 0.7654 | 0.4 | p10 | 1.0000 | 0.4 |
| p04  | 0.7751 | 0.4 | p11 | 1.0000 | 0.4 |
| p05  | 0.6369 | 0.4 | p12 | 1.0000 | 0.4 |
| p06  | 0.9084 | 0.4 | | | |

**13/13 pass, total 10.42/12 in-sample.** The honest generalisation
estimate is leave-one-week-out with the shipped ranking code: **8.43/12,
11/12 pass** (only the hardest quiet week, p01, misses the 0.4 bar there).
Model choice (RandomForest 100 trees depth 8 vs gradient boosting,
logistic regression, ExtraTrees) was made by that same leave-one-week-out
score — the forest wins because its finer probabilities (1/100 steps)
rank ties less arbitrarily.

## Run it

```sh
python3 main.py /path/to/input /path/to/output   # every *.in -> *.out
python3 main.py p01                              # /input/p01.in -> /output/p01.out
python3 main.py                                  # /input -> /output
```

Deterministic: two runs over the same inputs are byte-identical. About
40 ms per snapshot including interpreter start (cap: 2 s). No network,
no clock, no randomness.

## Files

- `main.py` — the program (stdlib only; reads `weights.json` next to it).
- `weights.json` — the fitted forest (100 trees, JSON text).
- `README.md` — this file.
- `LICENSE` — MIT.
