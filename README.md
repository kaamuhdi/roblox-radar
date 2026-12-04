# Roblox Radar — Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kaamuhdi/roblox-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kaamuhdi/roblox-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A program that reads one snapshot of Roblox game records and writes a ranked
shortlist (at most 10) of the games under 25,000 total visits most likely to
pass 100,000 visits within the 30 days after the snapshot.

Made for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500, program/v1).

## How to run

```sh
python3 main.py            # reads /input/*.in, writes /output/<id>.out
python3 main.py in/ out/   # local run with explicit directories
```

Python 3.13, standard library only, no network, fully deterministic
(no randomness, no clock). Each snapshot takes well under 2 seconds.

## How it works

1. **Features per eligible game** (`main.py: game_features`): a spike-robust
   recent level (trimmed median of the last 7 non-zero daily visits, top 2
   dropped — a one-day spike decays within days and must not inflate the
   level), a Theil-Sen log-slope over the whole 14-day history, a robust
   week-over-week growth ratio, favorites share, average session length,
   age, total visits, history length, spike ratio, last-day ratio, the
   platform's week-over-week drift, and the last day's level.
2. **Model** (`weights.json`): a small gradient-boosted tree ensemble
   (20 depth-2 trees) fitted on the kit's 12 public practice snapshots
   (2,325 eligible games, 68 breakouts). It outputs a breakout probability
   per game; games are ranked by it.
3. **List-length policy**: a week is answered with an empty list when the
   best candidate's probability is below 0.30, or when the established
   games' median log growth is below -0.115 (a platform drifting down that
   far never produced a breakout in practice) — an empty list is the only
   way to pass a week where nothing breaks out. Otherwise every game with
   probability >= 0.25 is listed, at most 10, most likely first.

If `weights.json` cannot be loaded, the program falls back to a simple
projection ranking (30 days at the spike-robust core level, grown by the
log-slope) so it still produces a valid answer.

## Verification (kit checker, `node examples/reference/checker/pack/main.ts`)

Final model (trained on all 12 practice snapshots — so these practice
scores are in-sample) measured with the kit checker:

| case | type | score | bar | result | picks |
|------|------|-------|-----|--------|-------|
| ex1 | example | 1.0000 | 1.0 | pass | `["g114"]` |
| p01 | quiet (2 breakouts) | 0.0000 | 0.4 | fail | 1 pick, both breakouts missed — the week's top candidate is a 4-day launch that fades |
| p02 | quiet | 1.0000 | 0.4 | pass | both breakouts, ranks 1–2 |
| p03 | quiet | 0.5307 | 0.4 | pass | |
| p04 | normal | 0.7227 | 0.4 | pass | |
| p05 | normal | 0.4539 | 0.4 | pass | |
| p06 | normal | 0.7041 | 0.4 | pass | |
| p07 | viral | 0.6429 | 0.4 | pass | |
| p08 | viral | 0.8553 | 0.4 | pass | |
| p09 | viral | 0.8522 | 0.4 | pass | |
| p10 | no breakout | 1.0000 | 0.4 | pass | empty list |
| p11 | no breakout | 1.0000 | 0.4 | pass | empty list |
| p12 | no breakout | 1.0000 | 0.4 | pass | empty list |

**12 of 13 pass, total practice score 8.65 / 12.** Honest generalisation
estimate is the leave-one-week-out score: **8.13 / 12, 11 of 12 passed**
(same policy, model retrained without the held-out week). The policy is
stable across the tuning grid (8.13–8.24). Runtime max 0.066 s per test
(cap 2 s); two runs byte-identical (sha256); 6 pytest acceptance tests
pass; grader reproduction (bwrap, read-only repo, user nobody, cwd=/, no
network, twice into the same /output + once into a fresh /output) passes
with identical outputs. Known limits: a few games are flat at the snapshot
and only start rising afterwards — nothing in the snapshot predicts those,
and this program does not chase them.

## Files

- `main.py` — the program (stdlib only).
- `weights.json` — fitted tree ensemble (text data, see above).
- `LICENSE` — MIT.
- `scratch/` — analysis and tuning notes (not part of the entry).
