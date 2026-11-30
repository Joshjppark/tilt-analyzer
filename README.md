# tilt-analyzer

Do losses (and losing streaks) change a League of Legends player's next game,
or are streaks just what independent coin flips with player-specific bias look like?
Data: the [DraftRec](https://github.com/dojeon-ai/DraftRec) dataset (high-elo ranked
solo queue, Jun–Sep 2021). See [report/REPORT.md](report/REPORT.md) for the findings.

## Layout

```
src/tilt/remote.py     byte-range reader for the 16 GB user_history.npy on the authors' share
src/tilt/matches.py    match CSVs -> one row per (player, game) with timestamps
src/tilt/build.py      downloaded chunks -> data/processed/games.parquet
src/tilt/stats.py      streaks, fixed-effects LPM, Markov LRTs, within-player permutations
scripts/fetch_history.py      download the non-padded part of each player's history
scripts/build_and_validate.py build the tidy table + sanity checks -> results/validation.json
scripts/run_analysis.py       models, Monte Carlo nulls, power, robustness -> results/
scripts/make_figures.py       results/ -> figures/
scripts/run_extended.py       extended analyses X1-X13 (ANALYSIS_PLAN.md) -> results/extended/
scripts/make_extended_figures.py  results/extended/ -> figures/extended/
tests/                         unit tests for the statistics code
```

## Reproduce

```bash
uv sync
git clone --depth 1 https://github.com/dojeon-ai/DraftRec.git data/external/DraftRec
uv run python scripts/fetch_history.py          # ~0.85 GB, ~35 min; resumable
uv run python scripts/fetch_history.py --min-games 1 --max-games 20 --prefix small --budget-gb 0.2  # remaining players, +93 MB
uv run python scripts/build_and_validate.py
uv run python scripts/run_analysis.py           # ~20 min on 8 cores
uv run python scripts/make_figures.py
uv run python scripts/run_extended.py           # ~50 min on 9 cores
uv run python scripts/make_extended_figures.py
uv run pytest -q
```

## Data notes

- `user_history.npy` is float32 `(62466 players, 1145 slots, 57 features)`; each
  player's real games fill the first slots of their row, the rest is zero padding.
  We fetch only the real rows: 902 MB covers all 62,466 players and 4.15M player-games. Feature layout: champion, role, team, 10 bans,
  win (4 = loss, 5 = win), then 43 stats that the authors already z-scored.
- Match CSVs give a game-start timestamp for ~70-85% of history rows; history order
  is chronological (verified: timestamps strictly increase with history index).
- `data/` is git-ignored.
