# Losing streaks in League of Legends (ECE 225A)

In high-elo League of Legends, does losing a game, or a run of games, change how a player does in the next one? Or are streaks just what independent games with player-specific skill would produce anyway?

We study this on the [DraftRec](https://github.com/dojeon-ai/DraftRec) dataset: ranked solo-queue histories of 62,466 high-ranked players (Jun–Sep 2021, about 4.1 million player-games).

## Repository layout

| Path | Contents |
| --- | --- |
| `eda.ipynb` | All analysis code and results (the code submission) |
| `core/` | Shared functions the notebook imports: data loading and history features (`data.py`), test statistics and model fits (`stats.py`) |
| `EXPERIMENTS.md` | Experiment log: data processing, methods, full result tables |
| `script/download_data.py` | Downloads the DraftRec data into `data/` |
| `figures/` | Figures saved by the notebook |
| `data/` | Raw data (git-ignored) |

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python script/download_data.py   # about 16 GB; add --metadata-only to skip the history array
uv run jupyter lab eda.ipynb
```
