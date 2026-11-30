"""Turn downloaded history chunks into one tidy per-(player, game) table.

Feature layout of each history row (data/lol/feature_to_array_idx.json):
  champion [0], role [1], team [2], ban [3:13], win [13], stat [14:57].
win: 4 = Fail, 5 = Win (the player's own team result).
Stats were already standardized by the dataset authors (z-scores).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .matches import CSV_DIR, load_player_games

ROOT = Path(__file__).resolve().parents[2]
CHUNKS = ROOT / "data/raw/hist_chunks"
GAMES = ROOT / "data/processed/games.parquet"

STAT_IDX = json.loads((CSV_DIR / "categorical_ids.json").read_text())["stats"]  # name -> offset
ROLE = {4: "TOP", 5: "JUNGLE", 6: "MIDDLE", 7: "DUO_CARRY", 8: "DUO_SUPPORT"}
TEAM = {4: "BLUE", 5: "RED"}
KEEP_STATS = {
    "kda": "kda_z",
    "goldearned": "gold_z",
    "totaldamagedealttochampions": "dmg_champ_z",
    "visionscore": "vision_z",
    "totalminionskilled": "cs_z",
    "totaldamagetaken": "dmg_taken_z",
    "wardsplaced": "wards_placed_z",
    "visionwardsboughtingame": "ctrl_wards_z",
    "wardskilled": "wards_killed_z",
    "damagedealttoobjectives": "dmg_obj_z",
}


def load_chunks() -> pd.DataFrame:
    frames = []
    for p in sorted(CHUNKS.glob("*_[0-9][0-9][0-9][0-9].npz")):
        z = np.load(p, allow_pickle=False)
        users, lengths, rows = z["users"], z["lengths"], z["rows"]
        user_col = np.repeat(users, lengths)
        idx_col = np.concatenate([np.arange(n) for n in lengths])
        df = pd.DataFrame(
            {
                "user": user_col.astype(np.int32),
                "idx": idx_col.astype(np.int32),
                "champion": rows[:, 0].astype(np.int16),
                "role_id": rows[:, 1].astype(np.int8),
                "team_id": rows[:, 2].astype(np.int8),
                "win_id": rows[:, 13].astype(np.int8),
            }
        )
        stats = rows[:, 14:57]
        for name, col in KEEP_STATS.items():
            df[col] = stats[:, STAT_IDX[name]]
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no chunks in {CHUNKS}")
    return pd.concat(frames, ignore_index=True)


def build() -> pd.DataFrame:
    g = load_chunks()
    g["win"] = (g.win_id == 5).astype(np.int8)
    g["role"] = g.role_id.map(ROLE).fillna("UNK").astype("category")
    g["side"] = g.team_id.map(TEAM).fillna("UNK").astype("category")
    # attach timestamps / match ids for games that appear in the match CSVs
    pg = load_player_games().rename(columns={"hidx": "idx"})
    g = g.merge(pg[["user", "idx", "time", "match_id"]], on=["user", "idx"], how="left")
    g = g.sort_values(["user", "idx"]).reset_index(drop=True)
    # role-normalized KDA: KDA scales differ a lot by role (supports die less, kill less)
    g["kda_rz"] = g.groupby("role", observed=True).kda_z.transform(lambda s: (s - s.mean()) / s.std())
    g = g.drop(columns=["win_id", "role_id", "team_id"])
    GAMES.parent.mkdir(parents=True, exist_ok=True)
    g.to_parquet(GAMES, index=False)
    return g


def load_games() -> pd.DataFrame:
    return pd.read_parquet(GAMES)
