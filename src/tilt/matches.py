"""Load the DraftRec match CSVs into one row per (player, game)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CSV_DIR = ROOT / "data/external/DraftRec/data/lol"


def load_matches() -> pd.DataFrame:
    dfs = []
    for split in ["train", "val", "test"]:
        df = pd.read_csv(CSV_DIR / f"{split}.csv", index_col=0)
        df["split"] = split
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def load_player_games() -> pd.DataFrame:
    """Columns: user, hidx, time (ms epoch), match_id, pick_slot (1-10, champion-select order)."""
    m = load_matches()
    parts = []
    for k in range(1, 11):
        uv = m[f"User{k}"].str.extract(r"\((\d+), (\d+)\)").astype("int64")
        parts.append(
            pd.DataFrame(
                {"user": uv[0], "hidx": uv[1], "time": m["time"], "match_id": m["match_id"].astype("int64"), "pick_slot": k}
            )
        )
    return pd.concat(parts, ignore_index=True).sort_values(["user", "hidx"]).reset_index(drop=True)
