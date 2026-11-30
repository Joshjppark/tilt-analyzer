"""Build data/processed/games.parquet from downloaded chunks and run sanity checks.

Writes results/validation.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tilt.build import build  # noqa: E402

RES = ROOT / "results"


def main() -> None:
    g = build()
    RES.mkdir(exist_ok=True)
    v: dict = {}
    v["n_players"] = int(g.user.nunique())
    v["n_games"] = int(len(g))
    v["games_per_player"] = g.groupby("user").size().describe().round(1).to_dict()
    v["overall_win_rate"] = float(g.win.mean())
    v["frac_with_timestamp"] = float(g.time.notna().mean())

    # 1) every match should have 5 winners and 5 losers among the players we hold
    m = g.dropna(subset=["match_id"])
    per = m.groupby("match_id").agg(n=("win", "size"), w=("win", "sum"))
    full = per[per.n == 10]
    v["matches_with_all_10_players"] = int(len(full))
    v["frac_full_matches_5v5_outcome"] = float((full.w == 5).mean())
    # 2) teammates share an outcome, opponents have the opposite one
    side_out = m.groupby(["match_id", "side"], observed=True).win.agg(["min", "max"])
    v["frac_team_outcome_consistent"] = float((side_out["min"] == side_out["max"]).mean())
    # 3) chronology: timestamps increase with history index within each player
    t = g.dropna(subset=["time"]).sort_values(["user", "idx"])
    dt = t.groupby("user").time.diff().dropna()
    v["frac_time_increasing_with_idx"] = float((dt > 0).mean())
    # 4) side balance and role mix
    v["win_rate_by_side"] = g.groupby("side", observed=True).win.mean().round(4).to_dict()
    v["role_share"] = g.role.value_counts(normalize=True).round(4).to_dict()
    # 5) stats look standardized
    v["kda_z_mean_sd"] = [float(g.kda_z.mean()), float(g.kda_z.std())]
    v["corr_win_kda"] = float(np.corrcoef(g.win, g.kda_z)[0, 1])

    (RES / "validation.json").write_text(json.dumps(v, indent=2, default=str))
    print(json.dumps(v, indent=2, default=str))


if __name__ == "__main__":
    main()
