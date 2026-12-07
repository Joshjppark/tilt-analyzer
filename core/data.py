"""Data loading and per-game history features."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from tqdm.auto import tqdm


def load_history(data_dir="data"):
    """Memory-map the history array and return it with the column/label ids we use."""
    data_dir = Path(data_dir)
    history = np.load(data_dir / "user_history.npy", mmap_mode="r")
    features = json.loads((data_dir / "feature_to_array_idx.json").read_text())
    categories = json.loads((data_dir / "categorical_ids.json").read_text())
    schema = {
        "win_col": features["win"][0],
        "kda_col": features["stat"][0] + categories["stats"]["kda"],
        "loss": categories["win"]["Fail"],
        "win": categories["win"]["Win"],
        "pad": categories["win"]["PAD"],
    }
    return history, schema


def load_cohort(history, schema, player_ids=None):
    """One row per valid game, in time order, for each player.

    `segment_start` is True on a player's first game and on the first game after
    a gap, so no history feature is carried across missing games.
    """
    if player_ids is None:
        player_ids = range(history.shape[0])
    users, indices, wins, kdas = [], [], [], []
    for user_id in tqdm(player_ids, desc="Loading players"):
        labels = history[user_id, :, schema["win_col"]]
        valid = np.flatnonzero((labels == schema["win"]) | (labels == schema["loss"]))
        users.append(np.full(valid.size, user_id, dtype=np.int32))
        indices.append(valid.astype(np.int16))
        wins.append((labels[valid] == schema["win"]).astype(np.int8))
        kdas.append(history[user_id, valid, schema["kda_col"]].astype(np.float32))
    cohort = pd.DataFrame({
        "user_id": np.concatenate(users),
        "history_idx": np.concatenate(indices),
        "win": np.concatenate(wins),
        "kda_z": np.concatenate(kdas),
    })
    user, idx = cohort["user_id"].to_numpy(), cohort["history_idx"].to_numpy()
    cohort["segment_start"] = np.r_[True, (user[1:] != user[:-1]) | (np.diff(idx) != 1)]
    return cohort


def segment_first_position(segment_start):
    """For each row, the row position where its segment begins."""
    positions = np.arange(len(segment_start))
    return np.maximum.accumulate(np.where(segment_start, positions, 0))


def add_history_features(cohort, max_lag=3):
    """Add what was known before each game: lost_lag1..max_lag and prior_loss_streak.

    A lag or streak that would reach back past the segment start is missing (NaN).
    The streak is known only once the segment contains an earlier win.
    """
    wins = cohort["win"].to_numpy()
    positions = np.arange(len(wins))
    seg_first = segment_first_position(cohort["segment_start"].to_numpy())
    games_before = positions - seg_first
    for lag in range(1, max_lag + 1):
        lost = np.full(len(wins), np.nan)
        known = games_before >= lag
        lost[known] = 1 - wins[positions[known] - lag]
        cohort[f"lost_lag{lag}"] = lost
    last_win = np.r_[-1, np.maximum.accumulate(np.where(wins[:-1] == 1, positions[:-1], -1))]
    cohort["prior_loss_streak"] = np.where(last_win >= seg_first, positions - last_win - 1, np.nan)
    return cohort


def leave_one_out_mean(values, groups):
    """Each row's group mean with that row left out (NaN for single-row groups)."""
    values = np.asarray(values, dtype=np.float64)
    total = np.bincount(groups, weights=values)[groups]
    count = np.bincount(groups)[groups]
    with np.errstate(divide="ignore", invalid="ignore"):
        return (total - values) / (count - 1)


def add_baseline(df):
    """Logit of each player's win rate over all their other valid games."""
    users = df["user_id"].to_numpy()
    n = np.bincount(users)[users]
    loo = leave_one_out_mean(df["win"], users)
    # Single-game players get NaN here; they never reach the sample.
    with np.errstate(divide="ignore", invalid="ignore"):
        df["baseline"] = logit(np.clip(loo, 0.5 / (n - 1), 1 - 0.5 / (n - 1)))
    return df


def add_kda_baseline(df):
    """Each player's mean standardized KDA over their other valid games."""
    df["kda_baseline"] = leave_one_out_mean(df["kda_z"], df["user_id"].to_numpy())
    return df
