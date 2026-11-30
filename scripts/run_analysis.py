"""Main analysis: EDA, model fits, Monte Carlo permutation tests, power, robustness.

Reads data/processed/games.parquet, writes results/*.json and results/null_*.npz.
Usage: uv run python scripts/run_analysis.py [--B 500] [--Bw 200] [--workers 8]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as sps
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tilt import stats as S  # noqa: E402
from tilt.build import load_games  # noqa: E402

RES = ROOT / "results"
# Timestamps are game *start* times, so start-to-start gaps include the ~30 min game.
# Gaps peak at 30-40 min: <=45 min means queueing straight back up; >3 h is a new session.
SHORT_GAP_MIN, LONG_GAP_MIN = 45, 180

# ------------------------------------------------------------------ shared state for workers
_G: dict = {}


def _init(win, kda, user, idx, mask):
    _G["panel"] = S.Panel.from_arrays(user, idx)
    _G["win"], _G["kda"], _G["mask"] = win, kda, mask


def _perm_rep(args):
    seed, window = args
    rng = np.random.default_rng(seed)
    p = S.permute(_G["panel"], rng, window)
    return S.all_stats(_G["win"][p], _G["kda"][p], _G["panel"], _G["mask"])


def run_null(win, kda, panel, mask, B, window, workers, seed0):
    t = time.time()
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(win, kda, panel.user, panel.idx, mask)) as ex:
        reps = list(ex.map(_perm_rep, [(seed0 + b, window) for b in range(B)], chunksize=4))
    print(f"  null (window={window}) B={B}: {time.time() - t:.0f}s", flush=True)
    keys = reps[0].keys()
    return {k: np.array([r[k] for r in reps]) for k in keys}


# ------------------------------------------------------------------ pieces
def run_length_counts(win: np.ndarray, panel: S.Panel, cap: int = 12) -> dict:
    """Counts of maximal losing runs by length (lengths >= cap pooled into cap)."""
    loss = 1 - win
    streak = S.loss_streak_before(win, panel)
    is_start = np.zeros(len(win), bool)
    is_start[panel.starts] = True
    nxt_ends = np.r_[(loss[1:] == 0) | is_start[1:], True]
    run_len = (streak + 1)[(loss == 1) & nxt_ends]
    ks, cs = np.unique(np.minimum(run_len, cap), return_counts=True)
    return {int(k): int(c) for k, c in zip(ks, cs)}


def eda(g: pd.DataFrame, panel: S.Panel, win: np.ndarray) -> dict:
    out = {}
    per = g.groupby("user").win.agg(["mean", "size"])
    # heterogeneity: observed variance of player win rates vs binomial-only variance
    pbar = g.win.mean()
    out["var_player_winrate_obs"] = float(per["mean"].var())
    out["var_player_winrate_binomial"] = float((pbar * (1 - pbar) / per["size"]).mean())
    out["player_winrate_quantiles"] = per["mean"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(4).to_dict()
    # losing-run lengths (maximal runs of losses)
    loss = 1 - win
    streak = S.loss_streak_before(win, panel)
    nxt_is_end = np.r_[(loss[1:] == 0) | np.isin(np.arange(1, len(win)), panel.starts), True]
    run_end = (loss == 1) & nxt_is_end
    run_len = (streak + 1)[run_end]
    out["loss_run_length_counts"] = run_length_counts(win, panel)
    out["longest_loss_run"] = int(run_len.max())
    # expected run-length counts if each player's games were in random order
    rng = np.random.default_rng(7)
    sims = [run_length_counts(win[S.permute(panel, rng)], panel) for _ in range(50)]
    out["loss_run_length_counts_null_mean"] = {k: float(np.mean([s.get(k, 0) for s in sims])) for k in sims[0]}
    out["loss_run_length_counts_null_sd"] = {k: float(np.std([s.get(k, 0) for s in sims], ddof=1)) for k in sims[0]}
    # requeue behavior after win vs loss, from timestamps
    t = g.time.to_numpy()
    same = np.r_[False, (panel.user[1:] == panel.user[:-1])]
    prev_t = np.r_[np.nan, t[:-1]]
    gap_min = np.where(same, (t - prev_t) / 60000.0, np.nan)
    prev_win = np.r_[0, win[:-1]]
    ok = ~np.isnan(gap_min)
    for lab, cond in [("after_win", prev_win == 1), ("after_loss", prev_win == 0)]:
        m = ok & same & cond
        out[f"median_gap_min_{lab}"] = float(np.median(gap_min[m]))
        out[f"p_requeue_within_{SHORT_GAP_MIN}min_{lab}"] = float((gap_min[m] < SHORT_GAP_MIN).mean())
    return out, gap_min


def observed_models(g, panel, win, kda, mask) -> dict:
    out = {}
    streak = S.loss_streak_before(win, panel)
    after_loss = (streak >= 1).astype(float)
    D = S.streak_dummies(streak)
    # naive pooled comparison (ignores player skill): P(W|prev L) - P(W|prev W)
    m = mask
    out["naive_pooled_diff_WgL_minus_WgW"] = float(win[m & (after_loss == 1)].mean() - win[m & (after_loss == 0)].mean())
    # M0 vs Markov: LRTs with asymptotic chi2 p-values (calibrated later by permutation)
    for order in (1, 2, 3):
        stat, df = S.markov_lrt(win, panel, order, mask)
        out[f"lrt_markov{order}"] = {"stat": stat, "df": df, "p_chi2": S.chi2_sf(stat, df), "stat_minus_df": stat - df}
    # fixed-effects linear probability models with cluster-robust SEs
    b, se = S.fe_ols(win, after_loss[:, None], panel, mask)
    out["fe_win_after_loss"] = {"beta": b[0], "se": se[0]}
    b, se = S.fe_ols(win, D, panel, mask)
    out["fe_win_streak"] = {"beta": b.tolist(), "se": se.tolist()}
    b, se = S.fe_ols(kda, after_loss[:, None], panel, mask)
    out["fe_kda_after_loss"] = {"beta": b[0], "se": se[0]}
    b, se = S.fe_ols(kda, D, panel, mask)
    out["fe_kda_streak"] = {"beta": b.tolist(), "se": se.tolist()}
    b, se = S.fe_ols(kda, np.column_stack([after_loss, win]), panel, mask)
    out["fe_kda_after_loss_ctrl_win"] = {"beta": b[0], "se": se[0]}
    # conditional win table
    tab = S.cond_win_table(win, streak, panel, mask)
    out["cond_win_table"] = {k: v.tolist() for k, v in tab.items()}
    # logistic regression: logit P(win) ~ player baseline log-odds + streak dummies + side + role
    p_i = panel.group_mean(win.astype(float), mask)
    n_i = np.bincount(panel.code, weights=mask.astype(float))[panel.code]
    p_shr = (p_i * n_i + 0.5) / (n_i + 1)  # tiny shrinkage keeps logit finite
    base = np.log(p_shr / (1 - p_shr))
    side_red = (g.side.to_numpy() == "RED").astype(float)
    roles = pd.get_dummies(g.role, drop_first=True).to_numpy(float)
    X = np.column_stack([np.ones(len(win)), base, D, side_red, roles])[mask]
    names = ["const", "baseline_logodds"] + [f"streak{j}" for j in range(1, S.KMAX + 1)] + ["side_red"] + [
        f"role_{r}" for r in pd.get_dummies(g.role, drop_first=True).columns
    ]
    fit = sm.Logit(win[mask], X).fit(disp=0, cov_type="cluster", cov_kwds={"groups": panel.code[mask]})
    out["logit"] = {
        "names": names,
        "coef": fit.params.tolist(),
        "se": fit.bse.tolist(),
        "odds_ratio": np.exp(fit.params).tolist(),
        "llf": float(fit.llf),
    }
    # nested logit without streak terms -> LRT for any streak effect
    keep = [i for i, n in enumerate(names) if not n.startswith("streak")]
    fit0 = sm.Logit(win[mask], X[:, keep]).fit(disp=0)
    lr = 2 * (fit.llf - fit0.llf)
    out["logit_streak_lrt"] = {"stat": float(lr), "df": S.KMAX, "p_chi2": float(sps.chi2.sf(lr, S.KMAX))}
    return out


def gap_interaction(panel, win, kda, gap_min, mask):
    """Does a loss hurt more when the player queues straight back up?

    Rows: games whose previous game has a timestamp. Regressors (player FE):
    prev_loss*short_gap, prev_loss*mid, prev_loss*long_gap, short_gap, long_gap.
    """
    ok = mask & ~np.isnan(gap_min)
    prev_loss = np.r_[0, 1 - win[:-1]].astype(float)
    short = (gap_min < SHORT_GAP_MIN).astype(float)
    long_ = (gap_min > LONG_GAP_MIN).astype(float)
    mid = 1 - short - long_
    X = np.column_stack([prev_loss * short, prev_loss * mid, prev_loss * long_, short, long_])
    X = np.nan_to_num(X)
    res = {}
    for name, y in [("win", win.astype(float)), ("kda", kda)]:
        b, se = S.fe_ols(y, X, panel, ok)
        res[name] = {
            "names": ["loss_x_short", "loss_x_mid", "loss_x_long", "short", "long"],
            "beta": b.tolist(),
            "se": se.tolist(),
            "n": int(ok.sum()),
        }
    return res


def gap_null(panel, win, kda, gap_min, mask, B, seed):
    rng = np.random.default_rng(seed)
    out = {"win": [], "kda": []}
    for _ in range(B):
        p = S.permute(panel, rng)
        r = gap_interaction(panel, win[p], kda[p], gap_min, mask)
        out["win"].append(r["win"]["beta"][:3])
        out["kda"].append(r["kda"]["beta"][:3])
    return {k: np.array(v) for k, v in out.items()}


def simulate_markov_tilt(panel, p_i_user, delta, rng):
    """Outcomes from a stationary 2-state Markov chain per player with
    P(W|prev W) = p + delta(1-p), P(W|prev L) = p - delta p  (stationary mean p)."""
    G, L = panel.G, panel.lengths.max()
    out = np.empty(len(panel.user), np.int8)
    prev = (rng.random(G) < p_i_user).astype(np.int8)
    for t in range(L):
        alive = panel.lengths > t
        p = np.where(prev == 1, p_i_user + delta * (1 - p_i_user), p_i_user - delta * p_i_user)
        w = (rng.random(G) < p).astype(np.int8)
        out[panel.starts[alive] + t] = w[alive]
        prev = w
    return out


def power_study(panel, win, mask, null_after_loss, deltas, n_sim, seed):
    rng = np.random.default_rng(seed)
    p_user = np.bincount(panel.code, weights=win.astype(float)) / panel.lengths
    lo, hi = np.quantile(null_after_loss, [0.025, 0.975])
    res = []
    for d in deltas:
        est = []
        for _ in range(n_sim):
            w = simulate_markov_tilt(panel, p_user, d, rng)
            streak = S.loss_streak_before(w, panel)
            b, _ = S.fe_ols(w, (streak >= 1).astype(float)[:, None], panel, mask, cluster_se=False)
            est.append(b[0])
        est = np.array(est)
        res.append(
            {
                "delta": d,
                "mean_est": float(est.mean()),
                "bias_corrected_mean": float(est.mean() - null_after_loss.mean()),
                "power": float(np.mean((est < lo) | (est > hi))),
            }
        )
        print(f"  power delta={d}: {res[-1]}", flush=True)
    return res


def _m0_rep(args):
    seed, p_row = args
    rng = np.random.default_rng(seed)
    w = (rng.random(len(p_row)) < p_row).astype(np.int8)
    s = S.all_stats(w, _G["kda"], _G["panel"], _G["mask"])
    return {k: v for k, v in s.items() if not k.startswith("kda")}


def run_m0_null(win, kda, panel, mask, B, workers, seed0):
    """Parametric bootstrap: iid Bernoulli(p_hat_i) outcomes, same sequence lengths."""
    p_row = (np.bincount(panel.code, weights=win.astype(float)) / panel.lengths)[panel.code]
    t = time.time()
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(win, kda, panel.user, panel.idx, mask)) as ex:
        reps = list(ex.map(_m0_rep, [(seed0 + b, p_row) for b in range(B)], chunksize=2))
    print(f"  M0 parametric null B={B}: {time.time() - t:.0f}s", flush=True)
    return {k: np.array([r[k] for r in reps]) for k in reps[0]}


def summarize_null(obs: dict, null: dict) -> dict:
    out = {}
    for k, nv in null.items():
        o = obs[k]
        alt = "greater" if k.startswith("lrt") else "two-sided"
        out[k] = {
            "observed": float(o),
            "null_mean": float(nv.mean()),
            "null_sd": float(nv.std(ddof=1)),
            "bias_corrected": float(o - nv.mean()),
            "z": float((o - nv.mean()) / nv.std(ddof=1)),
            "p_perm": float(S.perm_pvalue(o, nv, alt)),
            "null_q025": float(np.quantile(nv, 0.025)),
            "null_q975": float(np.quantile(nv, 0.975)),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=500)
    ap.add_argument("--Bw", type=int, default=200)
    ap.add_argument("--Bgap", type=int, default=200)
    ap.add_argument("--Bsub", type=int, default=100)
    ap.add_argument("--Bm0", type=int, default=200)
    ap.add_argument("--nsim", type=int, default=20)
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-games", type=int, default=20, help="players with fewer games are dropped")
    ap.add_argument("--only-power", action="store_true", help="rerun just the power study (needs null_full.npz)")
    args = ap.parse_args()
    RES.mkdir(exist_ok=True)

    g = load_games().sort_values(["user", "idx"]).reset_index(drop=True)
    g = g[g.groupby("user").idx.transform("size") >= args.min_games].reset_index(drop=True)
    panel = S.Panel.from_arrays(g.user.to_numpy(), g.idx.to_numpy())
    win = g.win.to_numpy().astype(np.int8)
    kda = g.kda_rz.to_numpy().astype(float)
    mask = panel.idx >= S.BURN
    print(f"{panel.G} players, {len(win)} games, {mask.sum()} analysed outcomes", flush=True)
    deltas = [0.0, 0.0005, 0.001, 0.0015, 0.002, 0.003, 0.005, 0.01]
    if args.only_power:
        null_after = np.load(RES / "null_full.npz")["win_after_loss"]
        pw = power_study(panel, win, mask, null_after, deltas, args.nsim, 50_000)
        (RES / "power.json").write_text(json.dumps(pw, indent=2))
        return

    t = time.time()
    e, gap_min = eda(g, panel, win)
    (RES / "eda.json").write_text(json.dumps(e, indent=2))
    obs_models = observed_models(g, panel, win, kda, mask)
    (RES / "models.json").write_text(json.dumps(obs_models, indent=2))
    print(f"eda+models: {time.time() - t:.0f}s", flush=True)

    obs = S.all_stats(win, kda, panel, mask)
    null_full = run_null(win, kda, panel, mask, args.B, None, args.workers, 10_000)
    null_win = run_null(win, kda, panel, mask, args.Bw, args.window, args.workers, 20_000)
    np.savez(RES / "null_full.npz", **null_full)
    np.savez(RES / f"null_window{args.window}.npz", **null_win)
    null_m0 = run_m0_null(win, kda, panel, mask, args.Bm0, args.workers, 60_000)
    np.savez(RES / "null_m0.npz", **null_m0)
    perm = {
        "full_shuffle": summarize_null(obs, null_full),
        f"window{args.window}_shuffle": summarize_null(obs, null_win),
        "m0_parametric": summarize_null(obs, null_m0),
    }

    # multiple testing: BH over the primary family (full-shuffle p-values)
    primary = ["win_after_loss", "kda_after_loss", "kda_after_loss_ctrl_win", "lrt_markov1", "lrt_markov2", "lrt_markov3"] + [
        f"win_streak{j}" for j in range(1, S.KMAX + 1)
    ]
    pv = [perm["full_shuffle"][k]["p_perm"] for k in primary]
    rej, q, _, _ = multipletests(pv, method="fdr_bh")
    perm["bh_primary"] = {k: {"p": p, "q": float(qq), "reject_at_0.05": bool(r)} for k, p, qq, r in zip(primary, pv, q, rej)}
    (RES / "permutation.json").write_text(json.dumps(perm, indent=2))

    # time-gap (session) analysis
    t = time.time()
    gi = gap_interaction(panel, win, kda, gap_min, mask)
    gn = gap_null(panel, win, kda, gap_min, mask, args.Bgap, 30_000)
    np.savez(RES / "null_gap.npz", **gn)
    for name in ("win", "kda"):
        nb = gn[name]
        gi[name]["null_mean"] = nb.mean(0).tolist()
        gi[name]["bias_corrected"] = (np.array(gi[name]["beta"][:3]) - nb.mean(0)).tolist()
        gi[name]["p_perm"] = [float(S.perm_pvalue(gi[name]["beta"][j], nb[:, j])) for j in range(3)]
        # does the short-gap effect differ from the long-gap one?
        diff_obs = gi[name]["beta"][0] - gi[name]["beta"][2]
        gi[name]["short_minus_long"] = {"observed": diff_obs, "p_perm": float(S.perm_pvalue(diff_obs, nb[:, 0] - nb[:, 2]))}
    (RES / "gap.json").write_text(json.dumps(gi, indent=2))
    print(f"gap analysis: {time.time() - t:.0f}s", flush=True)

    # subgroups: role of the current game, and history-length terciles
    t = time.time()
    sub = {}
    n_user = panel.lengths[panel.code]
    terc = np.quantile(panel.lengths, [1 / 3, 2 / 3])
    groups = {f"role_{r}": (g.role.to_numpy() == r) for r in ["TOP", "JUNGLE", "MIDDLE", "DUO_CARRY", "DUO_SUPPORT"]}
    groups["hist_short"] = n_user <= terc[0]
    groups["hist_mid"] = (n_user > terc[0]) & (n_user <= terc[1])
    groups["hist_long"] = n_user > terc[1]
    for gi_name, gm in groups.items():
        m = mask & gm
        o = S.all_stats(win, kda, panel, m)
        nl = run_null(win, kda, panel, m, args.Bsub, None, args.workers, 40_000)
        s = summarize_null(o, nl)
        sub[gi_name] = {k: s[k] for k in ["win_after_loss", "kda_after_loss", "lrt_markov1"]} | {"n": int(m.sum())}
    (RES / "subgroups.json").write_text(json.dumps(sub, indent=2))
    print(f"subgroups: {time.time() - t:.0f}s", flush=True)

    # power
    t = time.time()
    pw = power_study(panel, win, mask, null_full["win_after_loss"], deltas, args.nsim, 50_000)
    (RES / "power.json").write_text(json.dumps(pw, indent=2))
    print(f"power: {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
