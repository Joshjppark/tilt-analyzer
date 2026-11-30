"""Extended analyses from ANALYSIS_PLAN.md (items X1-X13).

Reads data/processed/games.parquet, writes data/processed/games_ext.parquet (derived columns)
and results/extended/*.json.

Every statistic that involves a player's own lagged outcome is calibrated against within-player
reshuffles (same engine as scripts/run_analysis.py): bias-corrected = observed - null mean.

Usage:
  uv run python scripts/run_extended.py                    # everything
  uv run python scripts/run_extended.py --only x04,x06     # selected items
  uv run python scripts/run_extended.py --quick            # tiny B, smoke test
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
from scipy import optimize
from scipy.special import expit, gammaln, logit, logsumexp, xlogy
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tilt import stats as S  # noqa: E402
from tilt.build import load_games  # noqa: E402

RES = ROOT / "results/extended"
EXT = ROOT / "data/processed/games_ext.parquet"
TZ_OFFSET_H = 9  # activity trough at 21-23 UTC = 06-08 KST, consistent with the Korean server
SESSION_BREAK_MIN = 120  # start-to-start gap above this starts a new session
RZ_SOURCE = ["gold_z", "dmg_champ_z", "vision_z", "cs_z", "dmg_taken_z", "wards_placed_z", "ctrl_wards_z", "wards_killed_z", "dmg_obj_z"]
GAP_BINS = [0, 35, 45, 60, 90, 180, 480, 1440, np.inf]
WORKERS = 9


# =================================================================== data
def prepare() -> None:
    """Derived per-game columns, computed once on every downloaded player."""
    t0 = time.time()
    g = load_games().sort_values(["user", "idx"]).reset_index(drop=True)
    for col in RZ_SOURCE:
        g[col.replace("_z", "_rz")] = g.groupby("role", observed=True)[col].transform(lambda s: (s - s.mean()) / s.std())
    u = g.user.to_numpy()
    t = g.time.to_numpy(float)
    same = np.r_[False, u[1:] == u[:-1]]
    g["gap"] = np.where(same, (t - np.r_[np.nan, t[:-1]]) / 60000.0, np.nan)
    g["hour_local"] = np.floor((t / 3.6e6 + TZ_OFFSET_H) % 24)
    # position within session: 1 after a break > SESSION_BREAK_MIN, +1 per game; unknown if any gap since is unknown
    gap = g.gap.to_numpy()
    pos = np.arange(len(g))
    brk = gap > SESSION_BREAK_MIN
    unk = np.isnan(gap)
    last_brk = np.maximum.accumulate(np.where(brk, pos, -1))
    last_unk = np.maximum.accumulate(np.where(unk, pos, -1))
    g["sess_pos"] = np.where(last_brk > last_unk, pos - last_brk + 1, np.nan)
    # match-level features from complete 5v5 matches
    m = g.loc[g.match_id.notna(), ["match_id", "side", "gold_z"]].copy()
    m["blue"] = (m.side == "BLUE").astype(int)
    sz = m.groupby("match_id").blue.agg(["size", "sum"])
    comp = sz.index[(sz["size"] == 10) & (sz["sum"] == 5)]
    tg = m[m.match_id.isin(comp)].groupby(["match_id", "blue"]).gold_z.sum().unstack()
    tg.columns = ["gold_red", "gold_blue"]
    g = g.merge(tg, left_on="match_id", right_index=True, how="left")
    own = np.where(g.side == "BLUE", g.gold_blue, g.gold_red)
    opp = np.where(g.side == "BLUE", g.gold_red, g.gold_blue)
    g["gdiff"] = own - opp  # team gold difference (in units of one player's gold SD)
    g["glen"] = g.gold_blue + g.gold_red  # total gold in the match: proxy for game length
    g["complete_match"] = g.match_id.isin(comp)
    g = g.drop(columns=["gold_red", "gold_blue"])
    # main champion = most-played champion over the player's history
    cnt = g.groupby(["user", "champion"]).size()
    main = cnt.groupby(level=0).idxmax().map(lambda x: x[1])
    g["is_main"] = (g.champion.to_numpy() == main.reindex(g.user).to_numpy()).astype(np.int8)
    n = g.groupby("user").idx.transform("size").to_numpy()
    g["n_games"] = n
    g["half"] = (g.idx.to_numpy() >= n // 2).astype(np.int8)
    g["idx_in_half"] = g.idx.to_numpy() - g.half.to_numpy() * (n // 2)
    g = g.sort_values(["user", "idx"]).reset_index(drop=True)
    g.to_parquet(EXT, index=False)
    print(f"prepare: {len(g)} rows, {g.user.nunique()} players, {time.time() - t0:.0f}s", flush=True)


class Ctx:
    """Aligned per-game arrays for one analysis sample, sorted by (user, idx)."""

    def __init__(self, cols: dict, burn: int = S.BURN, meta: dict | None = None):
        self.cols = cols
        self.burn = burn
        self.panel = S.Panel.from_arrays(cols["user"], cols["idx"])
        self.mask = cols["idx"] >= burn
        self.meta = meta or {}
        self._cache: dict = {}

    def get(self, k: str, p: np.ndarray | None = None) -> np.ndarray:
        v = self.cols[k]
        return v if p is None else v[p]

    def subset(self, rows: np.ndarray, newuser: np.ndarray) -> "Ctx":
        cols = {k: v[rows] for k, v in self.cols.items()}
        cols["user"] = newuser
        return Ctx(cols, self.burn, self.meta)


def load_ctx(min_games: int = 20, burn: int = S.BURN) -> Ctx:
    g = pd.read_parquet(EXT)
    g = g[g.n_games >= min_games].reset_index(drop=True)
    cols = {
        "user": g.user.to_numpy(np.int64),
        "idx": g.idx.to_numpy(np.int64),
        "win": g.win.to_numpy(np.int8),
        "kda": g.kda_rz.to_numpy(float),
        "gap": g.gap.to_numpy(float),
        "hour_local": g.hour_local.to_numpy(float),
        "sess_pos": g.sess_pos.to_numpy(float),
        "gdiff": g.gdiff.to_numpy(float),
        "glen": g.glen.to_numpy(float),
        "champion": g.champion.to_numpy(np.int64),
        "is_main": g.is_main.to_numpy(np.int8),
        "half": g.half.to_numpy(np.int64),
        "idx_in_half": g.idx_in_half.to_numpy(np.int64),
        "match_id": g.match_id.to_numpy(float),
        "side_blue": (g.side == "BLUE").to_numpy(),
        "role_code": g.role.cat.codes.to_numpy(np.int64),
    }
    for col in RZ_SOURCE:
        cols[col.replace("_z", "_rz")] = g[col.replace("_z", "_rz")].to_numpy(float)
    loss = g.win == 0
    meta = {
        "gdiff_cuts": np.nanquantile(g.gdiff[loss], [1 / 3, 2 / 3]),
        "glen_cuts": np.nanquantile(g.glen[loss], [1 / 3, 2 / 3]),
        "kda_cut": float(np.nanmedian(g.kda_rz[loss])),
    }
    return Ctx(cols, burn, meta)


def lag(x: np.ndarray, panel: S.Panel, k: int = 1) -> np.ndarray:
    """x shifted by k games within player (NaN where the player has < k earlier games)."""
    out = np.full(len(x), np.nan)
    if k > 0:
        out[k:] = x[:-k]
        out[panel.idx < k] = np.nan
    else:
        k = -k
        out[:-k] = x[k:]
        nxt_same = np.r_[panel.user[k:] == panel.user[:-k], np.zeros(k, bool)]
        out[~nxt_same] = np.nan
    return out


def within(code: np.ndarray, G: int):
    cnt = np.bincount(code, minlength=G).astype(float)
    cnt[cnt == 0] = 1.0
    return lambda v: v - (np.bincount(code, weights=v, minlength=G) / cnt)[code]


def fe(y, X, panel, mask):
    X = np.atleast_2d(np.asarray(X, float).T).T if np.ndim(X) == 1 else np.asarray(X, float)
    return S.fe_ols(np.asarray(y, float), X, panel, mask, cluster_se=False)[0]


# =================================================================== Monte Carlo engine
_W: dict = {}


def _winit(min_games: int, burn: int) -> None:
    _W["c"] = load_ctx(min_games, burn)


def bootstrap_ctx(c: Ctx, rng: np.random.Generator) -> Ctx:
    G = c.panel.G
    pick = rng.integers(0, G, G)
    lens = c.panel.lengths[pick]
    offs = np.repeat(c.panel.starts[pick] - np.r_[0, np.cumsum(lens)[:-1]], lens)
    rows = offs + np.arange(lens.sum())
    return c.subset(rows, np.repeat(np.arange(G), lens))


def _wtask(task):
    fn, seed, mode, kw = task
    c = _W["c"]
    rng = np.random.default_rng(seed)
    if mode == "boot":
        return FNS[fn](bootstrap_ctx(c, rng), None, **kw)
    window = None if mode == "perm" else int(mode[1:])
    return FNS[fn](c, S.permute(c.panel, rng, window), **kw)


def mc(fn: str, B: int, seed0: int, min_games: int = 20, burn: int = S.BURN, mode: str = "perm", **kw) -> dict:
    t = time.time()
    tasks = [(fn, seed0 + b, mode, kw) for b in range(B)]
    with ProcessPoolExecutor(WORKERS, initializer=_winit, initargs=(min_games, burn)) as ex:
        reps = list(ex.map(_wtask, tasks, chunksize=max(1, B // (WORKERS * 4))))
    print(f"    {fn} {mode} B={B}: {time.time() - t:.0f}s", flush=True)
    return {k: np.array([r[k] for r in reps]) for k in reps[0]}


def summarize(obs: dict, null: dict, greater: tuple = ()) -> dict:
    out = {}
    for k, nv in null.items():
        o = float(obs[k])
        sd = float(nv.std(ddof=1)) if len(nv) > 1 else float("nan")
        alt = "greater" if k in greater else "two-sided"
        out[k] = {
            "observed": o,
            "null_mean": float(nv.mean()),
            "null_sd": sd,
            "bias_corrected": o - float(nv.mean()),
            "z": (o - float(nv.mean())) / sd if sd > 0 else float("nan"),
            "p_perm": float(S.perm_pvalue(o, nv, alt)),
        }
    return out


def save(name: str, obj) -> None:
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
        raise TypeError(type(o))

    (RES / f"{name}.json").write_text(json.dumps(obj, indent=2, default=conv))


# =================================================================== X1 conditional logit + jackknife
def clogit_binary(y, x, code, G, mask, iters: int = 30):
    """Conditional (fixed-effects) logit with one binary regressor, exact likelihood.

    Within a player with k wins in n games, m1 of them with x = 1, the number j of wins among the
    x = 1 games follows Fisher's noncentral hypergeometric distribution with odds e^beta, so the
    conditional likelihood needs only (n, k, m1, s = sum y*x) per player. Newton-Raphson.
    Returns (beta, robust_se).
    """
    yv, xv, cv = y[mask].astype(float), x[mask].astype(float), code[mask]
    n = np.bincount(cv, minlength=G)
    k = np.rint(np.bincount(cv, weights=yv, minlength=G)).astype(int)
    m1 = np.rint(np.bincount(cv, weights=xv, minlength=G)).astype(int)
    s = np.bincount(cv, weights=yv * xv, minlength=G)
    keep = (k > 0) & (k < n) & (m1 > 0) & (m1 < n)
    n, k, m1, s = n[keep], k[keep], m1[keep], s[keep]
    m0 = n - m1
    jlo, jhi = np.maximum(0, k - m0), np.minimum(m1, k)
    order = np.argsort(jhi)
    blocks = []
    for ch in np.array_split(order, max(1, len(order) // 2000)):
        J = jhi[ch].max() + 1
        j = np.arange(J)[None, :]
        ok = (j >= jlo[ch, None]) & (j <= jhi[ch, None])
        jj = np.where(ok, j, 0)
        kj = np.where(ok, k[ch, None] - j, 0)
        lw = (
            gammaln(m1[ch, None] + 1) - gammaln(jj + 1) - gammaln(m1[ch, None] - jj + 1)
            + gammaln(m0[ch, None] + 1) - gammaln(kj + 1) - gammaln(m0[ch, None] - kj + 1)
        )
        blocks.append((np.where(ok, lw, -np.inf), j.astype(float), s[ch]))
    beta = 0.0
    for _ in range(iters):
        score = info = 0.0
        for lw, j, sb in blocks:
            a = lw + j * beta
            w = np.exp(a - logsumexp(a, axis=1, keepdims=True))
            ej = (w * j).sum(1)
            score += (sb - ej).sum()
            info += ((w * j * j).sum(1) - ej**2).sum()
        step = score / info
        beta += step
        if abs(step) < 1e-10:
            break
    meat = 0.0
    for lw, j, sb in blocks:
        a = lw + j * beta
        w = np.exp(a - logsumexp(a, axis=1, keepdims=True))
        meat += ((sb - (w * j).sum(1)) ** 2).sum()
    return float(beta), float(np.sqrt(meat) / info)


def half_panel(c: Ctx) -> S.Panel:
    if "hp" not in c._cache:
        c._cache["hp"] = S.Panel.from_arrays(c.cols["user"] * 2 + c.cols["half"], c.cols["idx_in_half"])
    return c._cache["hp"]


def st_clogit(c: Ctx, p):
    win = c.get("win", p).astype(float)
    pl = np.nan_to_num(1 - lag(win, c.panel))
    out = {}
    m5 = c.mask
    out["clogit_burn5"] = clogit_binary(win, pl, c.panel.code, c.panel.G, m5)[0]
    m1 = c.cols["idx"] >= 1
    out["clogit_full"] = clogit_binary(win, pl, c.panel.code, c.panel.G, m1)[0]
    out["fe_full"] = fe(win, pl, c.panel, m1)[0]
    hp = half_panel(c)
    plh = np.nan_to_num(1 - lag(win, hp))
    half = c.cols["half"]
    mh = c.cols["idx_in_half"] >= 1
    cl_h, fe_h = [], []
    for h in (0, 1):
        mm = mh & (half == h)
        cl_h.append(clogit_binary(win, plh, hp.code, hp.G, mm)[0])
        fe_h.append(fe(win, plh, hp, mm)[0])
    out["clogit_jackknife"] = 2 * out["clogit_full"] - np.mean(cl_h)
    out["fe_jackknife"] = 2 * out["fe_full"] - np.mean(fe_h)
    return out


def x01(B, quick):
    c = load_ctx(20)
    obs = st_clogit(c, None)
    win = c.cols["win"].astype(float)
    pl = np.nan_to_num(1 - lag(win, c.panel))
    b, se = clogit_binary(win, pl, c.panel.code, c.panel.G, c.mask)
    null = mc("st_clogit", B, 110_000)
    res = summarize(obs, null)
    res["clogit_burn5_se_robust"] = se
    res["note"] = (
        "clogit_* are log-odds ratios (after loss vs after win); multiply by ~0.25 for probability. "
        "Jackknife = split-panel (Dhaene & Jochmans 2015): 2*full - mean(first-half, second-half). "
        "fe_* are linear-probability coefficients. Full/jackknife use rows with >= 1 earlier game."
    )
    save("x01_clogit_jackknife", res)
    return res


# =================================================================== X2 heterogeneity in tilt
def st_hetero(c: Ctx, p, min_cell: int = 10):
    win = c.get("win", p).astype(float)
    pw = lag(win, c.panel)
    m = c.cols["idx"] >= 1
    code, G = c.panel.code, c.panel.G
    aw, al = m & (pw == 1), m & (pw == 0)
    nW = np.bincount(code[aw], minlength=G).astype(float)
    wW = np.bincount(code[aw], weights=win[aw], minlength=G)
    nL = np.bincount(code[al], minlength=G).astype(float)
    wL = np.bincount(code[al], weights=win[al], minlength=G)
    ok = (nW >= min_cell) & (nL >= min_cell)
    pW, pL = wW[ok] / nW[ok], wL[ok] / nL[ok]
    d = pL - pW
    s2 = pL * (1 - pL) / nL[ok] + pW * (1 - pW) / nW[ok]
    w = 1 / (1 / nL[ok] + 1 / nW[ok])
    pi = (wW[ok] + wL[ok]) / (nW[ok] + nL[ok])
    ln = np.log(nW[ok] + nL[ok])

    def wmean(x):
        return float((w * x).sum() / w.sum())

    def wcorr(x, y):
        mx, my = wmean(x), wmean(y)
        return float(wmean((x - mx) * (y - my)) / np.sqrt(wmean((x - mx) ** 2) * wmean((y - my) ** 2)))

    dbar = wmean(d)
    out = {
        "mean_delta": dbar,
        "var_delta": wmean((d - dbar) ** 2),
        "mean_sampling_var": wmean(s2),
        "excess_var": wmean((d - dbar) ** 2) - wmean(s2),
        "corr_delta_skill": wcorr(d, pi),
        "corr_delta_logn": wcorr(d, ln),
    }
    terc = np.quantile(pi, [1 / 3, 2 / 3])
    for lab, sel in [("low", pi <= terc[0]), ("mid", (pi > terc[0]) & (pi <= terc[1])), ("high", pi > terc[1])]:
        out[f"mean_delta_skill_{lab}"] = float((w[sel] * d[sel]).sum() / w[sel].sum())
    # main role (most frequent role) of each player
    rc = c.cols["role_code"]
    R = rc.max() + 1
    role_cnt = np.zeros((G, R))
    np.add.at(role_cnt, (code, rc), 1)
    main_role = role_cnt.argmax(1)[ok]
    for r in range(R):
        sel = main_role == r
        if sel.sum() > 50:
            out[f"mean_delta_role{r}"] = float((w[sel] * d[sel]).sum() / w[sel].sum())
    out["n_players"] = float(ok.sum())
    return out


def x02(B, quick):
    c = load_ctx(20)
    obs = st_hetero(c, None)
    null = mc("st_hetero", B, 120_000)
    res = summarize(obs, null, greater=("excess_var",))
    tau2 = res["excess_var"]["bias_corrected"]
    dbc = res["mean_delta"]["bias_corrected"]
    res["tau_sd_of_true_tilt"] = float(np.sqrt(tau2)) if tau2 > 0 else 0.0
    if tau2 > 0:
        from scipy.stats import norm

        res["share_players_negative_delta_if_normal"] = float(norm.cdf(-dbc / np.sqrt(tau2)))
    res["role_codes"] = dict(enumerate(pd.read_parquet(EXT, columns=["role"]).role.cat.categories))
    res["note"] = (
        "delta_i = P(win | prev loss) - P(win | prev win) per player (players with >= 10 games after each). "
        "excess_var = weighted variance of delta_i minus mean sampling variance; bias-corrected excess "
        "estimates tau^2, the variance of players' true tilt. Correlations are bias-corrected by the null."
    )
    save("x02_tilt_heterogeneity", res)
    return res


# =================================================================== X3 out-of-sample prediction
def x03(B, quick):
    c = load_ctx(30)
    panel, code, G = c.panel, c.panel.code, c.panel.G
    win = c.cols["win"].astype(float)
    n_i = panel.lengths[code]
    train = c.cols["idx"] < np.floor(0.8 * n_i)
    test = ~train
    pbar = win[train].mean()
    W = np.bincount(code, weights=win * train, minlength=G)
    N = np.bincount(code, weights=train.astype(float), minlength=G)
    ph = W / N
    tau2 = ph.var() - (pbar * (1 - pbar) / N).mean()
    a = pbar * (1 - pbar) / tau2 - 1
    p0u = (W + a * pbar) / (N + a)
    p0 = p0u[code]
    prev = lag(win, panel)
    prevL = (prev == 0).astype(float)
    streak = S.loss_streak_before(win.astype(np.int8), panel)
    D = S.streak_dummies(streak)
    gap = c.cols["gap"]
    short, long_ = gap < 45, gap > 180
    midg = (~short) & (~long_) & ~np.isnan(gap)
    Xg = np.column_stack([prevL * short, prevL * midg, prevL * long_, prevL * np.isnan(gap), short, long_, np.isnan(gap)]).astype(float)
    mtr = train & (c.cols["idx"] >= S.BURN)
    # train-only estimates and their train-only permutation nulls
    rng = np.random.default_rng(3)
    est = {"delta": fe(win, prevL, panel, mtr)[0], "streak": fe(win, D, panel, mtr), "gap": fe(win, Xg, panel, mtr)[:4]}
    nulls = {k: [] for k in est}
    for _ in range(B):
        r = rng.random(len(win))
        p = np.lexsort((r, test, code))  # shuffle train games among themselves
        wp = win[p]
        pl_p = (lag(wp, panel) == 0).astype(float)
        nulls["delta"].append(fe(wp, pl_p, panel, mtr)[0])
        nulls["streak"].append(fe(wp, S.streak_dummies(S.loss_streak_before(wp.astype(np.int8), panel)), panel, mtr))
        Xgp = np.column_stack([pl_p * short, pl_p * midg, pl_p * long_, pl_p * np.isnan(gap), short, long_, np.isnan(gap)]).astype(float)
        nulls["gap"].append(fe(wp, Xgp, panel, mtr)[:4])
    corr = {k: np.asarray(est[k]) - np.mean(nulls[k], axis=0) for k in est}
    # mean-preserving adjustments: centre each regressor on the player's train mean
    gm = lambda v: (np.bincount(code, weights=v * train, minlength=G) / N)[code]  # noqa: E731
    preds = {"global": np.full(len(win), pbar), "M0_player_rate": p0}
    preds["pooled_delta_raw"] = p0 + est["delta"] * (prevL - gm(prevL))
    preds["pooled_delta_corrected"] = p0 + corr["delta"] * (prevL - gm(prevL))
    preds["streak_corrected"] = p0 + sum(corr["streak"][j] * (D[:, j] - gm(D[:, j])) for j in range(S.KMAX))
    Xg4 = Xg[:, :4]
    preds["gap_corrected"] = p0 + sum(corr["gap"][j] * (Xg4[:, j] - gm(Xg4[:, j])) for j in range(4))
    # per-player Markov(1), shrunk to the player's rate
    trm = train & ~np.isnan(prev)
    for kappa in (2, 50):
        pr = {}
        for lab, cond in (("W", prev == 1), ("L", prev == 0)):
            sel = trm & cond
            nn = np.bincount(code[sel], minlength=G)
            ww = np.bincount(code[sel], weights=win[sel], minlength=G)
            pr[lab] = ((ww + kappa * p0u) / (nn + kappa))[code]
        preds[f"markov1_player_k{kappa}"] = np.where(prev == 1, pr["W"], pr["L"])
    cs = np.cumsum(win)
    last10 = (cs[np.arange(len(win)) - 1] - cs[np.maximum(np.arange(len(win)) - 11, 0)]) / 10
    preds["recent_form_last10_l0.1"] = p0 + 0.1 * (last10 - p0)
    preds["recent_form_plus_streak_corrected"] = preds["recent_form_last10_l0.1"] + (preds["streak_corrected"] - p0)
    tm = test & ~np.isnan(prev)
    y = win[tm]
    eps = 1e-6
    per_player = {}
    res = {"n_test_games": int(tm.sum()), "n_players": int(G), "shrinkage_a": float(a)}
    for k, pr in preds.items():
        q = np.clip(pr[tm], eps, 1 - eps)
        ll = -(y * np.log(q) + (1 - y) * np.log(1 - q))
        br = (y - q) ** 2
        per_player[k] = (np.bincount(code[tm], weights=ll, minlength=G), np.bincount(code[tm], weights=br, minlength=G))
        res[k] = {"logloss": float(ll.mean()), "brier": float(br.mean())}
    cnt = np.bincount(code[tm], minlength=G)
    rngb = np.random.default_rng(4)
    boots = rngb.integers(0, G, (1000, G))
    for k in preds:
        dll = per_player[k][0] - per_player["M0_player_rate"][0]
        dbr = per_player[k][1] - per_player["M0_player_rate"][1]
        bs = [(dll[b].sum() / cnt[b].sum(), dbr[b].sum() / cnt[b].sum()) for b in boots]
        bs = np.array(bs) * 1000
        res[k]["dlogloss_vs_M0_x1000"] = float(dll.sum() / cnt.sum() * 1000)
        res[k]["dlogloss_ci95"] = np.quantile(bs[:, 0], [0.025, 0.975]).tolist()
        res[k]["dbrier_vs_M0_x1000"] = float(dbr.sum() / cnt.sum() * 1000)
        res[k]["dbrier_ci95"] = np.quantile(bs[:, 1], [0.025, 0.975]).tolist()
    res["train_estimates"] = {k: {"raw": np.atleast_1d(est[k]).tolist(), "corrected": np.atleast_1d(corr[k]).tolist()} for k in est}
    res["note"] = (
        "Players with >= 30 games; first 80% of each history = train, last 20% = test (one-step-ahead). "
        "Negative dlogloss = better than the player-rate (M0) model. CIs: bootstrap over players."
    )
    save("x03_prediction", res)
    return res


# =================================================================== X4 three-game histories
def hist_label(s: int) -> str:
    return "".join("W" if (s >> (j - 1)) & 1 else "L" for j in (3, 2, 1))  # oldest -> most recent


def st_hist3(c: Ctx, p):
    win = c.get("win", p)
    st = S.prev_state(win, c.panel, 3)
    m = c.mask
    r = win - c.panel.group_mean(win.astype(float), m)
    out = {f"ex_{hist_label(s)}": float(r[m & (st == s)].mean()) for s in range(8)}
    mixed = np.mean([out[f"ex_{hist_label(s)}"] for s in range(1, 7)])
    out["momentum_WWW_vs_mixed"] = out["ex_WWW"] - mixed
    out["tilt_LLL_vs_mixed"] = out["ex_LLL"] - mixed
    out["asymmetry"] = out["momentum_WWW_vs_mixed"] + out["tilt_LLL_vs_mixed"]
    out["recency_WWL_minus_LWW"] = out["ex_WWL"] - out["ex_LWW"]
    out["recency_LLW_minus_WLL"] = out["ex_LLW"] - out["ex_WLL"]
    return out


def x04(B, quick):
    c = load_ctx(20)
    obs = st_hist3(c, None)
    st = S.prev_state(c.cols["win"], c.panel, 3)
    null = mc("st_hist3", B, 140_000)
    res = summarize(obs, null)
    res["n_by_history"] = {hist_label(s): int((c.mask & (st == s)).sum()) for s in range(8)}
    res["note"] = "ex_XYZ = mean(win - own win rate) after history XYZ (oldest -> most recent game)."
    save("x04_history3", res)
    return res


# =================================================================== X5 decay with time since last game
DECAY_MAX_GAP = 1440  # the parametric decay curve is fit on gaps up to one day


def _decay_design(c, p, max_gap=None):
    win = c.get("win", p).astype(float)
    pl = 1 - lag(win, c.panel)
    gap = c.cols["gap"]
    ok = c.mask & ~np.isnan(gap)
    if max_gap is not None:
        ok &= gap <= max_gap
    dm = within(c.panel.code[ok], c.panel.G)
    return win[ok], pl[ok], np.clip(gap[ok], 1, 7 * 1440), dm


def _decay_fit(y, pl, gp, dm, tau, yt=None, plt=None, lg=None):
    e = np.exp(-gp / tau)
    X = np.column_stack([plt, dm(pl * e), dm(e), lg])
    beta, res, *_ = np.linalg.lstsq(X, yt, rcond=None)
    return beta, float(((yt - X @ beta) ** 2).sum())


def st_decay(c: Ctx, p, tau_fixed: float | None = None, profile: bool = True):
    y, pl, gp, dm = _decay_design(c, p)
    yt, plt, lg = dm(y), dm(pl), dm(np.log(gp))
    out = {}
    bi = np.digitize(gp, GAP_BINS[1:-1])
    nb = len(GAP_BINS) - 1
    X = np.column_stack([dm(pl * (bi == j)) for j in range(nb)] + [dm((bi == j).astype(float)) for j in range(1, nb)])
    beta = np.linalg.lstsq(X, yt, rcond=None)[0]
    for j in range(nb):
        out[f"bin{j}"] = float(beta[j])
    y, pl, gp, dm = _decay_design(c, p, DECAY_MAX_GAP)
    yt, plt, lg = dm(y), dm(pl), dm(np.log(gp))
    if profile:
        f = lambda lt: _decay_fit(y, pl, gp, dm, np.exp(lt), yt, plt, lg)[1]  # noqa: E731
        r = optimize.minimize_scalar(f, bounds=(np.log(5), np.log(2880)), method="bounded", options={"xatol": 1e-3})
        tau = float(np.exp(r.x))
        b, _ = _decay_fit(y, pl, gp, dm, tau, yt, plt, lg)
        out["tau_hat"], out["a_hat"], out["b_hat"] = tau, float(b[0]), float(b[1])
    if tau_fixed is not None:
        b, _ = _decay_fit(y, pl, gp, dm, tau_fixed, yt, plt, lg)
        out["a_fix"], out["b_fix"] = float(b[0]), float(b[1])
        out["eff35_fix"] = float(b[0] + b[1] * np.exp(-35 / tau_fixed))
    return out


def x05(B, quick):
    c = load_ctx(20)
    obs = st_decay(c, None)
    tau = obs["tau_hat"]
    obs.update(st_decay(c, None, tau_fixed=tau, profile=False))
    y, pl, gp, dm = _decay_design(c, None, DECAY_MAX_GAP)
    yt, plt, lg = dm(y), dm(pl), dm(np.log(gp))
    taus = [10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 360, 480, 720, 1440, 2880]
    sse = [_decay_fit(y, pl, gp, dm, t, yt, plt, lg)[1] for t in taus]
    null = mc("st_decay", B, 150_000, tau_fixed=tau, profile=False)
    res = summarize({k: obs[k] for k in null}, null)
    boot = mc("st_decay", max(B // 2, 2), 151_000, mode="boot")
    res["tau_hat_min"] = tau
    res["half_life_min"] = tau * np.log(2)
    res["tau_boot_ci95"] = np.quantile(boot["tau_hat"], [0.025, 0.975]).tolist()
    res["half_life_boot_ci95"] = (np.quantile(boot["tau_hat"], [0.025, 0.975]) * np.log(2)).tolist()
    res["b_hat_boot_ci95"] = np.quantile(boot["b_hat"], [0.025, 0.975]).tolist()
    res["profile"] = {"tau": taus, "sse_minus_min": (np.array(sse) - min(sse)).tolist()}
    res["gap_bins_min"] = [str(x) for x in GAP_BINS]
    res["n_rows_curve"] = int(len(y))
    res["note"] = (
        f"Curve fit on gaps <= {DECAY_MAX_GAP} min (bins use all gaps). Model: win ~ a*prev_loss + b*prev_loss*exp(-gap/tau) + c*exp(-gap/tau) + d*log(gap) + player FE; "
        "gap = start-to-start minutes. a absorbs the long-run part (incl. finite-sequence bias), b is the "
        "transient part. binJ = loss effect in gap bin J (raw; bias-corrected values in the summary)."
    )
    save("x05_decay", res)
    return res


# =================================================================== X6 within-match comparison
def x06(B, quick):
    c = load_ctx(1)
    panel = c.panel
    win = c.cols["win"].astype(float)
    n = panel.lengths[panel.code].astype(float)
    W = np.bincount(panel.code, weights=win)[panel.code]
    pbar, A = win.mean(), 20.0
    skill = logit((W - win + A * pbar) / (n - 1 + A))  # leave-current-game-out, lightly shrunk
    K = [1, 2, 3, 5, 10, 20]
    df = pd.DataFrame({"match_id": c.cols["match_id"], "blue": c.cols["side_blue"].astype(int), "win": win, "skill": skill})
    for k in K:
        df[f"L{k}"] = 1 - lag(win, panel, k)
    df = df[df.match_id.notna()]
    sz = df.groupby("match_id").blue.agg(["size", "sum"])
    comp = sz.index[(sz["size"] == 10) & (sz["sum"] == 5)]
    df = df[df.match_id.isin(comp)]
    gb = df.groupby(["match_id", "blue"])
    agg = gb[["skill"] + [f"L{k}" for k in K]].sum().join(gb[[f"L{k}" for k in K]].count().add_suffix("_n")).join(gb.win.mean())
    t = agg.unstack("blue")
    blue, red = (lambda col: t[(col, 1)]), (lambda col: t[(col, 0)])
    y = blue("win").to_numpy()
    res = {"n_complete_matches": int(len(t)), "blue_win_rate": float(y.mean())}
    dskill = (blue("skill") - red("skill")).to_numpy()

    def ols(cols, sel):
        X = sm.add_constant(np.column_stack(cols)[sel])
        f = sm.OLS(y[sel], X).fit(cov_type="HC1")
        return f

    full = {}
    for k in K:
        sel = ((blue(f"L{k}_n") == 5) & (red(f"L{k}_n") == 5)).to_numpy()
        d = (blue(f"L{k}") - red(f"L{k}")).to_numpy()
        f = ols([d, dskill], sel)
        f0 = ols([d], sel)
        full[f"lag{k}"] = {
            "n": int(sel.sum()),
            "beta_per_player": float(f.params[1]),
            "se": float(f.bse[1]),
            "beta_no_skill_control": float(f0.params[1]),
            "se_no_skill_control": float(f0.bse[1]),
            "skill_coef": float(f.params[2]),
        }
    res["separate_by_lag"] = full
    sel = np.ones(len(t), bool)
    for k in [1, 2, 3, 5, 10]:
        sel &= ((blue(f"L{k}_n") == 5) & (red(f"L{k}_n") == 5)).to_numpy()
    ds = [(blue(f"L{k}") - red(f"L{k}")).to_numpy() for k in [1, 2, 3, 5, 10]]
    f = ols(ds + [dskill], sel)
    res["joint_lags_1_2_3_5_10"] = {
        "n": int(sel.sum()),
        "beta": dict(zip(["lag1", "lag2", "lag3", "lag5", "lag10", "skill"], f.params[1:].tolist())),
        "se": dict(zip(["lag1", "lag2", "lag3", "lag5", "lag10", "skill"], f.bse[1:].tolist())),
    }
    # lag-1 contrast net of the lag-10 placebo (same matches), with its SE from the joint fit
    cov = f.cov_params()
    res["joint_lags_1_2_3_5_10"]["lag1_minus_lag10"] = float(f.params[1] - f.params[5])
    res["joint_lags_1_2_3_5_10"]["lag1_minus_lag10_se"] = float(np.sqrt(cov[1, 1] + cov[5, 5] - 2 * cov[1, 5]))
    # own team vs opponents, lag 1
    sel1 = ((blue("L1_n") == 5) & (red("L1_n") == 5)).to_numpy()
    f = ols([blue("L1").to_numpy(), red("L1").to_numpy(), dskill], sel1)
    res["lag1_blue_vs_red_counts"] = {"blue_count": float(f.params[1]), "blue_se": float(f.bse[1]), "red_count": float(f.params[2]), "red_se": float(f.bse[2])}
    # raw table: blue win rate by difference in # players coming off a loss
    d1 = (blue("L1") - red("L1")).to_numpy()
    tab = {}
    for d in range(-3, 4):
        s = sel1 & (np.clip(d1, -3, 3) == d)
        tab[str(d)] = {"n": int(s.sum()), "blue_win": float(y[s].mean())}
    res["raw_blue_win_by_diff_lag1"] = tab
    res["note"] = (
        "One row per complete 5v5 match: blue_win ~ (# blue players who lost their previous game - # red) "
        "+ (sum of blue skill logits - red). Skill = player's win rate excluding the current game (shrunk). "
        "beta_per_player = change in a team's win probability per extra player coming off a loss. "
        "Lag-k rows are placebos: a game k games ago should matter less if the effect is short-lived; "
        "lag 10-20 estimates residual skill confounding. HC1 SEs (players appear in many matches)."
    )
    save("x06_within_match", res)
    return res


# =================================================================== X7 fatigue / session / time of day
def st_session(c: Ctx, p):
    win = c.get("win", p).astype(float)
    pl = np.nan_to_num(1 - lag(win, c.panel))
    pos = c.cols["sess_pos"]
    hr = c.cols["hour_local"]
    gap = c.cols["gap"]
    ok = c.mask & ~np.isnan(pos) & ~np.isnan(hr)
    posc = np.where(np.isnan(pos), 0, np.minimum(pos, 5))
    hb = np.where(np.isnan(hr), 0, hr) // 6  # 0: 0-5h, 1: 6-11h, 2: 12-17h, 3: 18-23h (reference)
    out = {}
    w2 = ok & (posc >= 2)
    out["A_loss_within_session"] = fe(win, pl, c.panel, w2)[0]
    hd = np.column_stack([(hb == j) for j in range(3)]).astype(float)
    pd_ = np.column_stack([(posc == j) for j in (3, 4, 5)]).astype(float)
    g45 = (np.nan_to_num(gap) < 45).astype(float)
    b = fe(win, np.column_stack([pl, pd_, hd, g45]), c.panel, w2)
    out["B_loss_with_controls"] = b[0]
    X = np.column_stack([pl * (posc == j) for j in range(1, 6)] + [(posc == j) for j in range(2, 6)] + [hd[:, j] for j in range(3)]).astype(float)
    b = fe(win, X, c.panel, ok)
    for j in range(5):
        out[f"C_loss_x_pos{j + 1}"] = b[j]
    for j in range(4):
        out[f"C_pos{j + 2}_vs_pos1"] = b[5 + j]
    for j, lab in enumerate(["night_0_5", "morning_6_11", "afternoon_12_17"]):
        out[f"C_hour_{lab}_vs_evening"] = b[9 + j]
    X = np.column_stack([pl * (hb == j) for j in range(4)] + [hd[:, j] for j in range(3)]).astype(float)
    b = fe(win, X, c.panel, ok)
    for j, lab in enumerate(["night_0_5", "morning_6_11", "afternoon_12_17", "evening_18_23"]):
        out[f"D_loss_x_{lab}"] = b[j]
    return out


def x07(B, quick):
    c = load_ctx(20)
    obs = st_session(c, None)
    null = mc("st_session", B, 170_000)
    res = summarize(obs, null)
    pos = c.cols["sess_pos"]
    ok = c.mask & ~np.isnan(pos)
    res["n_rows_known_session"] = int(ok.sum())
    res["session_pos_share"] = {str(k): float((np.minimum(pos[ok], 5) == k).mean()) for k in range(1, 6)}
    res["note"] = (
        f"Session = run of games with start-to-start gaps <= {SESSION_BREAK_MIN} min; local hour = UTC+{TZ_OFFSET_H} "
        "(inferred Korean server). A: loss effect for 2nd+ games of a session. B: same with session-position, "
        "hour-of-day and back-to-back controls. C: loss effect by session position, and position/hour main effects. "
        "D: loss effect by time of day."
    )
    save("x07_session_fatigue", res)
    return res


# =================================================================== X8 kind of loss
def st_severity(c: Ctx, p):
    win = c.get("win", p).astype(float)
    pw = lag(win, c.panel)
    pg, plen, pk = lag(c.get("gdiff", p), c.panel), lag(c.get("glen", p), c.panel), lag(c.get("kda", p), c.panel)
    L = pw == 0
    out = {}
    q1, q2 = c.meta["gdiff_cuts"]
    cats = [L & (pg <= q1), L & (pg > q1) & (pg <= q2), L & (pg > q2), L & np.isnan(pg)]
    b = fe(win, np.column_stack(cats).astype(float), c.panel, c.mask)
    out.update({"sev_stomp": b[0], "sev_mid": b[1], "sev_close": b[2]})
    out["sev_stomp_minus_close"] = b[0] - b[2]
    l1, l2 = c.meta["glen_cuts"]
    cats = [L & (plen <= l1), L & (plen > l1) & (plen <= l2), L & (plen > l2), L & np.isnan(plen)]
    b = fe(win, np.column_stack(cats).astype(float), c.panel, c.mask)
    out.update({"len_short": b[0], "len_mid": b[1], "len_long": b[2]})
    out["len_short_minus_long"] = b[0] - b[2]
    kc = c.meta["kda_cut"]
    cats = [L & (pk <= kc), L & (pk > kc)]
    b = fe(win, np.column_stack(cats).astype(float), c.panel, c.mask)
    out.update({"blame_low_kda": b[0], "blame_high_kda": b[1]})
    out["blame_low_minus_high"] = b[0] - b[1]
    return out


def x08(B, quick):
    c = load_ctx(20)
    obs = st_severity(c, None)
    null = mc("st_severity", B, 180_000)
    res = summarize(obs, null)
    res["cuts"] = {k: np.atleast_1d(v).tolist() for k, v in c.meta.items()}
    res["note"] = (
        "Categories describe the PREVIOUS game, reference = previous game won. Severity: terciles of own-minus-"
        "opponent team gold among losses (stomp = most behind). Length: terciles of total match gold among "
        "losses (short = quick loss). Blame: own role-normalized KDA in the loss below/above the median. "
        "Only previous games from complete 5v5 matches get severity/length (others in an 'unknown' category)."
    )
    save("x08_loss_kind", res)
    return res


# =================================================================== X9 two-way clustered SEs
def x09(B, quick):
    c = load_ctx(20)
    panel, mask = c.panel, c.mask
    win = c.cols["win"].astype(float)
    al = (S.loss_streak_before(c.cols["win"], panel) >= 1).astype(float)
    mid = c.cols["match_id"]
    mcode = pd.factorize(np.where(np.isnan(mid), -(np.arange(len(mid)) + 1.0), mid))[0]
    res = {}
    for name, y in [("win_after_loss", win), ("kda_after_loss", c.cols["kda"])]:
        code = panel.code[mask]
        dm = within(code, panel.G)
        yt, xt = dm(y[mask]), dm(al[mask])
        beta = (xt @ yt) / (xt @ xt)
        e = yt - xt * beta
        bread = 1 / (xt @ xt)
        sc = xt * e

        def meat(cl):
            s = np.bincount(cl, weights=sc)
            return (s**2).sum()

        vp, vm, vh = meat(code), meat(mcode[mask]), (sc**2).sum()
        res[name] = {
            "beta_raw": float(beta),
            "se_player": float(np.sqrt(vp) * bread),
            "se_match": float(np.sqrt(vm) * bread),
            "se_hc": float(np.sqrt(vh) * bread),
            "se_twoway_player_match": float(np.sqrt(max(vp + vm - vh, 0)) * bread),
        }
    res["note"] = "Cameron-Gelbach-Miller two-way clustering by player and match (rows without a match id are their own cluster). Raw (not bias-corrected) FE estimates; SEs are what matter here."
    save("x09_twoway_se", res)
    return res


# =================================================================== X10 requeue / stopping
def x10(B, quick):
    c = load_ctx(20)
    panel = c.panel
    win = c.cols["win"].astype(np.int8)
    gap_next = lag(c.cols["gap"], panel, -1)
    ok = c.mask & ~np.isnan(gap_next)
    loss = (1 - win).astype(float)
    streak_incl = np.where(loss == 1, S.loss_streak_before(win, panel) + 1, 0)
    D = S.streak_dummies(streak_incl)
    res = {"n_rows": int(ok.sum())}
    outcomes = {
        "requeue_within_45min": (gap_next < 45).astype(float),
        "stop_session_gap_over_3h": (gap_next > 180).astype(float),
        "log_gap_min": np.log(np.clip(gap_next, 1, None)),
    }
    for name, y in outcomes.items():
        b, se = S.fe_ols(y, loss[:, None], panel, ok)
        bs, ses = S.fe_ols(y, D, panel, ok)
        res[name] = {
            "mean_after_win": float(y[ok & (loss == 0)].mean()),
            "loss_effect": float(b[0]),
            "se": float(se[0]),
            "by_loss_streak_1_to_5plus": bs.tolist(),
            "by_loss_streak_se": ses.tolist(),
        }
    # stratified Cox model of time to next game on a random subset of players
    rng = np.random.default_rng(5)
    nplay = 300 if quick else 6000
    pick = rng.choice(panel.G, min(nplay, panel.G), replace=False)
    sel = ok & np.isin(panel.code, pick)
    gs = np.minimum(gap_next[sel], 7 * 1440)
    status = (gap_next[sel] <= 7 * 1440).astype(int)
    fit = sm.PHReg(gs, loss[sel][:, None], status=status, strata=panel.code[sel]).fit()
    res["cox_stratified"] = {
        "n_players": int(len(pick)),
        "n_rows": int(sel.sum()),
        "hazard_ratio_loss": float(np.exp(fit.params[0])),
        "ci95": np.exp(fit.params[0] + np.array([-1.96, 1.96]) * fit.bse[0]).tolist(),
        "note": "gaps > 7 days censored at 7 days; strata = player",
    }
    res["note"] = "Outcome = time until the player's next game starts (start-to-start), regressed on the current game's result with player FE; no lagged outcome, so no permutation correction is needed."
    save("x10_requeue", res)
    return res


# =================================================================== X11 effort and champion choice
EFFORT = ["wards_placed_rz", "ctrl_wards_rz", "vision_rz", "wards_killed_rz", "cs_rz", "gold_rz", "dmg_champ_rz", "dmg_obj_rz", "dmg_taken_rz"]


def st_effort(c: Ctx, p):
    win = c.get("win", p).astype(float)
    al = np.nan_to_num((lag(win, c.panel) == 0).astype(float))
    m = c.mask
    out = {}
    for col in EFFORT:
        out[f"{col}_after_loss_ctrl_win"] = fe(c.get(col, p), np.column_stack([al, win]), c.panel, m)[0]
    is_main = c.get("is_main", p).astype(float)
    out["main_champ_after_loss"] = fe(is_main, al, c.panel, m)[0]
    champ = c.get("champion", p)
    key = c.panel.code * 10_000 + champ
    first = np.zeros(len(key))
    first[np.unique(key, return_index=True)[1]] = 1
    out["new_champ_after_loss"] = fe(first, al, c.panel, m)[0]
    b = fe(win, np.column_stack([al, al * is_main, is_main]), c.panel, m)
    out["win_after_loss_on_other_champ"] = b[0]
    out["win_after_loss_extra_if_main_champ"] = b[1]
    return out


def x11(B, quick):
    c = load_ctx(20)
    obs = st_effort(c, None)
    null = mc("st_effort", B, 190_000)
    res = summarize(obs, null)
    fam = [k for k in res if k != "win_after_loss_on_other_champ"]
    rej, q, _, _ = multipletests([res[k]["p_perm"] for k in fam], method="fdr_bh")
    for k, qq, r in zip(fam, q, rej):
        res[k]["q_bh"] = float(qq)
        res[k]["reject_bh_0.05"] = bool(r)
    res["share_games_on_main_champ"] = float(c.cols["is_main"][c.mask].mean())
    res["note"] = (
        "Effort outcomes are role-normalized z-scores; coefficient = after a loss vs after a win, holding "
        "the current game's result fixed (so 'loses again' is not counted as 'tries less'). Champion choice: "
        "share of games on the player's most-played champion / on a champion never played before. The "
        "main-champion interaction is descriptive: players choose the champion, so it is not randomized."
    )
    save("x11_effort_champion", res)
    return res


# =================================================================== X12 hidden Markov model
def _hmm_setup(c: Ctx, p):
    win = c.get("win", p).astype(np.int8)
    order = np.argsort(-c.panel.lengths, kind="stable")
    starts, L = c.panel.starts[order], c.panel.lengths[order]
    pi = (np.bincount(c.panel.code, weights=c.cols["win"].astype(float)) / c.panel.lengths)[order]
    Wt = []
    for t in range(L.max()):
        alive = int((L > t).sum())
        Wt.append(win[starts[:alive] + t].astype(bool))
    return Wt, pi, L


def hmm_params(theta):
    """theta -> (a = P(normal->tilted), b = P(tilted->normal), gamma, piT, rho).

    Parametrized by the stationary tilted share piT and persistence rho = 1 - a - b in (0, 1), so states are
    sticky (positive autocorrelation); otherwise two states flipping every game could fit anti-streakiness.
    """
    piT, rho = expit(theta[0]), expit(theta[1])
    g = 0.5 * expit(theta[2])
    return piT * (1 - rho), (1 - piT) * (1 - rho), g, piT, rho


def hmm_ll(theta, Wt, pi):
    a, b, g, piT, _ = hmm_params(theta)
    eps = 1e-6
    q = np.clip(pi + piT * g, eps, 1 - eps)
    r = np.clip(q - g, eps, 1 - eps)
    w = Wt[0]
    n = len(w)
    aN = (1 - piT) * np.where(w, q[:n], 1 - q[:n])
    aT = piT * np.where(w, r[:n], 1 - r[:n])
    s = aN + aT
    ll = np.log(s).sum()
    aN, aT = aN / s, aT / s
    for w in Wt[1:]:
        n = len(w)
        aN, aT = aN[:n], aT[:n]
        pN = aN * (1 - a) + aT * b
        pT = aN * a + aT * (1 - b)
        aN = pN * np.where(w, q[:n], 1 - q[:n])
        aT = pT * np.where(w, r[:n], 1 - r[:n])
        s = aN + aT
        ll += np.log(s).sum()
        aN, aT = aN / s, aT / s
    return float(ll)


def st_hmm(c: Ctx, p):
    Wt, pi, L = _hmm_setup(c, p)
    ll0 = float((L * (xlogy(pi, pi) + xlogy(1 - pi, 1 - pi))).sum())
    best = None
    for start in ([logit(0.1), logit(0.5), logit(0.1)], [logit(0.3), logit(0.2), logit(0.05)], [logit(0.05), logit(0.8), logit(0.2)]):
        r = optimize.minimize(lambda th: -hmm_ll(th, Wt, pi), start, method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-4, "fatol": 1e-3})
        if best is None or r.fun < best.fun:
            best = r
    a, b, g, piT, rho = hmm_params(best.x)
    return {
        "lrt": max(2 * (-best.fun - ll0), 0.0),
        "p_enter_tilt": float(a),
        "p_leave_tilt": float(b),
        "persistence": float(rho),
        "tilt_win_drop": float(g),
        "share_time_tilted": float(piT),
        "mean_tilt_spell_games": float(1 / b),
    }


def x12(B, quick):
    c = load_ctx(20)
    t = time.time()
    obs = st_hmm(c, None)
    print(f"    HMM observed fit: {time.time() - t:.0f}s", flush=True)
    null = mc("st_hmm", B, 200_000)
    res = summarize(obs, null, greater=("lrt",))
    res["note"] = (
        "Two hidden states per player (normal / tilted) with shared switching probabilities; tilted-state win "
        "probability is lower by tilt_win_drop, normal-state rate set so the stationary mean equals the player's "
        "win rate. LRT vs independent games, calibrated by within-player reshuffles (chi2 does not apply)."
    )
    save("x12_hmm", res)
    return res


# =================================================================== X13 tidy-ups + X5b sensitivity
def st_headline(c: Ctx, p):
    win = c.get("win", p)
    al = (S.loss_streak_before(win, c.panel) >= 1).astype(float)
    return {
        "win_after_loss": fe(win, al, c.panel, c.mask)[0],
        "kda_after_loss": fe(c.get("kda", p), al, c.panel, c.mask)[0],
    }


def _lrt3_expectation(n: int, ps, sims: int, rng):
    out = []
    pnl = S.Panel.from_arrays(np.repeat(np.arange(sims), n), np.tile(np.arange(n), sims))
    m = pnl.idx >= S.BURN
    for p in ps:
        w = (rng.random(n * sims) < p).astype(np.int8)
        st, _ = S.markov_lrt(w, pnl, 3, m)
        out.append(st / sims)
    return out


def x13(B, quick):
    res = {}
    # (a) 5000-reshuffle null for the headline statistics
    c = load_ctx(20)
    obs = st_headline(c, None)
    null = mc("st_headline", B, 300_000)
    res["headline_large_B"] = summarize(obs, null) | {"B": B}
    # (b) order-3 Markov oddity
    old = ROOT / "results"
    try:
        nf, nm = np.load(old / "null_full.npz"), np.load(old / "null_m0.npz")
        mod = json.loads((old / "models.json").read_text())
        res["order3_nulls"] = {
            f"lrt_markov{k}": {
                "observed": mod[f"lrt_markov{k}"]["stat"],
                "shuffle_null_mean": float(nf[f"lrt_markov{k}"].mean()),
                "m0_null_mean": float(nm[f"lrt_markov{k}"].mean()),
                "shuffle_null_sd": float(nf[f"lrt_markov{k}"].std()),
                "m0_null_sd": float(nm[f"lrt_markov{k}"].std()),
            }
            for k in (1, 2, 3)
        }
    except FileNotFoundError:
        pass
    rng = np.random.default_rng(13)
    ps = [0.3, 0.4, 0.5, 0.6, 0.7]
    sims = 300 if quick else 4000
    res["lrt3_expectation_by_p_n90"] = dict(zip(map(str, ps), _lrt3_expectation(90, ps, sims, rng)))
    # dispersion of player win rates: observed vs a parametric M0 redraw
    win = c.cols["win"].astype(float)
    ph = np.bincount(c.panel.code, weights=win) / c.panel.lengths
    redraw = rng.binomial(c.panel.lengths, ph) / c.panel.lengths
    res["player_rate_sd_observed"] = float(ph.std())
    res["player_rate_sd_m0_redraw"] = float(redraw.std())
    res["note"] = (
        "Order-3 oddity: the parametric M0 null redraws each player's win count around p_hat, so simulated "
        "rates are more spread out than observed ones (two layers of binomial noise). The expected Markov(3) "
        "LRT depends on the win rate (lrt3_expectation_by_p_n90), so the M0 null is centred differently from "
        "the exact reshuffle null, which conditions on each player's actual win count."
    )
    save("x13_tidyups", res)
    return res


def x05b(B, quick):
    res = {}
    configs = [(6, 5), (10, 5), (20, 5), (50, 5), (20, 1), (20, 3), (20, 10)]
    for mg, burn in configs:
        c = load_ctx(mg, burn)
        obs = st_headline(c, None)
        null = mc("st_headline", B, 400_000 + mg * 100 + burn, min_games=mg, burn=burn)
        s = summarize(obs, null)
        res[f"min{mg}_burn{burn}"] = {
            "n_players": int(c.panel.G),
            "n_outcomes": int(c.mask.sum()),
            "win_after_loss_bc": s["win_after_loss"]["bias_corrected"],
            "win_after_loss_z": s["win_after_loss"]["z"],
            "kda_after_loss_bc": s["kda_after_loss"]["bias_corrected"],
            "kda_after_loss_z": s["kda_after_loss"]["z"],
            "null_mean_win": s["win_after_loss"]["null_mean"],
        }
        print(f"    min_games={mg} burn={burn}: {res[f'min{mg}_burn{burn}']}", flush=True)
    res["note"] = "Main estimate (bias-corrected by full within-player reshuffles) across minimum-history and burn-in choices. min6 = every player with at least one analysable outcome."
    save("x05b_sensitivity", res)
    return res


FNS = {f.__name__: f for f in [st_clogit, st_hetero, st_hist3, st_decay, st_session, st_severity, st_effort, st_hmm, st_headline]}
ITEMS = {
    "x04": (x04, 500),
    "x06": (x06, 0),
    "x01": (x01, 200),
    "x02": (x02, 200),
    "x03": (x03, 30),
    "x05": (x05, 200),
    "x05b": (x05b, 200),
    "x07": (x07, 200),
    "x08": (x08, 200),
    "x09": (x09, 0),
    "x10": (x10, 0),
    "x11": (x11, 200),
    "x13": (x13, 5000),
    "x12": (x12, 30),
}


def main() -> None:
    global WORKERS
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma-separated items, e.g. x04,x06")
    ap.add_argument("--quick", action="store_true", help="B=4 smoke test (results not meaningful)")
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--skip-prepare", action="store_true")
    args = ap.parse_args()
    WORKERS = args.workers
    RES.mkdir(parents=True, exist_ok=True)
    if not args.skip_prepare or not EXT.exists():
        prepare()
    items = args.only.split(",") if args.only else list(ITEMS)
    for it in items:
        fn, B = ITEMS[it]
        B = min(B, 4) if args.quick else B
        t = time.time()
        print(f"{it} (B={B}) ...", flush=True)
        fn(B, args.quick)
        print(f"{it} done: {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
