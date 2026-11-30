"""Vectorized statistics for streak / temporal-dependence analysis.

All functions take flat arrays sorted by (user, idx). ``Panel`` holds the group
structure. Every statistic here is also computed on within-player permutations
of the game order (see ``permute``), which is how we get exact-ish null
distributions that account for finite-sequence streak bias (Miller & Sanjurjo
2018) and for the lagged-outcome fixed-effect bias.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats as sps
from scipy.special import xlogy

KMAX = 5  # streak categories 0,1,2,3,4,5+
BURN = KMAX  # games with idx < BURN are only used as history, never as outcomes


@dataclass
class Panel:
    user: np.ndarray  # (N,) user id, sorted
    idx: np.ndarray  # (N,) position within user's history, 0..n_i-1
    code: np.ndarray  # (N,) 0..G-1
    starts: np.ndarray  # (G,)
    lengths: np.ndarray  # (G,)

    @classmethod
    def from_arrays(cls, user: np.ndarray, idx: np.ndarray) -> "Panel":
        assert np.all(np.diff(user) >= 0), "must be sorted by user"
        change = np.r_[True, user[1:] != user[:-1]]
        code = np.cumsum(change) - 1
        starts = np.flatnonzero(change)
        lengths = np.diff(np.r_[starts, len(user)])
        return cls(user, idx, code, starts, lengths)

    @property
    def G(self) -> int:
        return len(self.starts)

    def group_mean(self, x: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        """Per-row mean of x over the row's group (restricted to mask)."""
        w = np.ones_like(x, dtype=float) if mask is None else mask.astype(float)
        s = np.bincount(self.code, weights=x * w, minlength=self.G)
        n = np.bincount(self.code, weights=w, minlength=self.G)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = s / n
        return m[self.code]


# ---------------------------------------------------------------- permutations
def permute(panel: Panel, rng: np.random.Generator, window: int | None = None) -> np.ndarray:
    """Index array that shuffles game order within each player.

    window=None: full shuffle (H0: outcomes exchangeable within player).
    window=w: shuffle only within consecutive blocks of w games, preserving slow
    skill drift while destroying short-range dependence.
    """
    r = rng.random(len(panel.user))
    if window is None:
        return np.lexsort((r, panel.code))
    return np.lexsort((r, panel.idx // window, panel.code))


# ---------------------------------------------------------------- features
def loss_streak_before(win: np.ndarray, panel: Panel) -> np.ndarray:
    """Number of consecutive losses immediately before each game (same player)."""
    n = len(win)
    loss = 1 - win.astype(np.int64)
    first = np.zeros(n, bool)
    first[panel.starts] = True
    # streak including game t: reset at wins and at player starts
    pos = np.arange(n)
    reset = np.where((loss == 0) | first, pos, -1)
    last_reset = np.maximum.accumulate(reset)
    c = np.cumsum(loss)
    base = np.where(loss[last_reset] == 0, c[last_reset], c[last_reset] - 1)
    incl = c - base
    before = np.r_[0, incl[:-1]]
    before[first] = 0
    return before


def prev_state(win: np.ndarray, panel: Panel, order: int) -> np.ndarray:
    """Encode the previous `order` outcomes as an integer in [0, 2**order)."""
    s = np.zeros(len(win), np.int64)
    for j in range(1, order + 1):
        lag = np.r_[np.zeros(j, win.dtype), win[:-j]]
        s += lag.astype(np.int64) << (j - 1)
    return s


def streak_dummies(streak: np.ndarray) -> np.ndarray:
    k = np.minimum(streak, KMAX)
    return np.stack([(k == j) for j in range(1, KMAX + 1)], axis=1).astype(float)


# ---------------------------------------------------------------- estimators
def fe_ols(y: np.ndarray, X: np.ndarray, panel: Panel, mask: np.ndarray, cluster_se: bool = True):
    """Linear model with player fixed effects (within estimator) on rows in mask.

    Returns (beta, se). SEs are cluster-robust by player.
    """
    code = panel.code[mask]
    yv, Xv = y[mask].astype(float), X[mask].astype(float)
    G = panel.G
    cnt = np.bincount(code, minlength=G).astype(float)
    cnt[cnt == 0] = 1.0

    def demean(v):
        return v - (np.bincount(code, weights=v, minlength=G) / cnt)[code]

    yt = demean(yv)
    Xt = np.column_stack([demean(Xv[:, j]) for j in range(Xv.shape[1])])
    XtX = Xt.T @ Xt
    beta = np.linalg.solve(XtX, Xt.T @ yt)
    if not cluster_se:
        return beta, None
    e = yt - Xt @ beta
    S = np.column_stack([np.bincount(code, weights=Xt[:, j] * e, minlength=G) for j in range(Xt.shape[1])])
    bread = np.linalg.inv(XtX)
    ng = (np.bincount(code, minlength=G) > 0).sum()
    V = bread @ (S.T @ S) @ bread * ng / (ng - 1)
    return beta, np.sqrt(np.diag(V))


def markov_lrt(win: np.ndarray, panel: Panel, order: int, mask: np.ndarray) -> tuple[float, int]:
    """Sum over players of 2*(loglik Markov(order) - loglik Bernoulli) on rows in mask.

    Both models are fit by MLE per player on the same rows. Returns (stat, df).
    """
    state = prev_state(win, panel, order)
    code, w, s = panel.code[mask], win[mask].astype(int), state[mask]
    G, S = panel.G, 2**order
    # Bernoulli
    nw = np.bincount(code, weights=w, minlength=G)
    n = np.bincount(code, minlength=G).astype(float)
    ll0 = xlogy(nw, nw / np.maximum(n, 1)) + xlogy(n - nw, (n - nw) / np.maximum(n, 1))
    # Markov
    cell = code * S + s
    cw = np.bincount(cell, weights=w, minlength=G * S)
    cn = np.bincount(cell, minlength=G * S).astype(float)
    ll1 = xlogy(cw, cw / np.maximum(cn, 1)) + xlogy(cn - cw, (cn - cw) / np.maximum(cn, 1))
    stat = 2 * (ll1.sum() - ll0.sum())
    used = n > 0
    return float(stat), int(used.sum() * (S - 1))


def cond_win_table(win: np.ndarray, streak: np.ndarray, panel: Panel, mask: np.ndarray) -> dict:
    """Raw and baseline-adjusted P(win | loss streak k), k = 0..KMAX+."""
    k = np.minimum(streak, KMAX)
    p_i = panel.group_mean(win.astype(float), mask)
    out = {"k": [], "n": [], "p_win": [], "excess": []}
    for j in range(KMAX + 1):
        m = mask & (k == j)
        out["k"].append(j)
        out["n"].append(int(m.sum()))
        out["p_win"].append(float(win[m].mean()))
        out["excess"].append(float((win[m] - p_i[m]).mean()))  # vs own baseline
    return {key: np.array(v) for key, v in out.items()}


# ---------------------------------------------------------------- bundle
def all_stats(win: np.ndarray, kda: np.ndarray, panel: Panel, mask: np.ndarray) -> dict:
    """Every test statistic we calibrate by permutation, as a flat dict of floats."""
    streak = loss_streak_before(win, panel)
    D = streak_dummies(streak)
    after_loss = (streak >= 1).astype(float)[:, None]
    out = {}
    b, _ = fe_ols(win, after_loss, panel, mask, cluster_se=False)
    out["win_after_loss"] = b[0]
    b, _ = fe_ols(win, D, panel, mask, cluster_se=False)
    for j in range(KMAX):
        out[f"win_streak{j + 1}"] = b[j]
    b, _ = fe_ols(kda, after_loss, panel, mask, cluster_se=False)
    out["kda_after_loss"] = b[0]
    b, _ = fe_ols(kda, D, panel, mask, cluster_se=False)
    for j in range(KMAX):
        out[f"kda_streak{j + 1}"] = b[j]
    # performance holding the current game's result fixed
    b, _ = fe_ols(kda, np.column_stack([after_loss[:, 0], win]), panel, mask, cluster_se=False)
    out["kda_after_loss_ctrl_win"] = b[0]
    for order in (1, 2, 3):
        out[f"lrt_markov{order}"], _ = markov_lrt(win, panel, order, mask)
    tab = cond_win_table(win, streak, panel, mask)
    for j in range(KMAX + 1):
        out[f"excess_k{j}"] = tab["excess"][j]
    return out


def perm_pvalue(obs: float, null: np.ndarray, alternative: str = "two-sided") -> float:
    """Permutation p-value with the +1 correction."""
    B = len(null)
    if alternative == "greater":
        return (1 + np.sum(null >= obs)) / (B + 1)
    if alternative == "less":
        return (1 + np.sum(null <= obs)) / (B + 1)
    c = null.mean()
    return (1 + np.sum(np.abs(null - c) >= abs(obs - c))) / (B + 1)


def chi2_sf(stat: float, df: int) -> float:
    return float(sps.chi2.sf(stat, df))
