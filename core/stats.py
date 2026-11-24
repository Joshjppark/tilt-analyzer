"""Test statistics and model fits shared by the analyses."""

import numpy as np
import pandas as pd
import statsmodels.api as sm


def streak_gap(values, wins, segment_start):
    """Mean of `values` after 2+ straight losses minus its mean right after a win.

    `segment_start` is each row's segment start position (see segment_first_position).
    """
    positions = np.arange(len(wins))
    last_win = np.r_[-1, np.maximum.accumulate(np.where(wins[:-1], positions[:-1], -1))]
    after_win = (last_win >= segment_start) & (positions - last_win == 1)
    after_streak = (last_win >= segment_start) & (positions - last_win >= 3)
    if not after_win.any() or not after_streak.any():
        raise ValueError("Both comparison groups must contain games")
    return values[after_streak].mean() - values[after_win].mean()


def win_rate_gap(wins, segment_start):
    """Win rate after 2+ straight losses minus win rate right after a win."""
    return streak_gap(wins, wins, segment_start)


def bernoulli_loglik(wins, groups, n_groups):
    """Max log-likelihood with one win probability per group."""
    n = np.bincount(groups, minlength=n_groups)
    k = np.bincount(groups, weights=wins, minlength=n_groups)
    p = np.divide(k, n, out=np.zeros(n_groups), where=n > 0)
    # 0 * log(0) counts as 0, so groups with all wins or all losses add nothing.
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nansum(k * np.log(p)) + np.nansum((n - k) * np.log1p(-p))


def markov_lr(wins, follows, player, n_players):
    """Likelihood-ratio statistic: per-player Markov chain vs per-player Bernoulli."""
    target = wins[follows]
    prev = wins[np.flatnonzero(follows) - 1].astype(np.int64)
    owner = player[follows]
    return 2 * (bernoulli_loglik(target, 2 * owner + prev, 2 * n_players)
                - bernoulli_loglik(target, owner, n_players))


def fit_clustered(data, outcome, predictors, groups, family=None):
    """GLM with an intercept and standard errors clustered by `groups`.

    family=None fits a logistic regression; pass sm.families.Gaussian() for a linear model.
    """
    family = sm.families.Binomial() if family is None else family
    X = sm.add_constant(data[predictors].astype(np.float64))
    return sm.GLM(data[outcome].astype(np.float64), X, family=family).fit(
        cov_type="cluster", cov_kwds={"groups": np.asarray(groups)})


def coef_table(fits, rows):
    """One column per fit: coefficients with standard errors in brackets, then AIC."""
    table = pd.DataFrame({
        name: fit.params.round(4).astype(str) + " (" + fit.bse.round(4).astype(str) + ")"
        for name, fit in fits.items()
    }).reindex(rows).fillna("")
    table.loc["AIC"] = [f"{fit.aic:,.0f}" for fit in fits.values()]
    return table
