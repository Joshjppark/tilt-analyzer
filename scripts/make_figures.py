"""Static report figures from results/*.json and results/null_*.npz -> figures/*.png."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"

# reference palette (light mode)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, NULL = "#2a78d6", "#eb6834", "#b9b8b2"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "font.size": 9.5,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2,
    }
)


def load(name):
    return json.loads((RES / name).read_text())


def null_band(ax, x, null_mat, label="Expected if games were independent (95% band)"):
    lo, hi = np.quantile(null_mat, [0.025, 0.975], axis=0)
    ax.fill_between(x, lo, hi, color=NULL, alpha=0.45, lw=0, label=label)
    ax.plot(x, null_mat.mean(0), color=INK2, lw=1, ls="--")


def save(fig, name):
    (FIG / name).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_cond_win(models, null):
    tab = models["cond_win_table"]
    k = np.array(tab["k"])
    obs = np.array(tab["excess"]) * 100
    nm = np.column_stack([null[f"excess_k{j}"] for j in k]) * 100
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    null_band(ax, k, nm)
    ax.plot(k, obs, color=BLUE, marker="o", ms=7, mec=SURFACE, mew=2, label="Observed")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(k, [str(j) if j < k.max() else f"{j}+" for j in k])
    ax.set_xlabel("Consecutive losses immediately before the game")
    ax.set_ylabel("Win rate minus player's own win rate (pp)")
    ax.set_title("Next-game win rate vs. each player's own baseline", loc="left")
    for j, n in zip(k, tab["n"]):
        ax.annotate(f"n={n / 1000:.0f}k", (j, ax.get_ylim()[0]), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5, color=INK2)
    ax.legend(loc="upper left", fontsize=8.5)
    save(fig, "cond_win_by_streak.png")


def fig_streak_coefs(null, perm_key="full_shuffle"):
    perm = load("permutation.json")[perm_key]
    k = np.arange(1, 6)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
    for ax, stem, ylab, title in [
        (axes[0], "win_streak", "Change in win probability (pp)", "Win probability"),
        (axes[1], "kda_streak", "Change in role-normalized KDA (SD)", "Performance (KDA)"),
    ]:
        scale = 100 if stem.startswith("win") else 1
        obs = np.array([perm[f"{stem}{j}"]["observed"] for j in k]) * scale
        nm = np.column_stack([null[f"{stem}{j}"] for j in k]) * scale
        null_band(ax, k, nm, "Independence null (95%)")
        ax.plot(k, obs, color=BLUE, marker="o", ms=7, mec=SURFACE, mew=2, label="Observed")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(k, ["1", "2", "3", "4", "5+"])
        ax.set_xlabel("Losing streak before the game (vs. after a win)")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left")
    axes[0].legend(loc="best")
    fig.suptitle("Within-player fixed-effects estimates vs. permutation null", x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, "fe_streak_coefficients.png")


def fig_runs(eda):
    obs = {int(k): v for k, v in eda["loss_run_length_counts"].items()}
    mu = {int(k): v for k, v in eda["loss_run_length_counts_null_mean"].items()}
    sd = {int(k): v for k, v in eda["loss_run_length_counts_null_sd"].items()}
    ks = sorted(mu)
    ratio = np.array([obs.get(k, 0) / mu[k] for k in ks])
    band = np.array([2 * sd[k] / mu[k] for k in ks])
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.fill_between(ks, 1 - band, 1 + band, color=NULL, alpha=0.45, lw=0, label="Shuffled order ±2 SD")
    ax.axhline(1, color=INK2, lw=1, ls="--")
    ax.plot(ks, ratio, color=BLUE, marker="o", ms=7, mec=SURFACE, mew=2, label="Observed")
    ax.set_xticks(ks, [str(k) if k < max(ks) else f"{k}+" for k in ks])
    ax.set_xlabel("Length of losing run")
    ax.set_ylabel("Observed / expected count")
    ax.set_title("Losing-run lengths vs. what random ordering produces", loc="left")
    ax.legend(loc="upper left")
    save(fig, "loss_run_lengths.png")


def fig_markov(null, models):
    perm = load("permutation.json")["full_shuffle"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharey=False)
    for ax, order in zip(axes, (1, 2, 3)):
        nv = null[f"lrt_markov{order}"]
        o = models[f"lrt_markov{order}"]["stat"]
        df = models[f"lrt_markov{order}"]["df"]
        pc = models[f"lrt_markov{order}"]["p_chi2"]
        pp = perm[f"lrt_markov{order}"]["p_perm"]
        ax.hist(nv, bins=30, color=NULL, edgecolor=SURFACE, linewidth=1)
        ax.axvline(o, color=BLUE, lw=2)
        ax.set_title(f"Order-{order} Markov vs. Bernoulli", loc="left")
        ax.text(
            0.02, 0.97,
            f"df = {df:,}\nχ² p = {pc:.1e}\npermutation p = {pp:.2f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=8, color=INK2,
        )
        ax.set_xlabel("LRT statistic")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.grid(axis="y", visible=False)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    axes[2].plot([], [], color=BLUE, lw=2, label="Observed")
    axes[2].fill_between([], [], color=NULL, label="Permutation null")
    axes[2].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    save(fig, "markov_lrt_null.png")

    # single-panel version (order 1) sized for a half-slide
    nv = null["lrt_markov1"]
    m1 = models["lrt_markov1"]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.hist(nv, bins=30, color=NULL, edgecolor=SURFACE, linewidth=1, label="Permutation null")
    ax.axvline(m1["stat"], color=BLUE, lw=2.5, label="Observed")
    ax.set_title("Order-1 Markov vs. Bernoulli: LRT statistic", loc="left")
    ax.text(
        0.02, 0.97,
        f"χ² df = {m1['df']:,} (off-scale left)\nχ² p = {m1['p_chi2']:.1e}\npermutation p = {perm['lrt_markov1']['p_perm']:.2f}",
        transform=ax.transAxes, va="top", ha="left", fontsize=9, color=INK2,
    )
    ax.set_xlabel("LRT statistic")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    ax.grid(axis="y", visible=False)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    save(fig, "markov_lrt_order1.png")


def fig_gap():
    gap = load("gap.json")
    gn = np.load(RES / "null_gap.npz")
    labels = ["Back-to-back\n(≤45 min)", "Short break\n(45 min–3 h)", "New session\n(>3 h)"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
    for ax, name, scale, ylab, title in [
        (axes[0], "win", 100, "Effect of a previous loss (pp)", "Win probability"),
        (axes[1], "kda", 1, "Effect of a previous loss (SD)", "Role-normalized KDA"),
    ]:
        nb = gn[name] * scale
        est = (np.array(gap[name]["beta"][:3]) * scale) - nb.mean(0)
        sd = nb.std(0, ddof=1)
        x = np.arange(3)
        ax.errorbar(x, est, yerr=1.96 * sd, fmt="o", color=BLUE, ms=8, mec=SURFACE, mew=2, capsize=0, elinewidth=2)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(x, labels)
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left")
    fig.suptitle(
        "Previous loss vs. previous win, by time until the next game (bias-corrected, 95% permutation CI)",
        x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK,
    )
    fig.tight_layout()
    save(fig, "loss_effect_by_gap.png")


def fig_power():
    pw = load("power.json")
    d = np.array([p["delta"] for p in pw]) * 100
    pr = np.array([p["power"] for p in pw])
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    ax.axhline(0.8, color=INK2, lw=0.8, ls=":")
    ax.axhline(0.05, color=INK2, lw=0.8, ls=":")
    ax.plot(d, pr, color=BLUE, marker="o", ms=7, mec=SURFACE, mew=2)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("True tilt effect δ = P(W | prev W) − P(W | prev L)  (pp)")
    ax.set_ylabel("Power (α = 0.05)")
    ax.set_title("Power of the permutation test on this dataset", loc="left")
    ax.annotate("80% power", (d.max(), 0.8), xytext=(0, -9), ha="right", textcoords="offset points", va="center", fontsize=8, color=INK2)
    save(fig, "power_curve.png")


# ---------------------------------------------------------------- slide versions
# Plain-language variants for a non-technical audience: effects are shown
# relative to chance (observed minus the no-tilt simulation mean), so the zero
# line means "no tilt"; error bars are the 95% range of the simulations.
SLIDE_RC = {
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
}


def _vs_chance(obs, null_mat):
    """Point = obs - null mean; interval = obs - null 97.5/2.5% quantiles."""
    lo, hi = np.quantile(null_mat, [0.025, 0.975], axis=0)
    return obs - null_mat.mean(0), obs - hi, obs - lo


def _effect_plot(ax, x, est, lo, hi, labels):
    ax.axhline(0, color=INK2, lw=1, ls="--")
    ax.vlines(x, lo, hi, color=BLUE, lw=3, alpha=0.35)
    ax.plot(x, est, "o", color=BLUE, ms=10, mec=SURFACE, mew=2)
    ax.set_xticks(x, labels)
    ax.set_xlim(x[0] - 0.5, x[-1] + 0.5)
    ax.annotate("no tilt", (x[-1] + 0.45, 0), xytext=(0, 4), textcoords="offset points",
                ha="right", va="bottom", fontsize=10, color=INK2)


def slide_win_streak(null):
    perm = load("permutation.json")["full_shuffle"]
    k = np.arange(1, 6)
    obs = np.array([perm[f"win_streak{j}"]["observed"] for j in k]) * 100
    nm = np.column_stack([null[f"win_streak{j}"] for j in k]) * 100
    est, lo, hi = _vs_chance(obs, nm)
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    _effect_plot(ax, k, est, lo, hi, ["1", "2", "3", "4", "5+"])
    ax.set_xlabel("Losses in a row before the game")
    ax.set_ylabel("Change in win chance\n(percentage points)")
    ax.set_title("After losses, the next game is harder to win", loc="left")
    save(fig, "slides/win_after_losses.png")


def slide_kda_streak(null):
    perm = load("permutation.json")["full_shuffle"]
    k = np.arange(1, 6)
    obs = np.array([perm[f"kda_streak{j}"]["observed"] for j in k])
    nm = np.column_stack([null[f"kda_streak{j}"] for j in k])
    est, lo, hi = _vs_chance(obs, nm)
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    _effect_plot(ax, k, est, lo, hi, ["1", "2", "3", "4", "5+"])
    ax.set_xlabel("Losses in a row before the game")
    ax.set_ylabel("Change in KDA\n(standard deviations)")
    ax.set_title("After losses, players perform worse", loc="left")
    save(fig, "slides/kda_after_losses.png")


def slide_gap():
    gap = load("gap.json")
    nb = np.load(RES / "null_gap.npz")["win"] * 100
    obs = np.array(gap["win"]["beta"][:3]) * 100
    est, lo, hi = _vs_chance(obs, nb)
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    _effect_plot(ax, np.arange(3), est, lo, hi, ["Under 45 min", "45 min – 3 h", "Over 3 h"])
    ax.set_xlabel("Time until the next game")
    ax.set_ylabel("Change in win chance\nafter a loss (points)")
    ax.set_title("The slump fades with a break", loc="left")
    save(fig, "slides/win_by_break.png")


def slide_runs(eda):
    obs = {int(k): v for k, v in eda["loss_run_length_counts"].items()}
    mu = {int(k): v for k, v in eda["loss_run_length_counts_null_mean"].items()}
    sd = {int(k): v for k, v in eda["loss_run_length_counts_null_sd"].items()}
    ks = sorted(mu)
    pct = np.array([100 * (obs.get(k, 0) / mu[k] - 1) for k in ks])
    band = np.array([200 * sd[k] / mu[k] for k in ks])
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ax.fill_between(ks, -band, band, color=NULL, alpha=0.5, lw=0, label="Range expected by chance")
    ax.axhline(0, color=INK2, lw=1, ls="--")
    ax.plot(ks, pct, color=BLUE, marker="o", ms=8, mec=SURFACE, mew=2, label="Real players")
    ax.set_xticks(ks, [str(k) if k < max(ks) else f"{k}+" for k in ks])
    ax.set_xlabel("Length of losing streak (games)")
    ax.set_ylabel("More / fewer streaks\nthan chance (%)")
    ax.set_title("Long losing streaks happen a bit too often", loc="left")
    ax.legend(loc="upper left")
    save(fig, "slides/losing_streaks.png")


def slide_markov(null, models):
    perm = load("permutation.json")["full_shuffle"]
    nv = null["lrt_markov1"]
    m1 = models["lrt_markov1"]
    fig, ax = plt.subplots(figsize=(5.8, 3.9))
    ax.hist(nv, bins=30, color=NULL, edgecolor=SURFACE, linewidth=1, label="Simulated no-tilt histories")
    ax.axvline(m1["stat"], color=BLUE, lw=3, label="Real data")
    ax.set_title("Real data looks just like chance", loc="left")
    ax.text(0.02, 0.97,
            f"Simulation test: p = {perm['lrt_markov1']['p_perm']:.2f}\n"
            f"Textbook test: p = {m1['p_chi2']:.9f} (wrong)",
            transform=ax.transAxes, va="top", ha="left", fontsize=10.5, color=INK2, zorder=5,
            bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.92, pad=3))
    ax.set_xlabel("Test statistic")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    ax.grid(axis="y", visible=False)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=10)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    save(fig, "slides/per_player_test.png")


def main():
    models, eda = load("models.json"), load("eda.json")
    null = np.load(RES / "null_full.npz")
    fig_cond_win(models, null)
    fig_streak_coefs(null)
    fig_runs(eda)
    fig_markov(null, models)
    fig_gap()
    fig_power()
    with plt.rc_context(SLIDE_RC):
        slide_win_streak(null)
        slide_kda_streak(null)
        slide_gap()
        slide_runs(eda)
        slide_markov(null, models)
    print("figures ->", sorted(str(p.relative_to(FIG)) for p in FIG.rglob("*.png")))


if __name__ == "__main__":
    main()
