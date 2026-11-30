"""Figures for the extended analyses: results/extended/*.json -> figures/extended/*.png.

Error bars are bias-corrected estimate +/- 1.96 x the reshuffle-null SD (the null SD matches the
player-clustered SE, see HANDOVER E4) unless the analysis has its own standard errors.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as mf  # noqa: E402  (shared style, palette and save())

plt = mf.plt
BLUE, INK2, NULL = mf.BLUE, mf.INK2, mf.NULL
EXT = mf.ROOT / "results/extended"


def load(name):
    return json.loads((EXT / f"{name}.json").read_text())


def bc(d, key, scale=100):
    v = d[key]
    return v["bias_corrected"] * scale, 1.96 * v["null_sd"] * scale


def zero_line(ax, horizontal=True):
    (ax.axhline if horizontal else ax.axvline)(0, color=INK2, lw=0.9, ls="--", zorder=1)


def dots(ax, y, est, err, labels):
    ax.errorbar(est, y, xerr=err, fmt="o", color=BLUE, ms=7, mec=mf.SURFACE, mew=1.5, elinewidth=1.6, capsize=0, zorder=3)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    zero_line(ax, horizontal=False)


def fig_within_match():
    r = load("x06_within_match")["separate_by_lag"]
    lags = [1, 2, 3, 5, 10, 20]
    est = np.array([r[f"lag{k}"]["beta_per_player"] for k in lags]) * 100
    se = np.array([r[f"lag{k}"]["se"] for k in lags]) * 100
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    x = np.arange(len(lags))
    ax.errorbar(x, est, yerr=1.96 * se, fmt="o-", color=BLUE, ms=7, mec=mf.SURFACE, mew=1.5, elinewidth=1.6, capsize=0)
    zero_line(ax)
    ax.set_xticks(x, [f"{k}" for k in lags])
    ax.set_xlabel("Which earlier game was lost (1 = the game just before)")
    ax.set_ylabel("Change in team win chance\nper such player (pp)")
    ax.set_title("Within the same match: teammates fresh off a loss hurt the team", loc="left")
    save(fig, "within_match_by_lag.png")


def fig_gap_dose():
    r = load("x05_decay")
    labels = ["<35 min", "35-45", "45-60", "1-1.5 h", "1.5-3 h", "3-8 h", "8-24 h", ">24 h"]
    est, err = zip(*[bc(r, f"bin{j}") for j in range(8)])
    fig, ax = plt.subplots(figsize=(6.8, 3.7))
    x = np.arange(8)
    ax.errorbar(x, est, yerr=err, fmt="o", color=BLUE, ms=7, mec=mf.SURFACE, mew=1.5, elinewidth=1.6, capsize=0, label="Effect in each gap range")
    zero_line(ax)
    ax.set_xticks(x, labels, rotation=0, fontsize=8)
    ax.set_xlabel("Time from the start of the lost game to the start of the next game")
    ax.set_ylabel("Win chance after a loss\nvs. after a win (pp)")
    hl = r["half_life_min"]
    lo, hi = r["half_life_boot_ci95"]
    ax.set_title(f"The loss penalty fades within hours (half-life ≈ {hl:.0f} min, 95% CI {lo:.0f}-{hi:.0f})", loc="left")
    save(fig, "loss_effect_by_gap_fine.png")


def fig_history3():
    r = load("x04_history3")
    order = ["WWW", "LWW", "WLW", "WWL", "LLW", "LWL", "WLL", "LLL"]
    est, err = zip(*[bc(r, f"ex_{h}") for h in order])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    x = np.arange(8)
    ax.bar(x, est, color=BLUE, width=0.6, zorder=2)
    ax.errorbar(x, est, yerr=err, fmt="none", ecolor=INK2, elinewidth=1.2, zorder=3)
    zero_line(ax)
    ax.set_xticks(x, order)
    ax.set_xlabel("Last three results (oldest → most recent)")
    ax.set_ylabel("Next-game win chance vs.\nplayer's own average (pp)")
    ax.set_title("Wins help about as much as losses hurt; the latest game matters most", loc="left")
    save(fig, "three_game_histories.png")


def fig_effort():
    r = load("x11_effort_champion")
    rows = [
        ("ctrl_wards_rz_after_loss_ctrl_win", "Control wards bought", 1),
        ("vision_rz_after_loss_ctrl_win", "Vision score", 1),
        ("wards_killed_rz_after_loss_ctrl_win", "Enemy wards destroyed", 1),
        ("wards_placed_rz_after_loss_ctrl_win", "Wards placed", 1),
        ("dmg_obj_rz_after_loss_ctrl_win", "Objective damage", 1),
        ("cs_rz_after_loss_ctrl_win", "Minions killed (CS)", 1),
        ("dmg_taken_rz_after_loss_ctrl_win", "Damage taken", 1),
        ("gold_rz_after_loss_ctrl_win", "Gold earned", 1),
        ("dmg_champ_rz_after_loss_ctrl_win", "Damage to champions", 1),
    ]
    est, err = zip(*[bc(r, k, scale=s) for k, _, s in rows])
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    dots(ax, np.arange(len(rows)), est, err, [lab for _, lab, _ in rows])
    ax.set_xlabel("Next game after a loss vs. after a win (SD, same result held fixed)")
    ax.set_title("After a loss, players do less of the low-glory work", loc="left")
    save(fig, "effort_after_loss.png")


def fig_loss_kind():
    r = load("x08_loss_kind")
    rows = [
        ("sev_stomp", "Lost badly (far behind in gold)"),
        ("sev_mid", "Lost, middling gap"),
        ("sev_close", "Lost a close game"),
        ("blame_low_kda", "Lost and played poorly (low KDA)"),
        ("blame_high_kda", "Lost but played well (high KDA)"),
        ("len_short", "Lost a short game"),
        ("len_long", "Lost a long game"),
    ]
    est, err = zip(*[bc(r, k) for k, _ in rows])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    dots(ax, np.array([0, 1, 2, 3.4, 4.4, 5.8, 6.8]), est, err, [lab for _, lab in rows])
    ax.set_xlabel("Next-game win chance vs. after a win (pp)")
    ax.set_title("Blowouts and poor personal games sting more", loc="left")
    save(fig, "loss_kind.png")


def fig_prediction():
    r = load("x03_prediction")
    rows = [
        ("pooled_delta_raw", "Loss effect, uncorrected"),
        ("pooled_delta_corrected", "Loss effect, bias-corrected"),
        ("gap_corrected", "Loss effect by time gap"),
        ("streak_corrected", "Loss-streak effects"),
        ("recent_form_last10_l0.1", "Recent form (last 10 games)"),
        ("recent_form_plus_streak_corrected", "Recent form + loss streaks"),
        ("markov1_player_k50", "Separate Markov chain per player"),
    ]
    est = [r[k]["dlogloss_vs_M0_x1000"] for k, _ in rows]
    lo = [r[k]["dlogloss_ci95"][0] for k, _ in rows]
    hi = [r[k]["dlogloss_ci95"][1] for k, _ in rows]
    err = np.array([np.array(est) - np.array(lo), np.array(hi) - np.array(est)])
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    dots(ax, np.arange(len(rows)), est, err, [lab for _, lab in rows])
    ax.set_xlabel("Change in prediction error vs. 'each player's win rate' (log loss × 1000; left = better)")
    ax.set_title("History helps prediction, but only a sliver", loc="left")
    save(fig, "prediction_vs_baseline.png")


def save(fig, name):
    mf.save(fig, f"extended/{name}")


def main():
    for f in (fig_within_match, fig_gap_dose, fig_history3, fig_effort, fig_loss_kind, fig_prediction):
        try:
            f()
        except FileNotFoundError as e:
            print("skip", f.__name__, e)
    print("figures ->", sorted(str(p.relative_to(mf.FIG)) for p in (mf.FIG / "extended").glob("*.png")))


if __name__ == "__main__":
    main()
