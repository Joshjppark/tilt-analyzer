# Does losing make you lose? Temporal dependence in high-elo League of Legends

**Data:** DraftRec ranked solo-queue histories (Diamond 2+, Jun 1 – Sep 9 2021).
**Sample analysed:** 41,192 players with ≥ 20 games, 3,883,771 player-games
(3,677,811 outcomes analysed after a 5-game burn-in per player).

## TL;DR

- **Yes, a loss is followed by slightly worse results.** After accounting for each
  player's skill, a player's next-game win probability is **≈ 1.0 pp lower after a
  loss than after a win** (bias-corrected; permutation z = −19). Their role-normalized
  KDA is **≈ 0.023 SD lower**. Both effects survive a drift-robust null (−0.57 pp,
  −0.013 SD), the Benjamini–Hochberg correction, and every role and history-length subgroup.
- **The effect is short-lived.** It is largest when the player queues straight back
  up (−1.47 pp within 45 min of the previous game's start) and **disappears after a
  break of more than 3 hours** (+0.11 pp, p = 0.42).
- **Players queue faster after losing.** 54.6% start their next game within 45 min
  after a loss vs. 51.0% after a win.
- **The naive analyses all point the wrong way, or rest on invalid tests.** Raw win
  rates fall with streak length mostly because weaker players have more streaks.
  The within-player regression *without* bias correction shows losing streaks *raising*
  win probability. The textbook χ² Markov test "rejects" at p = 10⁻⁹ purely because
  its asymptotics fail here. The permutation (Monte Carlo) nulls are what make the
  analysis valid.

## 1. Question and models

For player *i* and game *t*, let $Y_{it}\in\{0,1\}$ be the outcome and
$L_{it}$ the number of consecutive losses immediately before game *t*.

| Model | Assumption | Fit |
|---|---|---|
| **M0 Independent Bernoulli** | $Y_{it}\sim\text{Bern}(p_i)$ iid | MLE $\hat p_i$ = win share |
| **M1 Markov(k)**, k = 1,2,3 | $P(Y_{it}=1)$ depends on the last *k* outcomes, separately for each player | MLE from transition counts; LRT vs M0 |
| **M2 Logistic regression** | logit $P(Y_{it}=1)$ = player baseline log-odds + streak dummies + side + role | MLE, player-clustered SEs |
| **FE-LPM** | $Y_{it}=\alpha_i+\sum_k\beta_k\,1[L_{it}=k]+\varepsilon_{it}$ | within (fixed-effects) estimator, player-clustered SEs |
| **M3 Performance** | same FE model with role-normalized KDA as the outcome | within estimator |

The main contrast, "win after loss", is the FE coefficient on $1[L_{it}\ge 1]$:
outcome after a loss minus outcome after a win, within the same player.

## 2. Why naive inference fails here (and what we do instead)

Two opposite biases contaminate the obvious analyses:

1. **Skill heterogeneity, which pushes estimates toward fake "tilt".** Player win rates vary
   more than binomial noise allows (SD 7.5 pp observed vs. 6.7 pp expected), so
   weaker players have more losing streaks *and* lose more next games. Pooling
   across players gives P(W | prev L) − P(W | prev W) = **−1.29 pp** even with no
   dependence at all. Fix: compare each player only to themselves (fixed effects, player baselines).
2. **Finite-sequence streak bias, which pushes estimates toward fake "bounce-back".** Within one
   finite sequence, conditioning on a run of losses leaves relatively more wins in the
   rest of the sequence (Miller & Sanjurjo 2018; the Nickell bias of fixed effects with a
   lagged outcome). With ~90 games per player this bias is **+1.1 pp** for "win after loss"
   and grows with streak length (+3.4 pp at 5+). It's a bias in the *center*, not the
   *spread*: the clustered SE (0.053 pp) matches the Monte Carlo SD (0.053 pp) almost
   exactly, so a standard *t*-test is precise but centered in the wrong place.

**Monte Carlo inference.** For every statistic we build its null distribution by
recomputing it on data generated under "no temporal dependence":

- **Full within-player shuffle** (B = 500): permute each player's game order. This keeps
  each player's win count, KDA values and roles, and destroys all ordering. It gives an exact
  conditional test of M0.
- **Parametric bootstrap under M0** (B = 200): simulate iid Bernoulli($\hat p_i$)
  sequences with the observed lengths. It agrees with the shuffle null (null mean +1.10 vs
  +1.11 pp), which cross-validates it.
- **Window shuffle** (B = 200, the conservative check): permute only within consecutive blocks of
  20 games. This keeps slow skill drift (players improving or declining over the
  summer, which also correlates nearby games) and destroys only short-range dependence.

The **bias-corrected estimate** is observed − null mean. The *p*-values are permutation
*p*-values (the minimum attainable is 1/(B+1) ≈ 0.002, so z-scores against the
null are also reported). Benjamini–Hochberg FDR is applied over the 11 primary tests.

## 3. Results

### 3.1 Descriptives

- Raw next-game win rate by preceding losing streak k = 0,1,2,3,4,5+:
  51.3, 50.4, 49.9, 49.5, 49.6, 48.9%. That's mostly heterogeneity (see §2).
- Losing runs of length ≥ 4 are 2–6% more common than random ordering produces,
  and singletons are 1.2% rarer. That's a direct, model-free sign of positive dependence
  ([figure](../figures/loss_run_lengths.png)).

![Losing-run lengths](../figures/loss_run_lengths.png)

### 3.2 Win probability after losses

![Conditional win rate vs baseline](../figures/cond_win_by_streak.png)

The observed curve (blue) sits *below* what independence produces (gray) at every
streak length. Compared with zero it looks like "losing streaks make you win more",
but that is the streak bias. Compared with the right null, it shows the opposite.

| Estimate (pp) | Raw FE | Shuffle null mean | **Bias-corrected** | z | Window-null bias-corrected |
|---|---|---|---|---|---|
| After any loss | +0.10 | +1.11 | **−1.01** | −19.2 | −0.57 (z = −11.9) |
| Streak 1 | −0.15 | +0.57 | **−0.72** | −11.0 | −0.47 |
| Streak 2 | −0.01 | +1.14 | **−1.15** | −13.5 | −0.67 |
| Streak 3 | +0.24 | +1.69 | **−1.45** | −13.0 | −0.77 |
| Streak 4 | +0.97 | +2.25 | **−1.28** | −8.4 | −0.45 |
| Streak 5+ | +1.50 | +3.38 | **−1.88** | −11.9 | −0.75 |

All are significant after BH (q = 0.003). There is little evidence that the effect keeps
growing beyond the first 1–2 losses. Most of it is "previous game was a loss".

![FE coefficients vs null](../figures/fe_streak_coefficients.png)

**Logistic regression (M2)** tells the same story and shows the same trap. The
streak odds ratios are 0.994, 1.000, 1.010, 1.039, 1.061 for k = 1…5+, and the LRT for any
streak effect has χ²₅ = 145 (p = 10⁻²⁹). Taken at face value that says long losing
streaks *raise* the odds of winning. Those coefficients contain the same finite-sample bias
as the FE model, which is why everything above is benchmarked against Monte Carlo nulls.

### 3.3 Markov chains vs. the Bernoulli model

![Markov LRT nulls](../figures/markov_lrt_null.png)

| Order | LRT stat | df | χ² p | **permutation p** | window p |
|---|---|---|---|---|---|
| 1 | 42,913 | 41,192 | 1.6 × 10⁻⁹ | **0.40** | 0.58 |
| 2 | 131,905 | 123,576 | 10⁻⁶⁰ | **0.69** | 0.73 |
| 3 | 320,858 | 288,344 | ≈ 0 | **0.43** | 0.61 |

Fitting a separate Markov chain to every player detects **nothing**. That is partly because
each player has only ~90 games, so the χ² approximation is badly off (the permutation
null sits ~1,600–32,000 above df). It is also because spending 41k–288k degrees of
freedom on player-specific dependence dilutes a small *common* shift. The
one-parameter FE contrast (§3.2) has ~80% power at a 0.14 pp effect (§3.6).
Lesson: a pooled, low-dimensional alternative is far more powerful than per-player
saturated models. (One discrepancy: the order-3 LRT exceeds the *parametric* M0 null,
p = 0.005, but not the exact permutation null. The permutation test conditions on each
player's win count and is the one we trust.)

### 3.4 Performance (KDA) after losses

Role-normalized KDA after a loss vs. after a win, within player:

| Estimate (SD units) | Bias-corrected (shuffle) | z | Window null |
|---|---|---|---|
| After any loss | **−0.023** | −21.6 | −0.013 |
| … holding the current game's result fixed | **−0.012** | −13.6 | −0.007 |
| Streak 1 / 2 / 3 / 4 / 5+ | −0.014 / −0.025 / −0.037 / −0.033 / −0.045 | −11 to −17 | −0.009 to −0.022 |

Players perform worse after losses, and roughly half of that drop shows up even in games
they go on to win. So it isn't only "lose again → low KDA".

### 3.5 Is it tilt? Time between games

Timestamps are game start times, so start-to-start gaps include the ~30 min game. Gaps
peak at 30–40 min. We split pairs of consecutive games into **back-to-back (≤ 45 min)**,
**short break (45 min–3 h)** and **new session (> 3 h)**, and estimated the after-loss
effect separately (FE model, the 2.25M games whose previous game has a timestamp,
B = 200 permutations).

![Loss effect by gap](../figures/loss_effect_by_gap.png)

| Gap | Win prob. (pp) | p | KDA (SD) | p |
|---|---|---|---|---|
| Back-to-back | **−1.47** | 0.005 | −0.028 | 0.005 |
| Short break | −0.70 | 0.005 | −0.020 | 0.005 |
| New session | +0.11 | 0.42 | −0.012 | 0.005 |
| Back-to-back − new session | −1.86 | 0.005 | −0.018 | 0.005 |

The win-probability penalty after a loss is concentrated in games played right away
and is gone after a few hours. Slow skill drift can't produce that pattern. It is
what a transient post-loss state, i.e. tilt, would produce. Players also requeue *faster*
after losses (54.6% vs 51.0% within 45 min; median gap 41.6 vs 44.2 min), which is
exactly the behavior that exposes them to it.

### 3.6 Robustness and power

| Subgroup | n outcomes | Win after loss (pp, bias-corr.) | z | KDA (SD) |
|---|---|---|---|---|
| Top | 737k | −0.64 | −4.8 | −0.021 |
| Jungle | 741k | −1.10 | −8.1 | −0.019 |
| Mid | 737k | −1.06 | −8.6 | −0.022 |
| ADC | 735k | −0.65 | −4.8 | −0.018 |
| Support | 727k | −0.85 | −6.2 | −0.015 |
| History ≤ 1st tercile | 402k | −1.19 | −7.9 | −0.024 |
| Middle tercile | 864k | −1.41 | −12.0 | −0.028 |
| Top tercile | 2.41M | −0.85 | −11.8 | −0.020 |

**Power / calibration (Monte Carlo).** We simulated stationary two-state Markov players
with $P(W|\text{prev }W)-P(W|\text{prev }L)=\delta$ and each player's own mean $\hat p_i$
and length. The bias-corrected estimator recovers −δ almost exactly: for example, a mean of
−1.004 pp at δ = 1 pp. The test rejects 6.7% of the time at δ = 0 (nominal 5%, 60 sims)
and has ~85% power at δ = 0.15 pp. Our estimate (δ ≈ 1 pp) is far above the detection limit.

![Power curve](../figures/power_curve.png)

## 4. Limitations

- **Matchmaking works against the finding.** After a loss, MMR falls and opponents get
  slightly easier, which should *raise* the next win probability. The data has no MMR, so
  the true tilt effect may be somewhat larger than estimated.
- **Tilt vs. other short-term states.** Fatigue, late-night play, or a bad connection
  also produce transient dependence. The gap analysis rules out slow drift but not these.
  Time-of-day controls would help.
- **Incomplete histories.** A player's history only contains matches the dataset
  collected, so some "consecutive" games have unseen games between them. That should bias
  toward zero. The gap analysis, restricted to timestamped pairs, partly addresses it.
- **Selection.** Only players with ≥ 20 games (95% of games). Overall win rate in the
  sample is 50.8%, so persistent players are slightly better than average.
- **Stats are pre-standardized** by the dataset authors and include only aggregate KDA
  (no separate deaths). Effects are in SD units, not raw KDA.
- **Not independent across players.** Teammates and opponents share a match. The
  within-player permutation treats players as independent units, which slightly understates
  uncertainty. With z-scores of 5–20 this doesn't change conclusions.

## 5. Reproducing

See the [README](../README.md). The full pipeline takes ~35 min to download and ~16 min to
analyse on 8 cores. All numbers above come from `results/*.json`.
