# Handover: tilt-analyzer

What was run, what each experiment was meant to determine, how it was done, and what came out.
Written 2026-11-23; extended 2026-11-26.
- E1–E10 numbers come from `results/*.json` (41,192 players).
- X1–X13 numbers come from `results/extended/*.json` (the full download, see §2b).

**Project question:** in high-elo League of Legends, does a loss (or a losing streak) change a player's next
game, or are streaks what independent games with player-specific skill would produce anyway?

**Short answer:** a small, real, short-lived effect. After a loss the next-game win probability is about 1.0 pp
lower than after a win (z = −19), and KDA is about 0.02 SD lower. The effect is concentrated in games
played straight away and is gone after a 3+ hour break. Naive analyses get this wrong in both directions,
so every estimate is calibrated against Monte Carlo nulls.

The extended analyses (§2b) back this up:
- It holds when the two teams in the same match are compared, which largely controls for matchmaking.
- It fades with a half-life of about 47 minutes.
- Fatigue and time of day don't explain it.
- Blowouts and poor personal games sting more.
- After a loss, players do less vision work and are more likely to switch to a champion they've never played.

---

## 0. Data acquisition and validation

### 0.1 Getting a ~1 GB subset of a 16 GB file

**Goal:** analyse the DraftRec data without downloading the full 16 GB `user_history.npy`.

**How:**
- The file is a float32 array `(62466 players, 1145 slots, 57 features)` behind a 128-byte `.npy`
  header. The header was read with a range request and checked against the file size.
- Each player is a contiguous block, and their real games fill the start of it; the rest is zero padding.
- The authors' Synology share supports HTTP `Range` requests, so `src/tilt/remote.py` fetches only each
  player's real rows. It opens the public share link to get a session cookie, then requests byte ranges.
- How many rows to fetch per player comes from the match CSVs (largest history index + 3). The real
  history end is found as the first row whose champion is PAD (0).
- Kept only players with ≥ 20 games: 41,192 players, 3,883,771 games (95% of all games), 845 MB.
  This is effectively the full usable dataset, not a sample.
- `scripts/fetch_history.py` (8 threads, resumable chunks of 1,000 players) took about 36 minutes.

**Didn't work:**
- Multi-range requests (`bytes=a-b,c-d,...`): the relay drops the connection.
- The share's web Download button uses a WebRTC downloader, so there's no plain URL to capture from it.

### 0.2 Building the table and sanity checks

**Goal:** confirm the decoding is right before modelling anything.

**How:** `scripts/build_and_validate.py` decodes the chunks and joins timestamps from the match CSVs.
Feature layout: champion, role, team, 10 bans, win (4 = loss, 5 = win), then 43 stats.

| Check | Result |
|---|---|
| Matches with all 10 players in the subset | 220,536 |
| Every complete match has exactly 5 winners and 5 losers | 100% |
| Teammates always share an outcome | 100% |
| Timestamps strictly increase with history index | 100%, so the order is chronological |
| Games with a timestamp | 70.5% |
| Overall win rate | 50.8% (blue side 51.0%, red side 50.5%) |
| Correlation between win and KDA | 0.53 |
| Stats are standardized | mean ≈ 0, SD ≈ 1 (the authors pre-standardized them) |

**Caveats:**
- Some history rows aren't in the match CSVs. They're still ordered, but have no timestamp.
- Only aggregate KDA is available; kills, deaths and assists aren't stored separately.
- KDA is normalized within each role (`kda_rz`) because roles differ a lot (supports die less, kill less).

---

## 1. Models compared

| Name | Assumption | Fit |
|---|---|---|
| M0 Independent Bernoulli | Each player's games are iid Bernoulli(pᵢ) | MLE p̂ᵢ = win share |
| M1 Markov(k), k = 1, 2, 3 | Win chance depends on the last k outcomes, fit separately per player | MLE from transition counts; LRT vs. M0 |
| M2 Logistic regression | logit P(win) = player baseline log-odds + streak dummies + side + role | `statsmodels` Logit with player-clustered SEs |
| FE linear probability model | Yᵢₜ = αᵢ + Σₖ βₖ·1[Lᵢₜ = k] + εᵢₜ | Within estimator with player-clustered SEs (`stats.fe_ols`) |
| M3 Performance | Same FE model with role-normalized KDA as the outcome | Within estimator |

- Lᵢₜ is the number of consecutive losses immediately before game t.
- The main contrast is `win_after_loss`: the FE coefficient on 1[Lᵢₜ ≥ 1], i.e. after a loss minus after a win, within player.
- Each player's first 5 games are only used as history (`BURN = 5`), so 3,677,811 outcomes are analysed.

---

## 2. Experiments

Each entry says what it was meant to determine, how, and the result.

### E1. Descriptives (`eda.json`)

**Goal:** see the raw patterns and check whether player skill varies enough to confound pooled comparisons.

**Results:**
- **Skill heterogeneity:** player win rates have SD 7.5 pp vs. 6.7 pp from binomial noise alone, so skill
  differences are real. The 5th–95th percentile range is 38.2%–63.0%.
- **Raw next-game win rate by preceding losing streak (k = 0…5+):** 51.3, 50.4, 49.9, 49.5, 49.6, 48.9%.
- **Losing-run lengths vs. random ordering:** the same count was done on 50 within-player shuffles.
  - Real data has slightly fewer runs of length 1–2 (−1.3% and −1.2%).
  - It has more runs of length ≥ 4 (+1.5% at length 4, rising to +14% at 12+).
  - That's a model-free sign of positive dependence. Longest run: 23.
- **Requeue behavior:** 54.6% of next games start within 45 min after a loss vs. 51.0% after a win.
  The median start-to-start gap is 41.6 vs. 44.2 min.

### E2. Naive pooled comparison

**Goal:** show what you'd conclude by ignoring player skill.

**Result:** pooled P(W | prev L) − P(W | prev W) = −1.29 pp. This mixes tilt with heterogeneity, because
weaker players have both more losses before games and lower win rates. It is not used as evidence.

### E3. Markov chains vs. Bernoulli (LRT)

**Goal:** formally test M0 against history dependence, as the proposal planned.

**How:** sum over players of 2·(loglik Markov(k) − loglik Bernoulli), for orders 1–3 (`stats.markov_lrt`).
It was compared against the χ² distribution and against the Monte Carlo nulls (E7).

| Order | LRT | df | χ² p | Shuffle p | Window p | Parametric-M0 p |
|---|---|---|---|---|---|---|
| 1 | 42,913 | 41,192 | 1.6e-9 | 0.40 | 0.58 | 0.60 |
| 2 | 131,905 | 123,576 | 1e-60 | 0.69 | 0.73 | 0.45 |
| 3 | 320,858 | 288,344 | ≈ 0 | 0.43 | 0.61 | 0.005 |

**Conclusions:**
- **The χ² approximation is badly miscalibrated here.** Players have about 90 games each, so the per-player
  cells are sparse, and the null mean sits 1,600–32,000 above df.
- **The per-player Markov test has almost no power.** It spends 41k–288k degrees of freedom on
  player-specific dependence, which dilutes a small common shift.
- **One unresolved oddity:** order 3 exceeds the parametric M0 null but not the exact permutation null. The
  permutation test conditions on each player's win count, so it's the one to trust.

### E4. Fixed-effects estimate of the loss effect (main result)

**Goal:** estimate one shared "after a loss" effect while comparing each player only to themselves.

**How:** `stats.fe_ols` with player-clustered SEs. A raw FE estimate with a lagged outcome is biased
(see E7), so every estimate is reported as observed − null mean.

| Win probability (pp) | Raw FE | Shuffle null mean | Bias-corrected | z | Window-null corrected |
|---|---|---|---|---|---|
| After any loss | +0.10 (SE 0.053) | +1.11 | **−1.01** | −19.2 | −0.57 (z −11.9) |
| Streak 1 | −0.15 | +0.57 | −0.72 | −11.0 | −0.47 |
| Streak 2 | −0.01 | +1.14 | −1.15 | −13.5 | −0.67 |
| Streak 3 | +0.24 | +1.69 | −1.45 | −13.0 | −0.77 |
| Streak 4 | +0.97 | +2.25 | −1.28 | −8.4 | −0.45 |
| Streak 5+ | +1.50 | +3.38 | −1.88 | −11.9 | −0.75 |

- Taken at face value, the raw coefficients say losing streaks help, which is the finite-sequence bias at work.
- The clustered SE (0.053 pp) matches the null SD (0.053 pp). So the problem is a shifted center, not the spread.

### E5. Logistic regression (M2)

**Goal:** run the logistic model the proposal planned, with side and role controls.

**Results:**
- Odds ratios for streaks 1 to 5+: 0.994, 1.000, 1.010, 1.039, 1.061.
- Red side OR 0.974.
- LRT for any streak effect: χ²₅ = 145, p = 1e-29.

This carries the same finite-sample bias as E4 (it looks like a "bounce-back"), so it's reported only as an
illustration. The FE model with Monte Carlo calibration is the inferential result.

### E6. Performance (KDA) after losses

**Goal:** check whether players actually play worse, not just lose more.

**How:** the E4 model with `kda_rz` as the outcome. A second version adds the current game's result as a
control, to separate "plays worse" from "loses again, so KDA is low".

| KDA (SD) | Bias-corrected (shuffle) | z | Window null |
|---|---|---|---|
| After any loss | −0.023 | −21.6 | −0.013 |
| Holding current result fixed | −0.012 | −13.6 | −0.007 |
| Streak 1 / 2 / 3 / 4 / 5+ | −0.014 / −0.025 / −0.037 / −0.033 / −0.045 | −11 to −17 | −0.009 to −0.022 |

### E7. Monte Carlo nulls (the inference engine)

**Goal:** get valid null distributions despite two opposite biases:
1. **Heterogeneity (E2)** creates fake "tilt" in pooled data.
2. **Finite-sequence streak bias** creates a fake "bounce-back" within a player (Miller & Sanjurjo 2018;
   Nickell bias of fixed effects with a lagged outcome). With about 90 games per player it is +1.1 pp for
   "win after loss" and +3.4 pp at 5+ losses.

**How** (`scripts/run_analysis.py`, `stats.permute`). Every statistic is recomputed on data generated with no
temporal dependence:

| Null | B | What it keeps | What it destroys |
|---|---|---|---|
| Full within-player shuffle | 500 | Each player's win count, KDA values, roles | All ordering. This is the exact conditional test of M0. |
| Parametric bootstrap under M0 | 200 | p̂ᵢ and history lengths (iid Bernoulli draws) | All ordering. Cross-check: null mean +1.10 vs. shuffle +1.11 pp, so they agree. |
| Window shuffle (blocks of 20 games) | 200 | Slow skill drift over the summer | Only short-range dependence. This is the conservative check. |

- Bias-corrected estimate = observed − null mean.
- p-values are permutation p-values with the +1 correction. The minimum possible is 1/501 ≈ 0.002, so
  z-scores against the null are also reported.
- Benjamini–Hochberg over 11 primary tests: everything rejects (q = 0.003) except the three Markov LRTs.
- Nulls are stored in `results/null_full.npz`, `null_window20.npz` and `null_m0.npz`.

### E8. Is it tilt? Effect by time between games (`gap.json`)

**Goal:** tell a transient post-loss state (tilt) apart from slow skill drift.

**How:**
- The gap between consecutive games is measured start to start. The first threshold tried, 15 min, was
  wrong: start-to-start gaps include the ~30 min game, and the distribution peaks at 30–40 min.
- Final buckets: back-to-back ≤ 45 min, short break 45 min–3 h, new session > 3 h.
- Fitted as an FE model with loss × gap-bucket interactions, on the 2.25M rows whose previous game has a
  timestamp.
- Null: shuffle outcomes within player while keeping the gap structure fixed (B = 200).

| Gap | Win (pp) | p | KDA (SD) | p |
|---|---|---|---|---|
| ≤ 45 min | −1.47 | 0.005 | −0.028 | 0.005 |
| 45 min–3 h | −0.70 | 0.005 | −0.020 | 0.005 |
| > 3 h | +0.11 | 0.42 | −0.012 | 0.005 |
| ≤ 45 min minus > 3 h | −1.86 | 0.005 | −0.018 | 0.005 |

**Conclusion:** the win penalty is concentrated in back-to-back games and is gone after a 3+ hour break.
Slow skill drift can't produce that pattern; a short-lived post-loss state would.

### E9. Robustness subgroups (`subgroups.json`)

**Goal:** make sure no single role or player type drives the result.

**How:** reran E4/E6 within subgroups (B = 100 shuffles each).

| Subgroup | Win after loss, bias-corrected (pp) | z | KDA (SD) |
|---|---|---|---|
| Top | −0.64 | −4.8 | −0.021 |
| Jungle | −1.10 | −8.1 | −0.019 |
| Mid | −1.06 | −8.6 | −0.022 |
| ADC | −0.65 | −4.8 | −0.018 |
| Support | −0.85 | −6.2 | −0.015 |
| History length, short / mid / long tercile | −1.19 / −1.41 / −0.85 | −7.9 / −12.0 / −11.8 | −0.024 / −0.028 / −0.020 |

### E10. Power and calibration (`power.json`)

**Goal:** check that the test has the right false-positive rate and enough power, and that the bias
correction recovers a known effect.

**How:**
- Simulated each player as a stationary two-state Markov chain with their own p̂ᵢ and history length:
  P(W | prev W) = p + δ(1−p) and P(W | prev L) = p − δp. The stationary mean stays p and the gap is exactly δ.
- Ran the E4 estimator on 60 simulated datasets per δ.
- The first grid (0.25–2 pp) was too coarse: everything had power 1. It was rerun on a finer grid.

| δ (pp) | 0 | 0.05 | 0.10 | 0.15 | 0.20 | 0.30+ |
|---|---|---|---|---|---|---|
| Power | 0.067 (size) | 0.15 | 0.63 | 0.87 | 0.97 | 1.00 |
| Bias-corrected mean (pp) | −0.01 | −0.05 | −0.11 | −0.16 | −0.21 | ≈ −δ |

**Conclusion:** the estimator recovers −δ (for example −1.004 at δ = 1), the test has about the right
size, and the observed ~1 pp effect is far above the detection limit (~0.14 pp for 80% power).

---

## 2b. Extended analyses (X1–X13, from `ANALYSIS_PLAN.md`)

Code: `scripts/run_extended.py`. Results: `results/extended/*.json`. Figures: `figures/extended/`.
The full run took about 50 minutes on 9 cores; 20 minutes of that is the 5,000-reshuffle null in X13.

### Data update: the rest of the players

- **What was fetched:** the remaining 21,274 players with fewer than 20 history rows listed in the match
  CSVs. Only their real rows were taken: 93 MB, for 902 MB in total.
- **Coverage:** all 62,466 players and 4,146,414 games are now local, so nothing of the 16 GB file is
  missing except zero padding.
- **Downloader changes** (`fetch_history.py`):
  - It now extends a history in steps instead of pulling the whole 1,145-slot block.
  - It skips players it already has.
  - It has a hard cap (`--hard-cap-gb 1.5`).
- **Sample definition changed.** "≥ 20 games" now uses each player's true history length, not the
  CSV-listed span. Some short-listed players actually have more games, so the main sample is **44,319
  players** (was 41,192).
  - The headline estimate barely moves: −1.01 pp (z −19.6) on the new sample vs −1.01 pp on the old.
  - E1–E10 results were **not** rerun. `run_analysis.py --min-games 20` now uses the new definition.

Every statistic that involves a player's own lagged outcome is again reported as observed − mean of
within-player reshuffles (B = 200 unless noted), with permutation p-values. The smallest possible p is 0.005
at B = 200.

### X6. Within-match comparison (the matchmaking check)

**Goal:** remove the matchmaking-rating confound that §3 couldn't handle.

**How:**
- Use the 279,893 complete 5v5 matches.
- Predict whether blue wins from (# blue players who lost their previous game) − (# red players who did).
- Control for the teams' skill difference. Skill = each player's win rate excluding the current game,
  lightly shrunk, on the logit scale.
  - Under independent games this control can't create a fake effect: given a player's total, the order of
    their other games carries no information about their skill.
- Both teams are matched against each other, so a rating shift after a loss affects the comparison much
  less.
- Lag-k versions (a game lost k games ago) serve as placebos.
- HC1 standard errors.

| Which earlier game | 1 | 2 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|
| Team win change per such player (pp) | **−0.84** | −0.60 | −0.36 | −0.34 | −0.17 | −0.28 |
| SE | 0.06 | 0.06 | 0.06 | 0.07 | 0.08 | 0.11 |

- On the same matches, lag 1 minus lag 10 is **−0.64 pp (SE 0.11)**. The lag-10/20 values estimate
  leftover skill confounding (about 0.2 pp), so the short-term effect net of it is about −0.65 pp.
- Raw view: blue wins 53.7% when red has 3 more players coming off a loss, and 46.5% when blue has 3 more.
- Blue and red counts have equal and opposite coefficients (−0.85 / +0.84 pp), as they should.

**Conclusion:** the effect survives a design where matchmaking acts on both sides. It is about the same
size as the within-player estimate and fades over a few games.

### X4. Three-game histories (momentum vs tilt)

**Goal:** separate "wins help" from "losses hurt"; so far only the difference was identified.

**How:** next-game win rate minus the player's own rate, after each of the 8 three-game histories,
bias-corrected (B = 500).

| History (oldest → newest) | WWW | LWW | WLW | WWL | LLW | LWL | WLL | LLL |
|---|---|---|---|---|---|---|---|---|
| vs own average (pp) | **+1.03** | +0.57 | +0.37 | −0.02 | −0.01 | −0.42 | −0.63 | **−0.99** |

- **Momentum:** WWW vs the mixed histories +1.05 pp. **Tilt:** LLL vs mixed −0.96 pp.
- **Asymmetry:** +0.09 pp, p = 0.47, so the two are symmetric.
- **Recency:** WWL − LWW = −0.58 pp and LLW − WLL = +0.61 pp (both p = 0.002). The latest game matters
  most.

**Conclusion:** recent results push the next game both ways about equally. "Tilt" is half of a
symmetric short-term form effect.

### X1. Conditional logit and split-panel jackknife

**Goal:** give the proposal's logistic model valid inference, and check the reshuffle correction with an
analytic one.

**How:**
- Exact conditional (fixed-effects) logit for "after a loss". With one binary regressor the conditional
  likelihood is Fisher's noncentral hypergeometric, so Newton's method is exact and fast.
- The code is checked against statsmodels `ConditionalLogit` in the tests.
- Split-panel jackknife (Dhaene & Jochmans 2015): 2·full − mean(first-half, second-half estimates).

| Estimator | Raw | Reshuffle null mean | Bias-corrected | z |
|---|---|---|---|---|
| Conditional logit (log-odds) | +0.006 | +0.047 | **−0.040** (≈ −1.0 pp) | −18.6 |
| Conditional logit, jackknife | −0.048 | −0.000 | −0.048 | −21.8 |
| FE linear probability (pp) | +0.11 | +1.12 | **−1.01** | −19.1 |
| FE linear probability, jackknife (pp) | −1.19 | −0.00 | −1.18 | −21.8 |

**Conclusion:**
- The jackknife's null mean is about 0, so it removes the finite-sequence bias analytically.
- It lands close to the reshuffle correction, slightly larger at −1.18 vs −1.01 pp.
- The logistic and linear models agree.

### X5. How fast does it fade? (dose-response on minutes since the last game)

**How:**
- Loss effect in 8 gap bins (start-to-start minutes).
- A decay curve fitted on gaps ≤ 24 h:
  win ~ a·loss + b·loss·e^(−gap/τ) + c·e^(−gap/τ) + d·log gap + player FE.
- τ by profile least squares; confidence intervals from a player bootstrap (B = 100).

| Gap | <35 min | 35–45 | 45–60 | 1–1.5 h | 1.5–3 h | 3–8 h | 8–24 h | >24 h |
|---|---|---|---|---|---|---|---|---|
| Win (pp) | **−1.76** | −0.97 | −0.96 | −0.33 | −0.64 | −0.76 | +0.05 | **+0.82** |
| p | 0.005 | 0.005 | 0.005 | 0.16 | 0.01 | 0.005 | 0.90 | 0.005 |

- **Half-life:** about **47 min** (τ = 68 min), with a wide bootstrap 95% CI of 13–109 min.
- **Persistent part:** a = −0.03 pp (p = 0.86), so nothing persists.
- **Effect at a typical back-to-back gap (35 min):** −1.39 pp (z −17.7).
- **Open thread:** the +0.82 pp after a gap of more than a day. One candidate is the matchmaking rebound:
  after a rating drop, opponents are easier, and that shows once the tilt has faded. If so, the short-gap
  tilt net of matchmaking would be larger than measured. This is not tested.

### X7. Fatigue, session position and time of day

**How:**
- A session is a run of games with start-to-start gaps ≤ 2 h.
- Local hour is UTC+9, assuming the Korean server; activity bottoms out at 6–8 am KST.
- Uses the 1.79M rows with a known session position.

| | Bias-corrected (pp) | p |
|---|---|---|
| Loss effect, 2nd+ game of a session | −1.21 | 0.005 |
| Same, controlling for session position, hour and back-to-back play | −1.22 | 0.005 |
| Loss effect when the next game starts a new session (pos 1) | +0.13 | 0.24 |
| Loss effect at session positions 2 / 3 / 4 / 5+ | −1.58 / −0.99 / −1.30 / −0.96 | all 0.005 |
| Win rate at session position 5+ vs 1 (fatigue) | −0.31 | 0.06 |
| Loss effect at night / morning / afternoon / evening | −1.05 / −0.74 / −0.53 / −0.79 | all 0.005 |

**Conclusion:**
- Fatigue and time of day don't explain the effect: controlling for them changes nothing.
- The effect doesn't carry into a new session, consistent with X5.
- There's a hint that it's larger late at night.

### X8. What kind of loss stings?

**How:** dummies for the type of previous loss, with "previous game won" as the reference:
- **Severity:** terciles of own-minus-opponent team gold. Complete matches only; others go in an "unknown"
  category.
- **Length:** terciles of total match gold.
- **Blame:** own role-normalized KDA below or above the median among losses.

| Previous loss | Win next (pp) | | Previous loss | Win next (pp) |
|---|---|---|---|---|
| Blowout (far behind in gold) | −1.90 | | Played poorly (low KDA) | −1.31 |
| Middling | −1.73 | | Played well (high KDA) | −0.72 |
| Close | −1.38 | | Short / long game | −1.70 / −1.69 |

- **Blowout − close:** −0.52 pp (p = 0.005). **Low − high KDA:** −0.59 pp (p = 0.005).
- **Short − long game:** 0.0 (p = 0.96).

**Conclusion:**
- How badly the team lost, and how badly the player personally did, both make the next game worse.
- Game length doesn't matter.

### X11. Effort and champion choice after a loss

**How:**
- FE model on role-normalized stats, holding the next game's own result fixed. "Lost again" therefore
  doesn't count as "tried less".
- Champion choice: whether the next pick is the player's most-played champion, or one never played before.
- Benjamini–Hochberg over the 12 tests; every one survives (q ≤ 0.045).

| Outcome after a loss vs after a win | Effect |
|---|---|
| Control wards bought | **−0.038 SD** (z −42) |
| Vision score | −0.031 SD |
| Wards placed / enemy wards destroyed | −0.023 / −0.023 SD |
| Objective damage / CS / damage taken | −0.010 / −0.008 / −0.007 SD |
| Gold / damage to champions | −0.003 / −0.002 SD |
| Picks their most-played champion | **−2.1 pp** (share 39%) |
| Picks a champion never played before | **+2.1 pp** |
| Extra win effect if they do go back to their main | +0.24 pp (q = 0.045; descriptive, since players choose the champion) |

**Conclusion:**
- After a loss, players cut the low-glory team work (vision, wards, objectives) much more than their own
  damage or gold.
- They also branch out to new champions rather than retreating to a comfort pick.

### X10. Requeue and stopping

**How:** FE models of the time until the next game, on the current game's result. There's no lagged
outcome here, so no reshuffle correction is needed. Plus a Cox model stratified by player, on 6,000
players.

| | After a win | Loss effect |
|---|---|---|
| Next game within 45 min | 51.2% | **+3.9 pp** (SE 0.1) |
| Stops for 3+ hours | 25.0% | −1.1 pp |
| Gap length | | −4.5% |
| Cox hazard ratio of starting the next game | | 1.037 (95% CI 1.029–1.045) |

- By the length of the losing streak just ended (1 → 5+), the chance of stopping for 3+ hours goes from
  −2.1 to +2.2 pp.
- So players **chase after one loss and quit after a long streak.**

### X2. Do some players tilt more than others?

**How:**
- Per-player δᵢ = P(win | prev loss) − P(win | prev win), for players with ≥ 10 games after each.
- The excess of their spread over sampling noise estimates τ², the variance of true tilt; it's calibrated
  against reshuffles.
- Correlations with skill and volume are bias-corrected the same way.

**Results:**
- **Spread of true tilt:** τ ≈ 1.2 pp (excess variance p = 0.04, so weak evidence). If tilt is normally
  distributed, about 79% of players have a negative δᵢ.
- **Average:** δ̄ = −0.99 pp, the same as E4.
- **Skill:** essentially no relation (r = −0.015). By skill tercile: −0.96 / −0.92 / −1.14 pp.
- **Experience:** players with more games tilt slightly less (r = +0.024, p = 0.005).
- **By main role:** jungle −1.23, mid −1.06, ADC −1.06, support −0.85, top −0.85 pp.

### X3. Does history improve prediction?

**How:**
- Players with ≥ 30 games. Train on the first 80% of each history and test one step ahead on the last 20%
  (771k games).
- Loss-effect sizes are estimated and bias-corrected on the training part only.
- Confidence intervals from a bootstrap over players.

| Model | Log loss vs player win rate (× 1000; negative = better) |
|---|---|
| Loss effect, uncorrected | **+0.19** (worse) |
| Loss effect, bias-corrected | −0.17 |
| Loss-streak effects, corrected | −0.20 |
| Recent form (last 10 games) | −0.89 |
| Recent form + loss streaks | **−1.00** |
| Separate Markov chain per player (shrunk / unshrunk) | +2.0 / +10.7 (much worse) |

**Conclusion:**
- The tilt effect is real but tiny for prediction.
- Using the uncorrected estimate makes predictions worse, which is the practical cost of the bias.
- Per-player Markov chains overfit badly, the out-of-sample version of the E3 power problem.
- Recent form, which includes slow skill drift, is worth more than tilt.

### X12. Hidden "tilt state" model

**How:**
- Two sticky hidden states (normal / tilted) with shared switching probabilities.
- The tilted state has a lower win chance. The player's rate is fixed so the long-run mean matches their
  win rate.
- LRT vs independent games, calibrated by 30 reshuffles.
- States are constrained to be persistent. Unconstrained, two states flipping every game fit the
  anti-streakiness that reshuffled data has by construction.

**Result:**
- The best fit puts the tilted state's win drop at 0, with LRT = 0 in both real and reshuffled data.
- Like the per-player Markov test (E3), a likelihood model of the raw sequences can't see the effect,
  because tilt and the finite-sequence bias roughly cancel in the raw data (raw FE estimate +0.1 pp).
- Effects of this size are only visible after bias correction.

### X5b, X9, X13. Robustness and tidy-ups

**X5b, sensitivity.** Bias-corrected win effect (z), B = 200 each:

| Min games / burn-in | 6/5 (all usable) | 10/5 | 20/5 | 50/5 | 20/1 | 20/3 | 20/10 |
|---|---|---|---|---|---|---|---|
| Players | 58,470 | 54,125 | 44,319 | 26,343 | 44,319 | 44,319 | 44,319 |
| Win after loss (pp) | −1.02 (−21) | −1.02 (−20) | −1.01 (−19) | −0.99 (−19) | −1.01 (−19) | −1.01 (−19) | −1.00 (−18) |

KDA stays between −0.022 and −0.023 SD throughout.

**X9, two-way clustering by player and match.** The SE is 0.0545 pp vs 0.0526 pp player-clustered (+4%).
Shared matches don't matter.

**X13a, 5,000 reshuffles.**
- Win after loss: −1.01 pp, z −19.6. KDA: −0.023 SD, z −22.0.
- p = 0.0002 for both, the smallest possible at this B.

**X13b, the order-3 Markov oddity.**
- The parametric M0 null is centred 3,300 below the reshuffle null (about 4 null SDs; 317,451 vs 320,726),
  so the observed 320,858 looks significant only against M0.
- The M0 redraw adds a second layer of binomial noise: simulated player win rates have SD 10.5 pp vs
  7.9 pp observed. That changes how sparse the per-player transition cells are.
- The per-player shift needed is only about 0.08 LRT units. That's below what the small simulation in
  X13 can resolve: E[LRT₃] at n = 90 is 7.4–7.7 for p from 0.3 to 0.7.
- So this is **partly explained.** Either way, the reshuffle null conditions on each player's actual win
  count and remains the one to trust.

---

## 3. Limitations and open threads

- **No MMR.** Matchmaking gives easier opponents after a loss, which works against finding tilt.
  - *Partly addressed by X6*: the within-match design gives −0.84 pp per player.
  - The +0.8 pp after day-long breaks (X5) may be the matchmaking rebound; untested.
- **Other short-term states.** *Fatigue and time of day were ruled out by X7.* Connection problems or
  similar can't be tested with this data.
- **Incomplete histories.** Uncollected games between rows make some "consecutive" games not truly
  consecutive, which biases toward zero. E8 and X5 partly address this.
- **Players share matches.** *Addressed by X9*: two-way clustering changes the SE by 4%.
- **Done since the first handover:**
  - conditional logit (X1)
  - dose-response on minutes since the last game (X5)
  - heterogeneity of tilt across players (X2, a method-of-moments stand-in for a mixed model)
- **Still untried:** a full mixed-effects logistic model; an HMM with player-specific switching.
- **Selection.** *Addressed by X5b*: including every player with at least one usable game gives the same
  −1.02 pp.
- **Choice is endogenous.** The champion-choice and comfort-pick results (X11) and the requeue results (X10)
  describe behaviour, not causal effects of that behaviour.
- **Region and time zone.** The Korean server is inferred from the activity pattern; DraftRec doesn't state
  it.

---

## 4. Reproducing

```bash
uv sync
git clone --depth 1 https://github.com/dojeon-ai/DraftRec.git data/external/DraftRec
uv run python scripts/fetch_history.py        # ~36 min, ~0.85 GB, resumable (players with >= 20 listed games)
uv run python scripts/fetch_history.py --min-games 1 --max-games 20 --prefix small --budget-gb 0.2  # ~17 min, +93 MB, the rest
uv run python scripts/build_and_validate.py   # -> results/validation.json
uv run python scripts/run_analysis.py         # ~17 min on 8 cores -> results/*.json, null_*.npz
uv run python scripts/run_analysis.py --only-power --nsim 60   # power on the fine grid
uv run python scripts/make_figures.py         # -> figures/*.png and figures/slides/*.png
uv run python scripts/run_extended.py         # ~50 min on 9 cores -> results/extended/*.json (--only x04,x06; --quick)
uv run python scripts/make_extended_figures.py  # -> figures/extended/*.png
uv run pytest -q                              # 8 tests on the statistics code
```

Note: E1–E10 in `results/` were produced before the second download, on 41,192 players. Rerunning
`run_analysis.py` now uses the 44,319-player sample; X5b shows the headline barely moves.

| Path | Contents |
|---|---|
| `src/tilt/remote.py` | Byte-range reader for the remote `.npy` |
| `src/tilt/matches.py`, `src/tilt/build.py` | CSV → per-game rows; chunks → `data/processed/games.parquet` |
| `src/tilt/stats.py` | Streak features, within-player permutations, FE OLS, Markov LRT, conditional win table |
| `scripts/run_analysis.py` | E1–E10; CLI flags `--B --Bw --Bm0 --Bgap --Bsub --nsim --only-power` |
| `scripts/make_figures.py` | Report figures plus plain-language slide versions (`figures/slides/`) |
| `scripts/run_extended.py` | X1–X13; writes `data/processed/games_ext.parquet` (derived columns) and `results/extended/` |
| `scripts/make_extended_figures.py` | `figures/extended/`: within-match by lag, effect by gap, 3-game histories, effort, loss kind, prediction |
| `results/` | `validation`, `eda`, `models`, `permutation` (incl. BH), `gap`, `subgroups`, `power` (`.json`) plus null draws (`.npz`) |
| `report/REPORT.md` | Full write-up |
| `data/` | Git-ignored: DraftRec clone, raw chunks, parquet |

---

## 5. Slide deck (ECE225A Slides, Google Slides on the UCSD account)

- 11 slides in the copied template style, edited through Claude in Chrome. Plain-language bullets, with
  technical detail in 9-pt footnotes.
- The charts on slides 3 and 6–9 are the `figures/slides/` versions.
- Figures were inserted by serving the PNGs from a local viewer page, copying each to the clipboard and
  pasting it into Slides. This overwrites the system clipboard, so do it when nobody else is using it.
- The date on every slide is Nov 23, 2026; update it for the actual presentation day.
- Footnotes on slides 3 and 9 still describe their charts in the older wording ("observed ÷ expected",
  win/KDA numbers). They're accurate but could be aligned with the new chart labels.
