# Further analyses: plan

These are follow-ups to the experiments in [HANDOVER.md](HANDOVER.md) (E1–E10). All of them use data already in
the repo, except 5b, which needs one extra download of about 50 MB.

**Status (2026-11-26): all 13 items have been run locally** as X1–X13 in `scripts/run_extended.py`. The extra
download came to 93 MB, for 902 MB of real data in total. Results are in `results/extended/` and written up in
HANDOVER §2b.

Deviations from the plan:
- #2 used method-of-moments plus reshuffles instead of Stan.
- #12 constrains the hidden states to be sticky.
- #5 fits its decay curve on gaps ≤ 24 h.

## Compute

- **Most of the 16 GB file is padding.** `user_history.npy` is a 62,466 × 1,145 × 57 float32 array, but only about
  5% of the 1,145 slots per player hold real games. The rest is zeros.
- **We already have almost all the real data.** `scripts/fetch_history.py` fetches only the real rows: 845 MB covers
  every player with ≥ 20 games, which is 95% of all games. All players would be about 0.93 GB.
  `games.parquet` is 121 MB.
- **No GPU is needed.** Everything is counting, sparse regression and Monte Carlo reshuffles. The reshuffles are
  independent, so they parallelize across CPU cores or across jobs in a job array. The current full run takes
  about 17 minutes on 8 laptop cores.
- **Suggested job size:** 32–64 cores and 32–64 GB of RAM. Each worker holds a copy of the roughly 0.5 GB table,
  so memory grows with the number of workers. These are estimates; peak memory hasn't been measured.
- **If you want the full 16 GB file anyway:** it needs 16 GB of disk, not RAM. `np.load(path, mmap_mode="r")`
  reads it without loading it into memory.
- **Download where there's internet.** Compute nodes often have no outbound access, so run `fetch_history.py` on a
  login or transfer node. The DraftRec match CSVs are 46 MB.

## Tier 1: finish what the proposal promised

### 1. Conditional (fixed-effects) logistic regression

The proper logistic version of the E4 result, so the proposal's logistic model gets its own valid inference.

- **How:**
  - Fit a conditional logit grouped by player.
  - Correct its bias with the same within-player reshuffles used for E4.
- **Separate analytic check:** a split-panel jackknife, β_jk = 2·β̂ − ½(β̂_first half + β̂_second half).
- **Why:** if the jackknife agrees with the reshuffle correction, the Monte Carlo approach is independently
  confirmed.
- **Compute:** the slowest item, because the logistic model is refit for every reshuffle. Spread the fits across
  cores, ideally as a job array; around 200 reshuffles should be enough.

### 2. Do some players tilt more than others?

A per-player model with partial pooling, which fixes the main weakness of the Markov test (E3).

- **Why:** E3 has almost no power because it estimates up to 288k free parameters.
- **Model:** each player gets their own tilt effect δᵢ, drawn from a shared Normal(δ, τ²) distribution.
- **How:**
  - Reduce each player to four transition counts: win→win, win→loss, loss→win, loss→loss.
  - That's about 41k rows instead of 3.7M, so Stan or PyMC runs quickly on a CPU.
  - Test τ² = 0 against reshuffled data. The finite-sequence bias depends on each player's number of games and
    win rate, so calibrate per player.
- **Follow-up:** check whether tilt-proneness relates to skill, number of games or role.

### 3. Does history improve prediction?

- **How:**
  - Hold out the last 20% of each player's games.
  - Score M0, Markov(1–3), logistic and HMM (#12) on log-loss and Brier score.
  - Get confidence intervals by bootstrapping over players.
- **Why:** this measures practical significance. "Statistically real, but improves prediction by 0.0x%" is a clear
  message for a general audience.

### 4. Win streaks as well as losing streaks

- **How:** fit the full pooled Markov(3) table: all 8 three-game histories, fixed effects, corrected against the
  reshuffles.
- **Why:** it shows whether WWW lifts the next game as much as LLL drags it down. So far everything is "after a
  loss minus after a win", so momentum and tilt can't be told apart.

### 5. How fast does tilt fade?

- **Model:** the loss effect decays with the minutes since the previous game, β·exp(−gap/τ).
- **How:** estimate τ by maximum likelihood (profile over τ), with a confidence interval from the reshuffles.
- **Why:** it turns E8's three time buckets into one number, the half-life of tilt.

### 5b. Fetch the excluded players

- Download the remaining players with fewer than 20 games (about 50 MB).
- Rerun the main estimate with different `--min-games` and `BURN` settings.
- This checks that excluding those players didn't skew the result.

## Tier 2: rule out other explanations

### 6. Compare the two teams within each match

The strongest new design.

- **How:** in the 220,536 matches where all 10 players are in the data, predict which team wins from how many
  players on each team just lost (0–5 vs 0–5).
- **Why:** both teams in a match are matched against each other, so this mostly removes the matchmaking-rating
  effect that HANDOVER §3 couldn't control for.
- **Bonus:** it also tests whether tilt spreads between teammates, and whether facing opponents fresh off a loss
  helps you.
- **Inference:** the same within-player reshuffle null. Recompute the "just lost" indicators from each reshuffled
  sequence.

### 7. Fatigue vs. tilt

- **Controls:** the game's position in the session, session length and hour of day.
- **Interaction:** "just lost" × "games into the session".
- **Why:** HANDOVER §3 lists fatigue as the main alternative explanation.
- **Caveat:** timestamps are in UTC; check whether the data is from a single server region before reading hour of
  day as local time.

### 8. Does the kind of loss matter?

- **Severity proxy:** each team's share of the match's total gold or damage. The stats are z-scored, which is a
  linear transform, so team sums are still comparable.
- **Game-length proxy:** total gold across all 10 players. There's no duration field, but gold grows with game
  length.
- **Blame:** compare losing with a good personal KDA ("teammates' fault") against losing with a bad one.

### 9. Match-level bootstrap or two-way clustering

- Cluster by player and by match, because players share matches.
- This closes an open item in HANDOVER §3.

## Tier 3: behavior and extra outcomes

### 10. Time to requeue as a survival model

- **Model:** a Cox model stratified by player, with "just lost" as the predictor.
- **Censoring:** at the end of the data window.
- **Why:** it formalizes the E1 finding that players requeue faster after a loss.

### 11. Effort and behavior after a loss

Several outcomes, with a Benjamini–Hochberg correction:
- vision wards bought, wards placed and vision score as effort proxies
- CS, as a laner's measure of attention
- picking a new champion vs. their most-played one

Also check whether returning to a comfort champion cancels the penalty. Be careful: players choose their champion,
so the comparison isn't random.

### 12. Hidden Markov model

- **Model:** two latent states ("normal" and "tilted") with player-specific baselines.
- **Choosing the number of states:** a bootstrapped likelihood-ratio test, since the χ² test doesn't apply here.
- **Status:** the most model-heavy item, so it's optional.

### 13. Tidy-ups

- Explain the E3 oddity: the order-3 Markov test rejects under the parametric M0 null but not the reshuffle null.
- Run around 5,000 reshuffles for the headline tests, so p-values can go below 0.002 instead of hitting that floor.

## Suggested order

1. **#6 and #4.** The most informative, and easy to explain on a slide.
2. **#1, #2 and #3.** They complete the proposal's model comparison.
3. **#5, #7 and #8.** They deal with other explanations.
4. **Tier 3,** if time allows.

All of it fits in one or two runs of a few hours on a 32–64-core node.
