# Project plan: do losing streaks affect the next game?

## Question

Does losing a game, or a streak of losses, change a player's performance in later League of Legends matches? Or can the patterns be explained by random variation around each player's own skill level?

## Data

[DraftRec](https://github.com/dojeon-ai/DraftRec): match histories of 62,466 high-ranked players, 4,146,414 valid player-games. For each game we use the outcome (win or loss) and standardized KDA. History indices were checked against match timestamps and are in time order. Streaks restart at every gap in a player's history, so no streak is counted across missing games.

## Steps

| # | Step | Method | Status |
| --- | --- | --- | --- |
| 1 | Next-game win rate and KDA by losing-streak length | Conditional means on a 1,000-player pilot | Done |
| 2 | Is the streak gap more than random variation? | Within-player permutation test, 999 shuffles | Done |
| 3 | Does the previous game predict the next? | Independent Bernoulli vs first-order Markov chain: MLE, likelihood-ratio test, parametric bootstrap with 999 simulations | Done |
| 4 | Effect of streak length with skill controlled | Logistic regression, clustered SEs | Done |
| 5 | Does performance change, not just outcomes? | Same models with KDA as the outcome | Done |
| 6 | Robustness to change over time | Shuffle only within short blocks of each player's history | Next (optional) |

### 1. Descriptive analysis (done)

Group each game by the player's losing streak before it (0, 1, 2, 3+) and report the next-game win rate and mean standardized KDA.

Pilot result: the win rate falls from 51.1% after a win to about 48.5–48.9% after 2 or more losses. Mean KDA falls from +0.01 to −0.04.

### 2. Permutation test (done)

- **Null hypothesis:** within each player, the order of wins and losses carries no information.
- **Statistic:** win rate after 2 or more straight losses minus win rate right after a win.
- **Procedure:** shuffle each player's outcomes independently, keeping their number of wins fixed, then compare the observed gap with the shuffled gaps. Two-sided p-value with the +1 correction.
- **Result:** observed gap −1.87 percentage points, against shuffled gaps of −0.55 to −0.31 pp (middle 95%). p = 0.002, the smallest value 999 shuffles can give.

### 3. Bernoulli vs Markov chain (done)

- **Null model:** player i wins every game with probability p_i.
- **Alternative model:** the win probability depends on the previous result, p_i,W and p_i,L.
- **Procedure:** fit both models per player by MLE and compute Λ = 2(ℓ_Markov − ℓ_Bernoulli). Simulate 999 cohorts from the fitted Bernoulli model and compare the observed Λ with the simulated values. One-sided p-value.
- **Result:** Λ = 65,422, against simulated values of 62,538 to 63,882 (middle 95%). p = 0.001. Pooled win rate: 51.22% after a win, 49.86% after a loss.

### 4. Logistic regression (done)

Model each game's win probability as

logit P(win) = baseline_i + β₁·(lost last game) + β₂·(losing-streak length) + …

- **Skill control:** each player's baseline is their win rate with the current game left out, which avoids fitting 62,466 separate intercepts.
- **Repeated observations:** standard errors clustered by player.
- **Check:** fit models with more history (last 1, 2, 3 games) and compare them by likelihood-ratio test or AIC, to find how far back the dependence reaches.
- **Time drift:** add a term for position in the player's history. If β₁ shrinks a lot, drift explains part of the effect.
- **Result:** on 3,948,243 games, β for losing the last game is −0.042 (SE 0.002), about −1.1 pp. Losses 2 and 3 games back add −0.025 and −0.017, and AIC improves with each extra lag. Each extra loss in a streak adds −0.009. The drift term leaves β₁ almost unchanged (−0.0422 to −0.0419). On simulated Bernoulli outcomes β₁ = −0.003 (p = 0.11), so the baseline removes skill. The baseline coefficient is 0.19, against 0.53 on simulated outcomes, which suggests win rates change over time (matchmaking), so step 6 is still worth running.

### 5. Performance (KDA) (done)

Repeat steps 2 and 4 with standardized KDA in place of the win, using a linear model instead of a logistic one. This tests whether players actually play worse after losses, not just lose more often.

- **Two versions:** total effect, and effect among games with the same result (controlling for the current game's win), since winners have 1.06 SD higher KDA.
- **Skill control:** both the player's leave-one-out mean KDA and their leave-one-out win-rate logit. With the KDA baseline alone, the loss coefficient is biased upward on resampled null data (+0.006 total, +0.019 same result).
- **Null check:** resample each player's (win, KDA) pairs with replacement; history terms come out at about 0.
- **Result:** after a loss, KDA is 0.024 SD lower in total and 0.012 SD lower for the same result. The effect fades over 3 games and grows with streak length, and the drift term leaves it unchanged. Permutation test: after 2+ losses, KDA is 0.032 SD (total) and 0.017 SD (same result) below the shuffled mean, both p = 0.002. Players play slightly worse after losses, but the effect is very small.

### 6. Block-shuffle robustness check (optional)

Repeat the permutation test but shuffle only within blocks of about 10 consecutive games. This keeps slow changes in form in place. If the gap is still well outside the shuffled range, the streak effect is not explained by drift.

## Known limitations

- **Players who shared matches:** they are treated as independent. A loss for one team is a win for the other, and both teams can contain sampled players.
- **Changing conditions:** form, opponents and game updates change over time and can produce dependence that looks like a streak effect. Steps 4 and 6 address this.
- **Association, not cause:** the tests show the previous result predicts the next one, not why.

## Conclusion so far

All four analyses reject independence: after a loss, and more so after a losing streak, players win slightly less often than their own skill level predicts. The effect is statistically clear but small, about 1.1 to 1.9 percentage points, and it reaches at least 3 games back. Performance also drops slightly: KDA is 0.012 SD lower after a loss even among games with the same result.
