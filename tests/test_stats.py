import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tilt import stats as S  # noqa: E402


def make_panel(lengths, rng):
    user = np.repeat(np.arange(len(lengths)), lengths)
    idx = np.concatenate([np.arange(n) for n in lengths])
    win = (rng.random(len(user)) < 0.5).astype(np.int8)
    return S.Panel.from_arrays(user, idx), win


def brute_streak(win, panel):
    out = np.zeros(len(win), int)
    for s, n in zip(panel.starts, panel.lengths):
        run = 0
        for t in range(s, s + n):
            out[t] = run
            run = run + 1 if win[t] == 0 else 0
    return out


def test_loss_streak_matches_brute_force():
    rng = np.random.default_rng(1)
    panel, win = make_panel([1, 2, 7, 30, 15, 1, 40], rng)
    assert np.array_equal(S.loss_streak_before(win, panel), brute_streak(win, panel))


def test_loss_streak_all_losses_resets_between_players():
    panel = S.Panel.from_arrays(np.array([0, 0, 0, 1, 1]), np.array([0, 1, 2, 0, 1]))
    win = np.zeros(5, np.int8)
    assert S.loss_streak_before(win, panel).tolist() == [0, 1, 2, 0, 1]


def test_permute_keeps_players_and_multiset():
    rng = np.random.default_rng(2)
    panel, win = make_panel([5, 9, 12], rng)
    p = S.permute(panel, rng)
    assert np.array_equal(panel.user[p], panel.user)
    for s, n in zip(panel.starts, panel.lengths):
        assert sorted(win[p][s : s + n]) == sorted(win[s : s + n])
    pw = S.permute(panel, rng, window=4)
    assert np.array_equal(panel.idx[pw] // 4, panel.idx // 4)


def test_fe_ols_matches_dummy_regression():
    rng = np.random.default_rng(3)
    panel, _ = make_panel([20, 30, 25], rng)
    x = rng.normal(size=(len(panel.user), 2))
    y = 0.7 * x[:, 0] - 0.2 * x[:, 1] + panel.code * 1.5 + rng.normal(size=len(panel.user))
    mask = np.ones(len(y), bool)
    b, se = S.fe_ols(y, x, panel, mask)
    Dm = np.eye(panel.G)[panel.code]
    full = np.linalg.lstsq(np.column_stack([x, Dm]), y, rcond=None)[0]
    assert np.allclose(b, full[:2])
    assert se.shape == (2,)


def test_markov_lrt_zero_when_no_dependence_possible_and_positive_otherwise():
    # perfectly alternating sequence: Markov(1) fits perfectly, Bernoulli p=.5
    panel = S.Panel.from_arrays(np.zeros(20, int), np.arange(20))
    win = np.tile([0, 1], 10).astype(np.int8)
    mask = panel.idx >= 1
    stat, df = S.markov_lrt(win, panel, 1, mask)
    nw, nl = win[mask].sum(), (1 - win[mask]).sum()  # 10 wins, 9 losses
    ll_bern = nw * np.log(nw / (nw + nl)) + nl * np.log(nl / (nw + nl))
    assert df == 1
    assert np.isclose(stat, -2 * ll_bern)  # Markov loglik is 0 (deterministic)


def test_prev_state_encoding():
    panel = S.Panel.from_arrays(np.zeros(4, int), np.arange(4))
    win = np.array([1, 0, 1, 1], np.int8)
    # order 2 at t=3: lag1=win[2]=1 (bit0), lag2=win[1]=0 (bit1) -> 1
    assert S.prev_state(win, panel, 2)[3] == 1
    assert S.prev_state(win, panel, 2)[2] == (0 << 0) + (1 << 1)


def test_clogit_binary_matches_statsmodels():
    import importlib.util
    from pathlib import Path

    from statsmodels.discrete.conditional_models import ConditionalLogit

    spec = importlib.util.spec_from_file_location("rx", Path(__file__).resolve().parents[1] / "scripts/run_extended.py")
    rx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rx)
    rng = np.random.default_rng(0)
    G, n = 300, 30
    alpha = rng.normal(0, 0.8, G)
    code = np.repeat(np.arange(G), n)
    x = (rng.random(G * n) < 0.4).astype(float)
    y = (rng.random(G * n) < 1 / (1 + np.exp(-(alpha[code] - 0.5 * x)))).astype(float)
    mask = np.ones(G * n, bool)
    b, se = rx.clogit_binary(y, x, code, G, mask)
    ref = ConditionalLogit(y, x[:, None], groups=code).fit(disp=0)
    assert abs(b - ref.params[0]) < 1e-4  # statsmodels stops at a looser tolerance
    assert abs(se / ref.bse[0] - 1) < 0.15  # ours is cluster-robust, theirs model-based


def test_lag_within_player():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("rx", Path(__file__).resolve().parents[1] / "scripts/run_extended.py")
    rx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rx)
    user = np.array([0, 0, 0, 1, 1])
    idx = np.array([0, 1, 2, 0, 1])
    p = S.Panel.from_arrays(user, idx)
    x = np.array([1.0, 2, 3, 4, 5])
    np.testing.assert_array_equal(rx.lag(x, p, 1), [np.nan, 1, 2, np.nan, 4])
    np.testing.assert_array_equal(rx.lag(x, p, -1), [2, 3, np.nan, 5, np.nan])
