"""Tests for daily trend following (engine/trend.py), its pre-registered test
(tools/trend.py) and the Lens trailing exit it compares against.

What is pinned: the arithmetic of the signal, volatility, weights, returns and
statistics by hand; that nothing at day t uses a later close; that the placebo
can find a real trend and does not find one in noise; the fixed-sequence rule;
and that the testing order in the code is the one written in
docs/TREND_RESEARCH.md.

Run: python3 tests/test_trend.py
"""

import io
import math
import os
import random
import re
import sys
from contextlib import redirect_stderr, redirect_stdout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from engine import lens, trend
from engine.lens import Candle, Setup
from tools import trend as tt

P = trend.PARAMS


def _noise(n, seed, vol=0.035):
    rng = random.Random(seed)
    c = [100.0]
    for _ in range(n - 1):
        c.append(c[-1] * math.exp(rng.gauss(0, vol)))
    return c


def _regime(n, seed, mu=0.003, mean_len=120, vol=0.035):
    rng = random.Random(seed)
    c, d = [100.0], mu
    for _ in range(n - 1):
        if rng.random() < 1 / mean_len:
            d = -d
        c.append(c[-1] * math.exp(d + rng.gauss(0, vol)))
    return c


# --------------------------------------------------------------------------- #
# Signal, volatility, weights
# --------------------------------------------------------------------------- #
def test_realized_vol_by_hand():
    c = [100.0 * math.exp(0.01 * i) for i in range(40)]
    v = trend.realized_vol(c, 30, 365)
    assert v[29] is None and abs(v[30]) < 1e-12           # constant growth: no vol
    c = [100.0]
    for i in range(40):
        c.append(c[-1] * math.exp(0.02 if i % 2 == 0 else -0.02))
    v = trend.realized_vol(c, 30, 365)
    sd = math.sqrt(30 * 0.02 ** 2 / 29)                    # mean 0 over 30 alternating
    assert abs(v[-1] - sd * math.sqrt(365)) < 1e-9


def test_trend_signal_is_the_mean_of_the_lookback_votes():
    c = [100.0] * 81
    c[80] = 101.0
    c[70] = 102.0                                          # 10 days ago was higher
    lf = trend.trend_signal(c, (10, 20, 40, 80), long_only=True)
    ls = trend.trend_signal(c, (10, 20, 40, 80), long_only=False)
    assert lf[79] is None and lf[80] == 0.75 and ls[80] == 0.5
    c[80] = 100.0                                          # equal to 20/40/80 ago: no vote
    assert trend.trend_signal(c, (10, 20, 40, 80), True)[80] == 0.0
    assert trend.trend_signal(c, (10, 20, 40, 80), False)[80] == -0.25


def test_weights_never_use_a_later_close():
    c = _noise(400, 1)
    for kind in ("volhold", "trend_lf", "trend_ls"):
        w = trend.weights(c, kind)
        for t in (100, 200, 399):
            changed = c[:t + 1] + [x * 3 for x in c[t + 1:]]
            assert trend.weights(changed, kind)[:t + 1] == w[:t + 1], (kind, t)


def test_weights_respect_the_cap_the_target_and_the_band():
    c = _noise(600, 2)
    vol = trend.realized_vol(c, P["vol_days"], 365)
    s0 = trend.start_index()
    assert s0 == 80
    w = trend.weights(c, "volhold")
    assert w[s0 - 1] is None and w[s0] == min(1.0, 0.25 / vol[s0])
    assert all(0 <= x <= 1.0 for x in w[s0:])
    assert trend.weights(c, "hold")[s0:] == [1.0] * (len(c) - s0)
    sig = trend.trend_signal(c, P["lookbacks"], True)
    wt = trend.weights(c, "trend_lf")
    for t in range(s0 + 1, len(c)):
        target = max(-1.0, min(1.0, sig[t] * min(1.0, 0.25 / vol[t])))
        if wt[t] != wt[t - 1]:                              # a trade happened
            assert wt[t] == target
            assert abs(target - wt[t - 1]) >= 0.10 or target == 0.0
        else:
            assert abs(target - wt[t - 1]) < 0.10 and not (target == 0.0 and wt[t - 1] != 0.0)
    ws = trend.weights(c, "trend_ls")
    assert min(x for x in ws if x is not None) < 0                # it does go short


def test_returns_charge_the_cost_on_every_unit_traded():
    c = [100.0, 110.0, 99.0, 99.0]
    w = [0.5, 1.0, 0.0, None]
    r = trend.returns(c, w, cost_bps=10)
    assert abs(r[0] - (0.5 * 0.10 - 0.001 * 0.5)) < 1e-12
    assert abs(r[1] - (1.0 * -0.10 - 0.001 * 0.5)) < 1e-12
    assert abs(r[2] - (0.0 - 0.001 * 1.0)) < 1e-12
    assert trend.returns(c, w, 10, first=2) == r[1:]


def test_stats_by_hand():
    st = trend.stats([0.1, -0.1, 0.1, -0.1], [1.0, 1.0, 1.0, 1.0], dpy=4)
    assert abs(st.cagr - ((1.1 * 0.9) ** 2 - 1)) < 1e-12 and st.sharpe == 0.0
    # peak 1.1 after day one; the low is 1.1*0.9*1.1*0.9 = 0.9801
    assert abs(st.max_dd - (1 - 0.9801 / 1.1)) < 1e-12 and st.exposure == 1.0
    assert abs(st.turnover - 1.0) < 1e-12                  # bought once, one year
    st = trend.stats([0.02, 0.01, 0.03], [0.0, 0.5, 1.0], dpy=3)
    m, sd = 0.02, 0.01
    assert abs(st.sharpe - m / sd * math.sqrt(3)) < 1e-9 and st.max_dd == 0.0
    assert abs(st.turnover - 1.0) < 1e-12 and abs(st.exposure - 0.5) < 1e-12
    assert abs(st.t_stat - st.sharpe * math.sqrt(3 / 365)) < 1e-12


def test_p_value():
    assert trend.p_value(1.0, []) is None
    assert trend.p_value(1.0, [0.5] * 99) == 1 / 100
    assert trend.p_value(1.0, [1.0] * 9 + [0.0]) == 10 / 11


# --------------------------------------------------------------------------- #
# The placebo has power, and no false alarm on noise
# --------------------------------------------------------------------------- #
def test_the_test_finds_a_real_trend():
    res = trend.evaluate(_regime(3000, 5), draws=200)
    assert res["trend_lf"]["p"] < 0.05 and res["trend_ls"]["p"] < 0.05
    assert trend.verdict(res, "trend_lf", 0.05).startswith("PASSED")
    a = trend.evaluate(_regime(3000, 5), draws=200)
    assert a["trend_lf"]["placebo"] == res["trend_lf"]["placebo"]     # seeded


def test_noise_rarely_passes():
    passed = sum(trend.verdict(trend.evaluate(_noise(2000, 50 + s), draws=100),
                               "trend_lf", 0.05).startswith("PASSED") for s in range(6))
    assert passed <= 1


def test_verdict_branches():
    def res(sh, base, p, days=1000):
        mk = lambda s: trend.Stats(days, 0.1, 0.5, s, 0.2, 0.5, 2.0)
        return {"volhold": {"stats": mk(base)}, "trend_lf": {"stats": mk(sh), "p": p}}
    assert trend.verdict(res(1.0, 0.5, 0.01, days=500), "trend_lf", 0.05).startswith("TOO SHORT")
    assert trend.verdict(res(1.0, 0.5, None), "trend_lf", 0.05).startswith("NO PLACEBO")
    assert trend.verdict(res(1.0, 0.5, 0.05), "trend_lf", 0.05).startswith("TIMING NOT SHOWN")
    assert trend.verdict(res(0.4, 0.5, 0.01), "trend_lf", 0.05).startswith("BEATS SHIFTED")
    assert trend.verdict(res(1.0, 0.5, 0.01), "trend_lf", 0.05).startswith("PASSED")


# --------------------------------------------------------------------------- #
# Fixed sequence, and the order written in the pre-registration
# --------------------------------------------------------------------------- #
def _rep(total, n=40):
    trades = []
    for k in range(n):
        t = lens.Trade(Setup(0, "x", 1, 80, 100.0, 98.0, 103.0, 106.0), 1, 100.0, 2, 100.0,
                       "stop")
        t.r_gross = total / n
        trades.append(t)
    return lens.Report(trades)


def test_the_sequence_stops_at_the_first_failure():
    rows = [{"hyp": "H1", "kind": "lens_trail", "sym": s, "rep": _rep(r), "p": p}
            for s, r, p in (("A", 10.0, 0.01), ("B", 10.0, 0.20), ("C", 10.0, 0.001))]
    out = tt.judge(rows)
    assert [r["status"] for r in out] == ["PASS", "FAIL", "EXPLORATORY"]
    assert "RANDOM" in out[1]["why"]
    rows = [{"hyp": "H1", "kind": "lens_trail", "sym": "A", "rep": _rep(-5.0), "p": 0.01},
            {"hyp": "H2", "kind": "trend_lf", "sym": "B", "verdict": "NO DATA", "p": None}]
    out = tt.judge(rows)
    assert out[0]["status"] == "FAIL" and "LOSES" in out[0]["why"]
    assert out[1]["status"] == "EXPLORATORY"
    out = tt.judge([{"hyp": "H2", "kind": "trend_lf", "sym": "B", "verdict": "NO DATA", "p": None}])
    assert out[0]["status"] == "FAIL"                       # missing data is not a pass


def test_the_order_in_the_code_is_the_preregistered_one():
    doc = open(os.path.join(ROOT, "docs", "TREND_RESEARCH.md"), encoding="utf-8").read()
    block = doc.split("<!-- SEQUENCE -->")[1]
    got = re.findall(r"^\s*\d+\.\s+(H\d)\s+(\w+)\s+(BTC|ETH|SOL)\s*$", block, re.M)
    assert tuple(got) == tt.SEQUENCE, got
    assert "2026-12-12" in doc and trend.FROZEN["date"] == "2026-12-12"
    for k, v in trend.PARAMS.items():
        assert str(v if not isinstance(v, tuple) else ", ".join(map(str, v))) in doc, k


def test_the_frozen_rule_is_the_current_one():
    assert trend.frozen_params_match()
    assert not trend.frozen_params_match(dict(P, band=0.2))


# --------------------------------------------------------------------------- #
# The Lens trailing exit (H1)
# --------------------------------------------------------------------------- #
def _bars(rows):
    return [Candle(f"t{i:03d}", *r) for i, r in enumerate(rows)]


def test_the_trailing_stop_moves_after_the_close_and_never_back():
    s = Setup(0, "t000", 1, 80, 100.0, 98.0, 103.0, 106.0)     # risk 2, trail 2R = 4
    c = _bars([(100, 100.5, 99.5, 100), (100, 103, 99.0, 102.5),   # high 103 -> stop 99
               (102.5, 108, 101, 107),                          # high 108 -> stop 104
               (107, 107.5, 105, 106),                          # stop stays 104
               (106, 106.5, 103.5, 104)])                       # low 103.5 hits 104
    tr = lens.resolve(c, s, target=103.0, max_hold=50, cost_bps=0, trail_r=2.0)
    assert tr.outcome == "trail" and tr.exit == 104.0 and tr.exit_index == 4
    assert abs(tr.r - (104.0 - 100.0) / 2.0) < 1e-12           # 103 target ignored
    # the candle that sets a new high cannot use it against itself
    c2 = _bars([(100, 100.5, 99.5, 100), (100, 110, 98.5, 109)])
    assert lens.resolve(c2, s, 103.0, 50, 0, 2.0).outcome == "open"


def test_the_trailing_stop_for_a_short():
    s = Setup(0, "t000", -1, 80, 100.0, 102.0, 97.0, 94.0)
    c = _bars([(100, 100.5, 99.5, 100), (100, 100.2, 95, 95.5),    # low 95 -> stop 99
               (95.5, 99.5, 95.2, 99)])                          # high 99.5 hits 99
    tr = lens.resolve(c, s, 97.0, 50, 0, 2.0)
    assert tr.outcome == "trail" and tr.exit == 99.0 and abs(tr.r - 0.5) < 1e-12


def test_without_trail_r_nothing_changes():
    s = Setup(0, "t000", 1, 80, 100.0, 98.0, 103.0, 106.0)
    c = _bars([(100, 100.5, 99.5, 100), (100, 103.5, 99.9, 103)])
    assert lens.resolve(c, s, 103.0, 50, 0).outcome == "target"


# --------------------------------------------------------------------------- #
# Data and CLI
# --------------------------------------------------------------------------- #
def test_fetch_daily_keeps_closed_days_and_tolerates_spans_before_listing():
    D = tt.DAY_MS
    calls = []

    def fake_get(base, method, **kw):
        calls.append(kw)
        if kw["end_timestamp"] <= 1000 * D:
            raise RuntimeError("no data before listing")
        ts = [t for t in range(kw["start_timestamp"] - kw["start_timestamp"] % D,
                               kw["end_timestamp"], D) if t >= 1000 * D]
        return {"ticks": ts, "open": [1.0] * len(ts), "high": [2.0] * len(ts),
                "low": [0.5] * len(ts), "close": [float(t // D) for t in ts]}

    import engine.deribit as d
    real = d._get
    d._get = fake_get
    ticks = []
    try:
        ds, cl = tt.fetch_daily("BTC", 2000, now_ms=2000 * D + 5, tick=lambda: ticks.append(1))
    finally:
        d._get = real
    assert all(k["resolution"] == "1D" for k in calls)
    assert cl[0] == 1000.0 and cl[-1] == 1999.0                # today (2000) is forming
    assert ds[-1] == "1975-06-23" and len(cl) == 1000
    assert len(ticks) == len(calls) == 3        # a progress dot per request, failed ones too


def test_no_answer_from_deribit_is_not_mistaken_for_a_span_before_listing():
    # A failed name lookup used to be retried span after span, each one waiting
    # out the timeout in silence -- which looked like a hang.
    import urllib.error
    assert tt.network_error(urllib.error.URLError("getaddrinfo failed"))
    assert tt.network_error(TimeoutError("timed out"))
    assert tt.network_error(ConnectionResetError())
    assert not tt.network_error(urllib.error.HTTPError("u", 400, "Bad Request", {}, None))
    assert not tt.network_error(RuntimeError("Deribit error"))
    calls = []

    def no_answer(base, method, **kw):
        calls.append(kw)
        raise urllib.error.URLError("getaddrinfo failed")

    import engine.deribit as d
    real = d._get
    d._get = no_answer
    try:
        tt.fetch_daily("BTC", 3300, now_ms=4000 * tt.DAY_MS)
        raised = False
    except urllib.error.URLError:
        raised = True
    finally:
        d._get = real
    assert raised and len(calls) == 1


def _cli(argv, closes):
    real_d, real_4 = tt.fetch_daily, tt.tlens.fetch_deribit
    ds = [f"2020-{1 + i // 28 % 12:02d}-{1 + i % 28:02d}" for i in range(len(closes))]
    tt.fetch_daily = lambda s, days, now_ms=None, tick=None: (ds, closes)
    tt.tlens.fetch_deribit = lambda s, days, now_ms=None, tick=None: []
    out, err = io.StringIO(), io.StringIO()
    try:
        with redirect_stdout(out), redirect_stderr(err):
            rc = tt.main(argv)
    finally:
        tt.fetch_daily, tt.tlens.fetch_deribit = real_d, real_4
    return rc, out.getvalue(), err.getvalue()


def test_now_prints_weights_and_an_action():
    rc, out, _ = _cli(["now", "--symbols", "BTC", "--capital", "1000"], _noise(500, 3))
    assert rc == 0 and "long/flat (H2)" in out and "weight" in out
    assert re.search(r"-> (HOLD|BUY|SELL)", out) and "of 1,000" in out


def test_test_prints_the_sequence_and_missing_4h_data_stops_it_honestly():
    rc, out, _ = _cli(["test", "--symbols", "BTC", "--draws", "20"], _noise(900, 4))
    assert rc == 0 and "PRE-REGISTERED TEST" in out
    assert "H1 Lens 4h + trailing   BTC" in out and "NO DATA" in out
    assert "ETH" in out and "-> " in out
    # every slow step says what it is doing and is finished with its time, so
    # minutes of downloading and computing do not look like a hang
    assert out.index("Ctrl+C") < out.index("BTC daily candles") < out.index("PRE-REGISTERED")
    assert re.search(r"BTC daily candles .*900 days \(\d+s\)\n", out)
    assert re.search(r"BTC H2\+H3: trend rules, 20 time-shifted runs each .*ok \(\d+s\)\n", out)


def _run_all():
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
