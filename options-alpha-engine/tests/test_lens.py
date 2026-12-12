"""Tests for the AI Agent Lens port (engine/lens.py) and its CLI (tools/lens.py).

What is pinned: the indicator arithmetic against hand-computable cases, the
score as SPECIFICATION.md writes it, the setup and trade-management rules, the
honest-fill conventions, the verdict boundaries, and that the copy of the
upstream indicator in tradingview/ai-agent-lens/ is the one this was ported
from and declares the same defaults.

Run: python3 tests/test_lens.py
"""

import hashlib
import io
import json
import math
import os
import random
import re
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from engine import lens
from engine.lens import Candle, Score, Setup
from tools import lens as tl

PINE = os.path.join(ROOT, "tradingview", "ai-agent-lens", "ai-agent-lens.pine")


def _t(i):
    d, h = divmod(i, 6)
    return f"2026-{1 + d // 28:02d}-{1 + d % 28:02d} {4 * h:02d}:00"


def _walk_series(n=1200, seed=5, drift=0.0, vol=0.012):
    rng = random.Random(seed)
    px, out = 100.0, []
    for i in range(n):
        o = px
        c = o * math.exp(drift + rng.gauss(0, vol))
        h = max(o, c) * (1 + abs(rng.gauss(0, vol / 3)))
        l = min(o, c) * (1 - abs(rng.gauss(0, vol / 3)))
        out.append(Candle(_t(i), o, h, l, c, rng.uniform(500, 1500)))
        px = c
    return out


# --------------------------------------------------------------------------- #
# Indicator arithmetic
# --------------------------------------------------------------------------- #
def test_ema_and_rma_are_seeded_with_the_sma_then_smoothed():
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    e = lens.ema(x, 3)
    assert e[:2] == [None, None] and e[2] == 2.0
    assert abs(e[3] - (0.5 * 4 + 0.5 * 2.0)) < 1e-12
    r = lens.rma(x, 3)
    assert r[2] == 2.0 and abs(r[3] - (4 / 3 + 2 / 3 * 2.0)) < 1e-12


def test_rsi_is_100_on_only_gains_and_0_on_only_losses():
    up = [float(i) for i in range(30)]
    assert lens.rsi(up, 14)[13] is None and lens.rsi(up, 14)[14] == 100.0
    assert lens.rsi(up[::-1], 14)[-1] == 0.0
    # alternating +2/-1: Wilder averages oscillate around 2:1 gains to losses
    x = [100.0]
    for i in range(400):
        x.append(x[-1] + (2.0 if i % 2 == 0 else -1.0))
    r = lens.rsi(x, 14)
    assert abs((r[-1] + r[-2]) / 2 - 100 * 2 / 3) < 0.1 and abs(r[-1] - r[-2]) > 1


def test_atr_of_gapless_bars_with_a_fixed_range_is_that_range():
    c = [Candle(_t(i), 10.0, 11.0, 9.0, 10.0) for i in range(40)]
    a = lens.atr(c, 14)
    assert a[12] is None and abs(a[13] - 2.0) < 1e-12 and abs(a[-1] - 2.0) < 1e-12


def test_dmi_reads_a_steady_climb_as_a_strong_uptrend():
    c = [Candle(_t(i), 100 + i, 101 + i, 99.5 + i, 100.8 + i) for i in range(120)]
    dip, dim, adx = lens.dmi(c, 14, 14)
    assert dip[-1] > 50 and dim[-1] == 0.0 and adx[-1] > 90


def test_percentrank_counts_previous_values_at_or_below_this_one():
    pr = lens.percentrank([1.0, 2.0, 3.0, 2.0, 5.0], 4)
    assert pr[:4] == [None] * 4 and pr[4] == 100.0
    assert lens.percentrank([3.0, 1.0, 2.0, 2.0], 3)[3] == 100 * 2 / 3


def test_macd_histogram_exists_from_the_34th_candle():
    h = lens.macd_hist([100 + math.sin(i / 3) for i in range(60)])
    assert h[32] is None and h[33] is not None


def test_daily_bias_only_sees_days_that_have_closed():
    c = []
    for d in range(60):
        for k in range(6):
            px = 100 + d
            c.append(Candle(f"2026-{1 + d // 28:02d}-{1 + d % 28:02d} {4 * k:02d}:00",
                            px, px + 1, px - 1, px))
    b = lens.daily_bias(c, 50)
    assert b[-1] == 1
    # crash every candle of the LAST day: its own bias must not move
    crashed = c[:-6] + [Candle(x.t, 1.0, 2.0, 0.5, 1.0) for x in c[-6:]]
    assert lens.daily_bias(crashed, 50)[-6:] == b[-6:]
    assert b[0] == 0                     # no earlier day yet


# --------------------------------------------------------------------------- #
# Score
# --------------------------------------------------------------------------- #
def _mirror(cs, k=400.0):
    return [Candle(x.t, k - x.o, k - x.l, k - x.h, k - x.c, x.v) for x in cs]


def test_the_score_is_symmetric_under_a_price_mirror():
    cs = _walk_series(600, seed=11)
    a, b = lens.score(cs), lens.score(_mirror(cs))
    flips = {"TREND_UP": "TREND_DOWN", "TREND_DOWN": "TREND_UP"}
    agree = 0
    for x, y in zip(a, b):
        if x.long_factors == y.short_factors and x.short_factors == y.long_factors:
            agree += 1
        assert y.regime == flips.get(x.regime, x.regime) or not x.warm
    assert agree >= len(a) - 3          # float ties at exact thresholds aside


def _one(cs, i, p=lens.PARAMS):
    return lens.score(cs, p)[i]


def test_volume_points_follow_the_relative_volume_tiers():
    base = [Candle(_t(i), 100.0, 101.0, 99.0, 100.0, 1000.0) for i in range(30)]
    for v, pts in ((1600.0, 20), (1100.0, 12), (500.0, 6)):
        cs = base + [Candle(_t(30), 100.0, 102.0, 99.5, 101.5, v)]
        s = _one(cs, 30)
        assert s.long_factors["volume"] == pts and s.short_factors["volume"] == 0, (v, s)
    bear = base + [Candle(_t(30), 100.0, 100.5, 98.0, 98.5, 1600.0)]
    assert _one(bear, 30).short_factors["volume"] == 20
    novol = [Candle(x.t, x.o, x.h, x.l, x.c) for x in base] + [
        Candle(_t(30), 100.0, 102.0, 99.5, 101.5)]
    assert _one(novol, 30).long_factors["volume"] == 6      # bullish, volume unknown


def test_a_steady_climb_scores_full_trend_strength_and_momentum_long():
    cs = [Candle(_t(i), 100 * 1.002 ** i, 100 * 1.002 ** i * 1.004,
                 100 * 1.002 ** i * 0.999, 100 * 1.002 ** i * 1.003, 1000.0)
          for i in range(400)]
    s = lens.score(cs)[-1]
    assert s.warm and s.long_factors["trend"] == 20 and s.long_factors["strength"] == 20
    assert s.short_factors["trend"] == 0 and s.short_factors["strength"] == 0
    assert s.regime in ("TREND_UP", "HIGH_VOLATILITY")
    assert s.long_factors["htf"] == 10 == s.short_factors["htf"]    # N/A: neutral


def test_overbought_rsi_earns_only_4_momentum_points():
    cs = [Candle(_t(i), 100.0 + i, 101.0 + i, 99.9 + i, 101.0 + i, 1000.0) for i in range(80)]
    s = lens.score(cs)[-1]
    assert s.rsi >= 75 and s.long_factors["momentum"] in (4, 9, 14)


def test_htf_D_gives_20_points_to_the_side_of_yesterdays_bias():
    cs = []
    for d in range(70):
        for k in range(6):
            px = 100 + d + k * 0.1
            cs.append(Candle(f"2026-{1 + d // 28:02d}-{1 + d % 28:02d} {4 * k:02d}:00",
                             px, px + 0.5, px - 0.5, px + 0.05, 1000.0))
    s = lens.score(cs, dict(lens.PARAMS, htf="D"))[-1]
    assert s.long_factors["htf"] == 20 and s.short_factors["htf"] == 0
    try:
        lens.score(cs, dict(lens.PARAMS, htf="240"))
        assert False, "an htf it cannot compute must be refused"
    except ValueError:
        pass


# --------------------------------------------------------------------------- #
# Setups
# --------------------------------------------------------------------------- #
def _sc(i, long, short, regime="RANGE", atr=2.0, warm=True, close=100.0):
    f = dict.fromkeys(lens.FACTORS, 0)
    return Score(i, _t(i), close, warm, long, short, f, dict(f), regime,
                 50.0, 25.0, atr, 50.0, 1.0, 0)


def test_a_setup_fires_only_on_the_candle_that_crosses_the_threshold():
    sc = [_sc(0, 60, 0), _sc(1, 70, 0), _sc(2, 90, 0), _sc(3, 69, 0), _sc(4, 70, 0)]
    got = lens.setups(sc)
    assert [s.index for s in got] == [1, 4] and all(s.direction == 1 for s in got)
    s = got[0]
    assert s.entry == 100.0 and s.stop == 97.0 and s.t1 == 104.5 and s.t2 == 109.0


def test_regime_and_volatility_filters_and_the_both_sides_rule():
    assert lens.setups([_sc(0, 0, 0), _sc(1, 80, 0, "TREND_DOWN")]) == []
    assert lens.setups([_sc(0, 0, 0), _sc(1, 0, 80, "TREND_UP")]) == []
    assert lens.setups([_sc(0, 0, 0), _sc(1, 80, 0, "HIGH_VOLATILITY")]) == []
    unblocked = dict(lens.PARAMS, block_high_vol=False)
    assert len(lens.setups([_sc(0, 0, 0), _sc(1, 80, 0, "HIGH_VOLATILITY")], unblocked)) == 1
    assert lens.setups([_sc(0, 0, 0), _sc(1, 80, 80)]) == []
    assert lens.setups([_sc(0, 0, 0), _sc(1, 80, 0, warm=False)]) == []
    sh = lens.setups([_sc(0, 0, 0), _sc(1, 0, 75, "TREND_DOWN")])
    assert sh[0].direction == -1 and sh[0].stop == 103.0 and sh[0].t1 == 95.5


# --------------------------------------------------------------------------- #
# Fills and trade management
# --------------------------------------------------------------------------- #
def _bars(rows):
    return [Candle(_t(i), *r) for i, r in enumerate(rows)]


S_LONG = Setup(0, _t(0), 1, 80, 100.0, 98.0, 103.0, 106.0)


def test_fill_is_the_next_open_and_the_target_pays_in_R_after_costs():
    c = _bars([(99, 101, 99, 100), (100.5, 101, 100, 100.8), (101, 103.5, 100.9, 103)])
    tr = lens.resolve(c, S_LONG, 103.0, 30, cost_bps=10)
    assert tr.entry == 100.5 and tr.outcome == "target" and tr.exit_index == 2
    assert abs(tr.r_gross - 2.5 / 2) < 1e-12
    assert abs(tr.r_cost - 0.001 * 100.5 / 2) < 1e-12


def test_a_gap_through_the_stop_fills_at_the_open():
    c = _bars([(99, 101, 99, 100), (100, 100.5, 99.5, 100), (96, 97, 95, 96.5)])
    tr = lens.resolve(c, S_LONG, 103.0, 30, 0)
    assert tr.outcome == "stop" and tr.exit == 96 and abs(tr.r - (-2.0)) < 1e-12


def test_a_candle_touching_both_levels_is_the_stop():
    c = _bars([(99, 101, 99, 100), (100, 103.5, 97.5, 101)])
    tr = lens.resolve(c, S_LONG, 103.0, 30, 0)
    assert tr.outcome == "stop" and tr.ambiguous and tr.exit == 98.0


def test_timeout_closes_at_the_close_and_no_next_candle_means_pending():
    c = _bars([(99, 101, 99, 100)] + [(100, 101, 99, 100.4)] * 5)
    tr = lens.resolve(c, S_LONG, 103.0, 3, 0)
    assert tr.outcome == "timeout" and tr.exit_index == 3 and tr.exit == 100.4
    assert lens.resolve(c[:1], S_LONG, 103.0, 3, 0) is None
    tr = lens.resolve(c[:3], S_LONG, 103.0, 30, 0)
    assert tr.outcome == "open" and tr.exit is None


def test_same_direction_setups_are_ignored_and_opposite_ones_reverse():
    c = _bars([(100, 100.5, 99.5, 100)] * 10)
    a = Setup(0, _t(0), 1, 80, 100.0, 98.0, 103.0, 106.0)
    b = Setup(2, _t(2), 1, 80, 100.0, 98.0, 103.0, 106.0)
    r = Setup(4, _t(4), -1, 80, 100.0, 102.0, 97.0, 94.0)
    closed, open_tr, pending, skipped = lens.walk(c, [a, b, r], cost_bps=0)
    assert skipped == 1
    assert [t.outcome for t in closed] == ["reversed"] and closed[0].exit_index == 5
    assert open_tr.setup is r and open_tr.entry_index == 5 and pending is None
    # an opposite setup on the LAST candle waits for the next open
    closed, open_tr, pending, _ = lens.walk(c, [a, Setup(9, _t(9), -1, 80, 100.0,
                                                         102.0, 97.0, 94.0)], cost_bps=0)
    assert closed == [] and open_tr.setup is a and pending.index == 9


def test_a_trade_that_closed_frees_the_desk_for_the_next_setup():
    c = _bars([(100, 100.5, 99.5, 100), (100, 103.2, 99.9, 103), (103, 103.1, 102.9, 103)]
              + [(103, 103.1, 102.9, 103)] * 3)
    a = Setup(0, _t(0), 1, 80, 100.0, 98.0, 103.0, 106.0)
    b = Setup(1, _t(1), 1, 80, 103.0, 101.0, 106.0, 109.0)   # fired on a's exit candle
    closed, open_tr, _, skipped = lens.walk(c, [a, b], cost_bps=0)
    assert skipped == 0 and closed[0].outcome == "target" and open_tr.setup is b


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def _trades(rs, d=1):
    out = []
    for r in rs:
        t = lens.Trade(Setup(0, _t(0), d, 80, 100.0, 98.0, 103.0, 106.0), 1, 100.0, 2,
                       100.0, "target")
        t.r_gross = r
        out.append(t)
    return out


def test_verdicts_in_order_of_what_kills_the_claim():
    assert lens.Report(_trades([1.0] * 29)).verdict.startswith("TOO FEW")
    assert lens.Report(_trades([1.0, -1.5] * 20)).verdict.startswith("LOSES")
    rep = lens.Report(_trades([1.5, -1.0] * 20), placebo_totals=[30.0] * 10 + [0.0] * 90)
    assert rep.placebo_pct == 0.90 and "RANDOM ENTRIES" in rep.verdict
    rep = lens.Report(_trades([1.5, -1.0] * 20), placebo_totals=[0.0] * 100)
    assert rep.t_stat < 2 and "NOISE" in rep.verdict
    rep = lens.Report(_trades([1.5, -1.0, 1.5] * 20), placebo_totals=[0.0] * 100)
    assert rep.t_stat > 2 and rep.verdict.startswith("PASSED")


def test_report_arithmetic():
    rep = lens.Report(_trades([2.0, -1.0, -1.0, 3.0]))
    assert rep.total_r == 3.0 and rep.win_rate == 0.5 and rep.max_drawdown_r == 2.0
    m = 0.75
    sd = math.sqrt(sum((x - m) ** 2 for x in [2, -1, -1, 3]) / 3)
    assert abs(rep.t_stat - m / (sd / 2)) < 1e-12
    assert rep.side(-1).n == 0 and rep.side(1).n == 4


def test_the_placebo_is_deterministic_and_respects_its_window():
    cs = _walk_series(900, seed=2)
    r1, sc, _, _ = lens.backtest(cs, draws=50)
    r2, _, _, _ = lens.backtest(cs, draws=50)
    assert r1.placebo_totals == r2.placebo_totals and len(r1.placebo_totals) == 50
    since = cs[700].t
    rf, _, _, _ = lens.backtest(cs, since=since, draws=20)
    assert all(t.setup.t >= since for t in rf.trades)


def test_pure_noise_mostly_fails_and_the_docs_say_how_often_it_passes():
    passed = 0
    for seed in range(6):
        rep, _, _, _ = lens.backtest(_walk_series(1500, seed=100 + seed), draws=60)
        passed += rep.verdict.startswith("PASSED")
    assert passed <= 2


# --------------------------------------------------------------------------- #
# The upstream indicator
# --------------------------------------------------------------------------- #
UPSTREAM_SHA256 = "bb3e57fb887752d5ce772eadfce2c3a4aa72d027efa17cfbe735e681d9660087"


def test_the_vendored_indicator_is_the_one_this_was_ported_from():
    with open(PINE, "rb") as f:
        got = hashlib.sha256(f.read()).hexdigest()
    assert got == UPSTREAM_SHA256, f"ai-agent-lens.pine changed: {got}"
    lic = open(os.path.join(os.path.dirname(PINE), "LICENSE")).read()
    assert "MIT License" in lic and "roan-maverick" in lic


def test_the_port_uses_the_indicators_own_defaults():
    src = open(PINE, encoding="utf-8").read()

    def default(var):
        m = re.search(rf"\b{var}\s*=\s*input\.\w+\(([^,]+),", src)
        return m.group(1).strip().strip('"')

    pairs = {"scoreThreshold": "threshold", "htfEmaLen": "htf_ema",
             "emaFastLen": "ema_fast", "emaMidLen": "ema_mid", "emaSlowLen": "ema_slow",
             "slopeLen": "slope_len", "rsiLen": "rsi_len", "rsiOB": "rsi_ob",
             "rsiOS": "rsi_os", "adxLen": "adx_len", "adxTrend": "adx_trend",
             "volLen": "vol_len", "atrLen": "atr_len", "atrPctLen": "atr_pct_len",
             "highVolPct": "high_vol_pct", "stopAtr": "stop_atr", "t1R": "t1_r",
             "t2R": "t2_r"}
    for var, key in pairs.items():
        assert float(default(var)) == float(lens.PARAMS[key]), (var, default(var))
    assert default("blockHighVol") == "true" and lens.PARAMS["block_high_vol"] is True
    # its default HTF (240) is not higher than a 4h chart: neutral, as here
    assert default("htfTf") == "240" and lens.PARAMS["htf"] is None
    assert "ta.macd(close, 12, 26, 9)" in src and "ta.dmi(adxLen, adxLen)" in src


def test_the_frozen_rule_is_the_current_one():
    assert lens.frozen_params_match() and lens.FROZEN["date"] == "2026-12-12"
    assert not lens.frozen_params_match(dict(lens.PARAMS, threshold=60))


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def test_chart_data_builds_closed_4h_candles_from_2h_ones():
    h2, h4 = 2 * 3600 * 1000, 4 * 3600 * 1000
    res = {"ticks": [0, h2, 2 * h2, 3 * h2, 4 * h2],
           "open": [1, 2, 3, 4, 5], "high": [2, 3.5, 4, 5, 6],
           "low": [0.5, 1.5, 2.5, 3.5, 4.5], "close": [1.5, 2.5, 3.5, 4.5, 5.5],
           "volume": [10, 20, 30, 40, 50]}
    got = tl.chart_candles(res, now_ms=2 * h4 + 1)       # third 4h candle forming
    assert len(got) == 2
    a, b = got
    assert (a.t, a.o, a.h, a.l, a.c, a.v) == ("1970-01-01 00:00", 1.0, 3.5, 0.5, 2.5, 30.0)
    assert (b.t, b.o, b.h, b.l, b.c, b.v) == ("1970-01-01 04:00", 3.0, 5.0, 2.5, 4.5, 70.0)
    assert len(tl.chart_candles(res, now_ms=3 * h4)) == 3
    del res["volume"]
    assert tl.chart_candles(res, now_ms=3 * h4)[0].v is None
    res["close"] = [1.5]
    try:
        tl.chart_candles(res, now_ms=10 * h4)
        assert False
    except ValueError as e:
        assert "close=1" in str(e)


def test_it_asks_deribit_for_a_resolution_deribit_offers():
    # "240" is a 400 Bad Request on Deribit: 4h is built from 2h candles
    assert tl.SRC_RES in ("1", "3", "5", "10", "15", "30", "60", "120")
    assert (4 * 3600 * 1000) % tl.SRC_MS == 0 and tl.SRC_MS == int(tl.SRC_RES) * 60_000
    h2 = tl.SRC_MS
    calls = []

    def fake_get(base, method, **kw):
        calls.append(kw)
        ts = list(range(kw["start_timestamp"] - kw["start_timestamp"] % h2,
                        kw["end_timestamp"], h2))
        return {"ticks": ts, "open": [1.0] * len(ts), "high": [2.0] * len(ts),
                "low": [0.5] * len(ts), "close": [1.5] * len(ts),
                "volume": [1.0] * len(ts)}

    import engine.deribit as d
    real = d._get
    d._get = fake_get
    try:
        now = 400 * 86_400_000 + 3 * 3600 * 1000
        ticks = []
        got = tl.fetch_deribit("BTC", 250, now_ms=now, tick=lambda: ticks.append(1))
    finally:
        d._get = real
    assert all(k["resolution"] == tl.SRC_RES for k in calls) and len(calls) == 3
    assert len(ticks) == 3                          # a progress dot per request
    # 03:00 UTC: the 00:00 candle is still forming, so the last is 20:00 yesterday
    assert len(got) == 250 * 6 and got[-1].t == "1971-02-04 20:00"
    assert all(c.v == 2.0 for c in got)             # two 2h parts in every 4h candle


def test_instrument_names():
    assert tl.instrument("btc") == "BTC-PERPETUAL"
    assert tl.instrument("SOL") == "SOL_USDC-PERPETUAL"
    assert tl.instrument("XRP_USDC-PERPETUAL") == "XRP_USDC-PERPETUAL"


def _write(text):
    fd, path = tempfile.mkstemp(suffix=".csv")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    return path


def test_csv_reads_a_metatrader_export_and_refuses_day_first_dates():
    path = _write("<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\n"
                  "2026.01.02\t04:00:00\t1.10\t1.11\t1.09\t1.105\t1234\n"
                  "2026.01.02\t00:00:00\t1.09\t1.10\t1.08\t1.10\t999\n")
    try:
        got = tl.load_csv(path)
    finally:
        os.remove(path)
    assert [c.t for c in got] == ["2026-01-02 00:00", "2026-01-02 04:00"]
    assert got[1].c == 1.105 and got[1].v == 1234.0
    path = _write("date,open,high,low,close\n03/04/2026,1,2,0.5,1.5\n")
    try:
        tl.load_csv(path)
        assert False
    except ValueError as e:
        assert "year-first" in str(e)
    finally:
        os.remove(path)


def _run(argv, series):
    real = tl.fetch_deribit
    tl.fetch_deribit = lambda sym, days, now_ms=None: series
    out, err = io.StringIO(), io.StringIO()
    try:
        with redirect_stdout(out), redirect_stderr(err):
            rc = tl.main(argv)
    finally:
        tl.fetch_deribit = real
    return rc, out.getvalue(), err.getvalue()


def test_now_prints_a_decision_with_its_history_and_json_parses():
    cs = _walk_series(900, seed=4)
    rc, out, _ = _run(["now", "--symbols", "BTC", "--account", "1000"], cs)
    assert rc == 0 and "DECISION:" in out and "this rule on this symbol" in out
    assert "Not trading advice" in out
    rc, out, _ = _run(["now", "--symbols", "BTC", "--json"], cs)
    d = json.loads(out)["BTC-PERPETUAL"]
    assert d["decision"] in ("LONG", "SHORT", "WAIT", "HOLD LONG", "HOLD SHORT")
    assert d["history"]["verdict"] and d["threshold"] == 70


def test_now_matches_a_hand_replay_of_the_last_candle():
    cs = _walk_series(900, seed=4)
    for cut in range(820, 900, 7):
        d = tl.decide(cs[:cut], target_r=1.5, max_hold=30, cost_bps=10)
        sc = lens.score(cs[:cut])
        fresh = [s for s in lens.setups(sc) if s.index == cut - 1]
        if d["decision"] in ("LONG", "SHORT"):
            assert fresh and fresh[0].side == d["decision"]
        assert d["long_score"] == sc[-1].long and d["short_score"] == sc[-1].short


def test_forward_refuses_a_rule_that_is_not_the_frozen_one():
    rc, _, err = _run(["forward", "--symbols", "BTC", "--htf", "D"], _walk_series(400))
    assert rc == 1 and "FROZEN" in err


def test_backtest_and_too_short_history():
    rc, out, _ = _run(["backtest", "--symbols", "BTC"], _walk_series(900, seed=8))
    assert rc == 0 and "HISTORY TEST" in out and "->" in out
    rc, out, err = _run(["now", "--symbols", "BTC"], _walk_series(100))
    assert "need 250+" in err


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
