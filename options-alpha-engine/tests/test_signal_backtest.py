"""Tests for the multi-date signal-driven walk-forward (engine/signal_backtest.py).

These assert the FRAMEWORK's mechanics — walk-forward (no look-ahead), that the
signal is selective and regime-gated vs the always-sell baseline — NOT that the
signal makes money (that is the empirical question you answer by feeding it real
chain snapshots; on a synthetic fixture the signal is deliberately ~neutral).
Run: python3 tests/test_signal_backtest.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.hedged_backtest import price_path_with_crash
from engine.signal_backtest import run_signal_backtest, synthetic_chain_series
from models.baseline import BaselineDensityForecaster

PRICES = price_path_with_crash(900)
F = BaselineDensityForecaster()


def test_runs_and_metrics_finite():
    r = run_signal_backtest(PRICES, synthetic_chain_series(dte=21), F, dte=21)
    assert r.n_periods > 10
    assert r.metrics.sharpe == r.metrics.sharpe          # not NaN
    assert -1.0 < r.metrics.max_drawdown <= 0.0


def test_signal_is_selective_and_regime_gated():
    ch = synthetic_chain_series(dte=21)
    sig = run_signal_backtest(PRICES, ch, F, dte=21, always_sell=False)
    alw = run_signal_backtest(PRICES, ch, F, dte=21, always_sell=True)
    assert sig.n_sold < alw.n_sold                       # signal trades fewer
    assert sig.skip_reasons.get("regime", 0) > 0         # regime gate fired in the crash
    # always-sell trades every period whose chain is usable
    assert alw.n_sold == alw.n_periods - alw.skip_reasons.get("bad_chain", 0)


def test_high_min_vrp_suppresses_selling():
    r = run_signal_backtest(PRICES, synthetic_chain_series(dte=21), F, dte=21, min_vrp=1.0)
    assert r.skip_reasons.get("not_rich", 0) > 0 and r.n_sold <= 2


def test_walk_forward_no_lookahead():
    # The chain builder must only ever see prices up to the decision date t.
    seen = []
    base = synthetic_chain_series(dte=21)

    def spy(t, trailing):
        seen.append((t, len(trailing)))
        return base(t, trailing)

    run_signal_backtest(PRICES, spy, F, dte=21, warmup=63)
    assert seen
    for t, length in seen:
        assert length == t + 1                           # exactly prices[:t+1], no future


def test_none_chain_is_skipped():
    r = run_signal_backtest(PRICES, lambda t, tr: None, F, dte=21)
    assert r.n_sold == 0 and r.skip_reasons.get("no_chain", 0) == r.n_periods


def test_macro_stress_at_vetoes_selling_in_a_window():
    # A macro series that flips to inverted-curve stress over a window must
    # suppress the sales the price gate alone would have allowed there.
    from models.macro import MacroSnapshot, macro_stress_at
    calm = MacroSnapshot("x", short_rate=0.03, long_rate=0.045)
    inverted = MacroSnapshot("x", short_rate=0.05, long_rate=0.04)   # fires

    base = run_signal_backtest(PRICES, synthetic_chain_series(dte=21), F, dte=21)
    # macro stressed for the back half of the series
    half = len(PRICES) // 2
    stress_at = macro_stress_at(lambda t: inverted if t >= half else calm)
    gated = run_signal_backtest(PRICES, synthetic_chain_series(dte=21), F, dte=21,
                                stress_at=stress_at)
    assert base.n_sold > 0
    assert gated.n_sold < base.n_sold
    assert gated.skip_reasons.get("news", 0) > 0


def test_news_stress_vetoes_selling():
    # A forward-looking stress signal that always fires must stop every sale the
    # price regime gate alone would have allowed (counted under 'news').
    base = run_signal_backtest(PRICES, synthetic_chain_series(dte=21), F, dte=21)
    gated = run_signal_backtest(PRICES, synthetic_chain_series(dte=21), F, dte=21,
                                stress_at=lambda t, trailing: True)
    assert base.n_sold > 0
    assert gated.n_sold == 0
    assert gated.skip_reasons.get("news", 0) > 0
    # price-regime skips are unchanged (regime is checked first)
    assert gated.skip_reasons.get("regime", 0) == base.skip_reasons.get("regime", 0)


# --------------------------------------------------------------------------- #
# The P&L itself, against an independent ledger.
#
# Everything above checks which periods trade. Nothing checked what a trade
# EARNS, and a mutation sweep showed it: the clock, the signs of the option and
# the hedge, the entry cost, the rebalance charge and the shared expiry/entry bar
# could all be broken without one test failing. The fixture below is built so
# every one of those changes the answer:
#
#   * a path that alternates +1% / -1%, so realised vol is constant (the regime
#     gate never fires) and the hedge re-sizes in BOTH directions every bar;
#   * spot 101.3 against a 5-wide strike grid, so the ATM strike (100) is not
#     spot;
#   * puts listed before calls, so the ATM quote found first is a PUT;
#   * a second expiry carrying a strike AT spot, priced at 90% vol, which only
#     an expiry-blind ATM pick would take.
# --------------------------------------------------------------------------- #
import math

from engine import backtest, pricing
from engine.data import OptionChain, OptionQuote
from engine.iv import implied_vol
from engine.signal_backtest import SignalBacktestResult
from models import rnd

R, Q, SPOT, DTE, WARM = 0.03, 0.0, 101.3, 5, 30
STRIKES = (90.0, 95.0, 100.0, 105.0, 110.0, 115.0)


def _zigzag(n=72, s0=SPOT):
    px = [s0]
    for i in range(1, n):
        px.append(px[-1] * (1.01 if i % 2 else 0.99))
    return px


ZIG = _zigzag()


def _chain(vol=0.25, atm_put_mid=None):
    T = DTE / 365.0
    quotes = []
    for kind in ("put", "call"):                      # put first on purpose
        for K in STRIKES:
            px = pricing.price(SPOT, K, T, R, Q, vol, kind)
            if kind == "put" and K == 100.0 and atm_put_mid is not None:
                px = atm_put_mid
            quotes.append(OptionQuote(DTE, K, kind, px, px))
    T2 = (DTE + 30) / 365.0
    for kind in ("put", "call"):                      # decoy expiry, strike AT spot
        px = pricing.price(SPOT, SPOT, T2, R, Q, 0.90, kind)
        quotes.append(OptionQuote(DTE + 30, SPOT, kind, px, px))
    return OptionChain("FIX", SPOT, R, Q, quotes)


CHAIN = _chain()
CHAIN_AT = lambda t, trailing: CHAIN


def _sold_iv():
    """What the engine must sell: the nearest strike at THIS expiry is 100, and the
    first quote there is the put, so it is the put's mid solved as a put."""
    return implied_vol(pricing.price(SPOT, 100.0, DTE / 365.0, R, Q, 0.25, "put"),
                       SPOT, 100.0, DTE / 365.0, R, Q, "put")


def _oracle_trade(prices, t, dte, K, iv, r, q, hedge_bps, spread_frac):
    """Short one straddle contract at t, hedge with shares daily, settle at expiry.

    Written as positions and cash, not as the engine's mark-to-market deltas:
    each bar's P&L is the change in (shares held * price - straddle value), less
    the cost of trading shares to the new delta. The straddle is priced from
    `pricing.greeks` call and put separately on the 252-day clock, and at expiry
    is its intrinsic value."""
    def straddle(S, rem):
        if rem <= 0:
            return abs(S - K), 0.0
        c = pricing.greeks(S, K, rem, r, q, iv, "call")
        p = pricing.greeks(S, K, rem, r, q, iv, "put")
        return c.price + p.price, c.delta + p.delta

    v0, d0 = straddle(prices[t], dte / 252.0)
    shares = 100 * d0
    out = {t: -100 * 0.5 * (spread_frac * v0 + 0.04)}
    book_prev = shares * prices[t] - 100 * v0
    for s in range(t + 1, t + dte + 1):
        v, d = straddle(prices[s], (t + dte - s) / 252.0)
        book_now = shares * prices[s] - 100 * v      # before re-hedging
        trade = abs(100 * d - shares) * prices[s] * hedge_bps
        out[s] = book_now - book_prev - trade
        shares = 100 * d
        book_prev = shares * prices[s] - 100 * v
    return out


def _oracle_ledger(prices, iv, K, dte=DTE, warmup=WARM, hedge_bps=5e-4,
                   spread_frac=0.015):
    pnl = [0.0] * len(prices)
    t, trades = warmup, 0
    while t + dte < len(prices):
        for s, v in _oracle_trade(prices, t, dte, K, iv, R, Q, hedge_bps,
                                  spread_frac).items():
            pnl[s] += v
        trades += 1
        t += dte
    return pnl, trades


def test_the_fixture_is_what_it_claims():
    from models import edge
    for t in range(WARM, len(ZIG)):
        assert not edge.regime_stressed(ZIG[:t + 1]), t
    iv = _sold_iv()
    assert abs(iv - 0.25) < 1e-4
    as_call = implied_vol(pricing.price(SPOT, 100.0, DTE / 365.0, R, Q, 0.25, "put"),
                          SPOT, 100.0, DTE / 365.0, R, Q, "call")
    assert as_call is None or abs(as_call - iv) > 0.01     # the kind matters here


def test_the_oracle_settles_to_the_telescoped_total():
    """The oracle's bars must sum to: premium kept minus intrinsic owed, plus the
    hedge's gains, minus costs. If it does not, the oracle is wrong, not the engine."""
    iv, K, t = _sold_iv(), 100.0, WARM
    days = _oracle_trade(ZIG, t, DTE, K, iv, R, Q, 5e-4, 0.015)
    def sd(S, rem):
        c = pricing.greeks(S, K, rem, R, Q, iv, "call")
        p = pricing.greeks(S, K, rem, R, Q, iv, "put")
        return c.price + p.price, c.delta + p.delta
    v0, d = sd(ZIG[t], DTE / 252.0)
    hedge, cost, h = 0.0, 0.0, 100 * d
    for s in range(t + 1, t + DTE + 1):
        hedge += h * (ZIG[s] - ZIG[s - 1])
        rem = (t + DTE - s) / 252.0
        nd = sd(ZIG[s], rem)[1] if rem > 0 else 0.0
        cost += abs(100 * nd - h) * ZIG[s] * 5e-4
        h = 100 * nd
    want = (-100 * 0.5 * (0.015 * v0 + 0.04) + 100 * (v0 - abs(ZIG[t + DTE] - K))
            + hedge - cost)
    assert abs(sum(days.values()) - want) < 1e-9


def test_every_bar_of_the_always_sell_book_matches_the_ledger():
    res = run_signal_backtest(ZIG, CHAIN_AT, F, dte=DTE, warmup=WARM, r=R, q=Q,
                              always_sell=True)
    want, trades = _oracle_ledger(ZIG, _sold_iv(), 100.0)
    assert res.n_sold == trades == res.n_periods == 8
    ref = backtest.run_backtest(want[WARM:])
    assert len(res.metrics.equity_curve) == len(ref.equity_curve)
    for a, b in zip(res.metrics.equity_curve, ref.equity_curve):
        assert abs(a - b) < 1e-6, (a, b)
    assert abs(res.metrics.sharpe - ref.sharpe) < 1e-9


def test_consecutive_trades_share_a_bar_and_it_adds():
    """Trade k expires on the bar trade k+1 is entered. That bar carries both the
    last mark and the next entry cost; overwriting either loses money silently."""
    want, _ = _oracle_ledger(ZIG, _sold_iv(), 100.0)
    a = _oracle_trade(ZIG, WARM, DTE, 100.0, _sold_iv(), R, Q, 5e-4, 0.015)
    b = _oracle_trade(ZIG, WARM + DTE, DTE, 100.0, _sold_iv(), R, Q, 5e-4, 0.015)
    shared = WARM + DTE
    assert abs(want[shared] - (a[shared] + b[shared])) < 1e-12
    assert a[shared] != 0 and b[shared] != 0
    res = run_signal_backtest(ZIG, CHAIN_AT, F, dte=DTE, warmup=WARM, r=R, q=Q,
                              always_sell=True)
    eq = res.metrics.equity_curve
    # equity_curve starts at the opening equity, so its steps are the bars
    diffs = [eq[i + 1] - eq[i] for i in range(len(eq) - 1)]
    assert abs(diffs[shared - WARM] - want[shared]) < 1e-6


class _Flat:
    """A forecaster whose physical vol is a constant: the signal reduces to a
    comparison of the chain's model-free vol against `vol`."""
    def __init__(self, vol):
        self.vol = vol

    def forecast(self, trailing, T, **kw):
        me = self

        class P:
            def log_return_vol(self, spot, T):
                return me.vol
        return P()


def _q_vol():
    return rnd.model_free_implied_vol(CHAIN, DTE / 365.0, DTE)


def test_rich_is_measured_in_variance_not_vol():
    q = _q_vol()
    f = q - 0.05
    var_gap, vol_gap = q * q - f * f, q - f
    assert var_gap < vol_gap
    mid = 0.5 * (var_gap + vol_gap)
    r = run_signal_backtest(ZIG, CHAIN_AT, _Flat(f), dte=DTE, warmup=WARM, r=R, q=Q,
                            min_vrp=mid)
    assert r.n_sold == 0 and r.skip_reasons == {"not_rich": r.n_periods}
    r = run_signal_backtest(ZIG, CHAIN_AT, _Flat(f), dte=DTE, warmup=WARM, r=R, q=Q,
                            min_vrp=var_gap * 0.999)
    assert r.n_sold == r.n_periods


def test_rich_is_strictly_above_the_threshold():
    f = 0.10
    at = _q_vol() ** 2 - f ** 2
    r = run_signal_backtest(ZIG, CHAIN_AT, _Flat(f), dte=DTE, warmup=WARM, r=R, q=Q,
                            min_vrp=at)
    assert r.n_sold == 0, "a VRP exactly at min_vrp is not rich"


def test_the_signal_book_trades_the_same_ledger_when_every_gate_is_clear():
    sig = run_signal_backtest(ZIG, CHAIN_AT, _Flat(0.01), dte=DTE, warmup=WARM,
                              r=R, q=Q)
    alw = run_signal_backtest(ZIG, CHAIN_AT, F, dte=DTE, warmup=WARM, r=R, q=Q,
                              always_sell=True)
    assert sig.n_sold == alw.n_sold == sig.n_periods
    assert sig.metrics.equity_curve == alw.metrics.equity_curve


def test_the_event_veto_binds_the_baseline_too():
    for always in (True, False):
        r = run_signal_backtest(ZIG, CHAIN_AT, _Flat(0.01), dte=DTE, warmup=WARM,
                                r=R, q=Q, always_sell=always,
                                event_at=lambda t, tr: True)
        assert r.n_sold == 0, always
        assert r.skip_reasons == {"event": r.n_periods}, (always, r.skip_reasons)
    one = run_signal_backtest(ZIG, CHAIN_AT, F, dte=DTE, warmup=WARM, r=R, q=Q,
                              always_sell=True, event_at=lambda t, tr: t == WARM + DTE)
    assert one.n_sold == one.n_periods - 1 and one.skip_reasons == {"event": 1}


def test_an_atm_quote_with_no_solvable_vol_is_skipped_not_sold():
    """A put mid of 60 on a 100 strike with five days left is above any price a
    vol up to 500% produces. There is no vol to sell; the period is skipped."""
    bad = _chain(atm_put_mid=60.0)
    assert implied_vol(60.0, SPOT, 100.0, DTE / 365.0, R, Q, "put") is None
    r = run_signal_backtest(ZIG, lambda t, tr: bad, F, dte=DTE, warmup=WARM,
                            r=R, q=Q, always_sell=True)
    assert r.n_sold == 0 and r.skip_reasons == {"no_atm": r.n_periods}


def test_a_chain_too_thin_for_the_signal_is_counted_not_crashed():
    thin = OptionChain("FIX", SPOT, R, Q,
                       [q for q in CHAIN.quotes if q.strike in (100.0, 105.0)])
    r = run_signal_backtest(ZIG, lambda t, tr: thin, F, dte=DTE, warmup=WARM,
                            r=R, q=Q, always_sell=True)
    assert r.n_sold == 0 and r.skip_reasons == {"bad_chain": r.n_periods}


def test_the_summary_says_none_when_nothing_was_skipped():
    res = run_signal_backtest(ZIG, CHAIN_AT, F, dte=DTE, warmup=WARM, r=R, q=Q,
                              always_sell=True)
    assert res.skip_reasons == {}
    assert "(skips: none)" in res.summary()
    assert "(skips: a:1; b:2)" in SignalBacktestResult(res.metrics, 3, 0,
                                                       {"a": 1, "b": 2}).summary()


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
