"""Daily trend following on BTC / ETH / SOL: today's position, and the
pre-registered test of whether it -- or the AI Agent Lens with a trailing exit --
reads the market at all.

    python -m tools.trend now                      # today's weight per coin
    python -m tools.trend now --capital 10000      # ...in money
    python -m tools.trend test                     # the pre-registered test (a few minutes)
    python -m tools.trend forward                  # only days after the rule was frozen
    python -m tools.trend test --csv IBIT_D1.csv --name IBIT   # exploratory, your file

THE PRE-REGISTERED TEST (docs/TREND_RESEARCH.md). Nine hypotheses, tested in a
FIXED ORDER, each at 5%, stopping at the first one that fails (the fixed-
sequence method; FDA, Multiple Endpoints in Clinical Trials, 2022). The order
was written down before any real-data result existed, so the overall chance of
a false "pass" stays at 5% however many lines are printed:

    H2  trend long/flat, daily:   BTC, ETH, SOL
    H3  trend long/short, daily:  BTC, ETH, SOL
    H1  AI Agent Lens 4h with a trailing exit instead of the 1.5R target:
        BTC, ETH, SOL

Everything after the first failure is still printed -- hiding it would be worse
-- but is labelled EXPLORATORY: it cannot be claimed as a result.

WHAT `now` TELLS YOU. The weight is the fraction of the money you have set
aside for that coin that the rule would hold today: 0 = cash, 1 = all of it. It
changes only when the target moves by 0.10 or more, so most days it says HOLD.
Daily data comes from Deribit's perpetual swaps; holding the coin through an
ETF in your own broker tracks the same price without the swap's funding, but
check the ETF's fee.
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.error
from datetime import datetime, timezone

from engine import lens, trend
from tools import lens as tlens

DAY_MS = 86_400_000

#: The fixed testing order. Changing it after seeing results would void the
#: test; tests/test_trend.py pins it to the order in docs/TREND_RESEARCH.md.
SEQUENCE = (
    ("H2", "trend_lf", "BTC"), ("H2", "trend_lf", "ETH"), ("H2", "trend_lf", "SOL"),
    ("H3", "trend_ls", "BTC"), ("H3", "trend_ls", "ETH"), ("H3", "trend_ls", "SOL"),
    ("H1", "lens_trail", "BTC"), ("H1", "lens_trail", "ETH"), ("H1", "lens_trail", "SOL"),
)
ALPHA = 0.05
#: H1's fixed settings: trail at 2R (= 3 ATR with the 1.5-ATR stop), up to 180
#: four-hour candles (30 days) per trade, two years of candles, and the same
#: 10bp round turn the Lens history test used.
H1 = {"trail_r": 2.0, "max_hold": 180, "days": 730, "cost_bps": 10.0}


def daily_rows(rows: list, now_ms: int) -> tuple:
    """Deribit 1D rows -> (dates, closes), closed days only."""
    dates, closes = [], []
    for t, o, h, l, c, v in rows:
        if t + DAY_MS <= now_ms:
            dates.append(datetime.fromtimestamp(t / 1000, timezone.utc).date().isoformat())
            closes.append(c)
    return dates, closes


def network_error(e: Exception) -> bool:
    """True when Deribit never answered (name lookup failed, connection refused
    or timed out), as opposed to answering with an error -- which is what a span
    before an instrument's listing date can get. After no answer, asking for
    the next span would only sit through the same timeout again."""
    return isinstance(e, OSError) and not isinstance(e, urllib.error.HTTPError)


def fetch_daily(sym: str, days: int, now_ms: int | None = None, tick=None) -> tuple:
    """`tick`, if given, is called after every request (the progress dots)."""
    from engine.deribit import MAINNET, _get
    now_ms = now_ms or int(datetime.now(timezone.utc).timestamp() * 1000)
    rows, err = {}, None
    t0 = now_ms - days * DAY_MS
    while t0 < now_ms:
        t1 = min(t0 + 900 * DAY_MS, now_ms)
        try:
            res = _get(MAINNET, "get_tradingview_chart_data",
                       instrument_name=tlens.instrument(sym), resolution="1D",
                       start_timestamp=t0, end_timestamp=t1)
            for r in tlens.chart_rows(res):
                rows[r[0]] = r
        except Exception as e:  # noqa: BLE001 -- a span before the listing date
            if rows or network_error(e):
                raise
            err = e
        if tick:
            tick()
        t0 = t1
    if not rows and err is not None:
        raise err
    return daily_rows([rows[k] for k in sorted(rows)], now_ms)


def csv_daily(path: str) -> tuple:
    """Any OHLC file tools.lens can read -> one close per date (the last)."""
    by_day = {}
    for c in tlens.load_csv(path):
        by_day[c.t[:10]] = c.c
    ds = sorted(by_day)
    return ds, [by_day[d] for d in ds]


# --------------------------------------------------------------------------- #
class Progress:
    """Prints each slow step when it starts and finishes the line with the
    seconds it took. `test` spends minutes downloading and computing with
    nothing else to show, which looks exactly like a hang; and if something
    really does hang, the unfinished last line says where."""

    def __init__(self, stream=None):
        self.stream = stream
        self.t0 = time.monotonic()

    def _write(self, text: str) -> None:
        out = self.stream or sys.stdout
        out.write(text)
        out.flush()

    def start(self, what: str) -> None:
        self._write(f"  {what} ")
        self.t0 = time.monotonic()

    def tick(self) -> None:
        self._write(".")

    def done(self, note: str = "ok") -> None:
        self._write(f" {note} ({time.monotonic() - self.t0:.0f}s)\n")


def run_tests(daily: dict, fourh: dict, *, cost_bps: float, draws: int,
              progress: Progress | None = None) -> list:
    """Evaluate every hypothesis in SEQUENCE whose data is present. Returns
    rows of dicts in sequence order, with `p` and `stats`."""
    cache, out = {}, []
    for hyp, kind, sym in SEQUENCE:
        row = {"hyp": hyp, "kind": kind, "sym": sym, "p": None, "verdict": None}
        if kind == "lens_trail":
            candles = fourh.get(sym)
            if not candles:
                row["verdict"] = "NO DATA"
            else:
                if progress:
                    progress.start(f"{sym} H1: Lens 4h + trailing exit, {draws} random-entry runs")
                rep, *_ = lens.backtest(candles, trail_r=H1["trail_r"], max_hold=H1["max_hold"],
                                        cost_bps=H1["cost_bps"], draws=draws)
                if progress:
                    progress.done(f"{rep.n} trades")
                pl = rep.placebo_totals
                row.update(rep=rep, n=rep.n,
                           p=trend.p_value(rep.total_r, pl) if pl else None)
        else:
            if sym not in daily:
                row["verdict"] = "NO DATA"
            else:
                if sym not in cache:
                    if progress:
                        progress.start(f"{sym} H2+H3: trend rules, {draws} time-shifted runs each")
                    cache[sym] = trend.evaluate(daily[sym][1], cost_bps=cost_bps, draws=draws)
                    if progress:
                        progress.done()
                res = cache[sym]
                row.update(res=res, p=res[kind]["p"], stats=res[kind]["stats"])
        out.append(row)
    return out


def judge(rows: list, alpha: float = ALPHA) -> list:
    """Fixed-sequence: each hypothesis at `alpha` until the first failure."""
    open_ = True
    for r in rows:
        if r.get("verdict") == "NO DATA":
            ok, why = False, "NO DATA"
        elif r["kind"] == "lens_trail":
            rep = r["rep"]
            if rep.n < lens.MIN_TRADES:
                ok, why = False, f"TOO FEW TRADES ({rep.n})"
            elif rep.total_r <= 0:
                ok, why = False, f"LOSES AFTER COSTS ({rep.total_r:+.1f}R)"
            elif r["p"] is None or r["p"] >= alpha:
                ok, why = False, (f"NOT BETTER THAN RANDOM ENTRIES (p={r['p']:.3f})"
                                  if r["p"] is not None else "NO PLACEBO")
            else:
                ok, why = True, "PASS"
        else:
            why = trend.verdict(r["res"], r["kind"], alpha)
            ok = why.startswith("PASSED")
            why = "PASS" if ok else why
        r["status"] = ("PASS" if ok else "FAIL") if open_ else "EXPLORATORY"
        r["why"] = why
        if open_ and not ok:
            open_ = False
    return rows


def _pct(x):
    return f"{100 * x:+.1f}%"


def print_tests(rows: list, daily: dict, cost_bps: float) -> None:
    print(f"\nPRE-REGISTERED TEST (docs/TREND_RESEARCH.md), fixed sequence at "
          f"{100 * ALPHA:.0f}% each, cost {cost_bps:g}bp per unit traded "
          f"(H1: {H1['cost_bps']:g}bp round turn)")
    for sym, (ds, cl) in daily.items():
        print(f"  {sym}: daily closes {ds[0]} .. {ds[-1]} ({len(cl)} days)")
    shown = set()
    for r in rows:
        if r["kind"] != "lens_trail" and r.get("res") is not None and r["sym"] not in shown:
            shown.add(r["sym"])
            res = r["res"]
            print(f"\n  {r['sym']}         Sharpe   CAGR    max DD  exposure  traded/yr")
            for k, lab in (("hold", "buy & hold"), ("volhold", "vol-target hold"),
                           ("trend_lf", "trend long/flat"), ("trend_ls", "trend long/short")):
                st = res[k]["stats"]
                print(f"    {lab:<17}{st.sharpe:6.2f} {_pct(st.cagr):>8} {100 * st.max_dd:7.1f}%"
                      f"   {st.exposure:5.2f}   {st.turnover:7.1f}")
    print("\n  #  hypothesis                   p       result")
    for i, r in enumerate(rows, 1):
        name = {"trend_lf": "trend long/flat", "trend_ls": "trend long/short",
                "lens_trail": "Lens 4h + trailing"}[r["kind"]]
        extra = ""
        if r["kind"] == "lens_trail" and r.get("rep") is not None:
            rep = r["rep"]
            extra = f"  [{rep.n} trades, {rep.total_r:+.1f}R, win {100 * rep.win_rate:.0f}%]"
        pv = "  -  " if r["p"] is None else f"{r['p']:.3f}"
        print(f"  {i}  {r['hyp']} {name:<20} {r['sym']:<4} {pv:>6}  {r['status']}: "
              f"{r['why']}{extra}")
    passed = [r for r in rows if r["status"] == "PASS"]
    print()
    if not passed:
        print("  -> Nothing passed. On this history, none of these rules has shown that it "
              "reads the market better than chance. Do not trade them with real money.")
    else:
        names = ", ".join(f"{r['hyp']} {r['sym']}" for r in passed)
        print(f"  -> Passed: {names}. That is a hypothesis that survived one history test, not "
              f"a promise. It now has to hold up in `python -m tools.trend forward`, on days "
              f"nobody had seen when the rule was fixed ({trend.FROZEN['date']}).")


def print_now(sym: str, dates: list, closes: list, capital: float | None) -> None:
    p = trend.PARAMS
    vol = trend.realized_vol(closes, p["vol_days"], p["days_per_year"])
    print(f"\n{sym}  last closed day {dates[-1]}  close {closes[-1]:,.2f}")
    votes = "  ".join(f"{n}d {'UP' if closes[-1] > closes[-1 - n] else 'DOWN'}"
                      for n in p["lookbacks"])
    print(f"  {votes}   30d vol {100 * vol[-1]:.0f}%/yr")
    for kind, lab in (("trend_lf", "long/flat (H2)"), ("trend_ls", "long/short (H3)")):
        w = trend.weights(closes, kind, p)
        today, before = w[-1], w[-2]
        act = "HOLD" if today == before else ("BUY" if today > before else "SELL")
        line = f"  {lab:<16} weight {today:+.2f} (yesterday {before:+.2f})  -> {act}"
        if capital:
            line += f"   = {today * capital:,.0f} of {capital:,.0f}"
        print(line)
    res = trend.evaluate(closes, draws=0)
    st, bh = res["trend_lf"]["stats"], res["hold"]["stats"]
    print(f"  history since {dates[trend.start_index()]}: long/flat Sharpe {st.sharpe:.2f}, "
          f"max drawdown {100 * st.max_dd:.0f}%  vs buy & hold {bh.sharpe:.2f}, "
          f"{100 * bh.max_dd:.0f}%   (verdict: python -m tools.trend test)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["now", "test", "forward"])
    ap.add_argument("--symbols", default="BTC,ETH,SOL")
    ap.add_argument("--days", type=int, default=3300, help="daily history to fetch")
    ap.add_argument("--cost-bps", type=float, default=10.0,
                    help="cost per unit of weight traded, one way")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--capital", type=float)
    ap.add_argument("--csv", help="daily or intraday OHLC file (exploratory only)")
    ap.add_argument("--name")
    a = ap.parse_args(argv)

    if a.command == "forward" and not trend.frozen_params_match():
        print("refused: engine/trend.py PARAMS differ from FROZEN -- this is not the rule "
              f"fixed on {trend.FROZEN['date']}", file=sys.stderr)
        return 1

    daily, prog = {}, Progress()
    if a.csv:
        daily[a.name or a.csv] = csv_daily(a.csv)
    else:
        if a.command == "test":
            print("Downloading from Deribit, then running the 9 pre-registered tests -- "
                  "usually 1 to 3 minutes.\nEach step prints as it runs. If one line stops "
                  "changing for 5 minutes, press Ctrl+C and send a screenshot.", flush=True)
        for s in [x.strip().upper() for x in a.symbols.split(",") if x.strip()]:
            prog.start(f"{s} daily candles")
            try:
                daily[s] = fetch_daily(s, a.days, tick=prog.tick)
                prog.done(f"{len(daily[s][1])} days")
            except Exception as e:  # noqa: BLE001
                prog.done("FAILED")
                print(f"{s}: could not fetch daily candles ({e})", file=sys.stderr)
    daily = {k: v for k, v in daily.items() if len(v[1]) > trend.start_index() + 2}
    if not daily:
        print("no usable daily history -- if Deribit did not answer, check the internet "
              "connection (on Windows: ipconfig /flushdns) and run it again", file=sys.stderr)
        return 1

    if a.command == "now":
        for s, (ds, cl) in daily.items():
            print_now(s, ds, cl, a.capital)
        print("\nNot trading advice. The weight is what the rule would hold; whether the rule "
              "is worth following is what `test` and `forward` are for.")
        return 0

    if a.command == "forward":
        print(f"\nFORWARD TEST: days after {trend.FROZEN['date']} only")
        for s, (ds, cl) in daily.items():
            first = next((i for i, d in enumerate(ds) if d > trend.FROZEN["date"]), None)
            if first is None:
                print(f"  {s}: no closed day after {trend.FROZEN['date']} yet")
                continue
            res = trend.evaluate(cl, cost_bps=a.cost_bps, draws=min(a.draws, 300), first=first)
            for k, lab in (("hold", "buy & hold"), ("volhold", "vol-target hold"),
                           ("trend_lf", "trend long/flat"), ("trend_ls", "trend long/short")):
                st = res[k]["stats"]
                print(f"  {s:<4} {lab:<17} {st.days:>4} days  Sharpe {st.sharpe:5.2f}  "
                      f"return {_pct((1 + st.cagr) ** (st.days / 365) - 1)}  "
                      f"max DD {100 * st.max_dd:.1f}%")
            print(f"  {s:<4} -> {trend.verdict(res, 'trend_lf', ALPHA, min_days=365)}")
        return 0

    # test
    if a.csv:
        res = trend.evaluate(daily[list(daily)[0]][1], cost_bps=a.cost_bps, draws=a.draws)
        name = list(daily)[0]
        print(f"\nEXPLORATORY (not part of the pre-registered test): {name}")
        for k in ("hold", "volhold", "trend_lf", "trend_ls"):
            st = res[k]["stats"]
            print(f"  {k:<9} Sharpe {st.sharpe:5.2f}  CAGR {_pct(st.cagr)}  max DD "
                  f"{100 * st.max_dd:.1f}%  p={res[k].get('p')}")
        print(f"  -> {trend.verdict(res, 'trend_lf', ALPHA)}")
        return 0
    fourh = {}
    for s in daily:
        prog.start(f"{s} 4h candles, last {H1['days']} days (for H1)")
        try:
            fourh[s] = tlens.fetch_deribit(s, H1["days"], tick=prog.tick)
            prog.done(f"{len(fourh[s])} candles")
        except Exception as e:  # noqa: BLE001
            prog.done("FAILED")
            print(f"{s}: could not fetch 4h candles ({e})", file=sys.stderr)
    rows = judge(run_tests(daily, fourh, cost_bps=a.cost_bps, draws=a.draws, progress=prog))
    print_tests(rows, daily, a.cost_bps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
