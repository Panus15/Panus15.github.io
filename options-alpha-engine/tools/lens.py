"""AI Agent Lens on 4-hour candles: LONG / SHORT / WAIT now, and how the rule
has actually done.

    python -m tools.lens now                       # BTC, ETH, SOL from Deribit
    python -m tools.lens now --account 1000 --risk-pct 1
    python -m tools.lens backtest --days 730       # the history test, with costs
    python -m tools.lens forward                   # only candles after the rule was fixed
    python -m tools.lens now --csv EURUSD_H4.csv --name EURUSD --cost-bps 1.5

WHAT `now` DOES. Fetches 4h candles, drops the one still forming, scores the
last closed candle with engine/lens.py -- a line-for-line port of the AI Agent
Lens TradingView indicator in tradingview/ai-agent-lens/ -- and replays the rule
over the history to know whether a paper trade is open. Then it says one of:

    LONG / SHORT   a fresh setup fired on the last closed candle and no trade is open
    HOLD           the rule is already in a trade; here are its stop and target
    WAIT           no setup; the line says which conditions are missing

Every `now` card ends with what this rule has done on this symbol's own history,
after costs and against random entries, so a signal is never shown without the
evidence for it.

WHY THE DECISION IS MECHANICAL. The rule decides, not a person or a language
model reading the panel. A discretionary layer cannot be tested: replaying old
charts to a model that may have seen what happened next tests its memory, not
its judgement. Paste the --json output into a chat if you want a second opinion,
but only the mechanical rule has a track record you can check.

COSTS. --cost-bps is a round turn in basis points of price. The default 10 is
Deribit perpetual taker fees (0.05% a side) with nothing for slippage; funding
is not charged. For FX, 1.3 pips on EURUSD at 1.08 is about 1.2 bps.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone

from engine import lens

H4_MS = 4 * 3600 * 1000

INSTRUMENTS = {"BTC": "BTC-PERPETUAL", "ETH": "ETH-PERPETUAL",
               "SOL": "SOL_USDC-PERPETUAL"}


def instrument(sym: str) -> str:
    s = sym.upper()
    return s if "-" in s else INSTRUMENTS.get(s, f"{s}_USDC-PERPETUAL")


def _utc(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M")


#: Deribit's chart endpoint has no 4-hour resolution (it offers 1, 3, 5, 10,
#: 15, 30, 60, 120, 180, 360, 720 minutes and 1D; "240" is a 400 Bad Request),
#: so 4h candles are built from 2h ones on the same UTC grid TradingView uses.
SRC_RES, SRC_MS = "120", 2 * 3600 * 1000


def chart_rows(res: dict) -> list:
    """Deribit chart data -> [(open ms, o, h, l, c, v|None)] oldest first."""
    keys = ("ticks", "open", "high", "low", "close")
    cols = [res.get(k, []) for k in keys]
    vol = res.get("volume")
    if vol is not None:
        keys, cols = keys + ("volume",), cols + [vol]
    if len({len(c) for c in cols}) != 1:
        raise ValueError("chart data columns have different lengths: "
                         + ", ".join(f"{k}={len(c)}" for k, c in zip(keys, cols)))
    rows = {}
    for row in zip(*cols):
        t, o, h, l, c = row[:5]
        v = float(row[5]) if len(row) > 5 and row[5] is not None else None
        rows[int(t)] = (int(t), float(o), float(h), float(l), float(c), v)
    return [rows[k] for k in sorted(rows)]


def to_4h(rows: list, now_ms: int, step_ms: int = H4_MS) -> list:
    """Group shorter candles into 4h candles starting at 00:00, 04:00, ... UTC
    and keep only those that have CLOSED. A 4h candle still forming has a
    'close' that is just the last trade; scoring it would let the signal change
    after the fact. Open is the first part's, close the last's, high/low the
    extremes, volume the sum (None if any part has none)."""
    buckets = {}
    for t, o, h, l, c, v in rows:
        buckets.setdefault(t - t % step_ms, []).append((t, o, h, l, c, v))
    out = []
    for k in sorted(buckets):
        if k + step_ms > now_ms:
            continue
        parts = sorted(buckets[k])
        vs = [x[5] for x in parts]
        out.append(lens.Candle(_utc(k), parts[0][1], max(x[2] for x in parts),
                               min(x[3] for x in parts), parts[-1][4],
                               None if any(v is None for v in vs) else sum(vs)))
    return out


def chart_candles(res: dict, now_ms: int) -> list:
    return to_4h(chart_rows(res), now_ms)


def fetch_deribit(sym: str, days: int, now_ms: int | None = None, tick=None) -> list:
    """`tick`, if given, is called after every request (progress dots)."""
    from engine.deribit import MAINNET, _get
    now_ms = now_ms or int(datetime.now(timezone.utc).timestamp() * 1000)
    start = now_ms - days * 86_400_000
    start -= start % H4_MS                    # begin on a 4h boundary
    rows = {}
    chunk = 100 * 86_400_000                  # 1,200 two-hour candles per request
    t0 = start
    while t0 < now_ms:
        t1 = min(t0 + chunk, now_ms)
        res = _get(MAINNET, "get_tradingview_chart_data",
                   instrument_name=instrument(sym), resolution=SRC_RES,
                   start_timestamp=t0, end_timestamp=t1)
        for r in chart_rows(res):
            rows[r[0]] = r
        if tick:
            tick()
        t0 = t1
    return to_4h([rows[k] for k in sorted(rows)], now_ms)


def _num(x: str) -> float:
    return float(x.strip().replace(",", ""))


def load_csv(path: str) -> list:
    """OHLC from a CSV: MetaTrader's export (<DATE> <TIME> <OPEN> ... tab
    separated, dates as 2024.01.02) or any file with date/time/open/high/low/
    close columns. Dates must be year-first; '03/04/2024' is April in London and
    March in New York, so it is refused rather than guessed."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        text = f.read()
    delim = "\t" if text.count("\t") > text.count(",") else ","
    rows = list(csv.reader(text.splitlines(), delimiter=delim))
    if not rows:
        raise ValueError(f"{path} is empty")
    head = [h.strip().strip("<>").lower() for h in rows[0]]

    def col(*names):
        for n in names:
            if n in head:
                return head.index(n)
        return None

    ci = {k: col(*v) for k, v in {
        "date": ("date", "datetime", "time", "timestamp"), "time": ("time",),
        "o": ("open",), "h": ("high",), "l": ("low",), "c": ("close",),
        "v": ("volume", "tickvol", "vol")}.items()}
    if ci["time"] == ci["date"]:
        ci["time"] = None
    missing = [k for k in ("date", "o", "h", "l", "c") if ci[k] is None]
    if missing:
        raise ValueError(f"{path}: no column for {missing}; header was {rows[0]}")
    out = []
    for r in rows[1:]:
        if not r or not "".join(r).strip():
            continue
        d = r[ci["date"]].strip().replace(".", "-").replace("/", "-")
        if not (len(d) >= 10 and d[4] == "-"):
            raise ValueError(f"{path}: date {r[ci['date']]!r} is not year-first "
                             f"(YYYY-MM-DD or YYYY.MM.DD); refusing to guess the order")
        stamp = d[:10] + " " + (r[ci["time"]].strip()[:5] if ci["time"] is not None
                                else (d[11:16] if len(d) >= 16 else "00:00"))
        v = _num(r[ci["v"]]) if ci["v"] is not None and r[ci["v"]].strip() else None
        out.append(lens.Candle(stamp, _num(r[ci["o"]]), _num(r[ci["h"]]),
                               _num(r[ci["l"]]), _num(r[ci["c"]]), v))
    out.sort(key=lambda c: c.t)
    return out


# --------------------------------------------------------------------------- #
def decide(candles: list, *, target_r: float, max_hold: int, cost_bps: float,
           account: float | None = None, risk_pct: float = 1.0,
           p: dict = lens.PARAMS) -> dict:
    """The card for the last closed candle, as a dict (what --json prints)."""
    rep, sc, open_tr, pending = lens.backtest(candles, target_r=target_r,
                                              max_hold=max_hold, cost_bps=cost_bps, p=p)
    last = sc[-1]
    out = {
        "candle": last.t, "close": last.close, "regime": last.regime,
        "long_score": last.long, "short_score": last.short,
        "long_factors": last.long_factors, "short_factors": last.short_factors,
        "rsi": last.rsi, "adx": last.adx, "atr": last.atr, "warm": last.warm,
        "atr_percentile": last.atr_pct, "relative_volume": last.rel_vol,
        "htf_bias": {1: "UP", -1: "DOWN", 0: "FLAT" if p.get("htf") else "N/A"}[last.htf_bias],
        "threshold": p["threshold"],
    }
    if pending is not None and pending.index == last.index:
        s = pending
        out.update(decision=s.side, reason="fresh setup on the last closed candle",
                   entry=s.entry, stop=s.stop, t1=s.t1, t2=s.t2, score=s.score)
        if account:
            units = account * risk_pct / 100.0 / s.risk
            out["size"] = {"account": account, "risk_pct": risk_pct,
                           "units": units, "notional": units * s.entry}
    elif open_tr is not None:
        s = open_tr.setup
        out.update(decision="HOLD " + s.side,
                   reason=f"paper trade open since {s.t}, filled at {open_tr.entry:.6g}",
                   entry=open_tr.entry, stop=s.stop,
                   t1=s.entry + s.direction * target_r * s.risk, t2=s.t2)
    else:
        out.update(decision="WAIT", reason=wait_reason(last, sc[-2] if len(sc) > 1 else None, p))
    out["history"] = {
        "trades": rep.n, "total_r": rep.total_r, "win_rate": rep.win_rate,
        "t_stat": rep.t_stat, "placebo_pct": rep.placebo_pct, "verdict": rep.verdict,
        "from": candles[0].t, "cost_bps": cost_bps,
    }
    return out


def wait_reason(last, prev, p: dict) -> str:
    """Why the last candle is not a setup, in the indicator's own terms."""
    if not last.warm:
        return "indicators still warming up"
    th = p["threshold"]
    d, best, fac = ((1, last.long, last.long_factors) if last.long >= last.short
                    else (-1, last.short, last.short_factors))
    side = "LONG" if d > 0 else "SHORT"
    if p["block_high_vol"] and last.regime == "HIGH_VOLATILITY":
        return f"regime HIGH_VOLATILITY (ATR percentile {last.atr_pct:.0f}) blocks setups"
    if best >= th:
        if (d > 0 and last.regime == "TREND_DOWN") or (d < 0 and last.regime == "TREND_UP"):
            return f"{side} {best}/100 but the regime is {last.regime}"
        before = (prev.long if d > 0 else prev.short) if prev else 0
        if before >= th:
            return (f"{side} already {best}/100 on the candle before -- only the "
                    f"candle that CROSSES {th} is a setup")
        return f"{side} {best}/100 but both sides crossed {th} together"
    weak = ", ".join(f"{k} {fac[k]}/20" for k in lens.FACTORS if fac[k] < 20)
    return f"best side {side} {best}/100, needs {th}; short of full: {weak}"


def _f(x, nd=2):
    return "-" if x is None else f"{x:,.{nd}f}"


def print_card(name: str, d: dict) -> None:
    print(f"\n{name}  4h  last closed candle {d['candle']} UTC  close {_f(d['close'])}")
    print(f"  LONG {d['long_score']}/100   SHORT {d['short_score']}/100   "
          f"regime: {d['regime']}   RSI {_f(d['rsi'], 1)}  ADX {_f(d['adx'], 1)}  "
          f"ATR {_f(d['atr'])}")
    print("  factors (long/short, of 20): " + "  ".join(
        f"{k} {d['long_factors'][k]}/{d['short_factors'][k]}" for k in lens.FACTORS)
        + f"   HTF {d['htf_bias']}")
    print(f"  DECISION: {d['decision']}  ({d['reason']})")
    if "stop" in d:
        print(f"    entry {_f(d['entry'])}   stop {_f(d['stop'])}   "
              f"T1 {_f(d['t1'])}   T2 {_f(d['t2'])}")
        if d["decision"] in ("LONG", "SHORT"):
            print("    (the fill is the NEXT candle's open, not this close)")
    if "size" in d:
        z = d["size"]
        print(f"    size risking {z['risk_pct']:g}% of {z['account']:,.0f}: "
              f"{z['units']:.6g} units (notional {z['notional']:,.0f})")
    h = d["history"]
    pct = "-" if h["placebo_pct"] is None else f"{100 * h['placebo_pct']:.0f}%"
    print(f"  this rule on this symbol since {h['from'][:10]} ({h['cost_bps']:g}bp cost): "
          f"{h['trades']} trades, {h['total_r']:+.2f}R, win {100 * h['win_rate']:.0f}%, "
          f"beat random entries {pct} of the time")
    print(f"  -> {h['verdict']}")


def print_report(name: str, rep, title: str) -> None:
    print(f"\n{name}  {title}")
    if rep.n == 0:
        print("  no closed trades")
        print(f"  -> {rep.verdict}")
        return
    print(f"  trades {rep.n}   win {100 * rep.win_rate:.0f}%   total {rep.total_r:+.2f}R   "
          f"mean {rep.mean_r:+.3f}R   t={rep.t_stat:.2f}   max drawdown {rep.max_drawdown_r:.1f}R")
    for d, lab in ((1, "LONG "), (-1, "SHORT")):
        s = rep.side(d)
        if s.n:
            print(f"    {lab} {s.n:>3} trades  win {100 * s.win_rate:.0f}%  {s.total_r:+.2f}R")
    amb = sum(t.ambiguous for t in rep.trades)
    if amb:
        print(f"    {amb} trade(s) touched stop and target in one candle; counted as the stop")
    if rep.placebo_pct is not None:
        srt = sorted(rep.placebo_totals)
        print(f"  random entries, same directions/stops/targets: median "
              f"{srt[len(srt) // 2]:+.2f}R; the rule beat {100 * rep.placebo_pct:.0f}% of them")
    print(f"  -> {rep.verdict}")


def _series(args):
    if args.csv:
        return [(args.name or args.csv, load_csv(args.csv))]
    out = []
    for s in [x.strip() for x in args.symbols.split(",") if x.strip()]:
        try:
            out.append((instrument(s), fetch_deribit(s, args.days)))
        except Exception as e:  # noqa: BLE001 -- name the symbol, keep the rest
            print(f"{instrument(s)}: could not fetch candles ({e})", file=sys.stderr)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["now", "backtest", "forward"])
    ap.add_argument("--symbols", default="BTC,ETH,SOL")
    ap.add_argument("--days", type=int, default=730, help="history to fetch")
    ap.add_argument("--csv", help="OHLC file instead of Deribit (e.g. an MT5 H4 export)")
    ap.add_argument("--name", help="label for --csv")
    ap.add_argument("--cost-bps", type=float, default=10.0)
    ap.add_argument("--target-r", type=float, default=lens.PARAMS["t1_r"])
    ap.add_argument("--max-hold", type=int, default=30, help="candles before a timeout exit")
    ap.add_argument("--account", type=float)
    ap.add_argument("--risk-pct", type=float, default=1.0)
    ap.add_argument("--htf", choices=["none", "D"], default="none",
                    help="higher-timeframe factor: none = neutral, as the indicator's "
                         "default is on a 4h chart; D = previous day vs its 50-day EMA")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    series = _series(a)
    if not series:
        print("no candles", file=sys.stderr)
        return 1
    p = dict(lens.PARAMS, htf=None if a.htf == "none" else a.htf)
    if a.command == "forward" and not lens.frozen_params_match(p):
        print("refused: PARAMS in engine/lens.py differ from FROZEN['params'], so "
              "this is not the rule that was fixed on " + lens.FROZEN["date"]
              + ". Re-freeze it with today's date; the forward test starts over.",
              file=sys.stderr)
        return 1
    cards = {}
    for name, candles in series:
        if len(candles) < 250:
            print(f"{name}: only {len(candles)} closed candles; need 250+ to warm up",
                  file=sys.stderr)
            continue
        kw = dict(target_r=a.target_r, max_hold=a.max_hold, cost_bps=a.cost_bps)
        if a.command == "now":
            d = decide(candles, account=a.account, risk_pct=a.risk_pct, p=p, **kw)
            cards[name] = d
            if not a.json:
                print_card(name, d)
        else:
            since = lens.FROZEN["date"] if a.command == "forward" else None
            rep, _, open_tr, _ = lens.backtest(candles, since=since, p=p, **kw)
            title = (f"FORWARD TEST: setups after {since} only (the rule was fixed then)"
                     if since else f"HISTORY TEST {candles[0].t[:10]} .. {candles[-1].t[:10]}, "
                     f"{a.cost_bps:g}bp round turn, target {a.target_r:g}R")
            if a.json:
                cards[name] = {"trades": rep.n, "total_r": rep.total_r,
                               "win_rate": rep.win_rate, "t_stat": rep.t_stat,
                               "placebo_pct": rep.placebo_pct, "verdict": rep.verdict}
            else:
                print_report(name, rep, title)
                if open_tr is not None:
                    print(f"  open: {open_tr.setup.side} since {open_tr.setup.t}")
    if a.json:
        print(json.dumps(cards, indent=1, default=str))
    elif a.command == "now":
        print("\nNot trading advice. A setup is the rule describing the chart; the "
              "history line under it is the only evidence it means anything.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
