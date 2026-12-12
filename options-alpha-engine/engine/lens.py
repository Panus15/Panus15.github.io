"""AI Agent Lens, ported to Python so its signals can be counted and tested.

WHERE IT COMES FROM. `tradingview/ai-agent-lens/ai-agent-lens.pine` is the
open-source TradingView indicator by roan-maverick (MIT licence, copied
unchanged with its LICENSE). On every closed candle it scores LONG and SHORT
0-100 from five factors worth 20 points each -- trend (EMA 20/50/200),
momentum (RSI, MACD histogram), strength (DMI/ADX), volume (relative volume on
a candle of that colour) and higher-timeframe bias -- classifies the regime,
and fires a setup when a score crosses 70. Its own spec is
`tradingview/ai-agent-lens/SPECIFICATION.md`; this module follows it line for
line, and the tests pin the arithmetic.

WHY PORT IT. On a chart you see a dozen setups and remember the winners. Here
the same rule runs over two years of candles, charges costs, and is compared
with RANDOM entries taken in the same direction with the same stop and
target. That comparison matters most for this kind of rule: in a market that
falls for weeks a trend-following short wins almost every time -- and so does
a random short. A run of winners in one regime says the regime was strong,
not that the score can read it.

WHAT DIFFERS FROM THE CHART, ON PURPOSE.
  * The fill is the NEXT candle's open. The indicator's tracker enters at the
    signal candle's close, which nobody can trade: the candle has to close
    before the setup exists.
  * Costs are charged. The tracker charges none.
  * The exit is target 1 (1.5R) by default, or `target_r`. The tracker keeps a
    trade open from T1 to T2 with the stop unmoved, which the README itself
    calls a reference, not a backtest.
  * VWAP, previous-day levels, candle patterns and swing structure go into the
    agent packet but NOT into the score or the setup, so they are not here.
  * Higher-timeframe bias: the indicator's default asks for 4h, which on a 4h
    chart is not higher, so the factor is neutral (10 points each side). That is
    the default here too; `htf="D"` uses the previous day's close against its
    50-day EMA, as the chart would with the input set to D.

Indicator arithmetic follows TradingView's published reference scripts
(SMA-seeded EMA/RMA, Wilder RSI/ATR/DMI). Values agree with the chart once both
have a few hundred candles of history; the first stretch differs if the two
start on different candles, because the seeds differ.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

#: AI Agent Lens defaults (SPECIFICATION.md section 2). A test reads the .pine
#: file and checks they match its input() defaults.
PARAMS = {
    "threshold": 70, "block_high_vol": True, "htf": None, "htf_ema": 50,
    "ema_fast": 20, "ema_mid": 50, "ema_slow": 200, "slope_len": 5,
    "rsi_len": 14, "rsi_ob": 75.0, "rsi_os": 25.0,
    "adx_len": 14, "adx_trend": 20.0,
    "vol_len": 20, "atr_len": 14, "atr_pct_len": 100, "high_vol_pct": 90.0,
    "stop_atr": 1.5, "t1_r": 1.5, "t2_r": 3.0,
}

#: The day these exact parameters were fixed. Setups on candles before it were
#: visible to whoever picked the rule; only those after it are a forward test.
FROZEN = {"date": "2026-12-12", "params": dict(PARAMS)}

FACTORS = ("trend", "momentum", "strength", "volume", "htf")

#: Fewer trades than this and the report says so instead of a verdict.
MIN_TRADES = 30


@dataclass(frozen=True)
class Candle:
    t: str                   # candle OPEN time, UTC, "YYYY-MM-DD HH:MM"
    o: float
    h: float
    l: float
    c: float
    v: float | None = None   # None when the feed has no volume (some FX)


# --------------------------------------------------------------------------- #
# Indicators, as TradingView computes them. None stands for Pine's na.
# --------------------------------------------------------------------------- #
def sma(src, n):
    out = [None] * len(src)
    for i in range(n - 1, len(src)):
        win = src[i - n + 1:i + 1]
        if all(v is not None for v in win):
            out[i] = sum(win) / n
    return out


def _smoothed(src, n, alpha):
    """Pine's ema/rma: seeded with the SMA of the first full window, then
    `alpha*x + (1-alpha)*prev`."""
    seed = sma(src, n)
    out = [None] * len(src)
    for i, x in enumerate(src):
        prev = out[i - 1] if i else None
        if prev is None:
            out[i] = seed[i]
        elif x is not None:
            out[i] = alpha * x + (1 - alpha) * prev
    return out


def ema(src, n):
    return _smoothed(src, n, 2.0 / (n + 1))


def rma(src, n):
    return _smoothed(src, n, 1.0 / n)


def rsi(close, n):
    up = [None] + [max(close[i] - close[i - 1], 0.0) for i in range(1, len(close))]
    dn = [None] + [max(close[i - 1] - close[i], 0.0) for i in range(1, len(close))]
    ru, rd = rma(up, n), rma(dn, n)
    out = [None] * len(close)
    for i in range(len(close)):
        if ru[i] is None or rd[i] is None:
            continue
        out[i] = 100.0 if rd[i] == 0 else 0.0 if ru[i] == 0 else \
            100.0 - 100.0 / (1.0 + ru[i] / rd[i])
    return out


def true_range(c: list, handle_na: bool):
    out = []
    for i, b in enumerate(c):
        if i == 0:
            out.append(b.h - b.l if handle_na else None)
        else:
            pc = c[i - 1].c
            out.append(max(b.h - b.l, abs(b.h - pc), abs(b.l - pc)))
    return out


def atr(c: list, n):
    """ta.atr: Wilder-smoothed true range; the first bar's range is high-low."""
    return rma(true_range(c, handle_na=True), n)


def dmi(c: list, n, smoothing):
    """ta.dmi -> (+DI, -DI, ADX), per TradingView's reference script."""
    plus_dm, minus_dm = [None], [None]
    for i in range(1, len(c)):
        up = c[i].h - c[i - 1].h
        down = c[i - 1].l - c[i].l
        plus_dm.append(up if up > down and up > 0 else 0.0)
        minus_dm.append(down if down > up and down > 0 else 0.0)
    tr = rma(true_range(c, handle_na=False), n)
    sp, sm = rma(plus_dm, n), rma(minus_dm, n)
    plus, minus, last_p, last_m = [], [], None, None
    for i in range(len(c)):
        if tr[i] is not None and sp[i] is not None and tr[i] != 0:
            last_p = 100.0 * sp[i] / tr[i]
            last_m = 100.0 * sm[i] / tr[i]
        plus.append(last_p)               # fixnan: carry the last value forward
        minus.append(last_m)
    ratio = []
    for p, m in zip(plus, minus):
        if p is None:
            ratio.append(None)
        else:
            s = p + m
            ratio.append(abs(p - m) / (s if s != 0 else 1.0))
    adx = [None if v is None else 100.0 * v for v in rma(ratio, smoothing)]
    return plus, minus, adx


def macd_hist(close, fast=12, slow=26, sig=9):
    ef, es = ema(close, fast), ema(close, slow)
    line = [None if a is None or b is None else a - b for a, b in zip(ef, es)]
    sl = ema(line, sig)
    return [None if a is None or b is None else a - b for a, b in zip(line, sl)]


def percentrank(src, n):
    """ta.percentrank: the share of the previous n values that are <= this one."""
    out = [None] * len(src)
    for i in range(n, len(src)):
        win = src[i - n:i]
        if src[i] is None or any(v is None for v in win):
            continue
        out[i] = 100.0 * sum(v <= src[i] for v in win) / n
    return out


def daily_bias(candles: list, n: int) -> list:
    """HTF bias with the timeframe set to D: the PREVIOUS UTC day's close
    against the 50-day EMA of daily closes as of that day (+1 up, -1 down, 0
    flat or not yet defined). Using the previous day is what the indicator's
    `[1]` with lookahead_on does: only closed daily candles are visible."""
    days, closes = [], []
    for b in candles:
        d = b.t[:10]
        if days and days[-1] == d:
            closes[-1] = b.c
        else:
            days.append(d)
            closes.append(b.c)
    e = ema(closes, n)
    pos = {d: k for k, d in enumerate(days)}
    out = []
    for b in candles:
        k = pos[b.t[:10]] - 1
        if k < 0 or e[k] is None:
            out.append(0)
        else:
            out.append(1 if closes[k] > e[k] else -1 if closes[k] < e[k] else 0)
    return out


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
@dataclass
class Score:
    index: int
    t: str
    close: float
    warm: bool
    long: int
    short: int
    long_factors: dict          # points per factor, 0-20 each
    short_factors: dict
    regime: str                 # HIGH_VOLATILITY | TREND_UP | TREND_DOWN | RANGE
    rsi: float | None
    adx: float | None
    atr: float | None
    atr_pct: float | None
    rel_vol: float | None
    htf_bias: int


def _gt(a, b):
    """Pine comparison: anything against na is false."""
    return a is not None and b is not None and a > b


def _lt(a, b):
    return a is not None and b is not None and a < b


def _ge(a, b):
    return a is not None and b is not None and a >= b


def _le(a, b):
    return a is not None and b is not None and a <= b


def score(candles: list, p: dict = PARAMS) -> list:
    """One Score per candle, per SPECIFICATION.md sections 4 and 5."""
    close = [b.c for b in candles]
    ef, em, es = (ema(close, p["ema_fast"]), ema(close, p["ema_mid"]),
                  ema(close, p["ema_slow"]))
    r = rsi(close, p["rsi_len"])
    mh = macd_hist(close)
    dip, dim, adx = dmi(candles, p["adx_len"], p["adx_len"])
    a = atr(candles, p["atr_len"])
    apct = percentrank(a, p["atr_pct_len"])
    vols = [b.v for b in candles]
    vavg = sma(vols, p["vol_len"])
    if p.get("htf") in ("D", "1D"):
        htf = daily_bias(candles, p["htf_ema"])
    elif p.get("htf") is None:
        htf = [0] * len(candles)          # N/A: not higher than the chart
    else:
        raise ValueError(f"htf must be None or 'D', got {p.get('htf')!r}")
    k = p["slope_len"]
    out = []
    for i, b in enumerate(candles):
        es_then = es[i - k] if i >= k else None
        mh_prev = mh[i - 1] if i else None
        rv = (b.v / vavg[i]) if (b.v is not None and vavg[i] is not None
                                 and vavg[i] > 0) else None
        bull, bear = b.c > b.o, b.c < b.o
        lf = {
            "trend": (7 if _gt(ef[i], em[i]) else 0) + (7 if _gt(em[i], es[i]) else 0)
                     + (6 if _gt(b.c, ef[i]) else 0),
            "momentum": ((4 if _ge(r[i], p["rsi_ob"]) else 10) if _gt(r[i], 50.0) else 0)
                        + (5 if _gt(mh[i], 0.0) else 0) + (5 if _gt(mh[i], mh_prev) else 0),
            "strength": (10 if _gt(dip[i], dim[i]) else 0)
                        + (10 if _gt(dip[i], dim[i]) and _ge(adx[i], p["adx_trend"]) else 0),
            "volume": (20 if bull and _ge(rv, 1.5) else 12 if bull and _ge(rv, 1.0)
                       else 6 if bull else 0),
            "htf": 20 if htf[i] == 1 else 10 if htf[i] == 0 else 0,
        }
        sf = {
            "trend": (7 if _lt(ef[i], em[i]) else 0) + (7 if _lt(em[i], es[i]) else 0)
                     + (6 if _lt(b.c, ef[i]) else 0),
            "momentum": ((4 if _le(r[i], p["rsi_os"]) else 10) if _lt(r[i], 50.0) else 0)
                        + (5 if _lt(mh[i], 0.0) else 0) + (5 if _lt(mh[i], mh_prev) else 0),
            "strength": (10 if _gt(dim[i], dip[i]) else 0)
                        + (10 if _gt(dim[i], dip[i]) and _ge(adx[i], p["adx_trend"]) else 0),
            "volume": (20 if bear and _ge(rv, 1.5) else 12 if bear and _ge(rv, 1.0)
                       else 6 if bear else 0),
            "htf": 20 if htf[i] == -1 else 10 if htf[i] == 0 else 0,
        }
        if _ge(apct[i], p["high_vol_pct"]):
            regime = "HIGH_VOLATILITY"
        elif _gt(b.c, es[i]) and _gt(es[i], es_then) and _ge(adx[i], p["adx_trend"]):
            regime = "TREND_UP"
        elif _lt(b.c, es[i]) and _lt(es[i], es_then) and _ge(adx[i], p["adx_trend"]):
            regime = "TREND_DOWN"
        else:
            regime = "RANGE"
        warm = all(v is not None for v in (es_then, adx[i], r[i], mh_prev, mh[i],
                                           a[i], apct[i]))
        out.append(Score(i, b.t, b.c, warm, sum(lf.values()), sum(sf.values()),
                         lf, sf, regime, r[i], adx[i], a[i], apct[i], rv, htf[i]))
    return out


@dataclass(frozen=True)
class Setup:
    index: int          # the confirmed candle the setup fired on
    t: str
    direction: int      # +1 long, -1 short
    score: int
    entry: float        # the signal candle's close; the fill is the NEXT open
    stop: float
    t1: float
    t2: float

    @property
    def side(self) -> str:
        return "LONG" if self.direction > 0 else "SHORT"

    @property
    def risk(self) -> float:
        return abs(self.entry - self.stop)


def setups(scores: list, p: dict = PARAMS) -> list:
    """SPECIFICATION.md section 6: a side's score crosses up through the
    threshold, the regime is not trending the other way, and (by default) not
    HIGH_VOLATILITY. If both sides fire on one candle, neither is taken.
    Candles before every indicator exists are skipped; the chart would score
    them with whatever factors were defined, which is history nobody trades."""
    th = p["threshold"]
    out = []
    for i, s in enumerate(scores):
        if not s.warm or i == 0 or s.atr is None or s.atr <= 0:
            continue
        prev = scores[i - 1]
        blocked = p["block_high_vol"] and s.regime == "HIGH_VOLATILITY"
        lc = s.long >= th and prev.long < th and s.regime != "TREND_DOWN" and not blocked
        sc = s.short >= th and prev.short < th and s.regime != "TREND_UP" and not blocked
        if lc == sc:
            continue
        d = 1 if lc else -1
        risk = p["stop_atr"] * s.atr
        out.append(Setup(i, s.t, d, s.long if lc else s.short, s.close,
                         s.close - d * risk, s.close + d * p["t1_r"] * risk,
                         s.close + d * p["t2_r"] * risk))
    return out


# --------------------------------------------------------------------------- #
# Walking a setup forward
# --------------------------------------------------------------------------- #
@dataclass
class Trade:
    setup: Setup
    entry_index: int
    entry: float              # the next candle's open
    exit_index: int | None
    exit: float | None
    outcome: str              # target | stop | trail | timeout | reversed | open
    ambiguous: bool = False
    r_gross: float = 0.0
    r_cost: float = 0.0

    @property
    def r(self) -> float:
        return self.r_gross - self.r_cost


def resolve(candles: list, s: Setup, target: float, max_hold: int,
            cost_bps: float, trail_r: float | None = None) -> Trade | None:
    """Same conventions as fx-engine's backtest: fill at the NEXT open; a candle
    that opens through the stop fills at the open, not the stop; a candle that
    touches both levels is counted as the stop, because OHLC cannot say which
    came first. 1R is the PLANNED risk, signal close to stop -- the distance a
    trader sizes on. Cost is a round turn in basis points of the fill price.
    Returns None when there is no next candle yet (the setup is still pending).

    With `trail_r`, there is no target: the stop trails the best price since
    entry at `trail_r` x the initial risk (2R = 3 ATR with the 1.5-ATR stop, a
    chandelier exit) and only ever tightens. It is moved after a candle closes
    and applies from the next candle, so a candle never uses its own high to
    set the stop that closes it. This is the "let profits run" exit that trend
    following is built on (Fung & Hsieh 2001); a fixed 1.5R target cuts off
    exactly the large trends that pay for the many small losses."""
    i0 = s.index + 1
    if i0 >= len(candles):
        return None
    d, stop, fill = s.direction, s.stop, candles[i0].o
    tr = Trade(s, i0, fill, None, None, "open")
    trailing = trail_r is not None
    for j in range(i0, min(i0 + max_hold, len(candles))):
        b = candles[j]
        gapped = b.o <= stop if d > 0 else b.o >= stop
        hit_stop = b.l <= stop if d > 0 else b.h >= stop
        hit_tgt = (not trailing) and (b.h >= target if d > 0 else b.l <= target)
        if gapped:
            tr.exit_index, tr.exit, tr.outcome = j, b.o, "stop"
            break
        if hit_stop:
            moved = trailing and (stop > s.stop if d > 0 else stop < s.stop)
            tr.exit_index, tr.exit, tr.outcome = j, stop, "trail" if moved else "stop"
            tr.ambiguous = hit_tgt
            break
        if hit_tgt:
            tr.exit_index, tr.exit, tr.outcome = j, target, "target"
            break
        if trailing:
            dist = trail_r * s.risk
            stop = max(stop, b.h - dist) if d > 0 else min(stop, b.l + dist)
    else:
        last = i0 + max_hold - 1
        if last < len(candles):
            tr.exit_index, tr.exit, tr.outcome = last, candles[last].c, "timeout"
    if tr.exit is not None:
        tr.r_gross = (tr.exit - fill) * d / s.risk
        tr.r_cost = cost_bps / 1e4 * fill / s.risk
    return tr


def _settle(tr: Trade, j: int, px: float, outcome: str, cost_bps: float) -> None:
    tr.exit_index, tr.exit, tr.outcome, tr.ambiguous = j, px, outcome, False
    tr.r_gross = (px - tr.entry) * tr.setup.direction / tr.setup.risk
    tr.r_cost = cost_bps / 1e4 * tr.entry / tr.setup.risk


def walk(candles: list, sets: list, *, target_r: float = PARAMS["t1_r"],
         max_hold: int = 30, cost_bps: float = 10.0, trail_r: float | None = None):
    """One position at a time, managed as the indicator does (spec section 6):
    a setup in the SAME direction as the open trade is ignored; an OPPOSITE
    setup closes it and opens the new one, both at the next candle's open.

    Returns (closed trades, the open trade or None, the pending setup or None,
    how many setups were ignored)."""
    closed, cur, pending, skipped = [], None, None, 0
    for s in sets:
        if cur is not None:
            busy = cur.exit_index is None or cur.exit_index > s.index
            if busy and cur.setup.direction == s.direction:
                skipped += 1
                continue
            if busy:
                if s.index + 1 >= len(candles):
                    pending = s           # reversal waits for the next open
                    continue
                _settle(cur, s.index + 1, candles[s.index + 1].o, "reversed", cost_bps)
            closed.append(cur)
            cur = None
        tgt = s.entry + s.direction * target_r * s.risk
        tr = resolve(candles, s, tgt, max_hold, cost_bps, trail_r)
        if tr is None:
            pending = s
        else:
            cur = tr
    open_tr = None
    if cur is not None:
        if cur.outcome == "open":
            open_tr = cur
        else:
            closed.append(cur)
    return closed, open_tr, pending, skipped


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #
@dataclass
class Report:
    trades: list
    placebo_totals: list = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.trades)

    @property
    def total_r(self) -> float:
        return sum(t.r for t in self.trades)

    @property
    def mean_r(self) -> float:
        return self.total_r / self.n if self.n else 0.0

    @property
    def win_rate(self) -> float:
        return sum(t.r > 0 for t in self.trades) / self.n if self.n else 0.0

    @property
    def t_stat(self) -> float:
        if self.n < 2:
            return 0.0
        m = self.mean_r
        var = sum((t.r - m) ** 2 for t in self.trades) / (self.n - 1)
        return m / math.sqrt(var / self.n) if var > 0 else 0.0

    @property
    def max_drawdown_r(self) -> float:
        peak = eq = dd = 0.0
        for t in self.trades:
            eq += t.r
            peak = max(peak, eq)
            dd = max(dd, peak - eq)
        return dd

    @property
    def placebo_pct(self) -> float | None:
        """Share of random-entry runs whose total R the rule beat."""
        if not self.placebo_totals:
            return None
        return sum(x < self.total_r for x in self.placebo_totals) / len(self.placebo_totals)

    def side(self, d: int) -> "Report":
        return Report([t for t in self.trades if t.setup.direction == d])

    @property
    def verdict(self) -> str:
        if self.n < MIN_TRADES:
            return (f"TOO FEW TRADES ({self.n} < {MIN_TRADES}) -- nothing can be "
                    f"concluded, in either direction")
        if self.total_r <= 0:
            return "LOSES AFTER COSTS -- do not trade it"
        pct = self.placebo_pct
        if pct is not None and pct < 0.95:
            return (f"PROFITABLE, BUT RANDOM ENTRIES IN THE SAME DIRECTION DID AS "
                    f"WELL {100 * (1 - pct):.0f}% OF THE TIME -- the market's "
                    f"direction paid, not the rule")
        if self.t_stat < 2.0:
            return f"PROFITABLE, BUT INSIDE THE NOISE (t={self.t_stat:.2f} < 2)"
        return ("PASSED THE HISTORY TEST -- a hypothesis, not a result: it must "
                "now pass the forward test on candles nobody had seen")


def placebo(candles: list, scores: list, trades: list, *, target_r: float,
            max_hold: int, cost_bps: float, draws: int = 500, seed: int = 7,
            p: dict = PARAMS, since: str | None = None,
            trail_r: float | None = None) -> list:
    """Total R of `draws` runs that each take as many trades as the rule did,
    in the SAME directions, with the same ATR stop and R target -- but on
    candles picked at random. If the rule cannot beat that, the score is not
    selecting anything; the trend is. With `since`, random candles come from the
    same window as the trades, so a forward test is compared with its own
    market, not with two years of a different one."""
    if not trades:
        return []
    pool = [s.index for s in scores
            if s.warm and s.atr and s.index + 1 < len(candles) - max_hold
            and (since is None or s.t >= since)]
    if not pool:
        return []
    rng = random.Random(seed)
    out = []
    for _ in range(draws):
        total = 0.0
        for t in trades:
            k = rng.choice(pool)
            sc = scores[k]
            d = t.setup.direction
            risk = p["stop_atr"] * sc.atr
            s = Setup(k, sc.t, d, 0, sc.close, sc.close - d * risk,
                      sc.close + d * target_r * risk, sc.close + d * p["t2_r"] * risk)
            tr = resolve(candles, s, s.entry + d * target_r * risk, max_hold, cost_bps,
                         trail_r)
            total += tr.r if tr is not None and tr.exit is not None else 0.0
        out.append(total)
    return out


def backtest(candles: list, *, since: str | None = None,
             target_r: float = PARAMS["t1_r"], max_hold: int = 30,
             cost_bps: float = 10.0, draws: int = 500, p: dict = PARAMS,
             trail_r: float | None = None):
    """Score, find setups (only those on candles at or after `since`, if given),
    walk them, and build the placebo. Returns (Report, scores, open trade,
    pending setup)."""
    sc = score(candles, p)
    sets = [s for s in setups(sc, p) if since is None or s.t >= since]
    closed, open_tr, pending, _ = walk(candles, sets, target_r=target_r,
                                       max_hold=max_hold, cost_bps=cost_bps,
                                       trail_r=trail_r)
    rep = Report(closed)
    rep.placebo_totals = placebo(candles, sc, closed, target_r=target_r,
                                 max_hold=max_hold, cost_bps=cost_bps,
                                 draws=draws, p=p, since=since, trail_r=trail_r)
    return rep, sc, open_tr, pending


def frozen_params_match(p: dict = PARAMS) -> bool:
    return p == FROZEN["params"]
