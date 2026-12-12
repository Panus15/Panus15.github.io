"""Daily trend following, sized by volatility -- the version of "trade the chart"
with the most evidence behind it -- and the test that keeps it honest.

WHY THIS AND NOT A FASTER CHART RULE. The AI Agent Lens rule (engine/lens.py)
lost money over two years on 4h BTC/ETH/SOL after costs. The research points at
three reasons, and this module changes exactly those three things:

  1. Horizon. Time-series momentum is documented at horizons of weeks to
     months: in 58 futures markets over 1985-2009 (Moskowitz, Ooi & Pedersen,
     JFE 2012), in 67 markets back to 1880 (Hurst, Ooi & Pedersen, JPM 2017),
     and in crypto at daily and weekly frequencies (Liu & Tsyvinski, RFS 2021);
     price-to-moving-average ratios forecast daily bitcoin returns in and out of
     sample (Detzel et al., Financial Management 2021). So the signal here is
     the sign of the past 10, 20, 40 and 80 DAYS' return.
  2. No profit cap. Trend-following returns behave like a lookback straddle
     (Fung & Hsieh, RFS 2001): a few large trends pay for many small losses. A
     fixed 1.5R target removes those trends. Here the position stays on for as
     long as the trend signal does.
  3. Size by volatility. Scaling exposure inversely to recent volatility raised
     momentum's Sharpe ratio and largely removed its crashes (Barroso &
     Santa-Clara, JFE 2015) and raised Sharpe ratios for risk assets (Harvey et
     al., JPM 2018) -- though later work finds the benefit is not universal.

WHY AN ENSEMBLE OF FOUR LOOKBACKS. Optimised moving-average windows on bitcoin
are fragile: small changes around the best setting swing the Sharpe ratio, and
a window picked on one year did not carry to the next (Rozario et al., arXiv
2020). Averaging four fixed horizons -- chosen from the literature, not from
this data -- avoids picking a winner after the fact. Zarattini, Pagani & Barbon
(SFI 2025) use the same idea with Donchian channels.

THE TEST. Two baselines and a placebo, because "it made money" is not the
question:
  * buy and hold, and buy and hold sized to the same volatility target. If the
    trend rule does not beat the vol-targeted hold, the gain came from sizing
    and from being long in a rising market, not from reading the trend;
  * the trend signal shifted in time (circularly, by 60+ days) while the
    volatility scaling stays aligned. That keeps the rule's average exposure
    and how long it holds positions, but breaks its timing. The p-value is the
    share of shifted signals that did at least as well.
The p-value is then judged against 0.05 divided by the number of pre-registered
tests (docs/TREND_RESEARCH.md), because the more rules one tries, the more one
of them wins by luck (Sullivan, Timmermann & White, JF 1999; Bailey & Lopez de
Prado, JPM 2014).

WHAT IT DOES NOT MODEL. Perpetual-swap funding (a long pays it most of the time
in rising markets; an ETF or spot holding does not, but has fees), slippage
beyond the cost per unit traded, and taxes.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

#: The rule, fixed before any real-data result was seen. See FROZEN.
PARAMS = {
    "lookbacks": (10, 20, 40, 80),   # days; the signal is the mean of their signs
    "vol_target": 0.25,              # annualised volatility the position aims for
    "vol_days": 30,                  # realised-vol window, daily log returns
    "cap": 1.0,                      # |weight| never above 1: no leverage
    "band": 0.10,                    # trade only when the target moves this much
    "days_per_year": 365,            # crypto trades every day
}

FROZEN = {"date": "2026-12-12", "params": dict(PARAMS)}


def frozen_params_match(p: dict = PARAMS) -> bool:
    return p == FROZEN["params"]


# --------------------------------------------------------------------------- #
# Signal and weights. Everything at index t uses closes up to t only; the
# weight set at the close of t earns the return from t to t+1.
# --------------------------------------------------------------------------- #
def realized_vol(closes: list, n: int, dpy: int) -> list:
    """Annualised sample stdev of the last n daily log returns, ending at t."""
    lr = [None] + [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]
    out = [None] * len(closes)
    for t in range(n, len(closes)):
        win = lr[t - n + 1:t + 1]
        m = sum(win) / n
        out[t] = math.sqrt(sum((x - m) ** 2 for x in win) / (n - 1) * dpy)
    return out


def trend_signal(closes: list, lookbacks, long_only: bool) -> list:
    """Mean over lookbacks of: +1 if the close is above the close N days ago,
    then 0 (long/flat) or -1 (long/short) if below; 0 if equal."""
    lo = 0.0 if long_only else -1.0
    out = [None] * len(closes)
    for t in range(max(lookbacks), len(closes)):
        votes = [1.0 if closes[t] > closes[t - n] else lo if closes[t] < closes[t - n]
                 else 0.0 for n in lookbacks]
        out[t] = sum(votes) / len(votes)
    return out


def start_index(p: dict = PARAMS) -> int:
    """First day every strategy has a weight, so all are compared on the same
    days."""
    return max(max(p["lookbacks"]), p["vol_days"])


def weights(closes: list, kind: str, p: dict = PARAMS, signal: list | None = None,
            vol: list | None = None) -> list:
    """Daily target weights with the no-trade band applied. kind:
    'hold' (always 1), 'volhold' (vol-target scale, long), 'trend_lf'
    (long/flat), 'trend_ls' (long/short). `signal` overrides the trend signal
    (the placebo passes a shifted one)."""
    if vol is None:
        vol = realized_vol(closes, p["vol_days"], p["days_per_year"])
    if kind in ("trend_lf", "trend_ls") and signal is None:
        signal = trend_signal(closes, p["lookbacks"], kind == "trend_lf")
    s0 = start_index(p)
    out = [None] * len(closes)
    prev = 0.0
    for t in range(s0, len(closes)):
        scale = p["cap"] if not vol[t] or vol[t] <= 0 else min(p["cap"], p["vol_target"] / vol[t])
        if kind == "hold":
            target = 1.0
        elif kind == "volhold":
            target = scale
        elif kind in ("trend_lf", "trend_ls"):
            target = max(-p["cap"], min(p["cap"], signal[t] * scale))
        else:
            raise ValueError(f"unknown kind {kind!r}")
        w = target if abs(target - prev) >= p["band"] or (target == 0.0 and prev != 0.0) \
            or t == s0 else prev
        out[t] = w
        prev = w
    return out


def returns(closes: list, w: list, cost_bps: float, first: int | None = None) -> list:
    """Strategy return for each day t+1: w_t x (C_{t+1}/C_t - 1), less a cost of
    `cost_bps` per unit of weight traded at the close of t. The first weight is
    bought from cash, so it pays the cost too. `first` drops days before it
    from the result (the forward test), but the position is still carried in."""
    out = []
    prev = 0.0
    for t in range(len(closes) - 1):
        if w[t] is None:
            continue
        r = w[t] * (closes[t + 1] / closes[t] - 1.0) - cost_bps / 1e4 * abs(w[t] - prev)
        prev = w[t]
        if first is None or t + 1 >= first:
            out.append(r)
    return out


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
@dataclass
class Stats:
    days: int
    cagr: float
    vol: float
    sharpe: float
    max_dd: float
    exposure: float
    turnover: float     # weight traded per year

    @property
    def t_stat(self) -> float:
        return self.sharpe * math.sqrt(self.days / 365.0)


def stats(rets: list, w_used: list, dpy: int = 365) -> Stats:
    n = len(rets)
    if n < 2:
        return Stats(n, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    m = sum(rets) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in rets) / (n - 1))
    eq = peak = 1.0
    dd = 0.0
    for r in rets:
        eq *= 1.0 + r
        peak = max(peak, eq)
        dd = max(dd, 1.0 - eq / peak)
    years = n / dpy
    ws = [x for x in w_used if x is not None]
    turn = sum(abs(ws[i] - ws[i - 1]) for i in range(1, len(ws))) + (abs(ws[0]) if ws else 0)
    return Stats(n, eq ** (1.0 / years) - 1.0 if eq > 0 else -1.0,
                 sd * math.sqrt(dpy), (m / sd * math.sqrt(dpy)) if sd > 0 else 0.0,
                 dd, sum(abs(x) for x in ws) / len(ws) if ws else 0.0,
                 turn / years if years > 0 else 0.0)


def shifted_sharpes(closes: list, kind: str, cost_bps: float, *, draws: int,
                    seed: int, p: dict = PARAMS, min_shift: int = 60,
                    first: int | None = None) -> list:
    """Sharpe ratios of the same rule with its trend signal rotated in time by
    a random 60+ day offset, volatility scaling left in place."""
    sig = trend_signal(closes, p["lookbacks"], kind == "trend_lf")
    s0 = start_index(p)
    core = sig[s0:]
    L = len(core)
    if L < 2 * min_shift + 1:
        return []
    vol = realized_vol(closes, p["vol_days"], p["days_per_year"])
    rng = random.Random(seed)
    out = []
    for _ in range(draws):
        k = rng.randint(min_shift, L - min_shift)
        rolled = [None] * s0 + core[k:] + core[:k]
        w = weights(closes, kind, p, signal=rolled, vol=vol)
        out.append(stats(returns(closes, w, cost_bps, first), w, p["days_per_year"]).sharpe)
    return out


def p_value(actual: float, placebo: list) -> float | None:
    """One-sided: (number of placebo runs at least as good + 1) / (runs + 1)."""
    if not placebo:
        return None
    return (sum(x >= actual for x in placebo) + 1) / (len(placebo) + 1)


def evaluate(closes: list, *, cost_bps: float = 10.0, draws: int = 1000,
             seed: int = 11, p: dict = PARAMS, first: int | None = None) -> dict:
    """Stats for both baselines and both trend rules, and placebo p-values for
    the trend rules. `first` restricts the scored days (forward test)."""
    out = {}
    for kind in ("hold", "volhold", "trend_lf", "trend_ls"):
        w = weights(closes, kind, p)
        rets = returns(closes, w, cost_bps, first)
        used = w if first is None else [x for i, x in enumerate(w) if i >= first - 1]
        out[kind] = {"stats": stats(rets, used, p["days_per_year"]), "weights": w}
    for kind in ("trend_lf", "trend_ls"):
        pl = shifted_sharpes(closes, kind, cost_bps, draws=draws, seed=seed, p=p,
                             first=first) if draws else []
        out[kind]["placebo"] = pl
        out[kind]["p"] = p_value(out[kind]["stats"].sharpe, pl)
    return out


def verdict(res: dict, kind: str, alpha_each: float, min_days: int = 730) -> str:
    st = res[kind]["stats"]
    base = res["volhold"]["stats"]
    pv = res[kind]["p"]
    if st.days < min_days:
        return f"TOO SHORT ({st.days} days < {min_days}) -- nothing can be concluded"
    if pv is None:
        return "NO PLACEBO -- not judged"
    if pv >= alpha_each:
        return (f"TIMING NOT SHOWN: {100 * pv:.1f}% of time-shifted signals did as well "
                f"(needs < {100 * alpha_each:.2f}%)")
    if st.sharpe <= base.sharpe:
        return (f"BEATS SHIFTED SIGNALS, BUT NOT A VOL-TARGETED HOLD "
                f"(Sharpe {st.sharpe:.2f} vs {base.sharpe:.2f}) -- sizing did the work")
    return ("PASSED THE PRE-REGISTERED HISTORY TEST -- a hypothesis that now has to "
            "survive the forward test")
