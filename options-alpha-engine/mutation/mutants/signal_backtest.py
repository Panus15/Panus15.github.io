"""Ways the signal-driven walk-forward could credit the signal with an edge it lacks.

engine/signal_backtest.py runs two books over the same chain snapshots -- one
that sells vol only when the chain is RICH against the physical forecast and the
regime is clear, and an always-sell baseline -- so that the signal's contribution
is the DIFFERENCE between them. Everything here is a way that difference could
be manufactured:

  1. THE DAILY HEDGED MARK. Each sale is a short ATM straddle, delta-hedged daily
     at its own implied vol on a single 252-day clock. A wrong clock, a sign slip
     on the option or the hedge, a hedge that never re-sizes, a rebalance charge
     that goes negative, or an entry cost that is dropped all move the P&L of both
     books by different amounts, because they trade on different days.
  2. THE ATM PICK. The vol sold is the vol of the strike nearest spot AT THE
     TRADE'S EXPIRY, priced as the kind that quote is. Taking another expiry's
     strike, or pricing a put's mid as a call, sells a vol the chain never quoted.
  3. THE GATES AND THEIR ORDER. The scheduled-event veto applies to BOTH books
     (exempting the baseline would hand it the event premium the signal book is
     denied); the regime gate runs before the news gate; "rich" is strictly above
     `min_vrp`, measured in VARIANCE.
  4. THE LEDGER. Consecutive trades share a bar -- one expires on the day the
     next is entered -- so the per-bar P&L must ADD; the metrics run on the
     post-warmup bars only.

MUTANTS THAT DELETE `t += dte` ARE NOT TRIED: they loop forever, and the runner's
only defence is a ten-minute timeout per mutant. Every test that counts periods
exercises the advance.

ONE EQUIVALENT MUTANT IS DELIBERATELY ABSENT. `if iv is None or K is None` against
`if iv is None`: `_atm_iv` returns (None, None) or (iv, strike), and `implied_vol`
can return None with a strike in hand, so `K is None` alone implies `iv is None`.
Dropping the `K` half changes nothing. Dropping the `iv` half IS tried.
"""

TARGET = "engine/signal_backtest.py"
TESTS = "tests/test_signal_backtest.py"

MUTANTS = [
 # 2. the ATM pick
 ("atm ignores expiry",          "        if qt.expiry_days == dte and abs(qt.strike - chain.spot) < best:", "        if abs(qt.strike - chain.spot) < best:"),
 ("atm picks the far strike",    "        if qt.expiry_days == dte and abs(qt.strike - chain.spot) < best:", "        if qt.expiry_days == dte and abs(qt.strike - chain.spot) > -1 and best > 1e17:"),
 ("put mid priced as a call",    "    iv = implied_vol(atm.mid, chain.spot, atm.strike, T, chain.r, chain.q, kind)", "    iv = implied_vol(atm.mid, chain.spot, atm.strike, T, chain.r, chain.q, \"call\")"),
 ("strike replaced by spot",     "    return iv, atm.strike", "    return iv, chain.spot"),
 ("unsolvable iv sold anyway",   "        if iv is None or K is None:", "        if K is None:"),

 # 1. the daily hedged mark
 ("entry on the 365 clock",      "    T0 = dte / 252.0", "    T0 = dte / 365.0"),
 ("decay on the 365 clock",      "        rem = (t + dte - s) / 252.0", "        rem = (t + dte - s) / 365.0"),
 ("entry cost dropped",          "    day_pnl = {t: -entry_cost}", "    day_pnl = {t: 0.0}"),
 ("entry fee dropped",           "    entry_cost = MULT * 0.5 * (spread_frac * v_prev + 0.04)", "    entry_cost = MULT * 0.5 * (spread_frac * v_prev)"),
 ("full spread charged",         "    entry_cost = MULT * 0.5 * (spread_frac * v_prev + 0.04)", "    entry_cost = MULT * 1.0 * (spread_frac * v_prev + 0.04)"),
 ("expiry bar never marked",     "    for s in range(t + 1, t + dte + 1):", "    for s in range(t + 1, t + dte):"),
 ("short marked as long",        "        option_mtm = MULT * (v_prev - v_now)          # short: gain if value falls", "        option_mtm = MULT * (v_now - v_prev)          # short: gain if value falls"),
 ("hedge sign flipped",          "        shares_pnl = hedge_prev * (S - S_prev)", "        shares_pnl = -hedge_prev * (S - S_prev)"),
 ("hedge uses today's delta",    "        shares_pnl = hedge_prev * (S - S_prev)", "        shares_pnl = MULT * d_now * (S - S_prev)"),
 ("rebalance is free",           "        day_pnl[s] = option_mtm + shares_pnl - rebal", "        day_pnl[s] = option_mtm + shares_pnl"),
 ("rebalance unsigned",          "        rebal = abs(hedge_now - hedge_prev) * S * hedge_bps", "        rebal = (hedge_now - hedge_prev) * S * hedge_bps"),
 ("hedge never re-sized",        "        v_prev, hedge_prev = v_now, hedge_now", "        v_prev = v_now"),
 ("option never re-marked",      "        v_prev, hedge_prev = v_now, hedge_now", "        hedge_prev = hedge_now"),

 # walk-forward
 ("trailing sees tomorrow",      "        trailing = prices[:t + 1]", "        trailing = prices[:t + 2]"),
 ("signal tenor on 252",         "        T = dte / 365.0\n        try:", "        T = dte / 252.0\n        try:"),

 # 3. the gates
 ("event veto ignored",          "        if event_at is not None and event_at(t, trailing):", "        if False:"),
 ("baseline exempt from events", "        if event_at is not None and event_at(t, trailing):", "        if event_at is not None and not always_sell and event_at(t, trailing):"),
 ("signal book never gated",     "        if not always_sell:", "        if False:"),
 ("regime gate dropped",         "            if edge.regime_stressed(trailing):", "            if False:"),
 ("rich measured in vol",        "            vrp = q_vol ** 2 - p.log_return_vol(prices[t], T) ** 2", "            vrp = q_vol - p.log_return_vol(prices[t], T)"),
 ("rich includes the boundary",  "            if vrp <= min_vrp:", "            if vrp < min_vrp:"),
 ("bad chain sold anyway",       "        except ValueError:\n            _skip(\"bad_chain\")", "        except ZeroDivisionError:\n            _skip(\"bad_chain\")"),

 # 4. the ledger
 ("shared bar overwritten",      "            pnl[s] += pv", "            pnl[s] = pv"),
 ("sales not counted",           "        n_sold += 1\n", "        n_sold += 0\n"),
 ("metrics include warmup",      "    metrics = backtest.run_backtest(pnl[warmup:], starting_equity=starting_equity)", "    metrics = backtest.run_backtest(pnl, starting_equity=starting_equity)"),
 ("summary hides no-skip case",  "or \"none\"", "or \"\""),
]
