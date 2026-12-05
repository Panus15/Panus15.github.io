"""Ways the paired crowding study could report an effect that is not there.

engine/crowding_backtest.py sells a CROWDED and an UNCROWDED OTM call on the same
date, same expiry, same size, and reports the paired difference with a t-stat and
a verdict that refuses to overclaim. Its docstring records the defect it was
rebuilt around: a control leg chosen in chain order kept landing on the
near-the-money strike, and the null fixture produced t = -2.27 out of gamma alone.
So the mutants are aimed at the places that manufacture or hide a difference:

  1. THE HEDGED SHORT CALL. Both legs are marked by the same function, so a
     defect in it moves both -- but by DIFFERENT amounts, because the legs have
     different strikes and vols. The paired difference is not immune.
  2. THE CANDIDATES. OTM calls at THIS expiry only, each priced as a call at its
     own mid. Admitting puts, ITM calls or another expiry changes which strikes
     can be paired.
  3. THE PAIRING. The crowded leg is the MOST crowded strike at or above the
     threshold; the control is the NEAREST uncrowded strike in log-moneyness,
     never the crowded strike itself, and the date is dropped if it is farther
     than the cap.
  4. THE STATISTICS AND THE VERDICT. Sample variance (n-1), standard error over
     root n, strict win counting, and three verdict boundaries.

MUTANTS THAT DELETE `t += dte` ARE NOT TRIED: they loop forever.

FOUR EQUIVALENT MUTANTS ARE DELIBERATELY ABSENT.
  * `min(t + dte + 1, len(prices))` -> `t + dte + 1`: the loop only runs while
    `t + dte < len(prices)`, so the cap never binds.
  * `supply_at(...) or []` -> `supply_at(...)`: the next line's `if not buckets`
    treats None and [] alike.
  * `iv is None or iv <= 0` -> `iv is None`: `implied_vol` never returns a vol
    below its `lo` bound of 1e-4.
  * `diff < 0` -> `diff <= 0` in the verdict: a zero mean difference has t = 0,
    which the `abs(t) < t_thresh` branch above has already taken for any positive
    threshold.
"""

TARGET = "engine/crowding_backtest.py"
TESTS = "tests/test_crowding_backtest.py"

MUTANTS = [
 # 1. the hedged short call
 ("entry on the 365 clock",      "    T0 = dte / 252.0", "    T0 = dte / 365.0"),
 ("decay on the 365 clock",      "        rem = (t + dte - s) / 252.0", "        rem = (t + dte - s) / 365.0"),
 ("entry cost dropped",          "    total = -entry_cost", "    total = 0.0"),
 ("entry fee dropped",           "    entry_cost = contract_mult * 0.5 * (spread_frac * v_prev + 0.04)", "    entry_cost = contract_mult * 0.5 * (spread_frac * v_prev)"),
 ("full spread charged",         "    entry_cost = contract_mult * 0.5 * (spread_frac * v_prev + 0.04)", "    entry_cost = contract_mult * (spread_frac * v_prev + 0.04)"),
 ("expiry bar never marked",     "    for s in range(t + 1, min(t + dte + 1, len(prices))):", "    for s in range(t + 1, min(t + dte, len(prices))):"),
 ("expiry valued as a put",      "            v_now, d_now = max(S - K, 0.0), (1.0 if S > K else 0.0)", "            v_now, d_now = max(K - S, 0.0), (1.0 if S > K else 0.0)"),
 ("assigned call left unhedged", "            v_now, d_now = max(S - K, 0.0), (1.0 if S > K else 0.0)", "            v_now, d_now = max(S - K, 0.0), 0.0"),
 ("short marked as long",        "        total += contract_mult * (v_prev - v_now)          # short: gain if value falls", "        total += contract_mult * (v_now - v_prev)          # short: gain if value falls"),
 ("hedge sign flipped",          "        total += hedge_prev * (S - S_prev)                 # the hedge", "        total -= hedge_prev * (S - S_prev)                 # the hedge"),
 ("rebalance is free",           "        total -= abs(hedge_now - hedge_prev) * S * hedge_bps", "        total -= 0.0"),
 ("rebalance unsigned",          "        total -= abs(hedge_now - hedge_prev) * S * hedge_bps", "        total -= (hedge_now - hedge_prev) * S * hedge_bps"),
 ("hedge never re-sized",        "        v_prev, hedge_prev = v_now, hedge_now", "        v_prev = v_now"),
 ("option never re-marked",      "        v_prev, hedge_prev = v_now, hedge_now", "        hedge_prev = hedge_now"),
 ("hedge ignores contract size", "    hedge_prev = contract_mult * d_prev", "    hedge_prev = MULT * d_prev"),

 # walk-forward and gates
 ("trailing sees tomorrow",      "        trailing = prices[:t + 1]", "        trailing = prices[:t + 2]"),
 ("empty supply not a skip",     "        if not buckets:", "        if False:"),
 ("candidate iv on 252",         "        T = dte / 365.0\n        cands = []", "        T = dte / 252.0\n        cands = []"),

 # 2. the candidates
 ("other expiries admitted",     "            if qt.expiry_days != dte or qt.kind != \"call\" or qt.strike <= chain.spot:", "            if qt.kind != \"call\" or qt.strike <= chain.spot:"),
 ("puts admitted",               "            if qt.expiry_days != dte or qt.kind != \"call\" or qt.strike <= chain.spot:", "            if qt.expiry_days != dte or qt.strike <= chain.spot:"),
 ("itm calls admitted",          "            if qt.expiry_days != dte or qt.kind != \"call\" or qt.strike <= chain.spot:", "            if qt.expiry_days != dte or qt.kind != \"call\":"),
 ("atm call admitted",           "            if qt.expiry_days != dte or qt.kind != \"call\" or qt.strike <= chain.spot:", "            if qt.expiry_days != dte or qt.kind != \"call\" or qt.strike < chain.spot:"),
 ("unsolvable iv kept",          "            if iv is None or iv <= 0:", "            if False:"),

 # 3. the pairing
 ("crowded threshold exclusive", "        crowded = max((c for c in cands if c[2] >= crowded_min),", "        crowded = max((c for c in cands if c[2] > crowded_min),"),
 ("least crowded tested",        "        crowded = max((c for c in cands if c[2] >= crowded_min),", "        crowded = min((c for c in cands if c[2] >= crowded_min),"),
 ("uncrowded cap exclusive",     "        free = [c for c in cands if c[2] <= uncrowded_max and c[0] != crowded[0]]", "        free = [c for c in cands if c[2] < uncrowded_max and c[0] != crowded[0]]"),
 ("paired with itself",          "        free = [c for c in cands if c[2] <= uncrowded_max and c[0] != crowded[0]]", "        free = [c for c in cands if c[2] <= uncrowded_max]"),
 ("nearest without abs",         "        uncrowded = min(free, key=lambda c: abs(math.log(c[0] / crowded[0])),", "        uncrowded = min(free, key=lambda c: math.log(c[0] / crowded[0]),"),
 ("first uncrowded taken",       "        uncrowded = min(free, key=lambda c: abs(math.log(c[0] / crowded[0])),", "        uncrowded = min(free, key=lambda c: 0,"),
 ("gap cap inclusive",           "        if abs(math.log(uncrowded[0] / crowded[0])) > max_moneyness_gap:", "        if abs(math.log(uncrowded[0] / crowded[0])) >= max_moneyness_gap:"),
 ("gap cap ignored",             "        if abs(math.log(uncrowded[0] / crowded[0])) > max_moneyness_gap:", "        if False:"),
 ("control sold at crowded iv",  "        up = _realize_short_call(prices, t, dte, uncrowded[0], uncrowded[1], r, q,", "        up = _realize_short_call(prices, t, dte, uncrowded[0], crowded[1], r, q,"),
 ("difference reversed",         "        diffs.append(cp - up)", "        diffs.append(up - cp)"),

 # 4. statistics and verdict
 ("population variance",         "        var = sum((x - mean_d) ** 2 for x in diffs) / (n - 1)", "        var = sum((x - mean_d) ** 2 for x in diffs) / n"),
 ("se without root n",           "        se = math.sqrt(var / n)", "        se = math.sqrt(var)"),
 ("zero-variance t blows up",    "        tstat = mean_d / se if se > 1e-12 else 0.0", "        tstat = mean_d / se if se > 0 else 0.0"),
 ("ties counted as wins",        "        win_rate_diff=sum(1 for d in diffs if d > 0) / n,", "        win_rate_diff=sum(1 for d in diffs if d >= 0) / n,"),
 ("mean crowded misreported",    "        mean_crowded=sum(c_pnls) / n,", "        mean_crowded=sum(u_pnls) / n,"),
 ("mean uncrowded misreported",  "        mean_uncrowded=sum(u_pnls) / n,", "        mean_uncrowded=sum(c_pnls) / n,"),
 ("min pairs inclusive",         "    if n < min_pairs:", "    if n <= min_pairs:"),
 ("t threshold inclusive",       "    if abs(t) < t_thresh:", "    if abs(t) <= t_thresh:"),
 ("worse and better swapped",    "    if diff < 0:", "    if diff > 0:"),
 ("summary hides no-skip case",  "or \"none\"", "or \"\""),
]
