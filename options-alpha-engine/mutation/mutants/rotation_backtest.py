"""Ways the rotation study could pass a chart that predicts nothing.

engine/rotation_backtest.py answers PREREGISTRATION.md §2.1 mechanically: does a
sector's quadrant today say anything about its excess return tomorrow, and does a
long/short book on the leaderboard beat a label-shuffled null? The recorded answer
is NO. A harness that drifted toward YES would reverse a pre-registered finding,
so the mutants are aimed at the places that would let it:

  1. THE FORWARD RETURN. Excess over the benchmark, over exactly [t, t+h], refused
     when either series has no bar t+h or a non-positive price at t.
  2. THE PANEL. Sample statistics (n-1, guarded for n = 1), the Leading-minus-
     Lagging spread with a two-sample standard error, and four verdicts.
  3. THE BOOK. Long top-k, short bottom-k, half each side; cost charged only on
     the legs that change; the placebo charged the REAL book's cost, so the fee
     differences out; draw 0 is the reported placebo.
  4. THE NULL. The permutation p counts ties against the finding and carries the
     +1 correction; the verdict refuses a book sitting inside its null.
  5. THE PRE-REGISTERED DECISION. A losing book fails whatever the placebo did,
     both halves are required, and the amendment can only make passing harder.

MUTANTS THAT DELETE `t += horizon` ARE NOT TRIED: they loop forever.

EQUIVALENT MUTANTS DELIBERATELY ABSENT.
  * `se = sd / math.sqrt(len(vals)) if len(vals) else 0.0` -> without the guard:
    the loop above `continue`s on an empty bucket, so `len(vals)` is never 0.

THE MAP IS SUBSTITUTED IN THE TESTS THAT KILL MOST OF THESE. The RRG math has its
own tests; here `rotation_map` is replaced by a stub that returns a chosen
ranking and quadrant per date, so the book and the panel can be recomputed by
hand from the written protocol and compared period by period.
"""

TARGET = "engine/rotation_backtest.py"
TESTS = "tests/test_rotation.py"

MUTANTS = [
 # 1. the forward return
 ("excess not over benchmark",   "    return (px[t + h] / px[t]) - (bench[t + h] / bench[t])", "    return (px[t + h] / px[t]) - 1.0"),
 ("excess over the wrong span",  "    return (px[t + h] / px[t]) - (bench[t + h] / bench[t])", "    return (px[t + h] / px[t + 1]) - (bench[t + h] / bench[t + 1])"),
 ("short series not refused",    "    if t + h >= len(px) or t + h >= len(bench):", "    if t + h >= len(px):"),
 ("bad price not refused",       "    if px[t] <= 0 or bench[t] <= 0:", "    if px[t] <= 0:"),

 # 2. the panel
 ("spread thin check dropped",   "        if not lead or not lag or min(lead[\"n\"], lag[\"n\"]) < self.min_obs:", "        if not lead or not lag:"),
 ("spread min_obs exclusive",    "        if not lead or not lag or min(lead[\"n\"], lag[\"n\"]) < self.min_obs:", "        if not lead or not lag or min(lead[\"n\"], lag[\"n\"]) <= self.min_obs:"),
 ("spread reversed",             "        spread = lead[\"mean\"] - lag[\"mean\"]", "        spread = lag[\"mean\"] - lead[\"mean\"]"),
 ("se of one side only",         "        se = math.sqrt(lead[\"sd\"] ** 2 / lead[\"n\"] + lag[\"sd\"] ** 2 / lag[\"n\"])", "        se = math.sqrt(lead[\"sd\"] ** 2 / lead[\"n\"])"),
 ("se without the n",            "        se = math.sqrt(lead[\"sd\"] ** 2 / lead[\"n\"] + lag[\"sd\"] ** 2 / lag[\"n\"])", "        se = math.sqrt(lead[\"sd\"] ** 2 + lag[\"sd\"] ** 2)"),
 ("verdict min_obs exclusive",   "        if min(lead[\"n\"], lag[\"n\"]) < self.min_obs:", "        if min(lead[\"n\"], lag[\"n\"]) <= self.min_obs:"),
 ("verdict t inclusive",         "        if abs(t) < self.t_thresh:", "        if abs(t) <= self.t_thresh:"),
 ("inverted reads as a win",     "        if spread < 0:\n            return (f\"THE CHART IS INVERTED", "        if spread > 0:\n            return (f\"THE CHART IS INVERTED"),
 ("panel population variance",   "        var = sum((x - m) ** 2 for x in vals) / max(len(vals) - 1, 1)", "        var = sum((x - m) ** 2 for x in vals) / len(vals)"),
 ("panel n=1 divides by zero",   "        var = sum((x - m) ** 2 for x in vals) / max(len(vals) - 1, 1)", "        var = sum((x - m) ** 2 for x in vals) / (len(vals) - 1)"),
 ("panel t without root n",      "        se = sd / math.sqrt(len(vals)) if len(vals) else 0.0", "        se = sd"),
 ("panel zero-sd t blows up",    "                    \"t\": (m / se if se > 1e-12 else 0.0)}", "                    \"t\": (m / se if se > 0 else 0.0)}"),
 ("panel sees tomorrow",         "        pts = rotation_map({s: p[:t + 1] for s, p in prices_by_symbol.items()},\n                           benchmark[:t + 1], window=window, mom_lag=mom_lag)\n        if pts:", "        pts = rotation_map({s: p[:t + 2] for s, p in prices_by_symbol.items()},\n                           benchmark[:t + 2], window=window, mom_lag=mom_lag)\n        if pts:"),
 ("empty dates counted",         "        if pts:\n            dates += 1", "        if True:\n            dates += 1"),

 # 3. the book
 ("book sees tomorrow",          "        pts = rotation_map({s: p[:t + 1] for s, p in prices_by_symbol.items()},\n                           benchmark[:t + 1], window=window, mom_lag=mom_lag)\n        if len(pts)", "        pts = rotation_map({s: p[:t + 2] for s, p in prices_by_symbol.items()},\n                           benchmark[:t + 2], window=window, mom_lag=mom_lag)\n        if len(pts)"),
 ("thin board traded",           "        if len(pts) < 2 * k:", "        if len(pts) < k:"),
 ("shorts are the longs",        "        shorts = [p.symbol for p in board[-k:]]", "        shorts = [p.symbol for p in board[k:2 * k]]"),
 ("missing forward kept",        "        if any(v is None for v in fwd.values()):", "        if all(v is None for v in fwd.values()):"),
 ("book not halved",             "                    - sum(fwd[s] for s in short_syms) / len(short_syms)) / 2.0 - cost", "                    - sum(fwd[s] for s in short_syms) / len(short_syms)) - cost"),
 ("short leg added",             "                    - sum(fwd[s] for s in short_syms) / len(short_syms)) / 2.0 - cost", "                    + sum(fwd[s] for s in short_syms) / len(short_syms)) / 2.0 - cost"),
 ("cost credited",               "                    - sum(fwd[s] for s in short_syms) / len(short_syms)) / 2.0 - cost", "                    - sum(fwd[s] for s in short_syms) / len(short_syms)) / 2.0 + cost"),
 ("full turnover always billed", "        real = _book(longs, shorts, full_cost * turn)", "        real = _book(longs, shorts, full_cost)"),
 ("turnover ignores shorts",     "        turn = (len(set(longs) - prev_long)\n                + len(set(shorts) - prev_short)) / (2.0 * k)", "        turn = (len(set(longs) - prev_long)) / (2.0 * k)"),
 ("holdings never remembered",   "        prev_long, prev_short = set(longs), set(shorts)", "        pass"),
 ("cost per leg doubled",        "    full_cost = 4.0 * k * cost_bps / 10_000.0 / (2.0 * k)   # at 100% turnover", "    full_cost = 4.0 * k * cost_bps / 10_000.0 / k   # at 100% turnover"),
 ("placebo pays its own churn",  "                fake = _book(syms[:k], syms[-k:], full_cost * turn)", "                fake = _book(syms[:k], syms[-k:], full_cost)"),
 ("placebo is free",             "                fake = _book(syms[:k], syms[-k:], full_cost * turn)", "                fake = _book(syms[:k], syms[-k:], 0.0)"),
 ("placebo never reshuffled",    "                rng.shuffle(syms)\n", "                pass\n"),
 ("zero draws allowed",          "    draws = max(1, int(placebo_draws)) if placebo_seed is not None else 0", "    draws = int(placebo_draws) if placebo_seed is not None else 0"),
 ("seed ignored",                "    rng = random.Random(placebo_seed if placebo_seed is not None else 0)", "    rng = random.Random(0)"),
 ("reported placebo is the last", "    fake_rets = draw_rets[0] if draw_rets else []", "    fake_rets = draw_rets[-1] if draw_rets else []"),
 ("turnover mean misreported",   "        mean_turnover=(sum(turnovers) / len(turnovers)) if turnovers else 0.0,", "        mean_turnover=max(turnovers) if turnovers else 0.0,"),

 # 4. the null and the book's verdict
 ("ties favour the finding",     "        beat = sum(1 for x in self.placebo_totals if x >= real)", "        beat = sum(1 for x in self.placebo_totals if x > real)"),
 ("no +1 correction",            "        return (1.0 + beat) / (1.0 + len(self.placebo_totals))", "        return beat / len(self.placebo_totals)"),
 ("edge not paired",             "        pairs = [r - f for r, f in zip(self.period_returns, self.placebo_returns)]", "        pairs = list(self.period_returns)"),
 ("too few rebalances judged",   "        if self.n_rebalances < 12:\n            return (f\"NOT ENOUGH DATA", "        if self.n_rebalances < 2:\n            return (f\"NOT ENOUGH DATA"),
 ("losing book not rejected",    "        if real <= 0:\n            return (f\"NO EDGE", "        if real < 0:\n            return (f\"NO EDGE"),
 ("one-shuffle rule loosened",   "            if fake >= real * 0.5:", "            if fake >= real:"),
 ("chance threshold loosened",   "        if p > 0.10:", "        if p > 0.50:"),

 # 5. the pre-registered decision
 ("panel sign not required",     "        panel_pass = spread > 0 and abs(t) >= PREREG_T_THRESH", "        panel_pass = abs(t) >= PREREG_T_THRESH"),
 ("panel t exclusive",           "        panel_pass = spread > 0 and abs(t) >= PREREG_T_THRESH", "        panel_pass = spread > 0 and abs(t) > PREREG_T_THRESH"),
 ("prereg rebalance floor",      "    if book.n_rebalances < 12:\n        book_pass", "    if book.n_rebalances < 1:\n        book_pass"),
 ("prereg loser passes",         "    elif real <= 0:\n        book_pass = False", "    elif real < 0:\n        book_pass = False"),
 ("ratio inclusive",             "        beats_ratio = fake < real / PREREG_PLACEBO_RATIO", "        beats_ratio = fake <= real / PREREG_PLACEBO_RATIO"),
 ("p not required",              "        book_pass = beats_ratio and (p is not None and p <= PREREG_MAX_P)", "        book_pass = beats_ratio"),
 ("p exclusive",                 "        book_pass = beats_ratio and (p is not None and p <= PREREG_MAX_P)", "        book_pass = beats_ratio and (p is not None and p < PREREG_MAX_P)"),
 ("one half enough",             "    passed = panel_pass and book_pass", "    passed = panel_pass or book_pass"),
]
