# Quickstart — test the engine on real options data

## 0. The one-command path (sector rotation, real prices)

**Windows:** open the `options-alpha-engine` folder and **double-click `START.bat`**.

**macOS / Linux:**

```bash
python3 -m tools.quickstart
```

It updates the checkout, downloads prices, renders the chart, opens it, and
writes the verdict lines to `RESULT.txt`. It runs every step **from its own
folder**, so it does not matter where your shell is — and if the data step
produces nothing it stops there and names the reason, instead of letting the
next step die on a missing file.

No network, or the vendor is blocking? `--demo` renders a generated world and
downloads nothing:

```bash
python3 -m tools.quickstart --demo
```

**Put the OPTIONS decision on the page too.** Without a chain the dashboard can only
show the context signals — and the one study this repo has run on real data answered
NO for the sector quadrant, so a page with only that half is a page leading with its
weakest number. It says so plainly rather than looking complete. Dump a chain once,
then pass it:

```bash
python3 -m tools.run_live tradier --symbol SPX --dte 30 --dump spx.json
python3 -m tools.quickstart --chain-json spx.json --price-json spx_px.json \
        --symbol SPX --equity 250000 --ledger spx.jsonl
```

The page then leads with the vol side, P vs Q, the VRP, the fused size multiplier,
and **the order itself** — every leg, the limit, the dollar worst case — or a named
refusal.

`--ledger` adds the second panel, and it is the one that can answer *"does the edge
persist?"* — recorded / settled / open, **P against Q over time** (the gap between
the lines is the variance premium), the calibration and profit scoreboards, and the
verdict. It also supplies the ticket's evidence label from the settled count on
disk: read, never typed. With no ledger it prints **0 recorded, 0 settled** and the
command that starts the clock, because an invisible clock is one nobody winds.

## 0b. Everything else, no network, no installs

```bash
cd options-alpha-engine
python3 demo.py                     # full loop on synthetic data
python3 -m tools.check_offline      # prove no test needs a network
for t in tests/test_*.py; do python3 "$t"; done   # 863 tests, 52 files
```

## 1. Test on REAL options (run where outbound network is open)

> ⚠️ A hosted web session's sandbox usually blocks market-data hosts. Run these
> on **your own machine**, or in an environment whose **network policy allows the
> vendor host** (e.g. `www.deribit.com`). Nothing here needs a paid account.

### Deribit — keyless, European crypto options (the zero-friction path)

BTC/ETH options are **European + cash-settled**, so the BKM / VIX / Breeden-
Litzenberger extraction is valid with no de-Americanizing — the cleanest first
real-data test.

```bash
python3 -m tools.run_live deribit --currency BTC --dte 30 --dump btc.json
```

You get: model-free (VIX-style) Q vol + BKM skew/kurtosis, a per-expiry P-vs-Q
variance-risk-premium scan, and a delta-hedged walk-forward backtest on BTC-
PERPETUAL history. **Cross-check** the printed model-free vol against Deribit's
**DVOL** index for the same time — agreement within a vol point or two validates
the whole Q path on real options.

### Tradier — free-key, SPX/XSP European equity options

```bash
export TRADIER_TOKEN=...            # free sandbox token: developer.tradier.com
python3 -m tools.run_live tradier --symbol SPX --dte 30
```

SPX/XSP are European cash-settled index options (clean BKM, USD quotes). Tradier
Sandbox also does **paper orders** (`engine.tradier.TradierAdapter.place_paper_order`).

### Replay offline — freeze once, iterate forever

`--dump` writes the chain to the JSON schema the offline adapter reads, so you can
re-run the exact snapshot with no network (great for CI / reproducible research):

```bash
python3 -m tools.run_live replay --chain-json btc.json --price-json prices.json
```

## 1b. Build a REAL track record — the forward-test paper ledger

`run_live` is a one-shot spot check. To actually answer *"is the edge real?"* you
need to accumulate dated forecasts and grade them once their horizon elapses. That
is `tools/paper_trade.py` — record → settle → proper-score — with a one-command CLI:

```bash
# --- run ONCE PER TRADING DAY: freeze today's forecast + the market Q ---
python3 -m tools.paper_trade record --source deribit --currency BTC \
        --dte 30 --ledger btc.jsonl

# --- any day: grade everything matured and print the scoreboard ---
python3 -m tools.paper_trade report --ledger btc.jsonl
```

A companion append-only price journal (`btc.jsonl.prices.json`) is seeded from
history on the first `record` and grows one close per day, so every entry keeps a
**stable index** and `no look-ahead` holds even as the vendor's window slides. The
first graded score therefore appears only after `dte` more daily records — that lag
is the honest cost of a real out-of-sample test.

You get two verdicts, kept honest and separate: **CALIBRATION** (did our physical
`P` density beat the market-implied `Q` one out-of-sample, by NLL and left-tail?)
and **PROFIT** (did the signal-fired, delta-hedged, cost-inclusive trades make
money?). The same thing runs fully offline on a replayed snapshot —
`--source replay --chain-json c.json --price-json p.json` — or in Python via
`PaperLedger` / `paper_trade_series(...)` (that is what `demo.py` section 6 prints).

## 1c. If your broker only lets you BUY options

Many retail apps sell US options long-only: buy a call, buy a put, sell to close.
The variance edge this engine measures belongs to the seller, so it cannot be
traded there -- but the same forecast answers the buyer's most expensive
question: **am I paying for more movement than this stock has been making?**
Copy three numbers off the app's option screen -- the implied vol, the days left,
and, optionally, the strike and premium -- and run:

```bash
python -m tools.option_check IREN --iv 121.42 --days 24 --spot 16.39 \
        --strike 16 --price 2.41 --kind call
```

It fetches the stock's daily closes (keyless), forecasts vol over the option's
life with the same `term_vol` the rest of the engine uses, and prints the IV
against that forecast, the market's one-sd move against the stock's, the
break-even and the move needed to reach it, and what the premium would be at the
forecast vol. The OVERPRICED / FAIR / CHEAP word is a reading aid, NOT a measured
threshold, and it cannot see earnings: check the date yourself before you buy.

## 1d. Updating the code on Windows (keeps every record)

Double-click `UPDATE.bat` in the `options-alpha-engine` folder. It downloads
this branch, copies only the code folders (`engine models tools tests mutation
docs tradingview`) and the top-level `*.md *.py *.txt START.bat UPDATE.bat`, and never
deletes anything — `btc.jsonl`, `daily.log`, `daily-job.bat`, `dashboard.html`,
`prices\` and `holdings\` are left exactly as they were, so the scheduled job
keeps appending to the same ledger. It then checks the new code imports and
prints the ledger's status. `tests/test_update_bat.py` pins all of that.

If the scheduled job was installed before a fix to its wrapper, rewrite the
wrapper (no Administrator needed; the existing task already points at it):

    python -m tools.daily install --ledger btc.jsonl --holdings= --dashboard dashboard.html

## 1e. Chart signals: AI Agent Lens on BTC / ETH / SOL 4h (or your FX file)

`tradingview/ai-agent-lens/ai-agent-lens.pine` is the open-source TradingView
indicator (MIT, by roan-maverick) that scores LONG and SHORT 0-100 on every
closed candle and draws an entry, an ATR stop and 1.5R/3R targets. Paste it into
TradingView's Pine Editor to see it on a chart. `engine/lens.py` is a
line-for-line Python port of its score and setup rules, so the same signals can
be produced from Deribit's keyless candles and TESTED:

    python -m tools.lens now --account 1000 --risk-pct 1   # LONG / SHORT / HOLD / WAIT
    python -m tools.lens backtest                         # 2 years, costs, vs random entries
    python -m tools.lens forward                          # only setups after 2026-12-12
    python -m tools.lens now --csv EURUSD_H4.csv --name EURUSD --cost-bps 1.5

Every `now` card ends with what the rule has done on that symbol's own history,
after costs, and how often random entries in the same direction did as well. A
history PASS is a hypothesis: on 12 seeded random walks, one passed. Only the
`forward` report, on candles that closed after the rule was frozen, can show an
edge -- and it needs 30 trades. Step-by-step Thai setup:
`tradingview/SETUP_TH.md`.

## 1f. Trend following, the evidence-backed version (pre-registered)

After AI Agent Lens lost over two years, `docs/TREND_RESEARCH.md` collects what
the research supports -- daily-to-monthly trend, no profit cap, volatility
sizing -- with references, and fixes three rules BEFORE seeing their results:

    python -m tools.trend test       # the pre-registered test, fixed order, a few minutes
    python -m tools.trend now --capital 10000   # today's weight per coin (0 = cash)
    python -m tools.trend forward    # only days after 2026-12-12

`test` prints buy & hold and a volatility-targeted hold beside each rule, a
placebo p-value from time-shifted signals, and PASS / FAIL / EXPLORATORY per
the fixed-sequence rule. Nothing passing is a valid, useful result.

It prints each download and calculation step as it runs, finished with the
seconds it took (about 1-3 minutes in all). A line left unfinished for minutes
names the step that is stuck; Ctrl+C there and the traceback says where. If
Deribit does not answer at all, it stops within seconds and says so. On
Windows, clicking inside the console window pauses the program until Esc is
pressed (the window title then starts with "Select").

## 2. What to look at (and not fool yourself)

- **`coverage_ok`** must be `True` — sparse/illiquid wings bias the Q variance LOW,
  exactly in stressed regimes. Prefer liquid index / BTC-ETH chains.
- **American options (US single-name / ETF: QQQ, SPY, ...)** must be de-Americanized
  before Q extraction — pass `--american` to `run_live` (binomial American IV ->
  European-equivalent prices; raw American prices bias the recovered variance HIGH).
  European instruments (SPX/XSP index, BTC/ETH) need no flag.
- A single snapshot is a **spot check**, not evidence of edge. The milestone is an
  honest **out-of-sample, cost-inclusive equity curve over many dates including a
  crash** (`--gate` adds the MDN-vs-HAR promotion check; run the backtest over long
  history). Gross single-name VRP is only ~1–4 vol points — costs eat most of it.

## 3. Data-source tiers (see `models/MODEL_SPEC.md` for the full map)

| Tier | Sources | Note |
|---|---|---|
| 0 · start today | Deribit (keyless), OptionsDX free SPX CSV | European, zero/near-zero auth |
| 1 · free-key | Tradier Sandbox, Deribit testnet, marketdata.app | adds paper execution |
| 2 · American (US equity/ETF) | Polygon/Finnhub free | defensible Q via `--american` de-Am |
| 3 · paid, defensible | ORATS, CBOE DataShop, OptionMetrics/WRDS | survivorship-safe |
