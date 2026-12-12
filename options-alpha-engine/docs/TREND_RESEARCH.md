# Chart signals that might work: the evidence, and a pre-registered test

Written 2026-12-12, before any real-data result for the rules below existed.
The session that wrote this could not reach the price feed, so the rules were
chosen from the literature, not fitted to the data they are tested on.

## 1. Why AI Agent Lens lost (measured 2026-12-12, 4h, 10bp round turn)

| | trades | total | win rate |
|---|---|---|---|
| BTC | 242 | -29.9R | 38% |
| ETH | 228 | -0.8R | 42% |
| SOL | 235 | -0.1R | 42% |

* **The arithmetic.** With a 1.5R target and a 1R stop, break-even before costs
  needs a win rate of 1/(1+1.5) = 40%. The rule won 38-42%. The cost is about
  0.03R a trade (10bp of price against a stop 1.5 ATR away, about 3% on BTC),
  so BTC lost about 23R before costs: on BTC the signal itself picked the wrong
  side slightly more often than not.
* **The target caps the winners.** Trend-following returns look like a
  lookback straddle: many small losses paid for by a few large trends (Fung &
  Hsieh 2001). A fixed 1.5R exit keeps every full loss and cuts off the trends.
* **The horizon is short.** The documented trend effect lives at days to
  months (below). At 4h the same move is mostly noise, and a stop 1.5 ATR away
  gets hit by it. Stop-losses only add value when returns trend (Kaminski & Lo
  2014).
* **The five factors are one factor.** EMA stack, MACD, RSI and DMI are all
  transforms of the same past prices; four of them agreeing is closer to one
  vote than to four.
* **The clip's 6 for 6** were shorts in a falling market (Nov 2026), where a
  random short also wins. That is why every test here compares against random
  or time-shifted entries.

## 2. What the research supports

| finding | source | quality |
|---|---|---|
| Time-series momentum: the past 1-12 months' return predicts the next, in all 58 futures markets studied | Moskowitz, Ooi & Pedersen (2012), *JFE* 104(2) | top journal |
| Trend following profitable over 110+ years, 67 markets, and in 8 of the 10 worst 60/40 drawdowns | Hurst, Ooi & Pedersen (2017), *JPM* | journal, practitioner authors |
| Strong time-series momentum in crypto at daily and weekly frequency | Liu & Tsyvinski (2021), *RFS* 34(6) | top journal |
| Price / moving-average ratios forecast daily bitcoin returns in and out of sample | Detzel, Liu, Strauss, Zhou & Zhu (2021), *Financial Management* 50(1) | journal |
| Many of ~15,000 technical rules stay significant on BTC/ETH/LTC/XRP after data-snooping corrections; break-even costs above typical crypto costs | Hudson & Urquhart (2021), *Annals of OR* 297 | journal |
| A trend factor built from many technical signals prices the cross-section of 3,000+ coins | Fieberg, Liedtke, Poddig, Walker & Zaremba (2025), *JFQA* | top journal; an arXiv critique finds it sample-dependent |
| Trend-following returns resemble lookback straddles: profits come from a few big moves | Fung & Hsieh (2001), *RFS* 14(2) | top journal |
| Stop-losses add value only when returns have momentum; under a random walk they reduce expected return | Kaminski & Lo (2014), *J. Financial Markets* 18 | journal |
| Scaling momentum by its recent volatility raised its Sharpe ratio and largely removed crashes | Barroso & Santa-Clara (2015), *JFE* 116(1) | top journal; later work finds it is not universal |
| Volatility targeting raises Sharpe ratios for risk assets, cuts extreme returns everywhere | Harvey et al. (2018), *JPM* 45(1) | journal |
| Ensemble of Donchian trend models + volatility sizing on crypto beat BTC buy-and-hold 2015-2025 | Zarattini, Pagani & Barbon (2025), SFI RP 25-80 | working paper |
| Optimised MA windows on BTC are fragile; a window picked on one year did not work the next | Rozario, Holt, West & Ng (2020), arXiv 2009.12155 | preprint |
| Testing many rules and keeping the best inflates results; the reality check removes most | Sullivan, Timmermann & White (1999), *JF* 54(5) | top journal |
| The best of many backtests has an inflated Sharpe; deflate it by the number of trials | Bailey & Lopez de Prado (2014), *JPM* 40(5) | journal |

On the AI layer specifically:

| finding | source | quality |
|---|---|---|
| LLMs have memorised economic and market data up to their cutoff; "forecasts" of that period cannot separate skill from recall | Lopez-Lira, Tang & Zhu (2025), arXiv 2504.14765 | preprint |
| LLM trading strategies' reported gains shrink on longer periods and wider universes; too timid in bull markets, too aggressive in bear | Li, Kim, Cucuringu & Ma (2025), FINSABER, arXiv 2505.07078 (KDD 2026) | preprint / conference |
| Six frontier models traded $10k each of real crypto perps for 17 days; more than half lost money, the worst ended at $3,733 | Alpha Arena Season 1 (nof1, Oct-Nov 2025), news reports | live, but one short run |
| Most crypto-app users lost money on their bitcoin, Aug 2015 - Dec 2022 | BIS Bulletin 69 (2023) | central-bank research |

So: replaying old charts to a model tests its memory, the long-run evidence
for LLM traders is weak, and the evidence for trend following is strongest at
daily-to-monthly horizons, with no profit cap and with volatility sizing.

## 3. The pre-registered rules

Frozen on **2026-12-12**. `engine/trend.py` `FROZEN` and `engine/lens.py`
`FROZEN` hold the same values; a test checks both, and `forward` refuses to
run on a changed rule. Any change after this date is a new rule with a new
date, and its forward test starts from zero.

**H2 / H3 -- daily trend, volatility-sized** (`engine/trend.py`)

* lookbacks (days): 10, 20, 40, 80. Each votes +1 if today's close is above the
  close that many days ago; below votes 0 (H2, long/flat) or -1 (H3,
  long/short). The signal is the mean vote.
* weight = signal x min(1.0, 0.25 / realised vol), realised vol = sample
  stdev of the last 30 daily log returns x sqrt(365); |weight| <= 1.0 (no
  leverage).
* trade only when the target weight moves by 0.1 or more (or goes to zero).
* cost: 10bp per unit of weight traded, each way. Funding is not modelled.
* days_per_year: 365.

**H1 -- AI Agent Lens 4h with a trailing exit** (`engine/lens.py`)

* the Lens setups exactly as before (threshold 70, 1.5-ATR stop);
* no target: the stop trails the best price since entry at 2R (3 ATR) and
  only tightens; up to 180 candles (30 days); 10bp round turn; two years.

## 4. The test and the decision rule

* Baselines for H2/H3: buy and hold, and buy and hold at the same volatility
  target. A rule that does not beat the vol-targeted hold has shown sizing, not
  timing.
* Placebo for H2/H3: the trend signal rotated in time by a random 60+ days,
  volatility scaling kept aligned, 1,000 draws. p = (shifted runs with a Sharpe
  at least as high + 1) / 1,001.
* Placebo for H1: the same number of trades, same directions, same stop and
  trailing exit, on random candles; p = (random runs with a total R at least
  as high + 1) / 1,001.
* A hypothesis passes if p < 0.05, it is profitable (H1: total R > 0 over 30+
  trades) and, for H2/H3, its Sharpe beats the vol-targeted hold over at least
  730 days.
* **Fixed sequence** (FDA, *Multiple Endpoints in Clinical Trials*, 2022): the
  hypotheses are tested in this order, each at 5%, and testing stops at the
  first failure. Later lines are printed as EXPLORATORY and cannot be claimed.
  This keeps the overall false-pass rate at 5%.

<!-- SEQUENCE -->
1. H2 trend_lf BTC
2. H2 trend_lf ETH
3. H2 trend_lf SOL
4. H3 trend_ls BTC
5. H3 trend_ls ETH
6. H3 trend_ls SOL
7. H1 lens_trail BTC
8. H1 lens_trail ETH
9. H1 lens_trail SOL
<!-- SEQUENCE -->

**Power, measured, not assumed.** On simulated prices with real trend regimes
(drift +/-0.3%/day switching every ~120 days, 3,000 days), the H2 test passed
11 of 26 runs at 5% -- about 4 in 10. On pure noise it passed 1 of 46 (about
2%, inside the 5% it is allowed). So the test rarely invents an edge, but it
misses a real one more often than it finds it: a FAIL on real data means "not
shown", not "proved absent".

## 5. After the test

* A PASS is a hypothesis that survived one history test. It still has to hold
  in `python -m tools.trend forward` -- days after 2026-12-12 -- and a daily
  trend rule needs about a year of those before its Sharpe means anything.
* A FAIL on everything is a result: these chart rules, on these coins, have not
  shown an edge, and the money stays out.
* The AI-agent layer from the video can only be judged forward: log each
  decision before the candle it is about, grade it after. Its historical
  replays are contaminated by memorisation (section 2).

## 6. Result of the first complete run (2026-12-12, user's PC, real Deribit data)

Recorded as printed so that it cannot later be replaced by a better-looking
re-run. Cost 10bp per unit traded, 1000 time-shifted placebo runs.

| # | hypothesis | p | result |
|---|---|---|---|
| 1 | H2 trend long/flat BTC | 0.001 | PASS |
| 2 | H2 trend long/flat ETH | 0.008 | PASS |
| 3 | H2 trend long/flat SOL | 0.027 | PASS |
| 4 | H3 trend long/short BTC | 0.001 | PASS |
| 5 | H3 trend long/short ETH | 0.011 | PASS |
| 6 | H3 trend long/short SOL | 0.067 | FAIL (timing not shown) |
| 7-9 | H1 Lens 4h + trailing | 0.39 / 0.42 / 0.38 | EXPLORATORY: not better than random entries (+5.0R, +22.6R, +7.2R) |

From the same run, as visible on the screenshot (BTC's table scrolled off):

| | Sharpe | CAGR | max DD | exposure |
|---|---|---|---|---|
| ETH buy & hold | 0.68 | +25.6% | 80.1% | 1.00 |
| ETH vol-target hold | 0.60 | +14.1% | 46.1% | 0.41 |
| ETH trend long/flat | 0.99 | +17.4% | 23.6% | 0.21 |
| SOL buy & hold | 0.56 | +10.2% | 80.9% | 1.00 |
| SOL vol-target hold | 0.45 | +9.3% | 43.9% | 0.34 |
| SOL trend long/flat | 0.79 | +12.9% | 23.7% | 0.16 |

What it means:

* The timing has information on this history. It agrees with the literature
  the rule was taken from. That history overlaps the samples of some of
  those papers, so it is not fully out of sample.
* The gain is in risk, not in return. Long/flat made less per year than
  buy & hold on ETH, with about a quarter of the drawdown, at about 20%
  average exposure.
* Not modelled: perpetual funding, ETF fees and tracking, taxes, and the
  delay between the 00:00 UTC close and a US-hours ETF order.
* Next is `forward`, on days after 2026-12-12 only. Parameters stay frozen;
  any change starts a new pre-registration with a new date.

## References

* Bailey, D. & Lopez de Prado, M. (2014). The deflated Sharpe ratio. *Journal of Portfolio Management* 40(5), 94-107. https://papers.ssrn.com/abstract=2460551
* Barroso, P. & Santa-Clara, P. (2015). Momentum has its moments. *Journal of Financial Economics* 116(1), 111-120. https://ideas.repec.org/a/eee/jfinec/v116y2015i1p111-120.html
* BIS (2023). Crypto shocks and retail losses. *BIS Bulletin* 69. https://www.bis.org/publ/bisbull69.htm
* Detzel, A., Liu, H., Strauss, J., Zhou, G. & Zhu, Y. (2021). Learning and predictability via technical analysis. *Financial Management* 50(1), 107-137. https://ideas.repec.org/a/bla/finmgt/v50y2021i1p107-137.html
* FDA (2022). Multiple Endpoints in Clinical Trials, guidance for industry. https://www.fda.gov/regulatory-information/search-fda-guidance-documents/multiple-endpoints-clinical-trials
* Fieberg, C., Liedtke, G., Poddig, T., Walker, T. & Zaremba, A. (2025). A trend factor for the cross section of cryptocurrency returns. *Journal of Financial and Quantitative Analysis*. https://www.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/trend-factor-for-the-cross-section-of-cryptocurrency-returns/4C1509ACBA33D5DCAF0AC24379148178
* Fung, W. & Hsieh, D. (2001). The risk in hedge fund strategies: theory and evidence from trend followers. *Review of Financial Studies* 14(2), 313-341. https://people.duke.edu/~dah7/TheRiskinHedgeFundStrategies.pdf
* Harvey, C., Hoyle, E., Korgaonkar, R., Rattray, S., Sargaison, M. & Van Hemert, O. (2018). The impact of volatility targeting. *Journal of Portfolio Management* 45(1), 14-33. https://people.duke.edu/~charvey/Research/Published_Papers/P135_The_impact_of.pdf
* Hudson, R. & Urquhart, A. (2021). Technical trading and cryptocurrencies. *Annals of Operations Research* 297, 191-220. https://link.springer.com/article/10.1007/s10479-019-03357-1
* Hurst, B., Ooi, Y. H. & Pedersen, L. H. (2017). A century of evidence on trend-following investing. *Journal of Portfolio Management*. https://www.aqr.com/insights/research/journal-article/a-century-of-evidence-on-trend-following-investing
* Kaminski, K. & Lo, A. (2014). When do stop-loss rules stop losses? *Journal of Financial Markets* 18, 234-254. https://dspace.mit.edu/handle/1721.1/114876
* Li, W. W., Kim, H., Cucuringu, M. & Ma, T. (2025). Can LLM-based financial investing strategies outperform the market in long run? arXiv 2505.07078. https://arxiv.org/abs/2505.07078v5
* Liu, Y. & Tsyvinski, A. (2021). Risks and returns of cryptocurrency. *Review of Financial Studies* 34(6), 2689-2727. https://www.nber.org/papers/w24877
* Lopez-Lira, A., Tang, Y. & Zhu, M. (2025). The memorization problem: can we trust LLMs' economic forecasts? arXiv 2504.14765. https://arxiv.org/abs/2504.14765v2
* Moskowitz, T., Ooi, Y. H. & Pedersen, L. H. (2012). Time series momentum. *Journal of Financial Economics* 104(2), 228-250. https://papers.ssrn.com/abstract=2089463
* nof1 Alpha Arena Season 1 results, as reported: https://www.gncrypto.news/news/qwen-wins-alpha-arena-season-1-with-22-percent-returns/ and https://forklog.com/en/four-out-of-six-ai-models-suffer-losses-in-trading-tournament/
* Rozario, Holt, West & Ng (2020). A decade of evidence of trend following investing in cryptocurrencies. arXiv 2009.12155. https://arxiv.org/abs/2009.12155v1
* Sullivan, R., Timmermann, A. & White, H. (1999). Data-snooping, technical trading rule performance, and the bootstrap. *Journal of Finance* 54(5), 1647-1691. https://econpapers.repec.org/RePEc:bla:jfinan:v:54:y:1999:i:5:p:1647-1691
* Zarattini, C., Pagani, A. & Barbon, A. (2025). Catching crypto trends: a tactical approach for Bitcoin and altcoins. Swiss Finance Institute RP 25-80. https://ideas.repec.org/p/chf/rpseri/rp2580.html
