# tradingview/

## ai-agent-lens/

The **AI Agent Lens** TradingView indicator, copied unchanged from
<https://github.com/roan-maverick/tradingview-indicator-for-ai-agents> at commit
`f1aa6ce185f943f1e825f638c10b1201ef0e1e0a` under its MIT licence (`LICENSE`,
copyright 2026 roan-maverick). `ai-agent-lens.pine` is the indicator;
`SPECIFICATION.md`, `PACKET_SCHEMA.md` and `AGENT_PROMPT.md` are its own docs;
`UPSTREAM_README.md` is its README. `tests/test_lens.py` pins the file's SHA-256,
so an edit here is caught rather than silently diverging from the port.

`engine/lens.py` ports its score and setup rules to Python and
`tools/lens.py` runs them on Deribit 4h candles or a CSV. What the port
changes on purpose, and why, is in the module docstring: the fill is the next
candle's open, costs are charged, the exit is target 1, and the higher-timeframe
factor is neutral on a 4h chart exactly as the indicator's default makes it.

Thai setup guide: `SETUP_TH.md`.
