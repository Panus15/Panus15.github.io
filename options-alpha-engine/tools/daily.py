"""The daily job — one command, so the clock that expires actually runs.

    python3 -m tools.daily run                  # do today's work
    python3 -m tools.daily status               # how far along the clocks are
    python3 -m tools.daily install              # print the scheduler line for this OS

The largest risk to this project is not a modelling error. It is that nobody runs
the daily job. `engine/crowding_backtest.py` is finished, tested and
mutation-verified, and it needs roughly eighteen months of dated fund books that
can only be captured one day at a time — a fund publishes today's option book and
overwrites it, so a day missed is gone at any price. A study that cannot start
until someone remembers a command every morning does not start.

So this collapses the routine to one invocation, keeps going when a step fails,
and reports the clocks in the only units that matter: how many days are banked and
what date the study becomes possible. Progress you can see is progress that keeps
happening.

With ``--dashboard`` it also renders the page at the end, from whatever the steps
above actually produced. That is not decoration: the clocks this job advances were
visible only as text from a command nobody had to run twice, and a clock nobody
looks at is one nobody winds. It renders on a partial capture too — a page reading
"0 settled" is the honest state and more use than no page.

WHAT IT DELIBERATELY DOES NOT DO. It does not trade, place orders, or size
anything. It captures data, records forecasts, and draws a picture of both.
Everything downstream of that is a decision a human makes after reading a report.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: crowding_backtest needs >= 30 paired dates at a 21-trading-day spacing.
PAIRS_NEEDED = 30
DTE_SPACING = 21
TRADING_DAYS_NEEDED = PAIRS_NEEDED * DTE_SPACING       # ~630 trading days


def _today() -> str:
    return datetime.date.today().isoformat()


def _step(name: str, fn) -> dict:
    """Run one step, catching everything: a failing step must not stop the rest."""
    try:
        detail = fn()
        return {"step": name, "ok": True, "detail": detail or ""}
    except SystemExit as e:                      # argparse/main() returning non-zero
        # `sys.exit("message")` sets code to a STRING, and int() on it raised
        # ValueError straight out of this handler — so the one construct this
        # function exists to contain was the one that escaped it, taking the
        # remaining steps with it. A non-integer code is a message and a failure.
        code = getattr(e, "code", 1)
        try:
            ok = int(code or 0) == 0
            detail = f"exit {code}"
        except (TypeError, ValueError):
            ok, detail = False, f"exit: {code}"
        return {"step": name, "ok": ok, "detail": detail}
    except Exception as e:                       # noqa: BLE001
        return {"step": name, "ok": False, "detail": f"{type(e).__name__}: {e}"}


def run(cfg: dict) -> list:
    """Today's capture. Returns one status dict per step."""
    out = []

    if cfg.get("holdings"):
        def _holdings():
            from tools.archive_holdings import fetch_all
            src = (json.load(open(cfg["sources"])) if cfg.get("sources") else None)
            rows = fetch_all(cfg["holdings"], sources=src)
            got = sum(r["status"] in ("archived", "already have it") for r in rows)
            bad = [f"{r['fund']}: {r['status']}" for r in rows
                   if r["status"] not in ("archived", "already have it")]
            return (f"{got}/{len(rows)} books"
                    + (f"  |  {'; '.join(bad)}" if bad else ""))
        out.append(_step("fund holdings", _holdings))

    if cfg.get("ledger"):
        def _ledger():
            argv = ["record", "--ledger", cfg["ledger"], "--source", cfg["source"],
                    "--dte", str(cfg["dte"])]
            if cfg["source"] == "deribit":
                argv += ["--currency", cfg.get("currency", "BTC")]
            else:
                argv += ["--symbol", cfg.get("symbol", "SPX")]
            if cfg.get("events"):
                argv += ["--events-json", cfg["events"]]
            from tools.paper_trade import main as pt
            rc = pt(argv)
            if rc:
                raise RuntimeError(f"paper_trade record returned {rc}")
            return f"recorded into {os.path.basename(cfg['ledger'])}"
        out.append(_step("paper ledger", _ledger))

    if cfg.get("prices"):
        def _prices():
            from tools.fetch_prices import main as fp
            rc = fp(["--out", cfg["prices"], "--pause", "0.3"])
            if rc:
                raise RuntimeError(f"fetch_prices returned {rc}")
            return f"refreshed {os.path.basename(cfg['prices'])}"
        out.append(_step("price basket", _prices))

    # The dashboard is rendered LAST, from whatever the steps above actually
    # produced. This module's whole argument is that progress you can see is
    # progress that keeps happening — and the clocks it advances were, until now,
    # visible only as text from a command nobody had to run twice. It renders on a
    # partial capture too: a page that says "0 settled" is the honest state and is
    # more use than no page.
    if cfg.get("dashboard"):
        out.append(_step("dashboard", lambda: render_dashboard(cfg)))

    return out


def render_dashboard(cfg: dict) -> str:
    """Draw the page from whatever is on disk. PURE of the network by design.

    A module-level function rather than a closure inside ``run`` because it has to
    be testable ALONE. The first version was a closure, so every test of it had to
    call ``run``, which also fetches prices and records a live ledger entry — and
    those two steps fail in a sandbox with no outbound access. Three tests
    therefore passed by depending on the network being BROKEN, and in CI, where it
    works, the fetch overwrote the fixture CSV they had just written and the
    recorder appended live vendor entries to their ledger. Tests must not need the
    network, and must not quietly use it either.
    """
    from tools import rotation_dashboard as rd
    csv_path = cfg.get("prices") or ""
    if csv_path and os.path.exists(csv_path):
        px, bench, dates = rd.load_csv(csv_path)
        src = os.path.basename(csv_path)
    else:
        px, bench, dates = rd.demo_world()
        src = "GENERATED FIXTURE (no price basket yet)"
    payload = rd.build_payload(
        px, bench, dates, window=63, mom_lag=5, tail=12, horizon=21,
        options=rd.options_panel(cfg.get("chain_json", ""),
                                 cfg.get("price_json", ""),
                                 symbol=cfg.get("symbol", ""),
                                 dte=cfg.get("dte", 30),
                                 equity=cfg.get("equity", 100_000.0),
                                 ledger=cfg.get("ledger", "")),
        ledger=rd.ledger_panel(cfg.get("ledger", ""),
                               dte_hint=cfg.get("dte", 30)))
    with open(cfg["dashboard"], "w", encoding="utf-8") as fh:
        fh.write(rd.render(payload))
    f = payload["ledger"]
    return (f"{os.path.basename(cfg['dashboard'])} from {src}  |  forward: "
            + (f"{f['recorded']} recorded, {f['settled']} settled"
               if f.get("available") else "0 recorded"))


def status(cfg: dict) -> str:
    """Where the two clocks stand, in days and in dates."""
    lines = []

    if cfg.get("holdings"):
        from tools.archive_holdings import coverage
        cov = coverage(cfg["holdings"])
        if not cov:
            lines.append(
                "  fund holdings   NOT STARTED\n"
                "                  crowding_backtest cannot run at all until this\n"
                "                  does, and the days in between are unrecoverable.")
        else:
            best = max(cov.values(), key=lambda c: c["days"])
            have = best["days"]
            left = max(0, TRADING_DAYS_NEEDED - have)
            eta = (datetime.date.today()
                   + datetime.timedelta(days=int(left * 7 / 5))).isoformat()
            pct = min(100, int(100 * have / TRADING_DAYS_NEEDED))
            bar = "#" * (pct // 5) + "." * (20 - pct // 5)
            lines.append(f"  fund holdings   [{bar}] {pct}%   {have}/"
                         f"{TRADING_DAYS_NEEDED} trading days")
            lines.append(f"                  first {best['first']}  "
                         f"latest {best['last']}  missing {best['missing']}")
            lines.append(f"                  the crowding study becomes possible "
                         f"around {eta}"
                         if left else
                         "                  ENOUGH DATA — run the crowding study now")

    if cfg.get("ledger") and os.path.exists(cfg["ledger"]):
        n = settled = corrupt = 0
        matures = []                    # (date, asof) of every still-open entry
        with open(cfg["ledger"]) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    corrupt += 1        # a line that will not parse is not an entry
                    continue
                n += 1
                settled += entry.get("status") == "settled"
                if entry.get("status") == "open":
                    try:
                        d0 = datetime.date.fromisoformat(str(entry.get("asof"))[:10])
                        matures.append(d0 + datetime.timedelta(
                            days=int(entry.get("dte", cfg["dte"]))))
                    except (TypeError, ValueError):
                        pass
        need = 30
        lines.append(f"  paper ledger    {n} entries, {settled} settled "
                     f"(need {need} settled for a verdict)"
                     + (f"  !! {corrupt} unreadable line(s)" if corrupt else ""))
        if settled < need:
            # Each entry is graded on the close of its own expiry DAY, the day after
            # that day has ended. Saying "N records after the first entry" was the
            # run-counted clock's wording, and it was wrong whenever a run was missed.
            if matures:
                first = min(matures)
                lines.append(f"                  next to be graded: the entry expiring "
                             f"{first.isoformat()} (scored the day after)")
            lines.append(f"                  each entry is scored after its option "
                         f"expires — that wait is the honest cost of an "
                         f"out-of-sample test; {need - settled} more scored "
                         f"entries are needed")
    elif cfg.get("ledger"):
        lines.append("  paper ledger    NOT STARTED — forward-test time only "
                     "accrues once it does")

    if cfg.get("prices"):
        p = cfg["prices"]
        if os.path.exists(p):
            with open(p) as fh:
                rows = sum(1 for _ in fh) - 1
            lines.append(f"  price basket    {rows} rows in "
                         f"{os.path.basename(p)}  (rotation study is ready to run)")
        else:
            lines.append("  price basket    not fetched yet — "
                         "`python3 -m tools.fetch_prices --out sectors.csv`")

    if cfg.get("dashboard"):
        d = cfg["dashboard"]
        lines.append(f"  dashboard       {d}"
                     + ("" if os.path.exists(d) else "  (not rendered yet — "
                        "`daily run` writes it)"))
    return "\n".join(lines) or "  nothing configured; see --help"


#: cfg key -> CLI flag, and when it must be emitted. Derived from ONE table so a
#: new flag cannot be added to the job and forgotten here. The old code listed
#: five flags by hand and appended two more, which silently dropped --symbol:
#: a job configured for SPY scheduled itself with no --symbol and fell back to
#: SPX at record time, forever, without a word.
_EMIT = {
    "holdings": lambda c: bool(c.get("holdings")),
    "ledger": lambda c: bool(c.get("ledger")),
    "prices": lambda c: bool(c.get("prices")),
    "events": lambda c: bool(c.get("events")),
    "sources": lambda c: bool(c.get("sources")),
    "source": lambda c: True,
    "dte": lambda c: True,
    "currency": lambda c: c.get("source") == "deribit",
    "symbol": lambda c: c.get("source") == "tradier",
    "dashboard": lambda c: bool(c.get("dashboard")),
    "chain_json": lambda c: bool(c.get("chain_json")),
    "price_json": lambda c: bool(c.get("price_json")),
    "equity": lambda c: bool(c.get("dashboard")),
}


#: Flags whose parser default is NOT empty, so an explicit '' has to be written
#: out to survive the trip into the scheduled job. Every other flag defaults to
#: '' already, where dropping an empty value changes nothing.
_EMPTY_MEANS_SKIP = {"holdings"}


def _q(v) -> str:
    """Quote a value for a shell/batch line. Paths on Windows contain spaces."""
    v = str(v)
    return v if v and not any(ch in v for ch in ' \t"&|<>^()') else '"' + v + '"'


def job_command(cfg: dict, *, python: str | None = None) -> str:
    """The full `daily run` command line, with every configured flag present."""
    py = python or sys.executable or "python3"
    parts = [_q(py), "-m", "tools.daily", "run"]
    for key, want in _EMIT.items():
        val = cfg.get(key)
        if key in _EMPTY_MEANS_SKIP and val == "":
            # '' is an instruction here, not an absence: it means SKIP this
            # step. Dropping it lets the parser's non-empty default come back,
            # so the scheduled job ran a step the operator had switched off.
            parts.append(f"--{key.replace('_', '-')}=")
            continue
        if want(cfg) and val not in (None, ""):
            parts += [f"--{key.replace('_', '-')}", _q(val)]
    return " ".join(parts)


def wrapper_path() -> str:
    sysname = platform.system()
    return os.path.join(ROOT, "daily-job.bat" if sysname == "Windows"
                        else "daily-job.sh")


def write_wrapper(cfg: dict, *, python: str | None = None,
                  path: str | None = None) -> str:
    """Write a one-line runnable script and return its path.

    The scheduler gets a PATH, never a compound command. schtasks takes its
    payload in /tr as one double-quoted string with no way to escape an inner
    quote, so the previous template — `/tr "cmd /c cd <root> && <python> -m ..."`
    — could not survive a space anywhere in the interpreter path or the repo
    path. C:\\Program Files\\Python313\\python.exe split at the space and the task
    failed every single day while schtasks still reported it registered, which
    is the worst available outcome: a clock the operator believes is running.
    """
    path = path or wrapper_path()
    cmd = job_command(cfg, python=python)
    log = _q(os.path.join(ROOT, "daily.log"))
    if path.endswith(".bat"):
        body = ("@echo off\r\n"
                "REM generated by `python -m tools.daily install` — safe to regenerate\r\n"
                f"cd /d {_q(ROOT)}\r\n"
                f"{cmd} >> {log} 2>&1\r\n")
        with open(path, "w", newline="") as fh:
            fh.write(body)
    else:
        body = ("#!/bin/sh\n"
                "# generated by `python3 -m tools.daily install` — safe to regenerate\n"
                f"cd {_q(ROOT)} || exit 1\n"
                f"exec {cmd} >> {log} 2>&1\n")
        with open(path, "w") as fh:
            fh.write(body)
        os.chmod(path, 0o755)
    return path


TASK_NAME = "options-alpha-daily"


def scheduler_command(path: str, *, hour: int = 18) -> str:
    """The one line that registers the wrapper with this machine's scheduler."""
    if platform.system() == "Windows":
        # always quoted, not only when it contains a space: schtasks accepts a
        # quoted path unconditionally, and the day someone clones into
        # "C:\Users\First Last\..." is not the day to discover this
        return (f'schtasks /create /f /tn "{TASK_NAME}" /sc daily '
                f'/st {hour:02d}:00 /tr "{path}"')
    return (f"(crontab -l 2>/dev/null | grep -v {_q(path)}; "
            f"echo '0 {hour} * * 1-5 {path}') | crontab -")


def install_line(cfg: dict, *, hour: int = 18) -> str:
    """What to run, and what it will do — written but NOT executed by default."""
    path = wrapper_path()
    sysname = platform.system()
    where = ("an Administrator PowerShell" if sysname == "Windows"
             else "a terminal")
    return (f"wrote {path}\n"
            f"  it runs: {job_command(cfg)}\n"
            f"  logging to: {os.path.join(ROOT, 'daily.log')}\n\n"
            f"To schedule it, run this in {where}:\n\n"
            f"  {scheduler_command(path, hour=hour)}\n\n"
            f"Or let this do it for you:  "
            f"python -m tools.daily install --apply\n")


def _cfg(a) -> dict:
    return {"holdings": a.holdings, "ledger": a.ledger, "prices": a.prices,
            "events": a.events, "sources": a.sources, "source": a.source,
            "dte": a.dte, "currency": a.currency, "symbol": a.symbol,
            "chain_json": a.chain_json,
            "price_json": a.price_json, "equity": a.equity,
            # `dashboard` was parsed and never copied in, so `--dashboard` was
            # accepted and then silently ignored -- on a manual run AND in the
            # scheduled job. Found on the first real Windows install: the run
            # printed no dashboard step, and the written job had no --dashboard.
            "dashboard": a.dashboard}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["run", "status", "install"])
    ap.add_argument("--holdings", default="holdings",
                    help="archive dir for fund books ('' to skip)")
    ap.add_argument("--ledger", default="", help="paper-trade ledger ('' to skip)")
    ap.add_argument("--prices", default="", help="price basket CSV ('' to skip)")
    ap.add_argument("--events", default="")
    ap.add_argument("--sources", default="", help="JSON of {FUND: url}")
    ap.add_argument("--source", default="deribit",
                    choices=["deribit", "tradier", "replay"])
    ap.add_argument("--dte", type=int, default=30)
    ap.add_argument("--currency", default="BTC")
    ap.add_argument("--symbol", default="SPX")
    ap.add_argument("--dashboard", default="",
                    help="render the dashboard here after the capture ('' to skip) "
                         "— the clocks this job advances are only visible on it")
    ap.add_argument("--chain-json", dest="chain_json", default="",
                    help="option chain for the dashboard's options panel")
    ap.add_argument("--price-json", dest="price_json", default="",
                    help="price history for that chain's underlying")
    ap.add_argument("--equity", type=float, default=100_000.0,
                    help="account equity the dashboard's order ticket sizes against")
    ap.add_argument("--hour", type=int, default=18)
    ap.add_argument("--apply", action="store_true",
                    help="install: actually register the scheduled task")
    a = ap.parse_args(argv)
    cfg = _cfg(a)

    if a.cmd == "install":
        path = write_wrapper(cfg)
        print(install_line(cfg, hour=a.hour))
        if not a.apply:
            # Printing by default is deliberate. Registering a scheduled task is
            # a side effect on the machine, and on Windows it needs elevation
            # the operator may not have granted this shell. Writing the wrapper
            # is not a side effect worth asking about; scheduling it is.
            print("Then check it took effect with:  python -m tools.daily status")
            return 0
        cmd = scheduler_command(path, hour=a.hour)
        print(f"--apply: running\n  {cmd}\n")
        rc = subprocess.call(cmd, shell=True)
        if rc != 0:
            print(f"\n  the scheduler refused (exit {rc}). On Windows this is "
                  f"almost always\n  a shell without Administrator rights — "
                  f"reopen it as Administrator\n  and run the line above.")
            return 1
        verify = (f'schtasks /query /tn "{TASK_NAME}"'
                  if platform.system() == "Windows" else "crontab -l")
        print(f"  registered. Verify with:  {verify}")
        return 0

    if a.cmd == "status":
        print(f"Clocks as of {_today()}\n")
        print(status(cfg))
        return 0

    print(f"daily run {_today()}")
    rows = run(cfg)
    if not rows:
        print("  nothing configured — pass --holdings and/or --ledger")
        return 1
    for r in rows:
        print(f"  {'ok ' if r['ok'] else '!! '}{r['step']:16}{r['detail']}")
    print()
    print(status(cfg))
    failed = [r for r in rows if not r["ok"]]
    if failed:
        print(f"\n  {len(failed)} step(s) failed. The others still ran — a broken "
              f"vendor must not cost you the whole day's capture.")
    return 1 if len(failed) == len(rows) else 0


if __name__ == "__main__":
    sys.exit(main())
