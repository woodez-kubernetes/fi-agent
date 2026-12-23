"""Command line interface."""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from fi_agent import digest as digest_mod
from fi_agent import notify
from fi_agent import notion as notion_mod
from fi_agent import publish as publish_mod
from fi_agent.agents.graph import Deps, run_pipeline
from fi_agent.config import (
    TickerConfig,
    load_settings,
    load_watchlist,
    move_threshold,
    save_watchlist,
)
from fi_agent.data.market import market_is_open
from fi_agent.data.store import Store
from fi_agent.llm import LLMClient
from fi_agent.report.render import Diagnostics
from fi_agent.schemas import MarketContext

app = typer.Typer(
    add_completion=False,
    help="Multi-agent stock watchlist monitor running on a local Qwen LLM.",
    no_args_is_help=True,
)
watchlist_app = typer.Typer(help="Inspect and edit the watchlist.", no_args_is_help=True)
app.add_typer(watchlist_app, name="watchlist")

console = Console()


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True, show_path=False)],
    )
    # These libraries are extremely chatty at DEBUG and drown out our own logs.
    for noisy in ("httpx", "httpcore", "urllib3", "yfinance", "peewee", "trafilatura"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


@app.command()
def run(
    tickers: Annotated[
        str | None,
        typer.Option("--tickers", "-t", help="Comma-separated subset to run, e.g. NVDA,AMD"),
    ] = None,
    no_llm: Annotated[
        bool, typer.Option("--no-llm", help="Data and screening only; skip all agents")
    ] = False,
    open_browser: Annotated[
        bool, typer.Option("--open", help="Open the report when it is written")
    ] = False,
    email: Annotated[
        bool | None,
        typer.Option(
            "--email/--no-email",
            help="Override config: enable or suppress the email for this run",
        ),
    ] = None,
    force_email: Annotated[
        bool,
        typer.Option(
            "--force-email",
            help="Email whatever this run flags, ignoring the newly-flagged rule",
        ),
    ] = False,
    notion: Annotated[
        bool | None,
        typer.Option(
            "--notion/--no-notion",
            help="Override config: enable or suppress publishing to Notion for this run",
        ),
    ] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Fetch, screen, investigate and publish a watchlist report."""
    _configure_logging(verbose)
    settings = load_settings()
    watchlist = load_watchlist()

    if notion is not None:
        settings.notion.enabled = notion
    if email is not None:
        settings.email.enabled = email
    # Asking to force an email plainly means wanting one, so it implies --email.
    if force_email and email is None:
        settings.email.enabled = True

    if tickers:
        wanted = {t.strip().upper() for t in tickers.split(",") if t.strip()}
        watchlist.tickers = [t for t in watchlist.tickers if t.symbol.upper() in wanted]
        missing = wanted - {t.symbol.upper() for t in watchlist.tickers}
        if missing:
            # Run them anyway - a one-off look at a ticker should not require editing config.
            watchlist.tickers.extend(TickerConfig(symbol=s, name=s) for s in sorted(missing))

    if not watchlist.tickers:
        console.print("[red]Watchlist is empty.[/] Add tickers to config/watchlist.yaml.")
        raise typer.Exit(1)

    client: LLMClient | None = None
    run_id = publish_mod.run_id_for()
    reports_dir = settings.reports_path
    directory = publish_mod.run_directory(reports_dir, run_id)

    if not no_llm:
        client = LLMClient(settings.llm, trace_path=directory / "llm_trace.jsonl")
        ok, message = client.check()
        if not ok:
            console.print(f"[yellow]LLM unavailable:[/] {message}")
            console.print("[yellow]Continuing without narrative analysis.[/]")
            client = None

    started = time.monotonic()
    generated_at = datetime.now(UTC)

    with Store(settings.database_path) as store:
        store.start_run(run_id)
        deps = Deps(
            settings=settings,
            watchlist=watchlist,
            client=client,
            store=store,
            run_id=run_id,
        )
        with console.status("[bold]Collecting market data and investigating movers..."):
            state = asyncio.run(run_pipeline(deps))

        findings = state.get("findings", [])
        quiet = state.get("quiet", [])
        context = state.get("context") or MarketContext()
        errors = state.get("errors", [])

        diagnostics = Diagnostics(
            model=settings.llm.model if client else "none (data only)",
            base_url=settings.llm.base_url,
            llm_calls=client.calls if client else 0,
            llm_seconds=round(client.total_seconds, 1) if client else 0.0,
            duration_s=round(time.monotonic() - started, 1),
            degraded=[f.mover.symbol for f in findings if f.degraded],
        )

        # Which names were flagged last time must be read before this run is recorded.
        previously = store.previously_flagged(run_id)
        flagged_symbols = [f.mover.symbol for f in findings]

        report_state = {
            "run_id": run_id,
            "findings": findings,
            "quiet": quiet,
            "context": context,
            "summary": state["summary"],
            "errors": errors,
            "diagnostics": diagnostics,
            "generated_at": generated_at,
        }
        paths = publish_mod.publish(
            reports_dir=reports_dir, open_browser=open_browser, **report_state
        )
        store.save_flagged(run_id, flagged_symbols)
        store.finish_run(run_id, len(findings), "ok", str(paths["dir"]))

        today = digest_mod.trading_day(generated_at).isoformat()
        mail = notify.maybe_send_report(
            settings=settings.email,
            findings=findings,
            flagged=flagged_symbols,
            previously_flagged=previously,
            html=paths["html"].read_text(encoding="utf-8"),
            report_path=paths["html"],
            force=force_email,
            thresholds={
                t.symbol: move_threshold(t, settings.screening) for t in watchlist.tickers
            },
            already_alerted=store.alerted_on(today),
        )
        if mail.sent and settings.email.mode == "digest" and not force_email:
            store.mark_alerted(today, mail.symbols)

    page = notion_mod.maybe_publish(settings.notion, report_state, flagged_symbols)

    _print_summary(findings, quiet, context, diagnostics, paths["html"], mail, page)


def _print_summary(
    findings, quiet, context, diagnostics, html_path: Path, mail=None, page=None
) -> None:
    table = Table(title=None, box=None, pad_edge=False, header_style="dim")
    table.add_column("Ticker")
    table.add_column("Change", justify="right")
    table.add_column(f"vs {context.benchmark}", justify="right")
    table.add_column("Driver")

    for finding in sorted(
        findings, key=lambda f: abs(f.mover.quote.pct_change), reverse=True
    ):
        change = finding.mover.quote.pct_change
        residual = finding.mover.residual_pct
        table.add_row(
            finding.mover.symbol,
            f"[{'green' if change >= 0 else 'red'}]{change:+.2f}%[/]",
            f"{residual:+.2f}%" if residual is not None else "—",
            finding.analysis.driver.replace("_", " ") if finding.analysis else "no analysis",
        )

    console.print()
    if findings:
        console.print(table)
    else:
        console.print("[dim]No names cleared screening.[/]")
    console.print(
        f"\n{len(findings)} flagged, {len(quiet)} quiet · "
        f"{diagnostics.llm_calls} LLM calls in {diagnostics.llm_seconds}s · "
        f"{diagnostics.duration_s}s total"
    )
    console.print(f"[bold]Report:[/] {html_path}")
    if mail is not None:
        if mail.sent:
            console.print(f"[green]Email:[/] {mail.detail}")
        elif mail.detail not in {"email disabled", "nothing flagged"}:
            console.print(f"[dim]Email:[/] {mail.detail}")
    if page is not None:
        if page.published:
            console.print(f"[green]Notion:[/] {page.detail} {page.url or ''}")
        elif page.detail not in {"notion disabled", "nothing flagged"}:
            console.print(f"[dim]Notion:[/] {page.detail}")


def _stored_state_path(reports_dir: Path, run: str) -> Path:
    """Resolve a run id, or 'latest', to its state.json, exiting if there is none."""
    if run == "latest":
        candidates = sorted(p for p in reports_dir.glob("*/state.json"))
        if not candidates:
            console.print("[red]No stored runs found.[/]")
            raise typer.Exit(1)
        return candidates[-1]
    state_path = reports_dir / run / "state.json"
    if not state_path.exists():
        console.print(f"[red]No such run:[/] {run}")
        raise typer.Exit(1)
    return state_path


@app.command()
def replay(
    run: Annotated[str, typer.Argument(help="Run id, or 'latest'")] = "latest",
    open_browser: Annotated[bool, typer.Option("--open")] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Re-render a stored run with the current templates. Makes no LLM calls."""
    _configure_logging(verbose)
    settings = load_settings()
    state_path = _stored_state_path(settings.reports_path, run)

    paths = publish_mod.rerender(state_path, open_browser=open_browser)
    console.print(f"[bold]Re-rendered:[/] {paths['html']}")


@app.command("notion-push")
def notion_push(
    run: Annotated[str, typer.Argument(help="Run id, or 'latest'")] = "latest",
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Publish a stored run to Notion. Makes no LLM calls.

    This writes to the database: it creates, or replaces the body of, the row for that
    run's trading day. It ignores notion.enabled, since asking for it is explicit.
    """
    _configure_logging(verbose)
    settings = load_settings()
    state_path = _stored_state_path(settings.reports_path, run)

    credentials, problem = notion_mod.load_credentials()
    if credentials is None:
        console.print(f"[red]Notion is not configured:[/] {problem}. See .env.example.")
        raise typer.Exit(1)

    result = notion_mod.publish(
        settings.notion, credentials, publish_mod.load_state(state_path)
    )
    if result.published:
        console.print(f"[green]Published.[/] {result.detail} {result.url or ''}")
    else:
        console.print(f"[red]Failed.[/] {result.detail}")
        raise typer.Exit(1)


@app.command("email-test")
def email_test(
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Send one test email, to check the SMTP settings work.

    This actually delivers a message to the configured recipients.
    """
    _configure_logging(verbose)
    settings = load_settings()

    if not settings.email.is_configured:
        console.print(
            "[red]Email is not configured.[/] Set email.enabled, email.to and "
            "email.from_address in config/settings.yaml."
        )
        raise typer.Exit(1)
    if notify.load_password() is None:
        console.print(
            f"[red]{notify.PASSWORD_ENV} is not set.[/] Put it in a .env file at the "
            "project root. See deploy-run.md."
        )
        raise typer.Exit(1)

    recipients = ", ".join(settings.email.to)
    console.print(f"Sending a test message to [bold]{recipients}[/]...")

    message = notify.build_message(
        settings.email,
        "[fi-agent] test message",
        "<p>fi-agent SMTP is working. This is a test message.</p>",
        "fi-agent SMTP is working. This is a test message.",
    )
    result = notify.send(settings.email, message)

    if result.sent:
        console.print(f"[green]Sent.[/] {result.detail}")
    else:
        console.print(f"[red]Failed.[/] {result.detail}")
        raise typer.Exit(1)


@app.command()
def doctor(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    """Check that everything the agent depends on is reachable."""
    _configure_logging(verbose)
    import sys

    settings = load_settings()
    watchlist = load_watchlist()
    checks: list[tuple[str, bool, str]] = []

    version = ".".join(str(v) for v in sys.version_info[:3])
    in_venv = sys.prefix != sys.base_prefix
    checks.append(("Python 3.13", sys.version_info[:2] == (3, 13), version))
    checks.append(("Virtualenv active", in_venv, sys.prefix))

    ok, message = LLMClient(settings.llm).check()
    checks.append(("Ollama", ok, message))

    try:
        from fi_agent.data.market import fetch_quotes

        quotes, _, failed = fetch_quotes([settings.screening.benchmark])
        quote = quotes.get(settings.screening.benchmark)
        checks.append(
            (
                "Market data",
                quote is not None,
                f"{settings.screening.benchmark} {quote.price:.2f} ({quote.pct_change:+.2f}%)"
                if quote
                else f"failed: {failed}",
            )
        )
    except Exception as exc:
        checks.append(("Market data", False, str(exc)))

    try:
        import asyncio as _asyncio

        from fi_agent.data.news import gather_headlines

        first = watchlist.tickers[0] if watchlist.tickers else None
        if first:
            articles = _asyncio.run(
                gather_headlines(first.symbol, first.display_name(), settings.news)
            )
            checks.append(
                ("News feeds", bool(articles), f"{len(articles)} headlines for {first.symbol}")
            )
    except Exception as exc:
        checks.append(("News feeds", False, str(exc)))

    checks.append(
        ("Watchlist", bool(watchlist.tickers), f"{len(watchlist.tickers)} tickers")
    )

    # Reports configuration only - this never contacts the mail server and never sends.
    if not settings.email.enabled:
        checks.append(("Email", True, "disabled"))
    elif not settings.email.is_configured:
        checks.append(("Email", False, "enabled but 'to' or 'from_address' is unset"))
    elif notify.load_password() is None:
        checks.append(("Email", False, f"{notify.PASSWORD_ENV} not set (see deploy-run.md)"))
    else:
        checks.append(
            (
                "Email",
                True,
                f"to {', '.join(settings.email.to)} via {settings.email.smtp_host} "
                f"(run 'fi-agent email-test' to verify delivery)",
            )
        )

    # Read-only: fetches the database's schema and never writes to it.
    if not settings.notion.enabled:
        checks.append(("Notion", True, "disabled"))
    else:
        credentials, problem = notion_mod.load_credentials()
        if credentials is None:
            checks.append(("Notion", False, problem))
        else:
            checks.append(("Notion", *notion_mod.check(credentials)))

    checks.append(("Market session", True, "open" if market_is_open() else "closed"))

    table = Table(box=None, pad_edge=False, header_style="dim")
    table.add_column("Check")
    table.add_column("")
    table.add_column("Detail", overflow="fold")
    for name, passed, detail in checks:
        table.add_row(name, "[green]ok[/]" if passed else "[red]fail[/]", detail)
    console.print(table)

    if not all(passed for _, passed, _ in checks):
        raise typer.Exit(1)


@app.command()
def digest(
    day: Annotated[
        str | None,
        typer.Option("--date", "-d", help="Trading day YYYY-MM-DD (default: today, New York)"),
    ] = None,
    refresh: Annotated[
        bool | None,
        typer.Option(
            "--refresh/--no-refresh",
            help="Take one fresh data-only run first so figures are closing ones "
            "(default from config; never for a past --date)",
        ),
    ] = None,
    send: Annotated[
        bool, typer.Option("--send/--no-send", help="Email the digest (default: send)")
    ] = True,
    open_browser: Annotated[bool, typer.Option("--open")] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Build the end-of-day digest from today's stored runs and email it."""
    _configure_logging(verbose)
    settings = load_settings()
    watchlist = load_watchlist()
    reports_dir = settings.reports_path

    today = digest_mod.trading_day(datetime.now(UTC))
    target = date.fromisoformat(day) if day else today

    # No watch runs on the day means the market was closed (weekend or holiday). Do not
    # take a refresh run then: it would report the previous session as today's.
    if not digest_mod.runs_for_day(reports_dir, target):
        console.print(f"[dim]No runs recorded on {target}; market closed, nothing to send.[/]")
        return

    do_refresh = settings.digest.refresh if refresh is None else refresh
    if do_refresh and target == today:
        console.print("[dim]Taking a closing data-only run...[/]")
        run(
            tickers=None,
            no_llm=True,
            open_browser=False,
            email=False,
            force_email=False,
            notion=False,
            verbose=verbose,
        )

    runs = digest_mod.runs_for_day(reports_dir, target)
    with Store(settings.database_path) as store:
        urgent = sorted(store.alerted_on(target.isoformat()))
    built = digest_mod.build_digest(runs, watchlist, settings, urgent_alerts=urgent)

    html = digest_mod.render_html(built)
    out = reports_dir / f"digest-{target.isoformat()}.html"
    out.write_text(html, encoding="utf-8")
    console.print(f"[bold]Digest:[/] {out}")
    if open_browser:
        import webbrowser

        webbrowser.open(out.resolve().as_uri())

    if not send:
        return
    if not settings.email.is_configured:
        console.print("[dim]Email:[/] not configured, digest written to disk only")
        return
    message = notify.build_message(
        settings.email, digest_mod.subject_line(built), html, digest_mod.render_text(built)
    )
    result = notify.send(settings.email, message)
    colour = "green" if result.sent else "red"
    console.print(f"[{colour}]Email:[/] {result.detail}")
    if not result.sent:
        raise typer.Exit(1)


@app.command()
def watch(
    interval: Annotated[
        int, typer.Option("--interval", "-i", help="Minutes between runs")
    ] = 30,
    market_hours_only: Annotated[
        bool, typer.Option("--market-hours/--always", help="Only run while the market is open")
    ] = True,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Run repeatedly on an interval."""
    _configure_logging(verbose)
    console.print(
        f"Watching every {interval} min"
        f"{' during market hours' if market_hours_only else ''}. Ctrl-C to stop."
    )
    try:
        while True:
            if market_hours_only and not market_is_open():
                console.print("[dim]Market closed, skipping this cycle.[/]")
            else:
                try:
                    run(
                        tickers=None,
                        no_llm=False,
                        open_browser=False,
                        email=None,
                        force_email=False,
                        notion=None,
                        verbose=verbose,
                    )
                except Exception as exc:
                    console.print(f"[red]Run failed:[/] {exc}")
            time.sleep(interval * 60)
    except KeyboardInterrupt:
        console.print("\nStopped.")


@watchlist_app.command("list")
def watchlist_list() -> None:
    """Show the configured watchlist."""
    watchlist = load_watchlist()
    settings = load_settings()
    table = Table(box=None, pad_edge=False, header_style="dim")
    table.add_column("Symbol")
    table.add_column("Name")
    table.add_column("Sector ETF")
    table.add_column("Threshold", justify="right")
    for ticker in watchlist.tickers:
        table.add_row(
            ticker.symbol,
            ticker.name,
            ticker.sector_etf or "—",
            f"{ticker.move_threshold_pct or settings.screening.move_threshold_pct:.1f}%",
        )
    console.print(table)


@watchlist_app.command("add")
def watchlist_add(
    symbol: Annotated[str, typer.Argument(help="Ticker symbol")],
    name: Annotated[str, typer.Option("--name", "-n")] = "",
    sector_etf: Annotated[str | None, typer.Option("--sector-etf", "-s")] = None,
    threshold: Annotated[float | None, typer.Option("--threshold")] = None,
) -> None:
    """Add a ticker to the watchlist."""
    watchlist = load_watchlist()
    symbol = symbol.upper()
    if watchlist.get(symbol):
        console.print(f"[yellow]{symbol} is already on the watchlist.[/]")
        raise typer.Exit(1)
    watchlist.tickers.append(
        TickerConfig(
            symbol=symbol, name=name or symbol, sector_etf=sector_etf,
            move_threshold_pct=threshold,
        )
    )
    path = save_watchlist(watchlist)
    console.print(f"Added [bold]{symbol}[/] to {path}")


@watchlist_app.command("remove")
def watchlist_remove(symbol: Annotated[str, typer.Argument(help="Ticker symbol")]) -> None:
    """Remove a ticker from the watchlist."""
    watchlist = load_watchlist()
    symbol = symbol.upper()
    if not watchlist.get(symbol):
        console.print(f"[yellow]{symbol} is not on the watchlist.[/]")
        raise typer.Exit(1)
    watchlist.tickers = [t for t in watchlist.tickers if t.symbol != symbol]
    path = save_watchlist(watchlist)
    console.print(f"Removed [bold]{symbol}[/] from {path}")


if __name__ == "__main__":
    app()
