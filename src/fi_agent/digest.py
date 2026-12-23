"""The end-of-day digest: one email that replaces the day's per-run emails.

Every watch cycle already writes `reports/<run_id>/state.json`. The digest reads the
day's runs back, judges each name on its closing picture, and sorts the watchlist into
three groups:

* real moves   - closed past the name's own threshold, moved well beyond what the
                 benchmark explains, set a 52-week extreme, or traded heavy volume
* faded        - flagged at some point during the day but not a real move at the close
* quiet        - everything else, one line

Opening-gap flags and a residual that is small relative to the name's own threshold do
not count on their own: they are what made the per-run emails repeat themselves.

Nothing here calls the language model or the network. Figures come from stored runs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from fi_agent.config import Settings, Watchlist, move_threshold
from fi_agent.data.market import MARKET_TZ
from fi_agent.publish import load_state
from fi_agent.report.render import _environment
from fi_agent.schemas import Article, Finding, Mover

log = logging.getLogger(__name__)

RUN_ID_FORMAT = "%Y-%m-%d_%H%M%S"


def run_time(run_id: str) -> datetime | None:
    """When a run happened, from its id. None for directories that are not runs."""
    try:
        return datetime.strptime(run_id, RUN_ID_FORMAT).replace(tzinfo=UTC)
    except ValueError:
        return None


def trading_day(when: datetime) -> date:
    return when.astimezone(MARKET_TZ).date()


def runs_for_day(reports_dir: Path, day: date) -> list[dict[str, Any]]:
    """Stored runs whose run time falls on `day` in New York time, oldest first."""
    runs = []
    for state_path in sorted(reports_dir.glob("*/state.json")):
        when = run_time(state_path.parent.name)
        if when is None or trading_day(when) != day:
            continue
        try:
            state = load_state(state_path)
        except (OSError, ValueError, KeyError) as exc:
            log.warning("skipping unreadable run %s: %s", state_path.parent.name, exc)
            continue
        state["at"] = when
        runs.append(state)
    runs.sort(key=lambda s: s["at"])
    return runs


@dataclass
class DigestItem:
    symbol: str
    name: str
    price: float
    pct_change: float
    residual_pct: float | None
    threshold: float
    volume_ratio: float | None
    reasons: list[str] = field(default_factory=list)
    first_flagged: datetime | None = None
    times_newly_flagged: int = 0
    peak_pct: float | None = None
    peak_at: datetime | None = None
    headlines: list[Article] = field(default_factory=list)
    analysis_headline: str = ""

    @property
    def up(self) -> bool:
        return self.pct_change >= 0


@dataclass
class Digest:
    day: date
    benchmark: str
    benchmark_pct: float
    as_of: datetime
    runs: int
    newly_flagged_events: int
    real: list[DigestItem]
    faded: list[DigestItem]
    quiet: list[DigestItem]
    llm_calls: int
    urgent_alerts: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def is_quiet(self) -> bool:
        return not self.real


def close_reasons(
    mover: Mover,
    threshold: float,
    settings: Settings,
    benchmark: str,
) -> list[str]:
    """Why a name counts as a real move on its closing picture. Empty means it does not."""
    quote = mover.quote
    reasons: list[str] = []
    if abs(quote.pct_change) >= threshold:
        reasons.append(f"closed {quote.pct_change:+.2f}%, past your {threshold:.1f}% threshold")
    needed = max(settings.screening.idio_threshold_pct, settings.digest.residual_share * threshold)
    if mover.residual_pct is not None and abs(mover.residual_pct) >= needed:
        reasons.append(f"{mover.residual_pct:+.2f} points beyond what {benchmark} explains")
    ratio = quote.volume_ratio
    if ratio is not None and ratio >= settings.screening.volume_multiple:
        reasons.append(f"volume {ratio:.1f}x its 30-day average")
    if settings.screening.flag_52w_extremes:
        if quote.at_52w_high:
            reasons.append("at a 52-week high")
        elif quote.at_52w_low:
            reasons.append("at a 52-week low")
    return reasons


def _headlines(finding: Finding | None, limit: int) -> list[Article]:
    """Cited articles first, then the newest of the rest, without repeats."""
    if finding is None or limit <= 0:
        return []
    chosen: list[Article] = [article for _, article in finding.cited_articles]
    rest = sorted(
        finding.articles,
        key=lambda a: a.published_at or datetime.min.replace(tzinfo=UTC),
        reverse=True,
    )
    seen: set[str] = set()
    out: list[Article] = []
    for article in [*chosen, *rest]:
        key = article.title.strip().lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(article)
        if len(out) >= limit:
            break
    return out


def build_digest(
    runs: list[dict[str, Any]],
    watchlist: Watchlist,
    settings: Settings,
    urgent_alerts: list[str] | None = None,
) -> Digest:
    """Judge the day from its stored runs. `runs` must be non-empty, oldest first."""
    if not runs:
        raise ValueError("no runs to build a digest from")

    last = runs[-1]
    context = last["context"]
    benchmark = context.benchmark

    # Per-symbol history across the day's runs.
    first_flagged: dict[str, datetime] = {}
    newly: dict[str, int] = {}
    peak: dict[str, tuple[float, datetime]] = {}
    latest_flagged_finding: dict[str, Finding] = {}
    newly_flagged_events = 0
    previous: set[str] = set()
    for state in runs:
        flagged = {f.mover.symbol for f in state["findings"]}
        if flagged - previous:
            newly_flagged_events += 1
        for symbol in flagged - previous:
            newly[symbol] = newly.get(symbol, 0) + 1
        previous = flagged
        for finding in state["findings"]:
            symbol = finding.mover.symbol
            first_flagged.setdefault(symbol, state["at"])
            latest_flagged_finding[symbol] = finding
            pct = finding.mover.quote.pct_change
            if symbol not in peak or abs(pct) > abs(peak[symbol][0]):
                peak[symbol] = (pct, state["at"])

    closing: dict[str, Mover] = {f.mover.symbol: f.mover for f in last["findings"]}
    closing.update({m.symbol: m for m in last["quiet"]})

    real: list[DigestItem] = []
    faded: list[DigestItem] = []
    quiet: list[DigestItem] = []
    limit = settings.digest.headlines_per_name

    for ticker in watchlist.tickers:
        mover = closing.get(ticker.symbol)
        if mover is None:
            continue
        threshold = move_threshold(ticker, settings.screening)
        finding = latest_flagged_finding.get(ticker.symbol)
        item = DigestItem(
            symbol=ticker.symbol,
            name=ticker.display_name(),
            price=mover.quote.price,
            pct_change=mover.quote.pct_change,
            residual_pct=mover.residual_pct,
            threshold=threshold,
            volume_ratio=mover.quote.volume_ratio,
            reasons=close_reasons(mover, threshold, settings, benchmark),
            first_flagged=first_flagged.get(ticker.symbol),
            times_newly_flagged=newly.get(ticker.symbol, 0),
            peak_pct=peak[ticker.symbol][0] if ticker.symbol in peak else None,
            peak_at=peak[ticker.symbol][1] if ticker.symbol in peak else None,
            analysis_headline=(finding.analysis.headline if finding and finding.analysis else ""),
        )
        if item.reasons:
            item.headlines = _headlines(finding, limit)
            real.append(item)
        elif ticker.symbol in first_flagged:
            item.headlines = _headlines(finding, 1)
            faded.append(item)
        else:
            quiet.append(item)

    def by_size(item: DigestItem) -> float:
        return abs(item.residual_pct if item.residual_pct is not None else item.pct_change)

    real.sort(key=by_size, reverse=True)
    faded.sort(key=lambda i: abs(i.peak_pct or 0.0), reverse=True)
    quiet.sort(key=lambda i: abs(i.pct_change), reverse=True)

    return Digest(
        day=trading_day(last["at"]),
        benchmark=benchmark,
        benchmark_pct=context.benchmark_pct,
        as_of=last["at"],
        runs=len(runs),
        newly_flagged_events=newly_flagged_events,
        real=real,
        faded=faded,
        quiet=quiet,
        llm_calls=sum(s["diagnostics"].llm_calls for s in runs),
        urgent_alerts=list(urgent_alerts or []),
        errors=list(last.get("errors") or []),
    )


# -- presentation ------------------------------------------------------------------


def local_time(when: datetime | None) -> str:
    if when is None:
        return ""
    return when.astimezone(MARKET_TZ).strftime("%-I:%M %p")


def headline_summary(digest: Digest) -> str:
    """The one paragraph to read if nothing else is read. Built from figures only."""
    if digest.is_quiet:
        text = "A quiet day: nothing finished past your thresholds."
    else:
        parts = []
        for item in digest.real[:3]:
            part = f"{item.symbol} {item.pct_change:+.1f}%"
            if item.residual_pct is not None:
                part += f" ({item.residual_pct:+.1f} vs {digest.benchmark})"
            parts.append(part)
        count = len(digest.real)
        noun = "name" if count == 1 else "names"
        text = f"{count} {noun} moved for real: {', '.join(parts)}"
        if count > 3:
            text += f", and {count - 3} more"
        text += "."
    if digest.faded:
        faded = ", ".join(i.symbol for i in digest.faded[:4])
        text += f" Flagged during the day but faded by the close: {faded}."
    return text


def subject_line(digest: Digest) -> str:
    day = digest.day.strftime("%a %b %-d")
    if digest.is_quiet:
        return f"[fi-agent] Watchlist digest {day} · quiet day"
    movers = ", ".join(f"{i.symbol} {i.pct_change:+.1f}%" for i in digest.real[:3])
    if len(digest.real) > 3:
        movers += f", +{len(digest.real) - 3} more"
    return f"[fi-agent] Watchlist digest {day} · {movers}"


def render_html(digest: Digest) -> str:
    template = _environment().get_template("digest.html.j2")
    return template.render(
        d=digest,
        summary=headline_summary(digest),
        local_time=local_time,
        day_label=digest.day.strftime("%A, %B %-d"),
    )


def render_text(digest: Digest) -> str:
    lines = [
        f"Watchlist digest, {digest.day.strftime('%A %B %-d')}",
        f"{digest.benchmark} {digest.benchmark_pct:+.2f}% · figures as of "
        f"{local_time(digest.as_of)} ET",
        "",
        headline_summary(digest),
        "",
    ]
    if digest.real:
        lines.append("Real moves at the close:")
        for item in digest.real:
            lines.append(
                f"  {item.symbol} ({item.name}) {item.pct_change:+.2f}% at {item.price:.2f}"
            )
            lines.append(f"    {'; '.join(item.reasons)}")
            for article in item.headlines:
                lines.append(f"    - {article.title} ({article.source})")
                lines.append(f"      {article.url}")
        lines.append("")
    if digest.faded:
        lines.append("Flagged during the day, faded by the close:")
        for item in digest.faded:
            peak = f"peaked {item.peak_pct:+.2f}% at {local_time(item.peak_at)}, "
            lines.append(f"  {item.symbol} {peak}closed {item.pct_change:+.2f}%")
        lines.append("")
    if digest.quiet:
        quiet = ", ".join(f"{i.symbol} {i.pct_change:+.2f}%" for i in digest.quiet)
        lines.append(f"Rest of the watchlist: {quiet}")
    return "\n".join(lines)
