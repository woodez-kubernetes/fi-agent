"""The end-of-day digest: judging the day from stored runs, and rendering it.

Offline: runs are built in memory or written with the real publisher to a temp dir.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from fi_agent import digest as digest_mod
from fi_agent.config import TickerConfig, Watchlist
from fi_agent.publish import publish
from fi_agent.report.render import Diagnostics
from fi_agent.schemas import Article, ExecutiveSummary, Finding, MarketContext, Mover

from .conftest import make_quote

DAY = date(2026, 12, 21)


def at(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, 21, hour, minute, tzinfo=UTC)


@pytest.fixture
def digest_watchlist() -> Watchlist:
    return Watchlist(
        tickers=[
            TickerConfig(symbol="VST", name="Vistra", move_threshold_pct=8.0),
            TickerConfig(symbol="BE", name="Bloom Energy", move_threshold_pct=15.0),
            TickerConfig(symbol="MSFT", name="Microsoft", move_threshold_pct=1.7),
            TickerConfig(symbol="TSLA", name="Tesla", move_threshold_pct=5.0),
            TickerConfig(symbol="AMZN", name="Amazon", move_threshold_pct=5.0),
        ]
    )


def mover(symbol: str, pct: float, residual: float | None, **quote) -> Mover:
    prev = 100.0
    return Mover(
        symbol=symbol,
        name=symbol,
        quote=make_quote(symbol, prev * (1 + pct / 100), prev, **quote),
        residual_pct=residual,
    )


def diagnostics(calls: int = 0) -> Diagnostics:
    return Diagnostics(
        model="none (data only)",
        base_url="http://test",
        llm_calls=calls,
        llm_seconds=0.0,
        duration_s=1.0,
        degraded=[],
    )


def run(when: datetime, flagged: list[Mover], quiet: list[Mover], articles=None) -> dict:
    return {
        "at": when,
        "context": MarketContext(benchmark="SPY", benchmark_pct=0.54),
        "findings": [
            Finding(mover=m, articles=(articles or {}).get(m.symbol, [])) for m in flagged
        ],
        "quiet": quiet,
        "diagnostics": diagnostics(),
        "errors": [],
    }


def vst_news() -> dict[str, list[Article]]:
    return {
        "VST": [
            Article(
                url="https://example.com/vst-old",
                title="Older Vistra story",
                source="Wire",
                published_at=at(14),
            ),
            Article(
                url="https://example.com/vst",
                title="Amazon signs nuclear deal with Vistra",
                source="TradingView",
                published_at=at(19, 26),
            ),
        ]
    }


@pytest.fixture
def day_runs() -> list[dict]:
    """A Dec 21-like day: VST holds a big residual, MSFT spikes then fades,
    BE and TSLA flag on small residuals and opening gaps, AMZN stays quiet."""
    return [
        run(
            at(14, 55),
            [mover("VST", 5.35, 4.9), mover("MSFT", 2.48, 2.1), mover("BE", -2.09, -3.0)],
            [mover("TSLA", 0.3, 0.2), mover("AMZN", 1.0, 0.4)],
            vst_news(),
        ),
        run(
            at(15, 59),
            [mover("VST", 6.12, 5.08), mover("MSFT", 2.89, 2.27), mover("BE", -2.36, -5.04)],
            [mover("TSLA", 0.58, -0.67), mover("AMZN", 1.4, 0.7)],
            vst_news(),
        ),
        run(
            at(17, 57),
            [mover("VST", 6.93, 5.9), mover("BE", -2.35, -4.0), mover("TSLA", 0.6, -0.5)],
            [mover("MSFT", 1.2, 0.6), mover("AMZN", 1.6, 0.9)],
            vst_news(),
        ),
        run(
            at(20, 49),
            [mover("VST", 6.12, 5.29), mover("BE", -1.55, -3.69), mover("TSLA", -0.28, -1.27)],
            [mover("MSFT", 1.1, 0.5), mover("AMZN", 1.99, 1.41)],
            vst_news(),
        ),
    ]


def test_real_move_needs_more_than_a_small_residual(day_runs, digest_watchlist, settings):
    built = digest_mod.build_digest(day_runs, digest_watchlist, settings)
    assert [i.symbol for i in built.real] == ["VST"]
    # BE's -3.69 residual is under half of its 15% threshold, so it is not real at the close.
    assert "BE" in {i.symbol for i in built.faded}


def test_faded_names_keep_their_peak(day_runs, digest_watchlist, settings):
    built = digest_mod.build_digest(day_runs, digest_watchlist, settings)
    msft = next(i for i in built.faded if i.symbol == "MSFT")
    assert msft.peak_pct == pytest.approx(2.89, abs=0.01)
    assert msft.peak_at == at(15, 59)
    assert msft.pct_change == pytest.approx(1.1, abs=0.01)


def test_never_flagged_names_are_quiet(day_runs, digest_watchlist, settings):
    built = digest_mod.build_digest(day_runs, digest_watchlist, settings)
    assert [i.symbol for i in built.quiet] == ["AMZN"]


def test_counts_what_used_to_be_emails(day_runs, digest_watchlist, settings):
    built = digest_mod.build_digest(day_runs, digest_watchlist, settings)
    # Run 1 flags three new names, run 3 adds TSLA, runs 2 and 4 add nothing.
    assert built.newly_flagged_events == 2
    assert built.runs == 4
    vst = built.real[0]
    assert vst.first_flagged == at(14, 55)
    assert vst.times_newly_flagged == 1


def test_closing_past_own_threshold_is_real(digest_watchlist, settings):
    runs = [run(at(20), [mover("MSFT", 2.0, 0.5)], [])]
    built = digest_mod.build_digest(runs, digest_watchlist, settings)
    assert built.real[0].symbol == "MSFT"
    assert "past your 1.7% threshold" in built.real[0].reasons[0]


def test_opening_gap_alone_is_not_real(digest_watchlist, settings):
    gapped = mover("TSLA", 0.1, 0.1, open=103.0)
    runs = [run(at(20), [gapped], [])]
    built = digest_mod.build_digest(runs, digest_watchlist, settings)
    assert built.real == []
    assert [i.symbol for i in built.faded] == ["TSLA"]


def test_headlines_newest_first_and_capped(day_runs, digest_watchlist, settings):
    settings.digest.headlines_per_name = 1
    built = digest_mod.build_digest(day_runs, digest_watchlist, settings)
    titles = [a.title for a in built.real[0].headlines]
    assert titles == ["Amazon signs nuclear deal with Vistra"]


def test_empty_day_is_refused(digest_watchlist, settings):
    with pytest.raises(ValueError):
        digest_mod.build_digest([], digest_watchlist, settings)


def test_summary_and_subject_name_the_real_moves(day_runs, digest_watchlist, settings):
    built = digest_mod.build_digest(day_runs, digest_watchlist, settings)
    assert digest_mod.subject_line(built) == "[fi-agent] Watchlist digest Mon Dec 21 · VST +6.1%"
    summary = digest_mod.headline_summary(built)
    assert summary.startswith("1 name moved for real: VST +6.1% (+5.3 vs SPY).")
    assert "faded by the close" in summary


def test_quiet_day_says_so(digest_watchlist, settings):
    runs = [run(at(20), [], [mover("AMZN", 0.4, 0.1)])]
    built = digest_mod.build_digest(runs, digest_watchlist, settings)
    assert built.is_quiet
    assert digest_mod.subject_line(built).endswith("· quiet day")
    assert digest_mod.headline_summary(built).startswith("A quiet day")


def test_html_is_email_safe_and_escaped(day_runs, digest_watchlist, settings):
    day_runs[-1]["findings"][0].articles.append(
        Article(url="https://example.com/x", title="<script>x</script>", source="Feed",
                published_at=at(20, 40))
    )
    built = digest_mod.build_digest(day_runs, digest_watchlist, settings)
    html = digest_mod.render_html(built)
    assert "<style" not in html
    assert "<svg" not in html
    assert "var(--" not in html
    assert "<script>" not in html
    assert "Monday, December 21" in html
    assert "VST" in html and "Faded" not in html  # section title is sentence case
    assert "Flagged during the day, faded by the close" in html
    assert "SPY" in html  # reasons keep the benchmark's capitals


def test_text_fallback_lists_every_group(day_runs, digest_watchlist, settings):
    text = digest_mod.render_text(digest_mod.build_digest(day_runs, digest_watchlist, settings))
    assert "Real moves at the close:" in text
    assert "MSFT peaked +2.89%" in text
    assert "Rest of the watchlist: AMZN +1.99%" in text


def test_runs_for_day_reads_stored_runs_in_new_york_time(tmp_path):
    reports = tmp_path / "reports"
    context = MarketContext(benchmark="SPY", benchmark_pct=0.1)
    summary = ExecutiveSummary(summary="")
    # 21:30 UTC on Dec 21 is 4:30 PM in New York (same day); 03:00 UTC Dec 22 is
    # 10 PM Dec 21 in New York.
    for run_id in ("2026-12-21_213000", "2026-12-22_030000", "2026-12-22_150000"):
        publish(reports, run_id, [], [mover("AMZN", 0.4, 0.1)], context, summary, [],
                diagnostics())
    (reports / "not-a-run").mkdir()
    runs = digest_mod.runs_for_day(reports, DAY)
    assert [r["run_id"] for r in runs] == ["2026-12-21_213000", "2026-12-22_030000"]


def test_digest_command_writes_the_file_without_sending(tmp_path, settings, monkeypatch):
    from typer.testing import CliRunner

    from fi_agent import cli
    from fi_agent.publish import run_id_for

    watchlist = Watchlist(tickers=[TickerConfig(symbol="AMZN", name="Amazon")])
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "load_watchlist", lambda: watchlist)
    publish(settings.reports_path, run_id_for(), [], [mover("AMZN", 0.4, 0.1)],
            MarketContext(), ExecutiveSummary(summary=""), [], diagnostics())

    result = CliRunner().invoke(cli.app, ["digest", "--no-refresh", "--no-send"])
    assert result.exit_code == 0, result.output
    written = list(settings.reports_path.glob("digest-*.html"))
    assert len(written) == 1
    assert "A quiet day" in written[0].read_text()


def test_digest_command_sends_nothing_on_a_closed_day(tmp_path, settings, monkeypatch):
    from typer.testing import CliRunner

    from fi_agent import cli

    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "load_watchlist", lambda: Watchlist())
    result = CliRunner().invoke(cli.app, ["digest", "--date", "2026-12-25"])
    assert result.exit_code == 0
    assert "market closed" in result.output
