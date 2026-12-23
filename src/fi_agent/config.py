"""Configuration loading: YAML files plus optional local overrides."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


def project_root() -> Path:
    """Repo root, i.e. the directory containing config/ and reports/."""
    return Path(__file__).resolve().parents[2]


class LLMSettings(BaseModel):
    base_url: str = "http://192.168.2.167:11434"
    model: str = "qwen2.5:7b"
    num_ctx: int = 16384
    temperature: float = 0.0
    # Hidden reasoning before each answer, for models that support it (qwen3). Ollama
    # turns it on by default; off is roughly 20x faster at a small cost in judgement.
    think: bool = False
    request_timeout_s: int = 180
    max_retries: int = 2


class ScreeningSettings(BaseModel):
    move_threshold_pct: float = 3.0
    volume_multiple: float = 2.0
    gap_pct: float = 2.0
    idio_threshold_pct: float = 2.0
    flag_52w_extremes: bool = True
    benchmark: str = "SPY"
    beta_lookback_days: int = 60
    # Shape of the intraday volume curve. 0 = volume assumed spread evenly across the
    # session, 1 = most pronounced U. Higher values expect more volume near the open
    # and close, which stops morning runs flagging everything on volume.
    intraday_volume_curve: float = Field(default=0.7, ge=0.0, le=1.0)
    # Minutes after the open during which volume is too erratic to judge.
    volume_warmup_minutes: float = Field(default=15.0, ge=0.0)


class NewsSettings(BaseModel):
    lookback_hours: int = 36
    max_headlines_per_ticker: int = 15
    max_articles_per_ticker: int = 4
    fetch_concurrency: int = 8
    article_char_limit: int = 2500
    fuzzy_title_threshold: int = 88
    http_timeout_s: int = 20
    user_agent: str = (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )


class RunSettings(BaseModel):
    budget_seconds: int = 900
    max_movers: int = 8


class EmailSettings(BaseModel):
    """Delivery of the report by email.

    The SMTP password is deliberately absent. It is read at send time from the
    FI_AGENT_SMTP_PASSWORD environment variable (or a gitignored .env file), so no
    credential is ever written into a config file that could be committed.
    """

    enabled: bool = False
    to: list[str] = Field(default_factory=list)
    from_address: str = ""
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    use_tls: bool = True
    attach_report: bool = False
    timeout_s: int = 30
    # "per_run": email whenever a name newly flags (the original behaviour).
    # "digest": no per-run email; one end-of-day digest from `fi-agent digest`, plus a
    # same-day alert only when a name moves `urgent_multiple` times its own threshold.
    mode: Literal["per_run", "digest"] = "per_run"
    urgent_multiple: float = Field(default=2.0, gt=0.0)

    @property
    def is_configured(self) -> bool:
        return bool(self.enabled and self.to and self.from_address and self.smtp_host)


class DigestSettings(BaseModel):
    """The end-of-day digest built by `fi-agent digest`."""

    # A beta-adjusted residual only counts as a real move at the close when it is at
    # least this share of the name's own move threshold (and at least
    # screening.idio_threshold_pct). Without it a high-beta name with a wide threshold
    # flags on the residual rule almost every day.
    residual_share: float = Field(default=0.5, ge=0.0)
    headlines_per_name: int = Field(default=2, ge=0)
    # Take one fresh data-only run before building the digest, so the figures are the
    # closing ones rather than the last intraday cycle's.
    refresh: bool = True


class NotionSettings(BaseModel):
    """Publishing the report to a Notion database, one row per trading day.

    The integration token and database link are deliberately absent. They are read at
    publish time from NOTION_TOKEN and NOTION_PARENT_PAGE (or a gitignored .env file).
    Column names are only written when the database has a column of that name and a
    compatible type.
    """

    enabled: bool = False
    only_when_flagged: bool = True
    title_prefix: str = "Watchlist"
    date_property: str = "Report date"
    model_property: str = "Model"
    category_property: str = "Category"
    category: str = "Watchlist"


class PathSettings(BaseModel):
    reports_dir: str = "reports"
    database: str = "data/fi_agent.db"


class Settings(BaseModel):
    llm: LLMSettings = Field(default_factory=LLMSettings)
    screening: ScreeningSettings = Field(default_factory=ScreeningSettings)
    news: NewsSettings = Field(default_factory=NewsSettings)
    run: RunSettings = Field(default_factory=RunSettings)
    email: EmailSettings = Field(default_factory=EmailSettings)
    digest: DigestSettings = Field(default_factory=DigestSettings)
    notion: NotionSettings = Field(default_factory=NotionSettings)
    paths: PathSettings = Field(default_factory=PathSettings)

    @property
    def reports_path(self) -> Path:
        return _resolve(self.paths.reports_dir)

    @property
    def database_path(self) -> Path:
        return _resolve(self.paths.database)


class TickerConfig(BaseModel):
    symbol: str
    name: str = ""
    sector_etf: str | None = None
    move_threshold_pct: float | None = None
    aliases: list[str] = Field(
        default_factory=list,
        description="Extra names the press uses, e.g. Google for Alphabet",
    )

    def display_name(self) -> str:
        return self.name or self.symbol


def move_threshold(ticker: TickerConfig, settings: ScreeningSettings) -> float:
    """The ticker's own move threshold, falling back to the global one."""
    return ticker.move_threshold_pct or settings.move_threshold_pct


class Watchlist(BaseModel):
    tickers: list[TickerConfig] = Field(default_factory=list)

    def symbols(self) -> list[str]:
        return [t.symbol for t in self.tickers]

    def get(self, symbol: str) -> TickerConfig | None:
        return next((t for t in self.tickers if t.symbol == symbol), None)


def _resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root() / path


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open() as fh:
        return yaml.safe_load(fh) or {}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_settings(config_dir: Path | None = None) -> Settings:
    """Load config/settings.yaml, overlaid with config/local.yaml if present."""
    directory = config_dir or project_root() / "config"
    data = _deep_merge(
        _read_yaml(directory / "settings.yaml"), _read_yaml(directory / "local.yaml")
    )
    return Settings.model_validate(data)


def watchlist_path(config_dir: Path | None = None) -> Path:
    directory = config_dir or project_root() / "config"
    return directory / "watchlist.yaml"


def load_watchlist(config_dir: Path | None = None) -> Watchlist:
    return Watchlist.model_validate(_read_yaml(watchlist_path(config_dir)))


def save_watchlist(watchlist: Watchlist, config_dir: Path | None = None) -> Path:
    path = watchlist_path(config_dir)
    payload = {
        "tickers": [
            t.model_dump(exclude_none=True, exclude_defaults=False) for t in watchlist.tickers
        ]
    }
    with path.open("w") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False)
    return path
