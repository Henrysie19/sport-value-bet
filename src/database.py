"""Persistencia PostgreSQL de resultados históricos y próximos partidos."""

from __future__ import annotations

import os
import math
from datetime import date, datetime, timezone
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import (
    Date,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    Numeric,
    String,
    Text,
    create_engine,
    delete,
    func,
    inspect,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Engine, URL
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")
POSTGRES_UPSERT_BATCH_SIZE = 1_000


class Base(DeclarativeBase):
    pass


class HistoricalMatch(Base):
    __tablename__ = "historical_matches"

    source_id: Mapped[str] = mapped_column(String(240), primary_key=True)
    source: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    competition_key: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    competition: Mapped[str] = mapped_column(String(160), nullable=False)
    season: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    match_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    match_day: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    home_team: Mapped[str] = mapped_column(String(160), nullable=False)
    away_team: Mapped[str] = mapped_column(String(160), nullable=False)
    home_team_key: Mapped[str] = mapped_column(String(200), nullable=False)
    away_team_key: Mapped[str] = mapped_column(String(200), nullable=False)
    home_goals: Mapped[int] = mapped_column(Integer, nullable=False)
    away_goals: Mapped[int] = mapped_column(Integer, nullable=False)
    source_url: Mapped[str] = mapped_column(Text, nullable=False)
    imported_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class Fixture(Base):
    __tablename__ = "fixtures"

    source_id: Mapped[str] = mapped_column(String(240), primary_key=True)
    source: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    competition_key: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    competition: Mapped[str] = mapped_column(String(160), nullable=False)
    season: Mapped[str] = mapped_column(String(20), nullable=False)
    commence_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    local_kickoff: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    home_team: Mapped[str] = mapped_column(String(160), nullable=False)
    away_team: Mapped[str] = mapped_column(String(160), nullable=False)
    home_team_key: Mapped[str] = mapped_column(String(200), nullable=False)
    away_team_key: Mapped[str] = mapped_column(String(200), nullable=False)
    status: Mapped[str] = mapped_column(String(40), nullable=False)
    matchday: Mapped[str] = mapped_column(String(120), nullable=False)
    source_url: Mapped[str] = mapped_column(Text, nullable=False)
    fetched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class Forecast(Base):
    __tablename__ = "forecasts"

    source_id: Mapped[str] = mapped_column(
        ForeignKey("fixtures.source_id", ondelete="CASCADE"), primary_key=True
    )
    predicted_result: Mapped[str] = mapped_column(String(40), nullable=False)
    home_win_probability: Mapped[float] = mapped_column(Float, nullable=False)
    draw_probability: Mapped[float] = mapped_column(Float, nullable=False)
    away_win_probability: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_home_goals: Mapped[int | None] = mapped_column(Integer, nullable=True)
    predicted_away_goals: Mapped[int | None] = mapped_column(Integer, nullable=True)
    expected_home_goals: Mapped[float | None] = mapped_column(Float, nullable=True)
    expected_away_goals: Mapped[float | None] = mapped_column(Float, nullable=True)
    history_through: Mapped[date] = mapped_column(Date, nullable=False)
    model_generated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class MatchOutcome(Base):
    __tablename__ = "match_outcomes"

    source_id: Mapped[str] = mapped_column(
        ForeignKey("fixtures.source_id", ondelete="CASCADE"), primary_key=True
    )
    actual_home_goals: Mapped[int] = mapped_column(Integer, nullable=False)
    actual_away_goals: Mapped[int] = mapped_column(Integer, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class TeamVenue(Base):
    __tablename__ = "team_venues"

    team_key: Mapped[str] = mapped_column(String(200), primary_key=True)
    team_name: Mapped[str] = mapped_column(String(160), nullable=False)
    provider_team_id: Mapped[str | None] = mapped_column(String(40), nullable=True)
    venue_id: Mapped[str | None] = mapped_column(String(40), nullable=True)
    stadium_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    location: Mapped[str | None] = mapped_column(String(200), nullable=True)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    altitude_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    elevation_dataset: Mapped[str | None] = mapped_column(String(80), nullable=True)
    venue_source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    elevation_source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class OddsSnapshot(Base):
    __tablename__ = "odds_snapshots"

    snapshot_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_id: Mapped[str | None] = mapped_column(
        ForeignKey("fixtures.source_id", ondelete="SET NULL"), nullable=True, index=True
    )
    provider_event_id: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    sport_key: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    commence_time: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    home_team: Mapped[str] = mapped_column(String(160), nullable=False)
    away_team: Mapped[str] = mapped_column(String(160), nullable=False)
    bookmaker: Mapped[str] = mapped_column(String(120), nullable=False)
    bookmaker_title: Mapped[str | None] = mapped_column(String(200), nullable=True)
    market: Mapped[str] = mapped_column(String(40), nullable=False)
    outcome: Mapped[str] = mapped_column(String(160), nullable=False)
    decimal_odds: Mapped[float] = mapped_column(Float, nullable=False)
    implied_probability: Mapped[float] = mapped_column(Float, nullable=False)
    no_vig_probability: Mapped[float] = mapped_column(Float, nullable=False)
    market_overround: Mapped[float] = mapped_column(Float, nullable=False)
    point: Mapped[float | None] = mapped_column(Float, nullable=True)
    provider_updated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    retrieved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class MatchNews(Base):
    __tablename__ = "match_news"

    article_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_id: Mapped[str] = mapped_column(
        ForeignKey("fixtures.source_id", ondelete="CASCADE"), nullable=False, index=True
    )
    article_url: Mapped[str] = mapped_column(Text, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str | None] = mapped_column(String(250), nullable=True)
    publisher: Mapped[str] = mapped_column(String(200), nullable=False)
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    search_query: Mapped[str] = mapped_column(String(200), nullable=False)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class SimulatedPortfolio(Base):
    __tablename__ = "simulated_portfolios"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    settled_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    strategy_type: Mapped[str] = mapped_column(Text, nullable=False)
    total_stake_cop: Mapped[Decimal] = mapped_column(Numeric(18, 2), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    total_return_cop: Mapped[Decimal | None] = mapped_column(
        Numeric(18, 2), nullable=True
    )
    net_profit_cop: Mapped[Decimal | None] = mapped_column(
        Numeric(18, 2), nullable=True
    )
    roi_pct: Mapped[Decimal | None] = mapped_column(Numeric(12, 4), nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    expected_ev_pct: Mapped[Decimal | None] = mapped_column(Numeric(12, 6), nullable=True)
    kelly_suggested_stake_cop: Mapped[Decimal | None] = mapped_column(Numeric(18, 2), nullable=True)
    strategy_paused: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false")
    pause_reason: Mapped[str | None] = mapped_column(Text, nullable=True)


class SimulatedTicket(Base):
    __tablename__ = "simulated_tickets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    portfolio_id: Mapped[int] = mapped_column(
        ForeignKey("simulated_portfolios.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    tier_name: Mapped[str] = mapped_column(Text, nullable=False)
    stake_cop: Mapped[Decimal] = mapped_column(Numeric(18, 2), nullable=False)
    combined_odds: Mapped[Decimal] = mapped_column(Numeric(24, 8), nullable=False)
    model_prob: Mapped[Decimal] = mapped_column(Numeric(14, 10), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    payout_cop: Mapped[Decimal] = mapped_column(
        Numeric(18, 2), nullable=False, server_default="0"
    )


class SimulatedTicketLeg(Base):
    __tablename__ = "simulated_ticket_legs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticket_id: Mapped[int] = mapped_column(
        ForeignKey("simulated_tickets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    fixture_source_id: Mapped[str] = mapped_column(
        ForeignKey("fixtures.source_id", ondelete="RESTRICT"), nullable=False
    )
    match_label: Mapped[str] = mapped_column(Text, nullable=False)
    kickoff_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    selection: Mapped[str] = mapped_column(String(1), nullable=False)
    frozen_odds: Mapped[Decimal] = mapped_column(Numeric(12, 4), nullable=False)
    frozen_model_prob: Mapped[Decimal] = mapped_column(Numeric(14, 10), nullable=False)
    leg_status: Mapped[str] = mapped_column(String(20), nullable=False)
    market_no_vig_prob: Mapped[Decimal | None] = mapped_column(Numeric(14, 10), nullable=True)
    frozen_ev_pct: Mapped[Decimal | None] = mapped_column(Numeric(12, 6), nullable=True)
    closing_odds: Mapped[Decimal | None] = mapped_column(Numeric(12, 4), nullable=True)
    clv_pct: Mapped[Decimal | None] = mapped_column(Numeric(12, 6), nullable=True)


class SimulatedPortfolioBenchmark(Base):
    __tablename__ = "simulated_portfolio_benchmarks"

    portfolio_id: Mapped[int] = mapped_column(
        ForeignKey("simulated_portfolios.id", ondelete="CASCADE"),
        primary_key=True,
    )
    singles_return_cop: Mapped[Decimal] = mapped_column(
        Numeric(18, 2), nullable=False
    )
    singles_net_profit_cop: Mapped[Decimal] = mapped_column(
        Numeric(18, 2), nullable=False
    )
    parlay_return_cop: Mapped[Decimal] = mapped_column(
        Numeric(18, 2), nullable=False
    )
    parlay_net_profit_cop: Mapped[Decimal] = mapped_column(
        Numeric(18, 2), nullable=False
    )
    calculated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class StrategyRiskState(Base):
    __tablename__ = "strategy_risk_state"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    is_paused: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false")
    pause_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    paused_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    peak_bankroll_cop: Mapped[Decimal] = mapped_column(
        Numeric(18, 2), nullable=False, server_default="200000"
    )
    consecutive_losing_days: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default="0"
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


def _normalize_postgres_url(raw_url: str) -> str:
    """Normaliza URIs de Supabase/Postgres al dialecto postgresql+psycopg."""
    url = raw_url.strip()
    if url.startswith("postgres://"):
        url = "postgresql+psycopg://" + url[len("postgres://") :]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://") :]
    return url


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    database_url = os.getenv("DATABASE_URL") or os.getenv("SPORTS_DATABASE_URL")
    if database_url:
        normalized_url = _normalize_postgres_url(database_url)
        is_local = "127.0.0.1" in normalized_url or "localhost" in normalized_url
        connect_args: dict[str, Any] = {}
        if not is_local:
            # Supabase exige SSL y el Transaction Pooler (puerto 6543) requiere desactivar prepared statements
            if "sslmode=" not in normalized_url:
                connect_args["sslmode"] = "require"
            connect_args["prepare_threshold"] = None
        return create_engine(
            normalized_url,
            pool_pre_ping=True,
            connect_args=connect_args,
        )

    username = os.getenv("SPORTS_POSTGRES_USER")
    password = os.getenv("SPORTS_POSTGRES_PASSWORD")
    database = os.getenv("SPORTS_POSTGRES_DB")
    if not username or not password or not database:
        raise RuntimeError(
            "Falta la configuración PostgreSQL. Define DATABASE_URL (Supabase) "
            "o SPORTS_POSTGRES_USER, SPORTS_POSTGRES_PASSWORD y SPORTS_POSTGRES_DB en el .env local."
        )
    url = URL.create(
        "postgresql+psycopg",
        username=username,
        password=password,
        host=os.getenv("SPORTS_POSTGRES_HOST", "127.0.0.1"),
        port=int(os.getenv("SPORTS_POSTGRES_PORT", "5433")),
        database=database,
    )
    return create_engine(url, pool_pre_ping=True)



def create_schema(engine: Engine | None = None) -> None:
    target = engine or get_engine()
    Base.metadata.create_all(target)
    existing_columns = {
        column["name"] for column in inspect(target).get_columns("team_venues")
    }
    with target.begin() as connection:
        connection.execute(
            text(
                "ALTER TABLE team_venues "
                "ADD COLUMN IF NOT EXISTS venue_source_url TEXT"
            )
        )
        connection.execute(
            text(
                "ALTER TABLE team_venues "
                "ADD COLUMN IF NOT EXISTS elevation_source_url TEXT"
            )
        )
        if (
            "provider_url" in existing_columns
            and "venue_source_url" not in existing_columns
        ):
            connection.execute(
                text(
                    "UPDATE team_venues "
                    "SET venue_source_url = provider_url "
                    "WHERE venue_source_url IS NULL"
                )
            )
        for ddl in (
            "ALTER TABLE simulated_portfolios ADD COLUMN IF NOT EXISTS expected_ev_pct NUMERIC(12, 6)",
            "ALTER TABLE simulated_portfolios ADD COLUMN IF NOT EXISTS kelly_suggested_stake_cop NUMERIC(18, 2)",
            "ALTER TABLE simulated_portfolios ADD COLUMN IF NOT EXISTS strategy_paused BOOLEAN DEFAULT FALSE",
            "ALTER TABLE simulated_portfolios ADD COLUMN IF NOT EXISTS pause_reason TEXT",
            "ALTER TABLE simulated_ticket_legs ADD COLUMN IF NOT EXISTS market_no_vig_prob NUMERIC(14, 10)",
            "ALTER TABLE simulated_ticket_legs ADD COLUMN IF NOT EXISTS frozen_ev_pct NUMERIC(12, 6)",
            "ALTER TABLE simulated_ticket_legs ADD COLUMN IF NOT EXISTS closing_odds NUMERIC(12, 4)",
            "ALTER TABLE simulated_ticket_legs ADD COLUMN IF NOT EXISTS clv_pct NUMERIC(12, 6)",
        ):
            connection.execute(text(ddl))
        connection.execute(
            text(
                "INSERT INTO strategy_risk_state (id, is_paused, peak_bankroll_cop, consecutive_losing_days) "
                "VALUES (1, FALSE, 200000, 0) ON CONFLICT (id) DO NOTHING"
            )
        )


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in frame.to_dict(orient="records"):
        cleaned: dict[str, Any] = {}
        for key, value in row.items():
            if value is None or pd.isna(value):
                cleaned[key] = None
            elif isinstance(value, pd.Timestamp):
                cleaned[key] = value.to_pydatetime()
            else:
                cleaned[key] = value
        records.append(cleaned)
    return records


def upsert_historical_matches(
    matches: pd.DataFrame,
    engine: Engine | None = None,
) -> int:
    if matches.empty:
        raise ValueError("No hay resultados históricos para guardar.")
    records = _records(matches)
    with (engine or get_engine()).begin() as connection:
        for offset in range(0, len(records), POSTGRES_UPSERT_BATCH_SIZE):
            statement = insert(HistoricalMatch).values(
                records[offset : offset + POSTGRES_UPSERT_BATCH_SIZE]
            )
            update_values = {
                column.name: getattr(statement.excluded, column.name)
                for column in HistoricalMatch.__table__.columns
                if column.name not in {"source_id", "imported_at"}
            }
            statement = statement.on_conflict_do_update(
                index_elements=[HistoricalMatch.source_id],
                set_=update_values,
            )
            connection.execute(statement)
    return len(records)


def upsert_fixtures(
    fixtures: pd.DataFrame,
    engine: Engine | None = None,
) -> int:
    if fixtures.empty:
        return 0
    records = _records(fixtures)
    with (engine or get_engine()).begin() as connection:
        for offset in range(0, len(records), POSTGRES_UPSERT_BATCH_SIZE):
            statement = insert(Fixture).values(
                records[offset : offset + POSTGRES_UPSERT_BATCH_SIZE]
            )
            update_values = {
                column.name: getattr(statement.excluded, column.name)
                for column in Fixture.__table__.columns
                if column.name not in {"source_id", "fetched_at"}
            }
            statement = statement.on_conflict_do_update(
                index_elements=[Fixture.source_id],
                set_=update_values,
            )
            connection.execute(statement)
    return len(records)


def update_fixture_kickoffs(
    updates: pd.DataFrame,
    engine: Engine | None = None,
) -> int:
    if updates.empty:
        return 0
    required = {"source_id", "commence_time", "local_kickoff"}
    missing = sorted(required - set(updates.columns))
    if missing:
        raise ValueError(f"Faltan columnas de actualización de horario: {missing}.")

    records: list[dict[str, Any]] = []
    for row in updates.loc[:, list(required)].to_dict(orient="records"):
        source_id = row["source_id"]
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("El source_id para actualizar horario es inválido.")
        for field in ("commence_time", "local_kickoff"):
            value = row[field]
            if not isinstance(value, datetime) or value.tzinfo is None:
                raise ValueError(f"El horario {field} debe incluir zona horaria.")
        records.append(row)

    changed = 0
    with (engine or get_engine()).begin() as connection:
        for record in records:
            result = connection.execute(
                Fixture.__table__.update()
                .where(Fixture.source_id == record["source_id"])
                .values(
                    commence_time=record["commence_time"],
                    local_kickoff=record["local_kickoff"],
                )
            )
            changed += int(result.rowcount or 0)
    return changed


def read_historical_matches(
    competition_key: str | None = None,
    engine: Engine | None = None,
) -> pd.DataFrame:
    statement = select(HistoricalMatch)
    if competition_key:
        statement = statement.where(HistoricalMatch.competition_key == competition_key)
    statement = statement.order_by(HistoricalMatch.match_date, HistoricalMatch.source_id)
    with (engine or get_engine()).connect() as connection:
        return pd.read_sql(statement, connection)


def read_fixtures(engine: Engine | None = None) -> pd.DataFrame:
    statement = select(Fixture).order_by(Fixture.commence_time, Fixture.competition_key)
    with (engine or get_engine()).connect() as connection:
        return pd.read_sql(statement, connection)


def upsert_team_venues(
    venues: pd.DataFrame,
    engine: Engine | None = None,
) -> int:
    if venues.empty:
        return 0
    required = {
        "team_key",
        "team_name",
        "provider_team_id",
        "venue_id",
        "stadium_name",
        "location",
        "latitude",
        "longitude",
        "altitude_m",
        "elevation_dataset",
        "venue_source_url",
        "elevation_source_url",
        "status",
    }
    missing = sorted(required - set(venues.columns))
    if missing:
        raise ValueError(f"Faltan columnas de estadios: {', '.join(missing)}.")
    if venues["team_key"].isna().any() or venues["team_key"].duplicated().any():
        raise ValueError("Hay claves vacías o duplicadas en los estadios.")
    records = _records(venues.loc[:, list(required)])
    now = datetime.now(timezone.utc)
    for row in records:
        if not isinstance(row["team_key"], str) or not row["team_key"]:
            raise ValueError("Un estadio tiene una clave de equipo inválida.")
        if not isinstance(row["team_name"], str) or not row["team_name"]:
            raise ValueError("Un estadio tiene un nombre de equipo inválido.")
        if row["status"] not in {"matched", "unmatched"}:
            raise ValueError(f"Estado de estadio inválido para {row['team_key']}.")
        if row["status"] == "matched":
            coordinates = {
                "latitude": row["latitude"],
                "longitude": row["longitude"],
                "altitude_m": row["altitude_m"],
            }
            if any(value is None for value in coordinates.values()):
                raise ValueError(f"Faltan coordenadas o altura para {row['team_key']}.")
            for name, value in coordinates.items():
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    raise ValueError(f"Valor {name} inválido para {row['team_key']}.")
            if not -90 <= coordinates["latitude"] <= 90:
                raise ValueError(f"Latitud inválida para {row['team_key']}.")
            if not -180 <= coordinates["longitude"] <= 180:
                raise ValueError(f"Longitud inválida para {row['team_key']}.")
        row["updated_at"] = now

    statement = insert(TeamVenue).values(records)
    update_values = {
        column.name: getattr(statement.excluded, column.name)
        for column in TeamVenue.__table__.columns
        if column.name != "team_key"
    }
    statement = statement.on_conflict_do_update(
        index_elements=[TeamVenue.team_key],
        set_=update_values,
    )
    with (engine or get_engine()).begin() as connection:
        connection.execute(statement)
    return len(records)


def read_team_venues(engine: Engine | None = None) -> pd.DataFrame:
    statement = select(TeamVenue).order_by(TeamVenue.team_name)
    with (engine or get_engine()).connect() as connection:
        return pd.read_sql(statement, connection)


def insert_odds_snapshots(
    odds: pd.DataFrame,
    engine: Engine | None = None,
) -> int:
    if odds.empty:
        return 0
    required = {
        "source_id",
        "event_id",
        "sport_key",
        "commence_time",
        "home_team",
        "away_team",
        "bookmaker",
        "bookmaker_title",
        "market",
        "outcome",
        "decimal_odds",
        "implied_probability",
        "no_vig_probability",
        "market_overround",
        "point",
        "provider_updated_at",
        "retrieved_at",
    }
    missing = sorted(required - set(odds.columns))
    if missing:
        raise ValueError(f"Faltan columnas de cuotas: {', '.join(missing)}.")
    records = _records(odds.loc[:, list(required)])
    for row in records:
        row["provider_event_id"] = row.pop("event_id")
        for field in (
            "provider_event_id",
            "sport_key",
            "home_team",
            "away_team",
            "bookmaker",
            "market",
            "outcome",
        ):
            if not isinstance(row[field], str) or not row[field]:
                raise ValueError(f"Cuota con campo {field} inválido.")
        price = row["decimal_odds"]
        probabilities = (
            row["implied_probability"],
            row["no_vig_probability"],
            row["market_overround"],
        )
        if (
            isinstance(price, bool)
            or not isinstance(price, (int, float))
            or not math.isfinite(price)
            or price <= 1
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in probabilities
            )
            or not 0 <= row["implied_probability"] <= 1
            or not 0 <= row["no_vig_probability"] <= 1
            or row["market_overround"] <= 0
        ):
            raise ValueError(
                f"Cuota o probabilidad inválida para el evento {row['provider_event_id']}."
            )
        for field in ("commence_time", "provider_updated_at", "retrieved_at"):
            value = row[field]
            if value is not None and (
                not isinstance(value, datetime) or value.tzinfo is None
            ):
                raise ValueError(
                    f"Fecha {field} inválida para el evento {row['provider_event_id']}."
                )

    with (engine or get_engine()).begin() as connection:
        connection.execute(insert(OddsSnapshot).values(records))
    return len(records)


def read_odds_snapshots(engine: Engine | None = None) -> pd.DataFrame:
    statement = select(OddsSnapshot).order_by(OddsSnapshot.retrieved_at.desc())
    with (engine or get_engine()).connect() as connection:
        return pd.read_sql(statement, connection)


def update_odds_snapshot_fixture_links(
    links: pd.DataFrame,
    engine: Engine | None = None,
) -> int:
    if links.empty:
        return 0
    required = {"snapshot_id", "source_id"}
    missing = sorted(required - set(links.columns))
    if missing:
        raise ValueError(f"Faltan columnas para vincular cuotas: {missing}.")

    records = []
    for row in links.itertuples(index=False):
        snapshot_id = getattr(row, "snapshot_id")
        source_id = getattr(row, "source_id")
        if isinstance(snapshot_id, bool) or not isinstance(snapshot_id, (int, float)):
            raise ValueError("El snapshot_id de cuotas es inválido.")
        if source_id is not None and (
            not isinstance(source_id, str) or not source_id.strip()
        ):
            raise ValueError("El source_id vinculado a cuotas es inválido.")
        records.append(
            {
                "snapshot_id": int(snapshot_id),
                "source_id": source_id,
            }
        )

    if not records:
        return 0
    changed = 0
    with (engine or get_engine()).begin() as connection:
        for record in records:
            result = connection.execute(
                OddsSnapshot.__table__.update()
                .where(OddsSnapshot.snapshot_id == record["snapshot_id"])
                .values(source_id=record["source_id"])
            )
            changed += int(result.rowcount or 0)
    return changed


def upsert_match_news(
    articles: pd.DataFrame,
    engine: Engine | None = None,
) -> int:
    if articles.empty:
        return 0
    required = {
        "article_key",
        "source_id",
        "article_url",
        "title",
        "description",
        "publisher",
        "published_at",
        "search_query",
        "first_seen_at",
        "last_seen_at",
    }
    missing = sorted(required - set(articles.columns))
    if missing:
        raise ValueError(f"Faltan columnas de noticias: {', '.join(missing)}.")
    if articles["article_key"].isna().any() or articles["article_key"].duplicated().any():
        raise ValueError("Hay claves vacías o duplicadas en la bitácora de noticias.")
    records = _records(articles.loc[:, list(required)])
    for row in records:
        for field in ("article_key", "source_id", "article_url", "title", "publisher", "search_query"):
            if not isinstance(row[field], str) or not row[field]:
                raise ValueError(f"Noticia con campo {field} inválido.")
        if len(row["article_key"]) != 64:
            raise ValueError("La clave de noticia debe ser un SHA-256.")
        if row["description"] is not None and len(row["description"]) > 250:
            raise ValueError("La descripción de noticia excede 250 caracteres.")
        for field in ("published_at", "first_seen_at", "last_seen_at"):
            value = row[field]
            if not isinstance(value, datetime) or value.tzinfo is None:
                raise ValueError(f"Fecha {field} inválida para la noticia {row['article_key']}.")

    statement = insert(MatchNews).values(records)
    update_values = {
        column.name: getattr(statement.excluded, column.name)
        for column in MatchNews.__table__.columns
        if column.name not in {"article_key", "first_seen_at"}
    }
    statement = statement.on_conflict_do_update(
        index_elements=[MatchNews.article_key],
        set_=update_values,
    )
    with (engine or get_engine()).begin() as connection:
        connection.execute(statement)
    return len(records)


def read_match_news(
    source_id: str | None = None,
    engine: Engine | None = None,
) -> pd.DataFrame:
    statement = select(MatchNews)
    if source_id is not None:
        statement = statement.where(MatchNews.source_id == source_id)
    statement = statement.order_by(MatchNews.published_at.desc())
    with (engine or get_engine()).connect() as connection:
        return pd.read_sql(statement, connection)


def insert_forecasts_once(
    predictions: pd.DataFrame,
    engine: Engine | None = None,
) -> int:
    if predictions.empty:
        return 0
    optional_goal_cols = (
        "predicted_home_goals",
        "predicted_away_goals",
        "expected_home_goals",
        "expected_away_goals",
    )
    if any(col not in predictions.columns for col in optional_goal_cols):
        predictions = predictions.copy()
        for col in optional_goal_cols:
            if col not in predictions.columns:
                predictions[col] = None

    required = {
        "source_id",
        "predicted_result",
        "home_win_probability",
        "draw_probability",
        "away_win_probability",
        "predicted_home_goals",
        "predicted_away_goals",
        "expected_home_goals",
        "expected_away_goals",
        "history_through",
        "match_date",
    }
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"Faltan columnas de pronósticos: {', '.join(missing)}.")

    now = datetime.now(timezone.utc)
    match_dates = pd.to_datetime(predictions["match_date"], errors="coerce", utc=True)
    if match_dates.isna().any():
        raise ValueError("Los pronósticos contienen fechas de partido inválidas.")
    if predictions["source_id"].isna().any() or predictions["source_id"].duplicated().any():
        raise ValueError("Hay IDs vacíos o duplicados en los pronósticos.")
    future = predictions.loc[match_dates > pd.Timestamp(now)]
    records: list[dict[str, Any]] = []
    for row in future.to_dict(orient="records"):
        source_id = row["source_id"]
        if not isinstance(source_id, str) or not source_id:
            raise ValueError("Un pronóstico no tiene ID de fixture.")
        if row["predicted_result"] not in {
            "Gana local",
            "Empate",
            "Gana visitante",
        }:
            raise ValueError(f"Resultado 1X2 inválido para {source_id}.")
        probabilities = [
            float(row[column])
            for column in (
                "home_win_probability",
                "draw_probability",
                "away_win_probability",
            )
        ]
        if (
            not all(math.isfinite(value) and 0 <= value <= 1 for value in probabilities)
            or not math.isclose(sum(probabilities), 1.0, abs_tol=1e-6)
        ):
            raise ValueError(f"Probabilidades 1X2 inválidas para {source_id}.")

        home_goals = row["predicted_home_goals"]
        away_goals = row["predicted_away_goals"]
        home_missing = home_goals is None or pd.isna(home_goals)
        away_missing = away_goals is None or pd.isna(away_goals)
        if home_missing != away_missing:
            raise ValueError(f"Pronóstico de marcador parcial para {source_id}.")
        if not home_missing:
            parsed_home_goals = _parse_goal(home_goals)
            parsed_away_goals = _parse_goal(away_goals)
            if parsed_home_goals is None or parsed_away_goals is None:
                raise ValueError(f"Pronóstico de goles inválido para {source_id}.")
            home_goals = parsed_home_goals
            away_goals = parsed_away_goals
        else:
            home_goals = None
            away_goals = None

        history_through = pd.to_datetime(row["history_through"], errors="coerce")
        if pd.isna(history_through):
            raise ValueError(f"Fecha de corte inválida para {source_id}.")
        expected_home = row["expected_home_goals"]
        expected_away = row["expected_away_goals"]
        expected_home_missing = expected_home is None or pd.isna(expected_home)
        expected_away_missing = expected_away is None or pd.isna(expected_away)
        if expected_home_missing != expected_away_missing:
            raise ValueError(f"Goles esperados parciales para {source_id}.")
        if expected_home_missing:
            expected_home = None
            expected_away = None
        else:
            expected_home = float(expected_home)
            expected_away = float(expected_away)
            if (
                not math.isfinite(expected_home)
                or not math.isfinite(expected_away)
                or expected_home < 0
                or expected_away < 0
            ):
                raise ValueError(f"Goles esperados inválidos para {source_id}.")
        records.append(
            {
                "source_id": source_id,
                "predicted_result": row["predicted_result"],
                "home_win_probability": probabilities[0],
                "draw_probability": probabilities[1],
                "away_win_probability": probabilities[2],
                "predicted_home_goals": home_goals,
                "predicted_away_goals": away_goals,
                "expected_home_goals": expected_home,
                "expected_away_goals": expected_away,
                "history_through": history_through.date(),
                "model_generated_at": now,
            }
        )
    if not records:
        return 0

    statement = (
        insert(Forecast)
        .values(records)
        .on_conflict_do_nothing(index_elements=[Forecast.source_id])
        .returning(Forecast.source_id)
    )
    with (engine or get_engine()).begin() as connection:
        inserted = connection.execute(statement).scalars().all()
    return len(inserted)


def read_forecasts(engine: Engine | None = None) -> pd.DataFrame:
    statement = select(Forecast).order_by(Forecast.source_id)
    with (engine or get_engine()).connect() as connection:
        return pd.read_sql(statement, connection)


def _parse_goal(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return None
    if (
        not math.isfinite(numeric_value)
        or numeric_value < 0
        or not numeric_value.is_integer()
    ):
        return None
    return int(numeric_value)


def _outcome_changes(
    results: pd.DataFrame,
) -> tuple[list[dict[str, Any]], list[str]]:
    required = {"source_id", "actual_home_goals", "actual_away_goals"}
    missing = sorted(required - set(results.columns))
    if missing:
        raise ValueError(f"Faltan columnas de resultados manuales: {', '.join(missing)}.")
    if results["source_id"].isna().any() or results["source_id"].duplicated().any():
        raise ValueError("Hay IDs vacíos o duplicados en los resultados manuales.")

    records: list[dict[str, Any]] = []
    clear_ids: list[str] = []
    for row in results.loc[:, list(required)].to_dict(orient="records"):
        source_id = row["source_id"]
        if not isinstance(source_id, str) or not source_id:
            raise ValueError("Un resultado manual no tiene ID de fixture.")
        home_goals = row["actual_home_goals"]
        away_goals = row["actual_away_goals"]
        home_missing = home_goals is None or pd.isna(home_goals)
        away_missing = away_goals is None or pd.isna(away_goals)
        if home_missing and away_missing:
            clear_ids.append(source_id)
            continue
        if home_missing != away_missing:
            raise ValueError(
                f"Completa ambos marcadores o deja ambos vacíos para {source_id}."
            )
        parsed_home_goals = _parse_goal(home_goals)
        parsed_away_goals = _parse_goal(away_goals)
        if parsed_home_goals is None or parsed_away_goals is None:
            raise ValueError(f"Los goles deben ser enteros no negativos para {source_id}.")
        records.append(
            {
                "source_id": source_id,
                "actual_home_goals": parsed_home_goals,
                "actual_away_goals": parsed_away_goals,
            }
        )
    return records, clear_ids


def save_match_outcomes(
    results: pd.DataFrame,
    engine: Engine | None = None,
) -> tuple[int, int]:
    records, clear_ids = _outcome_changes(results)
    if not records and not clear_ids:
        return 0, 0
    connection_engine = engine if engine is not None else get_engine()
    saved = 0
    cleared = 0
    with connection_engine.begin() as connection:
        if records:
            statement = insert(MatchOutcome).values(records)
            statement = statement.on_conflict_do_update(
                index_elements=[MatchOutcome.source_id],
                set_={
                    "actual_home_goals": statement.excluded.actual_home_goals,
                    "actual_away_goals": statement.excluded.actual_away_goals,
                    "updated_at": func.now(),
                },
            )
            connection.execute(statement)
            saved = len(records)
        if clear_ids:
            deletion = connection.execute(
                delete(MatchOutcome).where(MatchOutcome.source_id.in_(clear_ids))
            )
            cleared = max(deletion.rowcount or 0, 0)
    return saved, cleared


def read_match_outcomes(engine: Engine | None = None) -> pd.DataFrame:
    statement = select(MatchOutcome).order_by(MatchOutcome.source_id)
    with (engine or get_engine()).connect() as connection:
        return pd.read_sql(statement, connection)
