"""Operaciones repetibles de ingesta, actualización y evaluación."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from datetime import datetime, time, timezone
from typing import Iterable
from zoneinfo import ZoneInfo

import pandas as pd

from .database import (
    create_schema,
    insert_odds_snapshots,
    read_odds_snapshots,
    update_odds_snapshot_fixture_links,
    update_fixture_kickoffs,
    read_historical_matches,
    read_fixtures,
    upsert_match_news,
    read_team_venues,
    upsert_team_venues,
    upsert_fixtures,
    upsert_historical_matches,
)
from .extract import ApiUsage, fetch_odds, list_sports
from .modeling import evaluate_competition
from .news import fetch_match_news
from .sources import (
    ColombiaParseReport,
    OpenFootballParseReport,
    OpenLigaDBParseReport,
    fetch_historical_matches,
    fetch_upcoming_fixtures,
)
from .transform import normalize_odds
from .venues import VenueDataError, fetch_team_venue


TEAM_ALIASES = {
    "rom": "roma",
    "mailand": "milan",
    "brugge": "club brugge",
    "sporting": "sporting lisbon",
    "athen": "athens",
    "st germain": "saint germain",
    "bodo glimt": "bodo glimt",
    "fenerbahce": "fenerbahce",
    "inter mailand": "inter milan",
    "bayern munchen": "bayern munich",
    "sporting cp": "sporting lisbon",
    "sporting lissabon": "sporting lisbon",
    "aek athen": "aek athens",
    "paris st germain": "paris saint germain",
    "slavia prag": "slavia praha",
}
FIXTURE_TIMEZONES = {
    "england_premier_league": "Europe/London",
    "france_ligue_1": "Europe/Paris",
    "italy_serie_a": "Europe/Rome",
    "spain_la_liga": "Europe/Madrid",
}
_TEAM_CHARACTER_ALIASES = str.maketrans(
    {
        "ø": "o",
        "Ø": "o",
        "ü": "u",
        "Ü": "u",
        "ä": "a",
        "Ä": "a",
        "ö": "o",
        "Ö": "o",
        "š": "s",
        "Š": "s",
        "ß": "ss",
        "æ": "ae",
        "Æ": "ae",
        "œ": "oe",
        "Œ": "oe",
    }
)
_CLUB_PREFIXES = {
    "fc",
    "cf",
    "sc",
    "fk",
    "sk",
    "ssc",
    "as",
    "rc",
    "vfb",
    "ac",
    "afc",
    "bsc",
    "tsg",
}
_CLUB_SUFFIXES = _CLUB_PREFIXES | {
    "1907",
    "istanbul",
    "lissabon",
    "rotterdam",
    "prag",
}


def ingest_history() -> tuple[
    int,
    list[ColombiaParseReport],
    list[OpenLigaDBParseReport],
    list[OpenFootballParseReport],
]:
    create_schema()
    (
        matches,
        colombia_reports,
        openligadb_reports,
        openfootball_reports,
    ) = fetch_historical_matches()
    saved = upsert_historical_matches(matches)
    return saved, colombia_reports, openligadb_reports, openfootball_reports


def refresh_fixtures(
    thesportsdb_league_ids: Iterable[str] | None = None,
    competition_keys: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, int]:
    create_schema()
    fixtures = fetch_upcoming_fixtures(
        thesportsdb_league_ids=thesportsdb_league_ids,
        competition_keys=competition_keys,
    )
    saved = upsert_fixtures(fixtures)
    sync_odds_fixture_links()
    return fixtures, saved


def fixture_is_simulatable(
    commence_time: object,
    local_kickoff: object,
    now: datetime | pd.Timestamp | None = None,
    competition_key: str | None = None,
) -> bool:
    cutoff = pd.Timestamp(now or datetime.now(timezone.utc))
    if cutoff.tzinfo is None:
        raise ValueError("now debe incluir zona horaria.")
    kickoff = pd.to_datetime(commence_time, errors="coerce", utc=True)
    if pd.isna(kickoff):
        raise ValueError("commence_time debe ser una fecha válida.")
    if pd.notna(local_kickoff):
        return bool(kickoff > cutoff.tz_convert("UTC"))
    timezone_name = FIXTURE_TIMEZONES.get(
        competition_key or "",
        "America/Bogota",
    )
    match_day = kickoff.tz_convert(timezone_name).date()
    earliest_possible_kickoff = pd.Timestamp(
        datetime.combine(
            match_day,
            time.min,
            tzinfo=ZoneInfo(timezone_name),
        )
    ).tz_convert("UTC")
    return bool(earliest_possible_kickoff > cutoff.tz_convert("UTC"))


def list_soccer_sports() -> list[dict[str, object]]:
    sports = list_sports()
    return [
        sport
        for sport in sports
        if isinstance(sport.get("key"), str)
        and sport["key"].startswith("soccer_")
    ]


def normalize_odds_team_key(name: str) -> str:
    if not isinstance(name, str):
        raise ValueError("El nombre del equipo debe ser texto.")
    transliterated = name.translate(_TEAM_CHARACTER_ALIASES)
    decomposed = unicodedata.normalize("NFKD", transliterated)
    ascii_name = "".join(
        character
        for character in decomposed
        if not unicodedata.combining(character)
    )
    key = re.sub(r"[^a-z0-9]+", " ", ascii_name.casefold()).strip()
    if not key:
        return ""
    if key in TEAM_ALIASES:
        return TEAM_ALIASES[key]

    tokens = key.split()
    while tokens and tokens[0] in _CLUB_PREFIXES:
        tokens.pop(0)
    while tokens and tokens[-1] in _CLUB_SUFFIXES:
        tokens.pop()
    if not tokens:
        return ""

    key = " ".join(tokens)
    if key in TEAM_ALIASES:
        return TEAM_ALIASES[key]

    aliased: list[str] = []
    index = 0
    while index < len(tokens):
        if (
            index + 1 < len(tokens)
            and " ".join(tokens[index : index + 2]) in TEAM_ALIASES
        ):
            alias = TEAM_ALIASES[" ".join(tokens[index : index + 2])]
            aliased.extend(alias.split())
            index += 2
            continue
        token = tokens[index]
        alias = TEAM_ALIASES.get(token, token)
        if alias == "club brugge" and aliased and aliased[-1] == "club":
            aliased.append("brugge")
        elif alias == "sporting lisbon" and index + 1 < len(tokens) and tokens[
            index + 1
        ] in {"lisbon", "lissabon"}:
            aliased.append(token)
        else:
            aliased.extend(alias.split())
        index += 1
    return re.sub(r"\s+", " ", " ".join(aliased)).strip()


def link_odds_to_fixtures(
    odds: pd.DataFrame,
    fixtures: pd.DataFrame,
) -> pd.DataFrame:
    linked = odds.copy()
    linked["source_id"] = pd.Series([None] * len(linked), dtype="object")
    if linked.empty or fixtures.empty:
        return linked

    fixture_columns = ["source_id", "commence_time", "home_team", "away_team"]
    has_kickoff_confirmation = "local_kickoff" in fixtures.columns
    if has_kickoff_confirmation:
        fixture_columns.append("local_kickoff")
    fixture_rows = fixtures.loc[:, fixture_columns].copy()
    fixture_rows["kickoff_confirmed"] = (
        fixture_rows["local_kickoff"].notna()
        if has_kickoff_confirmation
        else True
    )
    fixture_rows["commence_time"] = pd.to_datetime(
        fixture_rows["commence_time"], errors="coerce", utc=True
    )
    fixture_rows["home_key"] = fixture_rows["home_team"].map(normalize_odds_team_key)
    fixture_rows["away_key"] = fixture_rows["away_team"].map(normalize_odds_team_key)

    for event in linked.drop_duplicates(["sport_key", "event_id"]).itertuples(index=False):
        home_key = normalize_odds_team_key(event.home_team)
        away_key = normalize_odds_team_key(event.away_team)
        commence_time = pd.to_datetime(event.commence_time, errors="coerce", utc=True)
        if not home_key or not away_key or pd.isna(commence_time):
            continue
        candidates = fixture_rows.loc[
            (
                (fixture_rows["home_key"] == home_key)
                & (fixture_rows["away_key"] == away_key)
            )
            | (
                (fixture_rows["home_key"] == away_key)
                & (fixture_rows["away_key"] == home_key)
            )
        ].copy()
        candidates["time_delta"] = (
            candidates["commence_time"] - commence_time
        ).abs()
        candidates = candidates.loc[
            candidates["time_delta"]
            <= candidates["kickoff_confirmed"].map(
                {
                    True: pd.Timedelta(hours=3),
                    False: pd.Timedelta(hours=36),
                }
            )
        ].sort_values("time_delta")
        if candidates.empty:
            continue
        if (
            len(candidates) > 1
            and candidates["time_delta"].iloc[0] == candidates["time_delta"].iloc[1]
        ):
            continue
        source_id = candidates["source_id"].iloc[0]
        event_mask = (
            (linked["sport_key"] == event.sport_key)
            & (linked["event_id"] == event.event_id)
        )
        linked.loc[event_mask, "source_id"] = source_id
    return linked


def link_odds_snapshots_to_fixtures(
    odds: pd.DataFrame,
    fixtures: pd.DataFrame,
) -> pd.DataFrame:
    linked = odds.copy()
    if linked.empty or fixtures.empty:
        return linked

    unmatched = linked["source_id"].isna()
    if not unmatched.any():
        return linked

    candidates = (
        linked.loc[
            unmatched,
            [
                "sport_key",
                "provider_event_id",
                "commence_time",
                "home_team",
                "away_team",
            ],
        ]
        .rename(columns={"provider_event_id": "event_id"})
        .reset_index(drop=True)
    )
    matched = link_odds_to_fixtures(candidates, fixtures)
    linked.loc[unmatched, "source_id"] = matched["source_id"].to_numpy()
    return linked


def sync_odds_fixture_links() -> tuple[int, int]:
    create_schema()
    snapshots = read_odds_snapshots()
    fixtures = read_fixtures()
    if snapshots.empty:
        return 0, 0
    linked = link_odds_snapshots_to_fixtures(snapshots, fixtures)
    if "snapshot_id" not in linked.columns:
        return 0, int(linked["source_id"].notna().sum())

    changed_mask = (
        linked["source_id"].fillna("")
        != snapshots["source_id"].fillna("")
    )
    changed_links = linked.loc[
        changed_mask,
        ["snapshot_id", "source_id"],
    ]
    updated = update_odds_snapshot_fixture_links(changed_links)
    matched = int(linked["source_id"].notna().sum())
    exact_times = linked.loc[
        linked["source_id"].notna()
        & linked["commence_time"].notna()
        & linked["retrieved_at"].notna(),
        ["source_id", "commence_time", "retrieved_at"],
    ].sort_values("retrieved_at", ascending=False)
    exact_times = exact_times.drop_duplicates("source_id", keep="first")
    kickoff_updates = exact_times.assign(
        local_kickoff=pd.to_datetime(
            exact_times["commence_time"], utc=True
        ).dt.tz_convert("America/Bogota")
    ).loc[:, ["source_id", "commence_time", "local_kickoff"]]
    update_fixture_kickoffs(kickoff_updates)
    return updated, matched


def refresh_odds(
    sport_key: str,
    *,
    region: str = "eu",
) -> tuple[pd.DataFrame, int, ApiUsage, int]:
    if "," in region:
        raise ValueError("Consulta una sola región por solicitud para controlar créditos.")
    create_schema()
    events, usage = fetch_odds(
        sport_key=sport_key,
        regions=region,
        markets="h2h",
        odds_format="decimal",
    )
    odds = normalize_odds(events)
    if odds.empty:
        return odds, 0, usage, 0
    odds = link_odds_to_fixtures(odds, read_fixtures())
    odds["retrieved_at"] = datetime.now(timezone.utc)
    saved = insert_odds_snapshots(odds)
    exact_times = odds.loc[
        odds["source_id"].notna() & odds["commence_time"].notna(),
        ["source_id", "commence_time"],
    ].drop_duplicates("source_id", keep="last")
    kickoff_updates = exact_times.assign(
        local_kickoff=pd.to_datetime(
            exact_times["commence_time"], utc=True
        ).dt.tz_convert("America/Bogota")
    ).loc[:, ["source_id", "commence_time", "local_kickoff"]]
    update_fixture_kickoffs(kickoff_updates)
    matched_events = int(
        odds.loc[odds["source_id"].notna(), ["sport_key", "event_id"]]
        .drop_duplicates()
        .shape[0]
    )
    return odds, saved, usage, matched_events


def refresh_match_news(
    source_id: str,
) -> tuple[pd.DataFrame, int, str]:
    create_schema()
    fixtures = read_fixtures()
    match = fixtures.loc[fixtures["source_id"] == source_id]
    if len(match) != 1:
        raise ValueError(f"No se encontró un fixture único para {source_id}.")
    fixture = match.iloc[0]
    articles, query = fetch_match_news(
        str(fixture["home_team"]),
        str(fixture["away_team"]),
    )
    if not articles:
        return pd.DataFrame(), 0, query

    now = datetime.now(timezone.utc)
    records = []
    for article in articles:
        article_key = hashlib.sha256(
            f"{source_id}\0{article['article_url']}".encode("utf-8")
        ).hexdigest()
        records.append(
            {
                **article,
                "article_key": article_key,
                "source_id": source_id,
                "search_query": query,
                "first_seen_at": now,
                "last_seen_at": now,
            }
        )
    saved = upsert_match_news(pd.DataFrame(records))
    return pd.DataFrame(articles), saved, query


def refresh_team_venues(
    *,
    limit: int = 20,
    retry_unmatched: bool = False,
) -> tuple[int, list[str], list[str], int]:
    """Enriquece un lote de equipos con estadio, coordenadas y elevación."""
    if limit < 1:
        raise ValueError("limit debe ser al menos 1.")
    create_schema()
    history = read_historical_matches()
    fixtures = read_fixtures()
    team_frames = []
    for frame in (history, fixtures):
        if frame.empty:
            continue
        team_frames.extend(
            [
                frame.loc[:, ["home_team_key", "home_team"]].rename(
                    columns={"home_team_key": "team_key", "home_team": "team_name"}
                ),
                frame.loc[:, ["away_team_key", "away_team"]].rename(
                    columns={"away_team_key": "team_key", "away_team": "team_name"}
                ),
            ]
        )
    if not team_frames:
        return 0, [], [], 0

    teams = (
        pd.concat(team_frames, ignore_index=True)
        .dropna(subset=["team_key", "team_name"])
        .groupby(["team_key", "team_name"], as_index=False)
        .size()
        .sort_values(
            ["team_key", "size", "team_name"],
            ascending=[True, False, True],
        )
        .drop_duplicates("team_key", keep="first")
        .loc[:, ["team_key", "team_name"]]
        .reset_index(drop=True)
    )
    existing = read_team_venues()
    if retry_unmatched:
        matched_keys = set(
            existing.loc[existing["status"] == "matched", "team_key"]
        )
    else:
        matched_keys = set(existing["team_key"])
    pending = teams.loc[~teams["team_key"].isin(matched_keys)]
    selected = pending.head(limit)

    records: list[dict[str, object]] = []
    unmatched: list[str] = []
    errors: list[str] = []
    for row in selected.itertuples(index=False):
        try:
            venue = fetch_team_venue(row.team_name)
        except VenueDataError as exc:
            errors.append(f"{row.team_name}: {exc}")
            break
        if venue is None:
            unmatched.append(row.team_name)
            records.append(
                {
                    "team_key": row.team_key,
                    "team_name": row.team_name,
                    "provider_team_id": None,
                    "venue_id": None,
                    "stadium_name": None,
                    "location": None,
                    "latitude": None,
                    "longitude": None,
                    "altitude_m": None,
                    "elevation_dataset": None,
                    "venue_source_url": None,
                    "elevation_source_url": None,
                    "status": "unmatched",
                }
            )
        else:
            records.append(
                {
                    "team_key": row.team_key,
                    "team_name": row.team_name,
                    **venue,
                    "status": "matched",
                }
            )

    saved = upsert_team_venues(pd.DataFrame(records)) if records else 0
    remaining = max(len(pending) - len(records), 0)
    return saved, unmatched, errors, remaining


def validate_history() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    matches = read_historical_matches()
    if matches.empty:
        raise ValueError("La base de datos no contiene resultados históricos.")
    coverage = (
        matches.groupby(["competition_key", "competition", "season"], as_index=False)
        .agg(
            matches=("source_id", "count"),
            first_match=("match_day", "min"),
            last_match=("match_day", "max"),
        )
        .sort_values(["competition_key", "season"])
        .reset_index(drop=True)
    )
    metric_frames: list[pd.DataFrame] = []
    prediction_frames: list[pd.DataFrame] = []
    skipped: dict[str, str] = {}
    for competition_key, competition_matches in matches.groupby(
        "competition_key", sort=True
    ):
        try:
            metrics, predictions = evaluate_competition(competition_matches)
        except ValueError as exc:
            skipped[str(competition_key)] = str(exc)
            continue
        metric_frames.append(metrics)
        prediction_frames.append(predictions)
    metrics = (
        pd.concat(metric_frames, ignore_index=True)
        if metric_frames
        else pd.DataFrame(
            columns=[
                "model",
                "competition_key",
                "competition",
                "split_method",
                "train_seasons",
                "test_seasons",
                "train_matches",
                "test_matches",
                "log_loss",
                "brier_score",
                "accuracy",
                "macro_f1",
            ]
        )
    )
    predictions = (
        pd.concat(prediction_frames, ignore_index=True)
        if prediction_frames
        else pd.DataFrame()
    )
    return coverage, metrics, predictions, skipped
