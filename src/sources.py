"""Fuentes de resultados históricos y fixtures gratuitos."""

from __future__ import annotations

import hashlib
import re
import time as time_module
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any, Iterable
from zoneinfo import ZoneInfo

import pandas as pd
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_DIR = PROJECT_ROOT / "data" / "source_snapshots"
OPENFOOTBALL_COMMIT = "f51b2dcf5e0fab9f0abd5206ab8c24a413e67277"
OPENFOOTBALL_BASE_URL = (
    "https://raw.githubusercontent.com/openfootball/south-america/"
    f"{OPENFOOTBALL_COMMIT}/colombia"
)
OPENFOOTBALL_CURRENT_BASE_URL = "https://raw.githubusercontent.com/openfootball"
OPENLIGADB_BASE_URL = "https://api.openligadb.de"
THESPORTSDB_BASE_URL = "https://www.thesportsdb.com/api/v1/json/123"
COLOMBIA_TIMEZONE = ZoneInfo("America/Bogota")
REQUEST_TIMEOUT = 30.0
OPENFOOTBALL_FIRST_SEASON = 2022

HISTORY_COLUMNS = (
    "source",
    "source_id",
    "competition_key",
    "competition",
    "season",
    "match_date",
    "match_day",
    "home_team",
    "away_team",
    "home_team_key",
    "away_team_key",
    "home_goals",
    "away_goals",
    "source_url",
)
FIXTURE_COLUMNS = (
    "source",
    "source_id",
    "competition_key",
    "competition",
    "season",
    "commence_time",
    "local_kickoff",
    "home_team",
    "away_team",
    "home_team_key",
    "away_team_key",
    "status",
    "matchday",
    "source_url",
)

HISTORICAL_OPENLIGADB_SOURCES = (
    ("uefa_champions_league", "UEFA Champions League", "champion1", 2023, 120),
    ("uefa_champions_league", "UEFA Champions League", "ucl24", 2024, 180),
    ("uefa_champions_league", "UEFA Champions League", "ucl", 2025, 180),
    ("uefa_champions_league", "UEFA Champions League", "ucl", 2026, 60),
    ("uefa_europa_league", "UEFA Europa League", "uel24", 2024, 180),
    ("uefa_europa_league", "UEFA Europa League", "uel2026", 2026, 60),
)

COLOMBIAN_LEAGUES = (
    ("4497", "Colombian Liga DIMAYOR", "colombia_primera_a"),
    ("4951", "Colombian Torneo DIMAYOR", "colombia_primera_b"),
    ("5183", "Copa Colombia", "colombia_cup"),
)
THESPORTSDB_OTHER_LEAGUES = (
    ("4346", "Major League Soccer", "usa_mls"),
)
THESPORTSDB_HISTORY_LEAGUES = (
    ("4497", "Colombian Liga DIMAYOR", "colombia_primera_a"),
    ("4951", "Colombian Torneo DIMAYOR", "colombia_primera_b"),
    ("5183", "Copa Colombia", "colombia_cup"),
    ("4346", "Major League Soccer", "usa_mls"),
)
OPENFOOTBALL_LEAGUES = (
    (
        "england_premier_league",
        "English Premier League",
        "england",
        "{season}/1-premierleague.txt",
        "Europe/London",
    ),
    (
        "france_ligue_1",
        "French Ligue 1",
        "france",
        "france/{season}_fr1.txt",
        "Europe/Paris",
    ),
    (
        "italy_serie_a",
        "Italian Serie A",
        "italy",
        "{season}/1-seriea.txt",
        "Europe/Rome",
    ),
    (
        "spain_la_liga",
        "Spanish La Liga",
        "espana",
        "{season}/1-liga.txt",
        "Europe/Madrid",
    ),
)

_DATE_LINE = re.compile(
    r"^\s*(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+"
    r"(?P<month>[A-Za-z]{3})\s+(?P<day>\d{1,2})(?:\s+(?P<year>\d{4}))?\s*$"
)
_FIXTURE_LINE = re.compile(
    r"^\s*(?:(?P<time>\d{1,2}:\d{2})\s+)?"
    r"(?P<home>.+?)\s+v\s+(?P<away>.+?)\s+"
    r"(?P<home_goals>\d{1,2})-(?P<away_goals>\d{1,2})(?P<suffix>.*)$"
)
_OPENFOOTBALL_RESULT_LINE = re.compile(
    r"^(?:(?P<time>\d{1,2}:\d{2})\s+)?"
    r"(?P<home>.+?)\s+(?P<home_goals>\d{1,2})-"
    r"(?P<away_goals>\d{1,2})(?:\s+\([^)]*\))?\s+"
    r"(?P<away>.+?)(?P<suffix>\s+(?:pen\.|a\.e\.t\.))?$",
    re.IGNORECASE,
)
_MONTHS = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}


class DataSourceError(RuntimeError):
    """Error de acceso o estructura inválida en una fuente de partidos."""


@dataclass(frozen=True)
class ColombiaParseReport:
    season: int
    declared_matches: int
    source_match_rows: int
    imported_matches: int
    unscored_matches: int
    excluded_knockout_results: int
    source_sha256: str


@dataclass(frozen=True)
class OpenLigaDBParseReport:
    competition_key: str
    competition: str
    season: int
    source_rows: int
    finished_rows: int
    imported_matches: int
    matches_without_after90_result: int
    inconsistent_match_ids: tuple[str, ...]


@dataclass(frozen=True)
class OpenFootballParseReport:
    competition_key: str
    competition: str
    season: str
    source_rows: int
    imported_matches: int
    upcoming_fixtures: int
    unscored_matches: int
    excluded_knockout_results: int
    source_sha256: str


def normalize_team_key(name: str) -> str:
    normalized = unicodedata.normalize("NFKD", " ".join(name.split()))
    ascii_name = "".join(char for char in normalized if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9]+", " ", ascii_name.casefold()).strip()


def parse_openfootball_season(
    text: str,
    season: int,
    source_sha256: str = "",
) -> tuple[pd.DataFrame, ColombiaParseReport]:
    """Normaliza una temporada Football.TXT de Colombia Primera A."""
    header = re.search(r"^= Colombia Primera A (\d{4})\s*$", text, re.MULTILINE)
    declared = re.search(r"^# Matches\s+(\d+)\s*$", text, re.MULTILINE)
    if header is None or int(header.group(1)) != season:
        raise DataSourceError(f"El archivo no corresponde a Colombia Primera A {season}.")
    if declared is None:
        raise DataSourceError(f"El archivo de {season} no declara cuántos partidos contiene.")

    current_day: date | None = None
    source_match_rows = 0
    unscored_matches = 0
    excluded_knockouts = 0
    rows: list[dict[str, Any]] = []

    for line in text.splitlines():
        date_match = _DATE_LINE.fullmatch(line)
        if date_match is not None:
            month = _MONTHS.get(date_match.group("month").casefold())
            if month is None:
                raise DataSourceError(f"Mes no reconocido en la fuente: {line.strip()!r}.")
            current_day = date(
                int(date_match.group("year") or season),
                month,
                int(date_match.group("day")),
            )
            continue
        if re.search(r"\s+v\s+", line) is None:
            continue

        source_match_rows += 1
        parsed = _FIXTURE_LINE.fullmatch(line)
        if parsed is None:
            if re.search(r"\d+-\d+", line) is not None:
                raise DataSourceError(f"No se pudo interpretar un resultado: {line.strip()!r}.")
            unscored_matches += 1
            continue
        if current_day is None:
            raise DataSourceError("Se encontró un partido antes de su encabezado de fecha.")

        suffix = parsed.group("suffix")
        if re.search(r"\bpen\.|\ba\.e\.t\.", suffix, re.IGNORECASE):
            excluded_knockouts += 1
            continue

        kickoff_text = parsed.group("time")
        kickoff_local = datetime.combine(
            current_day,
            time.fromisoformat(kickoff_text) if kickoff_text else time(12, 0),
            tzinfo=COLOMBIA_TIMEZONE,
        )
        home_team = " ".join(parsed.group("home").split())
        away_team = " ".join(parsed.group("away").split())
        home_key = normalize_team_key(home_team)
        away_key = normalize_team_key(away_team)
        rows.append(
            {
                "source": "openfootball",
                "source_id": (
                    f"openfootball:{season}:{current_day.isoformat()}:"
                    f"{home_key}:{away_key}"
                ),
                "competition_key": "colombia_primera_a",
                "competition": "Colombia Primera A",
                "season": str(season),
                "match_date": kickoff_local.astimezone(timezone.utc),
                "match_day": current_day,
                "home_team": home_team,
                "away_team": away_team,
                "home_team_key": home_key,
                "away_team_key": away_key,
                "home_goals": int(parsed.group("home_goals")),
                "away_goals": int(parsed.group("away_goals")),
                "source_url": (
                    f"{OPENFOOTBALL_BASE_URL}/{season}_co1.txt"
                ),
            }
        )

    declared_count = int(declared.group(1))
    if source_match_rows != declared_count:
        raise DataSourceError(
            f"El archivo de {season} declara {declared_count} partidos, "
            f"pero contiene {source_match_rows} filas."
        )
    frame = pd.DataFrame(rows, columns=HISTORY_COLUMNS)
    if frame["source_id"].duplicated().any():
        raise DataSourceError(f"Hay partidos duplicados en la temporada {season}.")
    if frame.empty:
        raise DataSourceError(f"No se pudieron cargar resultados de la temporada {season}.")

    report = ColombiaParseReport(
        season=season,
        declared_matches=declared_count,
        source_match_rows=source_match_rows,
        imported_matches=len(frame),
        unscored_matches=unscored_matches,
        excluded_knockout_results=excluded_knockouts,
        source_sha256=source_sha256,
    )
    return frame, report


def _save_snapshot(snapshot_dir: Path | None, filename: str, content: bytes) -> str:
    digest = hashlib.sha256(content).hexdigest()
    if snapshot_dir is not None:
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        path = snapshot_dir / filename
        if not path.exists():
            path.write_bytes(content)
    return digest


def _get_response(url: str) -> requests.Response:
    last_error: requests.RequestException | None = None
    for attempt in range(4):
        try:
            response = requests.get(url, timeout=REQUEST_TIMEOUT)
            if response.status_code == 429 and attempt < 3:
                retry_after = response.headers.get("Retry-After")
                try:
                    delay = float(retry_after) if retry_after else 2.0 * (attempt + 1)
                except ValueError:
                    delay = 2.0 * (attempt + 1)
                time_module.sleep(min(delay, 15.0))
                continue
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            last_error = exc
            if attempt < 3:
                time_module.sleep(2.0 * (attempt + 1))
                continue
    raise DataSourceError(
        f"No se pudo consultar la fuente {url}: {last_error}"
    )


def fetch_colombia_history(
    seasons: tuple[int, ...] = (2023, 2024, 2025),
    snapshot_dir: Path | None = SNAPSHOT_DIR,
) -> tuple[pd.DataFrame, list[ColombiaParseReport]]:
    frames: list[pd.DataFrame] = []
    reports: list[ColombiaParseReport] = []
    for season in seasons:
        url = f"{OPENFOOTBALL_BASE_URL}/{season}_co1.txt"
        response = _get_response(url)
        digest = _save_snapshot(
            snapshot_dir,
            f"colombia_primera_a_{season}_{OPENFOOTBALL_COMMIT}.txt",
            response.content,
        )
        try:
            text = response.content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DataSourceError(f"El archivo de Colombia {season} no es UTF-8.") from exc
        frame, report = parse_openfootball_season(text, season, digest)
        frames.append(frame)
        reports.append(report)
    return pd.concat(frames, ignore_index=True), reports


def _openfootball_season_name(start_year: int) -> str:
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def _openfootball_source_url(repository: str, relative_path: str) -> str:
    return f"{OPENFOOTBALL_CURRENT_BASE_URL}/{repository}/master/{relative_path}"


def _parse_openfootball_season_data(
    text: str,
    *,
    competition_key: str,
    competition: str,
    season: str,
    source_url: str,
    timezone_name: str,
    now: datetime | None = None,
    source_sha256: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame, OpenFootballParseReport]:
    if not isinstance(text, str) or not text.strip():
        raise DataSourceError(f"OpenFootball devolvió un archivo vacío: {source_url}.")
    if not isinstance(timezone_name, str) or not timezone_name:
        raise ValueError("La zona horaria del torneo debe ser texto.")

    start_year = int(season[:4])
    header = re.search(r"^=\s+.+?\s+\d{4}[/-]\d{2,4}\s*$", text, re.MULTILINE)
    declared = re.search(r"^# Matches\s+(\d+)\s*$", text, re.MULTILINE)
    if header is None or declared is None:
        raise DataSourceError(
            f"OpenFootball no devolvió encabezado de temporada válido: {source_url}."
        )

    cutoff = pd.Timestamp(now or datetime.now(timezone.utc))
    if cutoff.tzinfo is None:
        raise ValueError("now debe incluir zona horaria.")
    cutoff = cutoff.tz_convert("UTC")
    local_timezone = ZoneInfo(timezone_name)
    current_day: date | None = None
    current_year = start_year
    last_month: int | None = None
    current_matchday = ""
    source_rows = 0
    unscored_matches = 0
    excluded_knockouts = 0
    history_rows: list[dict[str, Any]] = []
    fixture_rows: list[dict[str, Any]] = []

    for line in text.splitlines():
        date_match = _DATE_LINE.fullmatch(line)
        if date_match is not None:
            month = _MONTHS.get(date_match.group("month").casefold())
            if month is None:
                raise DataSourceError(
                    f"Mes no reconocido en OpenFootball: {line.strip()!r}."
                )
            explicit_year = date_match.group("year")
            if explicit_year is not None:
                current_year = int(explicit_year)
            elif last_month is not None and last_month - month > 6:
                current_year += 1
            try:
                current_day = date(current_year, month, int(date_match.group("day")))
            except ValueError as exc:
                raise DataSourceError(
                    f"Fecha inválida en OpenFootball: {line.strip()!r}."
                ) from exc
            last_month = month
            continue

        matchday_match = re.search(r"\bmatchday\s+(\d+)\b", line, re.IGNORECASE)
        if matchday_match is not None:
            current_matchday = f"Matchday {matchday_match.group(1)}"
            continue
        result_line = _OPENFOOTBALL_RESULT_LINE.fullmatch(line.strip())
        has_v_separator = re.search(r"\s+v\s+", line) is not None
        if not has_v_separator and result_line is None:
            continue
        source_rows += 1

        kickoff_time: time | None = None
        home_goals: int | None = None
        away_goals: int | None = None
        suffix = ""
        if result_line is not None and not has_v_separator:
            home_team = result_line.group("home").strip()
            away_part = result_line.group("away").strip()
            home_goals = int(result_line.group("home_goals"))
            away_goals = int(result_line.group("away_goals"))
            suffix = result_line.group("suffix") or ""
            if result_line.group("time"):
                kickoff_time = time.fromisoformat(result_line.group("time"))
        else:
            match_parts = re.split(r"\s+v\s+", line.strip(), maxsplit=1)
            if len(match_parts) != 2:
                raise DataSourceError(
                    f"No se pudo interpretar un partido de OpenFootball: {line.strip()!r}."
                )
            home_part = match_parts[0]
            time_match = re.match(
                r"^(?P<time>\d{1,2}:\d{2})\s+(?P<team>.+)$",
                home_part,
            )
            home_team = home_part
            if time_match is not None:
                try:
                    kickoff_time = time.fromisoformat(time_match.group("time"))
                except ValueError as exc:
                    raise DataSourceError(
                        f"Hora inválida en OpenFootball: {line.strip()!r}."
                    ) from exc
                home_team = time_match.group("team")
            away_part = match_parts[1].strip()
            score_match = re.search(
                r"\s+(?P<home_goals>\d{1,2})-(?P<away_goals>\d{1,2})"
                r"(?P<suffix>.*)$",
                away_part,
            )
            if score_match is not None:
                home_goals = int(score_match.group("home_goals"))
                away_goals = int(score_match.group("away_goals"))
                suffix = score_match.group("suffix")
                away_part = away_part[: score_match.start()].strip()
        if not home_team.strip() or not away_part:
            raise DataSourceError(
                f"OpenFootball devolvió un equipo vacío: {line.strip()!r}."
            )
        if current_day is None:
            raise DataSourceError(
                "OpenFootball contiene un partido antes de su encabezado de fecha."
            )

        kickoff_local = datetime.combine(
            current_day,
            kickoff_time or time(12, 0),
            tzinfo=local_timezone,
        )
        kickoff_utc = kickoff_local.astimezone(timezone.utc)
        home_name = " ".join(home_team.split())
        away_name = " ".join(away_part.split())
        home_key = normalize_team_key(home_name)
        away_key = normalize_team_key(away_name)
        source_id = (
            f"openfootball:{competition_key}:{season}:"
            f"{current_day.isoformat()}:{home_key}:{away_key}"
        )

        if home_goals is not None:
            if re.search(r"\b(?:pen\.|a\.e\.t\.)", suffix, re.IGNORECASE):
                excluded_knockouts += 1
            else:
                history_rows.append(
                    {
                        "source": "openfootball",
                        "source_id": source_id,
                        "competition_key": competition_key,
                        "competition": competition,
                        "season": season,
                        "match_date": kickoff_utc,
                        "match_day": current_day,
                        "home_team": home_name,
                        "away_team": away_name,
                        "home_team_key": home_key,
                        "away_team_key": away_key,
                        "home_goals": home_goals,
                        "away_goals": away_goals,
                        "source_url": source_url,
                    }
                )
        else:
            unscored_matches += 1

        bogota_match_day = cutoff.tz_convert(COLOMBIA_TIMEZONE).date()
        is_upcoming = (
            current_day >= bogota_match_day
            if kickoff_time is None
            else kickoff_utc > cutoff.to_pydatetime()
        )
        if is_upcoming:
            fixture_rows.append(
                {
                    "source": "openfootball",
                    "source_id": source_id,
                    "competition_key": competition_key,
                    "competition": competition,
                    "season": season,
                    "commence_time": kickoff_utc,
                    "local_kickoff": kickoff_local if kickoff_time is not None else None,
                    "home_team": home_name,
                    "away_team": away_name,
                    "home_team_key": home_key,
                    "away_team_key": away_key,
                    "status": "scheduled",
                    "matchday": current_matchday,
                    "source_url": source_url,
                }
            )

    if source_rows != int(declared.group(1)):
        raise DataSourceError(
            f"{source_url} declara {declared.group(1)} partidos, "
            f"pero contiene {source_rows}."
        )
    history = pd.DataFrame(history_rows, columns=HISTORY_COLUMNS)
    fixtures = pd.DataFrame(fixture_rows, columns=FIXTURE_COLUMNS)
    if history["source_id"].duplicated().any() or fixtures["source_id"].duplicated().any():
        raise DataSourceError(f"OpenFootball devolvió IDs duplicados desde {source_url}.")

    report = OpenFootballParseReport(
        competition_key=competition_key,
        competition=competition,
        season=season,
        source_rows=source_rows,
        imported_matches=len(history),
        upcoming_fixtures=len(fixtures),
        unscored_matches=unscored_matches,
        excluded_knockout_results=excluded_knockouts,
        source_sha256=source_sha256,
    )
    return history, fixtures, report


def _fetch_openfootball_season(
    *,
    competition_key: str,
    competition: str,
    repository: str,
    path_template: str,
    timezone_name: str,
    start_year: int,
    now: datetime | None = None,
    snapshot_dir: Path | None = SNAPSHOT_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, OpenFootballParseReport]:
    season = _openfootball_season_name(start_year)
    relative_path = path_template.format(season=season)
    url = _openfootball_source_url(repository, relative_path)
    response = _get_response(url)
    digest = _save_snapshot(
        snapshot_dir,
        f"openfootball_{competition_key}_{season}_{datetime.now(timezone.utc):%Y%m%d}.txt",
        response.content,
    )
    try:
        text = response.content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DataSourceError(f"El archivo OpenFootball no es UTF-8: {url}.") from exc
    return _parse_openfootball_season_data(
        text,
        competition_key=competition_key,
        competition=competition,
        season=season,
        source_url=url,
        timezone_name=timezone_name,
        now=now,
        source_sha256=digest,
    )


def fetch_openfootball_history(
    *,
    snapshot_dir: Path | None = SNAPSHOT_DIR,
    now: datetime | None = None,
) -> tuple[pd.DataFrame, list[OpenFootballParseReport]]:
    cutoff = pd.Timestamp(now or datetime.now(timezone.utc))
    if cutoff.tzinfo is None:
        raise ValueError("now debe incluir zona horaria.")
    current_start_year = cutoff.year if cutoff.month >= 7 else cutoff.year - 1
    frames: list[pd.DataFrame] = []
    reports: list[OpenFootballParseReport] = []
    for (
        competition_key,
        competition,
        repository,
        path_template,
        timezone_name,
    ) in OPENFOOTBALL_LEAGUES:
        for start_year in range(OPENFOOTBALL_FIRST_SEASON, current_start_year + 1):
            history, _, report = _fetch_openfootball_season(
                competition_key=competition_key,
                competition=competition,
                repository=repository,
                path_template=path_template,
                timezone_name=timezone_name,
                start_year=start_year,
                now=now,
                snapshot_dir=snapshot_dir,
            )
            frames.append(history)
            reports.append(report)
    return pd.concat(frames, ignore_index=True), reports


def _parse_utc(value: Any, label: str) -> pd.Timestamp:
    timestamp = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(timestamp):
        raise DataSourceError(f"Fecha inválida para {label}: {value!r}.")
    return timestamp


def parse_openligadb_history(
    payload: Any,
    *,
    competition_key: str,
    competition: str,
    season: int,
    source_url: str,
) -> tuple[pd.DataFrame, OpenLigaDBParseReport]:
    if not isinstance(payload, list):
        raise DataSourceError(f"OpenLigaDB devolvió una lista inválida para {source_url}.")

    rows: list[dict[str, Any]] = []
    finished_rows = 0
    missing_after90 = 0
    inconsistent_match_ids: list[str] = []
    for match in payload:
        if not isinstance(match, dict) or match.get("matchIsFinished") is not True:
            continue
        finished_rows += 1
        results = match.get("matchResults")
        if not isinstance(results, list):
            raise DataSourceError("OpenLigaDB devolvió resultados con formato inválido.")
        final_scores = [
            result
            for result in results
            if isinstance(result, dict)
            and result.get("resultTypeKind") == "After90Minutes"
        ]
        if not final_scores:
            missing_after90 += 1
            continue
        scores = {
            (result.get("pointsTeam1"), result.get("pointsTeam2"))
            for result in final_scores
        }
        if len(scores) != 1:
            inconsistent_match_ids.append(str(match.get("matchID", "sin-id")))
            continue
        home_goals, away_goals = next(iter(scores))
        if (
            isinstance(home_goals, bool)
            or isinstance(away_goals, bool)
            or not isinstance(home_goals, int)
            or not isinstance(away_goals, int)
            or home_goals < 0
            or away_goals < 0
        ):
            raise DataSourceError(
                f"OpenLigaDB devolvió goles inválidos para {match.get('matchID')!r}."
            )
        home = match.get("team1")
        away = match.get("team2")
        if not isinstance(home, dict) or not isinstance(away, dict):
            raise DataSourceError("OpenLigaDB devolvió equipos con formato inválido.")
        home_team = str(home.get("teamName") or "").strip()
        away_team = str(away.get("teamName") or "").strip()
        source_id = match.get("matchID")
        if not home_team or not away_team or source_id is None:
            raise DataSourceError("OpenLigaDB devolvió un partido sin ID o sin equipos.")

        match_date = _parse_utc(match.get("matchDateTimeUTC"), str(source_id))
        home_team_id = home.get("teamId")
        away_team_id = away.get("teamId")
        rows.append(
            {
                "source": "openligadb",
                "source_id": f"openligadb:{source_id}",
                "competition_key": competition_key,
                "competition": competition,
                "season": str(season),
                "match_date": match_date.to_pydatetime(),
                "match_day": match_date.date(),
                "home_team": home_team,
                "away_team": away_team,
                "home_team_key": (
                    f"openligadb-team:{home_team_id}"
                    if home_team_id is not None
                    else normalize_team_key(home_team)
                ),
                "away_team_key": (
                    f"openligadb-team:{away_team_id}"
                    if away_team_id is not None
                    else normalize_team_key(away_team)
                ),
                "home_goals": home_goals,
                "away_goals": away_goals,
                "source_url": source_url,
            }
        )

    frame = pd.DataFrame(rows, columns=HISTORY_COLUMNS)
    if frame["source_id"].duplicated().any():
        raise DataSourceError(f"OpenLigaDB devolvió IDs duplicados desde {source_url}.")
    report = OpenLigaDBParseReport(
        competition_key=competition_key,
        competition=competition,
        season=season,
        source_rows=len(payload),
        finished_rows=finished_rows,
        imported_matches=len(frame),
        matches_without_after90_result=missing_after90,
        inconsistent_match_ids=tuple(inconsistent_match_ids),
    )
    return frame, report


def fetch_openligadb_history(
    *,
    competition_key: str,
    competition: str,
    shortcut: str,
    season: int,
    minimum_matches: int,
    snapshot_dir: Path | None = SNAPSHOT_DIR,
) -> tuple[pd.DataFrame, OpenLigaDBParseReport]:
    url = f"{OPENLIGADB_BASE_URL}/getmatchdata/{shortcut}/{season}"
    response = _get_response(url)
    digest = _save_snapshot(
        snapshot_dir,
        f"openligadb_{shortcut}_{season}_{datetime.now(timezone.utc):%Y%m%d}.json",
        response.content,
    )
    try:
        payload = response.json()
    except requests.JSONDecodeError as exc:
        raise DataSourceError(f"OpenLigaDB devolvió JSON inválido desde {url}.") from exc
    frame, report = parse_openligadb_history(
        payload,
        competition_key=competition_key,
        competition=competition,
        season=season,
        source_url=url,
    )
    if len(frame) < minimum_matches:
        raise DataSourceError(
            f"Datos insuficientes para {competition} {season}: "
            f"{len(frame)} partidos válidos; se esperaban al menos {minimum_matches}. "
            f"SHA-256 de la respuesta: {digest}."
        )
    return frame, report


def fetch_historical_matches(
    snapshot_dir: Path | None = SNAPSHOT_DIR,
) -> tuple[
    pd.DataFrame,
    list[ColombiaParseReport],
    list[OpenLigaDBParseReport],
    list[OpenFootballParseReport],
]:
    colombia, reports = fetch_colombia_history(snapshot_dir=snapshot_dir)
    openfootball_history, openfootball_reports = fetch_openfootball_history(
        snapshot_dir=snapshot_dir,
    )
    frames = [colombia, openfootball_history]
    thesportsdb_history = fetch_thesportsdb_history(
        cutoff=pd.Timestamp(datetime.now(timezone.utc)),
        snapshot_dir=snapshot_dir,
    )
    if not thesportsdb_history.empty:
        frames.append(thesportsdb_history)
    openligadb_reports: list[OpenLigaDBParseReport] = []
    for key, label, shortcut, season, minimum in HISTORICAL_OPENLIGADB_SOURCES:
        history, report = fetch_openligadb_history(
            competition_key=key,
            competition=label,
            shortcut=shortcut,
            season=season,
            minimum_matches=minimum,
            snapshot_dir=snapshot_dir,
        )
        frames.append(history)
        openligadb_reports.append(report)
    history = pd.concat(frames, ignore_index=True)
    if history["source_id"].duplicated().any():
        raise DataSourceError("El historial combinado contiene IDs de origen duplicados.")
    if history[["home_team_key", "away_team_key"]].isna().any().any():
        raise DataSourceError("El historial combinado contiene equipos sin clave.")
    return history, reports, openligadb_reports, openfootball_reports


def _parse_local_kickoff(event: dict[str, Any]) -> datetime | None:
    local_time = event.get("strTimeLocal")
    local_date = event.get("dateEvent")
    if not isinstance(local_time, str) or not local_time.strip():
        return None
    if not isinstance(local_date, str) or not local_date.strip():
        return None
    try:
        local_value = datetime.fromisoformat(f"{local_date}T{local_time}")
    except ValueError as exc:
        raise DataSourceError(
            f"Hora local inválida en TheSportsDB para {event.get('idEvent')!r}."
        ) from exc
    return local_value.replace(tzinfo=COLOMBIA_TIMEZONE)


def _parse_thesportsdb_kickoff(
    event: dict[str, Any],
    competition_key: str,
) -> tuple[pd.Timestamp, datetime | None]:
    source_id = str(event.get("idEvent") or "sin-id")
    if competition_key in {
        "colombia_primera_a",
        "colombia_primera_b",
        "colombia_cup",
    }:
        local_date = event.get("dateEventLocal") or event.get("dateEvent")
        local_time = event.get("strTimeLocal") or event.get("strTime")
        if isinstance(local_date, str) and local_date.strip() and isinstance(local_time, str) and local_time.strip():
            try:
                local_value = datetime.fromisoformat(
                    f"{local_date.strip()}T{local_time.strip()}"
                ).replace(tzinfo=COLOMBIA_TIMEZONE)
            except ValueError as exc:
                raise DataSourceError(
                    f"Hora local inválida en TheSportsDB para {source_id!r}."
                ) from exc
            return pd.Timestamp(local_value.astimezone(timezone.utc)), local_value

    kickoff = _parse_utc(
        event.get("strTimestamp"),
        source_id,
    )
    return kickoff, kickoff.to_pydatetime()


def _openligadb_current_candidates(
    competition_key: str,
    competition: str,
    season: int,
    now: pd.Timestamp,
) -> list[dict[str, Any]]:
    available_url = f"{OPENLIGADB_BASE_URL}/getavailableleagues/{season}"
    response = _get_response(available_url)
    try:
        available = response.json()
    except requests.JSONDecodeError as exc:
        raise DataSourceError("OpenLigaDB devolvió un listado de ligas inválido.") from exc
    if not isinstance(available, list):
        raise DataSourceError("OpenLigaDB devolvió un listado de ligas con formato inválido.")

    keyword = "champions league" if competition_key == "uefa_champions_league" else "europa league"
    candidates = [
        item
        for item in available
        if isinstance(item, dict)
        and str(item.get("leagueSeason")) == str(season)
        and keyword in str(item.get("leagueName", "")).casefold()
        and isinstance(item.get("leagueShortcut"), str)
    ]
    payloads: list[tuple[int, str, list[dict[str, Any]]]] = []
    shortcuts = sorted({item["leagueShortcut"] for item in candidates})
    for shortcut in shortcuts:
        url = f"{OPENLIGADB_BASE_URL}/getmatchdata/{shortcut}/{season}"
        match_response = _get_response(url)
        try:
            payload = match_response.json()
        except requests.JSONDecodeError as exc:
            raise DataSourceError(f"OpenLigaDB devolvió JSON inválido desde {url}.") from exc
        if not isinstance(payload, list):
            raise DataSourceError(f"OpenLigaDB devolvió un calendario inválido desde {url}.")
        payloads.append((len(payload), url, payload))

    payloads.sort(key=lambda item: (item[0], item[1]), reverse=True)
    if not payloads or payloads[0][0] == 0:
        return []

    _, source_url, payload = payloads[0]
    rows: list[dict[str, Any]] = []
    for match in payload:
        if not isinstance(match, dict):
            raise DataSourceError("OpenLigaDB devolvió un partido con formato inválido.")
        kickoff = _parse_utc(match.get("matchDateTimeUTC"), str(match.get("matchID")))
        if kickoff <= now:
            continue
        home = match.get("team1")
        away = match.get("team2")
        if not isinstance(home, dict) or not isinstance(away, dict):
            raise DataSourceError("OpenLigaDB devolvió equipos con formato inválido.")
        home_name = str(home.get("teamName") or "").strip()
        away_name = str(away.get("teamName") or "").strip()
        if not home_name or not away_name or match.get("matchID") is None:
            raise DataSourceError("OpenLigaDB devolvió un fixture sin ID o sin equipos.")
        local_value = match.get("matchDateTime")
        local_kickoff = None
        if local_value:
            parsed_local = pd.to_datetime(local_value, errors="coerce")
            if pd.notna(parsed_local):
                local_kickoff = parsed_local.to_pydatetime()
        group = match.get("group")
        rows.append(
            {
                "source": "openligadb",
                "source_id": f"openligadb:{match['matchID']}",
                "competition_key": competition_key,
                "competition": competition,
                "season": str(season),
                "commence_time": kickoff.to_pydatetime(),
                "local_kickoff": local_kickoff,
                "home_team": home_name,
                "away_team": away_name,
                "home_team_key": (
                    f"openligadb-team:{home['teamId']}"
                    if home.get("teamId") is not None
                    else normalize_team_key(home_name)
                ),
                "away_team_key": (
                    f"openligadb-team:{away['teamId']}"
                    if away.get("teamId") is not None
                    else normalize_team_key(away_name)
                ),
                "status": "scheduled",
                "matchday": str(group.get("groupName", "")) if isinstance(group, dict) else "",
                "source_url": source_url,
            }
        )
    return rows


def _fetch_thesportsdb_fixtures(
    now: pd.Timestamp,
    league_ids: Iterable[str] | None = None,
    competition_keys: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    selected_additional_ids = (
        {str(league_id) for league_id in league_ids}
        if league_ids is not None
        else None
    )
    leagues = list(COLOMBIAN_LEAGUES)
    if selected_additional_ids is None:
        leagues.extend(THESPORTSDB_OTHER_LEAGUES)
    else:
        leagues.extend(
            league
            for league in THESPORTSDB_OTHER_LEAGUES
            if league[0] in selected_additional_ids
        )
    if competition_keys is not None:
        selected_keys = {str(key) for key in competition_keys}
        leagues = [
            league
            for league in leagues
            if league[2] in selected_keys
        ]
    for league_id, label, competition_key in leagues:
        url = f"{THESPORTSDB_BASE_URL}/eventsnextleague.php?id={league_id}"
        try:
            response = _get_response(url)
        except DataSourceError as exc:
            if "429" in str(exc):
                continue
            raise
        try:
            payload = response.json()
        except requests.JSONDecodeError as exc:
            raise DataSourceError(f"TheSportsDB devolvió JSON inválido desde {url}.") from exc
        if not isinstance(payload, dict):
            raise DataSourceError(f"TheSportsDB devolvió una respuesta inválida desde {url}.")
        events = payload.get("events")
        if events is None:
            continue
        if not isinstance(events, list):
            raise DataSourceError(f"TheSportsDB devolvió eventos con formato inválido desde {url}.")
        for event in events:
            if not isinstance(event, dict):
                raise DataSourceError("TheSportsDB devolvió un fixture con formato inválido.")
            kickoff, local_kickoff = _parse_thesportsdb_kickoff(
                event,
                competition_key,
            )
            if kickoff <= now:
                continue
            home_name = str(event.get("strHomeTeam") or "").strip()
            away_name = str(event.get("strAwayTeam") or "").strip()
            source_id = event.get("idEvent")
            if not source_id or not home_name or not away_name:
                raise DataSourceError("TheSportsDB devolvió un fixture sin ID o equipos.")
            rows.append(
                {
                    "source": "thesportsdb",
                    "source_id": f"thesportsdb:{source_id}",
                    "competition_key": competition_key,
                    "competition": label,
                    "season": str(event.get("strSeason") or ""),
                    "commence_time": kickoff.to_pydatetime(),
                    "local_kickoff": local_kickoff,
                    "home_team": home_name,
                    "away_team": away_name,
                    "home_team_key": normalize_team_key(home_name),
                    "away_team_key": normalize_team_key(away_name),
                    "status": str(event.get("strStatus") or "scheduled"),
                    "matchday": str(event.get("intRound") or ""),
                    "source_url": url,
                }
            )
    return rows


def parse_thesportsdb_history(
    payload: Any,
    *,
    league_id: str,
    competition_key: str,
    competition: str,
    requested_season: str,
    source_url: str,
) -> pd.DataFrame:
    if not isinstance(payload, dict):
        raise DataSourceError(
            f"TheSportsDB devolvió una respuesta inválida desde {source_url}."
        )
    events = payload.get("events")
    if events is None:
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    if not isinstance(events, list):
        raise DataSourceError(
            f"TheSportsDB devolvió eventos con formato inválido desde {source_url}."
        )

    rows: list[dict[str, Any]] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        home_goals = event.get("intHomeScore")
        away_goals = event.get("intAwayScore")
        if (
            isinstance(home_goals, bool)
            or isinstance(away_goals, bool)
            or not isinstance(home_goals, int)
            or not isinstance(away_goals, int)
            or home_goals < 0
            or away_goals < 0
        ):
            continue
        home_name = str(event.get("strHomeTeam") or "").strip()
        away_name = str(event.get("strAwayTeam") or "").strip()
        source_id = event.get("idEvent")
        kickoff_value = event.get("strTimestamp") or event.get("dateEvent")
        if not source_id or not home_name or not away_name or not kickoff_value:
            continue
        match_date = _parse_utc(kickoff_value, str(source_id))
        season = str(event.get("strSeason") or requested_season)
        rows.append(
            {
                "source": "thesportsdb",
                "source_id": f"thesportsdb:{source_id}",
                "competition_key": competition_key,
                "competition": competition,
                "season": season,
                "match_date": match_date.to_pydatetime(),
                "match_day": match_date.date(),
                "home_team": home_name,
                "away_team": away_name,
                "home_team_key": normalize_team_key(home_name),
                "away_team_key": normalize_team_key(away_name),
                "home_goals": home_goals,
                "away_goals": away_goals,
                "source_url": source_url,
            }
        )

    frame = pd.DataFrame(rows, columns=HISTORY_COLUMNS)
    if frame["source_id"].duplicated().any():
        raise DataSourceError(
            f"TheSportsDB devolvió IDs duplicados desde {source_url}."
        )
    return frame


def fetch_thesportsdb_history(
    *,
    cutoff: pd.Timestamp,
    snapshot_dir: Path | None = SNAPSHOT_DIR,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    current_start_year = cutoff.year if cutoff.month >= 7 else cutoff.year - 1
    season_candidates: tuple[str, ...] = tuple(
        str(season)
        for season in range(max(2022, current_start_year - 4), current_start_year + 1)
    )
    for league_id, competition, competition_key in THESPORTSDB_HISTORY_LEAGUES:
        league_frames: list[pd.DataFrame] = []
        for requested_season in season_candidates:
            url = (
                f"{THESPORTSDB_BASE_URL}/eventsseason.php?"
                f"id={league_id}&s={requested_season}"
            )
            try:
                response = _get_response(url)
            except DataSourceError as exc:
                if "429" in str(exc) or "1015" in str(exc):
                    continue
                continue
            _save_snapshot(
                snapshot_dir,
                (
                    f"thesportsdb_{competition_key}_{requested_season}_"
                    f"{datetime.now(timezone.utc):%Y%m%d}.json"
                ),
                response.content,
            )
            try:
                payload = response.json()
            except requests.JSONDecodeError:
                continue
            try:
                frame = parse_thesportsdb_history(
                    payload,
                    league_id=league_id,
                    competition_key=competition_key,
                    competition=competition,
                    requested_season=requested_season,
                    source_url=url,
                )
            except DataSourceError:
                continue
            if not frame.empty:
                league_frames.append(frame)

        if league_frames:
            league_history = pd.concat(league_frames, ignore_index=True)
            league_history = league_history.drop_duplicates("source_id")
            if len(league_history) >= 50:
                frames.append(league_history)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=HISTORY_COLUMNS)


def fetch_upcoming_fixtures(
    now: datetime | None = None,
    thesportsdb_league_ids: Iterable[str] | None = None,
    competition_keys: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Lee fixtures disponibles en las ligas configuradas posteriores al instante indicado."""
    cutoff = pd.Timestamp(now or datetime.now(timezone.utc))
    if cutoff.tzinfo is None:
        raise ValueError("now debe incluir zona horaria.")
    cutoff = cutoff.tz_convert("UTC")
    season = cutoff.year

    rows: list[dict[str, Any]] = []
    current_start_year = cutoff.year if cutoff.month >= 7 else cutoff.year - 1
    selected_keys = (
        {str(key) for key in competition_keys}
        if competition_keys is not None
        else None
    )
    for (
        competition_key,
        competition,
        repository,
        path_template,
        timezone_name,
    ) in OPENFOOTBALL_LEAGUES:
        if selected_keys is not None and competition_key not in selected_keys:
            continue
        _, fixtures, _ = _fetch_openfootball_season(
            competition_key=competition_key,
            competition=competition,
            repository=repository,
            path_template=path_template,
            timezone_name=timezone_name,
            start_year=current_start_year,
            now=cutoff.to_pydatetime(),
        )
        rows.extend(fixtures.to_dict("records"))

    if selected_keys is None or "uefa_champions_league" in selected_keys:
        rows.extend(
            _openligadb_current_candidates(
                "uefa_champions_league",
                "UEFA Champions League",
                season,
                cutoff,
            )
        )
    if selected_keys is None or "uefa_europa_league" in selected_keys:
        rows.extend(
            _openligadb_current_candidates(
                "uefa_europa_league",
                "UEFA Europa League",
                season,
                cutoff,
            )
        )
    rows.extend(
        _fetch_thesportsdb_fixtures(
            cutoff,
            league_ids=thesportsdb_league_ids,
            competition_keys=selected_keys,
        )
    )

    fixtures = pd.DataFrame(rows, columns=FIXTURE_COLUMNS)
    if fixtures["source_id"].duplicated().any():
        raise DataSourceError("La consulta de fixtures devolvió IDs duplicados.")
    return fixtures.sort_values(
        ["commence_time", "competition_key", "home_team"], ignore_index=True
    )
