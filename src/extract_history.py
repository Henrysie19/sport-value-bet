"""Extracción y normalización de resultados históricos de FBref."""

from __future__ import annotations

import math
import os
import re
import unicodedata
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv


FBREF_LEAGUE = "INT-Champions League"
DEFAULT_SEASONS = ("2023-24", "2024-25", "2025-26")
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOCCERDATA_DIR = PROJECT_ROOT / ".soccerdata"
HISTORY_COLUMNS = (
    "competition",
    "match_date",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
)
TEAM_NAME_MAPPING = {
    "Bayern Munich": "Bayern Munich",
    "Bayern München": "Bayern Munich",
    "FC Bayern": "Bayern Munich",
    "FC Bayern München": "Bayern Munich",
    "Internazionale": "Inter",
    "Inter Milan": "Inter",
}

_REQUIRED_FBREF_COLUMNS = (
    "league",
    "season",
    "team",
    "game",
    "date",
    "venue",
    "gf",
    "ga",
    "opponent",
)


def fetch_fbref_history(
    league: str | None = None,
    seasons: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Descarga el historial de los equipos del torneo indicado desde FBref.

    FBref devuelve sus calendarios de partidos por equipo para todas las
    competiciones de la temporada seleccionada. `league` selecciona el grupo
    de equipos a consultar y se conserva como ámbito del modelo en `competition`.
    """
    load_dotenv(dotenv_path=ENV_FILE)
    sport = os.getenv("HISTORY_SPORT", "football").strip().lower()
    source = os.getenv("HISTORY_SOURCE", "fbref").strip().lower()
    selected_league = (league or os.getenv("HISTORY_LEAGUE", FBREF_LEAGUE)).strip()
    season_values = seasons
    if season_values is None:
        configured_seasons = os.getenv("HISTORY_SEASONS")
        season_values = (
            tuple(part.strip() for part in configured_seasons.split(",") if part.strip())
            if configured_seasons
            else DEFAULT_SEASONS
        )
    selected_seasons = tuple(str(season).strip() for season in season_values)
    if sport != "football" or source != "fbref":
        raise ValueError(
            "Esta extracción solo admite HISTORY_SPORT=football y HISTORY_SOURCE=fbref."
        )
    if not selected_league:
        raise ValueError("HISTORY_LEAGUE no puede estar vacío.")
    if not selected_seasons or any(not season for season in selected_seasons):
        raise ValueError("HISTORY_SEASONS debe incluir al menos una temporada.")

    try:
        os.environ.setdefault("SOCCERDATA_DIR", str(SOCCERDATA_DIR))
        import soccerdata as sd
    except ImportError as exc:
        raise RuntimeError(
            "Falta soccerdata. Instálalo con `uv sync` desde sport_value_bet."
        ) from exc

    if selected_league not in sd.FBref.available_leagues():
        raise RuntimeError(
            f"La configuración activa de soccerdata no incluye {selected_league!r}. "
            "Revisa HISTORY_LEAGUE y el mapeo personalizado de .soccerdata/config."
        )
    fbref = sd.FBref(leagues=selected_league, seasons=list(selected_seasons))
    try:
        schedule = fbref.read_team_match_stats(stat_type="schedule")
    except ValueError as exc:
        if str(exc) == "No objects to concatenate":
            raise RuntimeError(
                "FBref no devolvió temporadas para esa competición. Comprueba el acceso "
                "a FBref, el mapeo de liga y las temporadas configuradas."
            ) from exc
        raise
    history = normalize_fbref_schedule(schedule, competition=selected_league)
    if history.empty:
        raise ValueError(
            "FBref no devolvió partidos finalizados para la liga y temporadas solicitadas."
        )
    return history


def normalize_fbref_schedule(
    schedule: pd.DataFrame,
    competition: str = FBREF_LEAGUE,
) -> pd.DataFrame:
    """Convierte filas del calendario por equipo al esquema histórico del modelo."""
    if not isinstance(schedule, pd.DataFrame):
        raise TypeError("El calendario de FBref debe ser un DataFrame.")
    if schedule.empty:
        return _empty_history()

    source = schedule.copy()
    if isinstance(source.columns, pd.MultiIndex):
        source.columns = [_flatten_column(column) for column in source.columns]
    if any(name is not None for name in source.index.names):
        source = source.reset_index()

    renamed: dict[Any, str] = {}
    for column in source.columns:
        normalized = _column_key(column)
        if normalized in _REQUIRED_FBREF_COLUMNS:
            if normalized in renamed.values():
                raise ValueError(f"FBref devolvió la columna {normalized!r} más de una vez.")
            renamed[column] = normalized
    source = source.rename(columns=renamed)
    missing = sorted(set(_REQUIRED_FBREF_COLUMNS) - set(source.columns))
    if missing:
        raise ValueError(
            "El calendario FBref no contiene las columnas esperadas: "
            + ", ".join(missing)
            + "."
        )

    source = source.loc[:, _REQUIRED_FBREF_COLUMNS].copy()
    source["venue"] = source["venue"].map(_normalize_text).str.lower()
    source["gf"] = pd.to_numeric(source["gf"], errors="coerce")
    source["ga"] = pd.to_numeric(source["ga"], errors="coerce")
    played = source.loc[source["gf"].notna() & source["ga"].notna()].copy()
    if played.empty:
        return _empty_history()

    scores = played[["gf", "ga"]]
    invalid_scores = (
        (scores < 0).any().any()
        or (scores > 32767).any().any()
        or not all(
            math.isfinite(float(value)) and float(value).is_integer()
            for value in scores.to_numpy().ravel()
        )
    )
    if invalid_scores:
        raise ValueError("FBref devolvió goles fuera del rango admitido por int16.")

    played["date"] = pd.to_datetime(played["date"], errors="coerce", utc=True)
    if played["date"].isna().any():
        raise ValueError("FBref devolvió una fecha inválida para un partido finalizado.")
    played["team"] = played["team"].map(_normalize_team)
    played["opponent"] = played["opponent"].map(_normalize_team)
    if played[["team", "opponent"]].isna().any().any() or (
        played[["team", "opponent"]] == ""
    ).any().any():
        raise ValueError("FBref devolvió nombres de equipo vacíos en partidos finalizados.")

    rows: list[dict[str, Any]] = []
    for match in played.itertuples(index=False):
        if match.venue == "home":
            home_team, away_team = match.team, match.opponent
            home_goals, away_goals = match.gf, match.ga
        elif match.venue == "away":
            home_team, away_team = match.opponent, match.team
            home_goals, away_goals = match.ga, match.gf
        else:
            raise ValueError(f"FBref devolvió una localía inválida: {match.venue!r}.")
        rows.append(
            {
                "competition": competition,
                "match_date": match.date,
                "home_team": home_team,
                "away_team": away_team,
                "home_goals": int(home_goals),
                "away_goals": int(away_goals),
            }
        )

    result = pd.DataFrame(rows, columns=HISTORY_COLUMNS)
    if result.empty:
        return _empty_history()
    deduplication_keys = ["competition", "match_date", "home_team", "away_team"]
    score_counts = result.groupby(deduplication_keys, observed=True)[
        ["home_goals", "away_goals"]
    ].nunique()
    if (score_counts > 1).any().any():
        raise ValueError("FBref devolvió marcadores distintos para el mismo partido.")
    result = result.drop_duplicates(deduplication_keys, keep="first")
    result["competition"] = result["competition"].astype("category")
    result["home_team"] = result["home_team"].astype("category")
    result["away_team"] = result["away_team"].astype("category")
    result["home_goals"] = result["home_goals"].astype("int16")
    result["away_goals"] = result["away_goals"].astype("int16")
    return result.loc[:, HISTORY_COLUMNS].sort_values(
        ["match_date", "home_team", "away_team"]
    ).reset_index(drop=True)


def _empty_history() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "competition": pd.Series(dtype="category"),
            "match_date": pd.Series(dtype="datetime64[ns, UTC]"),
            "home_team": pd.Series(dtype="category"),
            "away_team": pd.Series(dtype="category"),
            "home_goals": pd.Series(dtype="int16"),
            "away_goals": pd.Series(dtype="int16"),
        },
        columns=HISTORY_COLUMNS,
    )


def _flatten_column(column: Any) -> str:
    if isinstance(column, tuple):
        return str(next((value for value in reversed(column) if value not in ("", None)), ""))
    return str(column)


def _column_key(column: Any) -> str:
    value = _flatten_column(column).strip().lower()
    return re.sub(r"[^a-z0-9]+", "", value)


def _normalize_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    return " ".join(str(value).split())


def _normalize_team(value: Any) -> str:
    name = unicodedata.normalize("NFC", _normalize_text(value))
    return TEAM_NAME_MAPPING.get(name, name)


if __name__ == "__main__":
    history = fetch_fbref_history()
    print(f"Partidos finalizados extraídos: {len(history)}")
    print(history.head().to_string(index=False))
