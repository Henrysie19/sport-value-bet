"""Consulta de estadios y elevación desde APIs públicas."""

from __future__ import annotations

import math
import re
from typing import Any

import requests

from .sources import normalize_team_key


THESPORTSDB_BASE_URL = "https://www.thesportsdb.com/api/v1/json/123"
OPENTOPO_DATA_URL = "https://api.opentopodata.org/v1/srtm90m"
REQUEST_TIMEOUT = 15.0
_DMS_COORDINATES = re.compile(
    r"^\s*(\d{1,3})\s*°\s*(\d{1,2})\s*[′']\s*"
    r"(\d+(?:\.\d+)?)\s*[″\"]\s*([NS])\s+"
    r"(\d{1,3})\s*°\s*(\d{1,2})\s*[′']\s*"
    r"(\d+(?:\.\d+)?)\s*[″\"]\s*([EW])\s*$",
    re.IGNORECASE,
)


class VenueDataError(RuntimeError):
    """Error de acceso o estructura inválida en una API de estadios."""


def parse_venue_coordinates(value: str) -> tuple[float, float] | None:
    """Convierte coordenadas decimales o grados/minutos/segundos."""
    decimal_match = re.fullmatch(
        r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*",
        value,
    )
    if decimal_match is not None:
        latitude, longitude = map(float, decimal_match.groups())
    else:
        match = _DMS_COORDINATES.fullmatch(value)
        if match is None:
            return None
        lat_degrees, lat_minutes, lat_seconds, lat_direction = match.groups()[:4]
        lon_degrees, lon_minutes, lon_seconds, lon_direction = match.groups()[4:]
        latitude = _dms_to_decimal(lat_degrees, lat_minutes, lat_seconds, lat_direction)
        longitude = _dms_to_decimal(
            lon_degrees, lon_minutes, lon_seconds, lon_direction
        )
    if (
        not math.isfinite(latitude)
        or not math.isfinite(longitude)
        or not -90 <= latitude <= 90
        or not -180 <= longitude <= 180
    ):
        return None
    return latitude, longitude


def _dms_to_decimal(
    degrees: str,
    minutes: str,
    seconds: str,
    direction: str,
) -> float:
    degree_value = int(degrees)
    minute_value = int(minutes)
    second_value = float(seconds)
    if minute_value >= 60 or second_value >= 60:
        raise VenueDataError("Coordenadas DMS inválidas en los datos del estadio.")
    decimal = degree_value + minute_value / 60 + second_value / 3600
    if direction.upper() in {"S", "W"}:
        decimal *= -1
    return decimal


def _get_json(url: str, *, params: dict[str, str] | None = None) -> Any:
    try:
        response = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise VenueDataError(f"No se pudo consultar la API de estadios: {exc}") from exc
    try:
        return response.json()
    except requests.JSONDecodeError as exc:
        raise VenueDataError("La API de estadios devolvió JSON inválido.") from exc


def _matching_team(name: str) -> dict[str, Any] | None:
    payload = _get_json(
        f"{THESPORTSDB_BASE_URL}/searchteams.php",
        params={"t": name},
    )
    if not isinstance(payload, dict):
        raise VenueDataError("TheSportsDB devolvió una respuesta de equipos inválida.")
    teams = payload.get("teams")
    if teams is None:
        return None
    if not isinstance(teams, list) or any(not isinstance(team, dict) for team in teams):
        raise VenueDataError("TheSportsDB devolvió equipos con formato inválido.")

    requested_name = normalize_team_key(name)
    matches = [
        team
        for team in teams
        if str(team.get("strSport") or "").casefold() == "soccer"
        and requested_name
        in {
            normalize_team_key(str(team.get("strTeam") or "")),
            *(
                normalize_team_key(alias)
                for alias in re.split(
                    r"[,;|]", str(team.get("strTeamAlternate") or "")
                )
                if alias.strip()
            ),
        }
    ]
    venue_ids = {str(team.get("idVenue")) for team in matches if team.get("idVenue")}
    if len(venue_ids) != 1:
        return None
    return next(team for team in matches if str(team.get("idVenue")) in venue_ids)


def fetch_team_venue(team_name: str) -> dict[str, Any] | None:
    """Devuelve estadio, coordenadas y elevación si el equipo tiene match exacto."""
    team = _matching_team(team_name)
    if team is None:
        return None
    venue_id = str(team.get("idVenue") or "").strip()
    if not venue_id:
        return None

    payload = _get_json(
        f"{THESPORTSDB_BASE_URL}/lookupvenue.php",
        params={"id": venue_id},
    )
    if not isinstance(payload, dict):
        raise VenueDataError("TheSportsDB devolvió una respuesta de estadio inválida.")
    venues = payload.get("venues")
    if not isinstance(venues, list) or any(not isinstance(item, dict) for item in venues):
        raise VenueDataError("TheSportsDB devolvió estadios con formato inválido.")
    venue = next(
        (item for item in venues if str(item.get("idVenue")) == venue_id),
        None,
    )
    if venue is None:
        return None
    coordinates = venue.get("strMap")
    if not isinstance(coordinates, str):
        return None
    parsed_coordinates = parse_venue_coordinates(coordinates)
    if parsed_coordinates is None:
        return None
    latitude, longitude = parsed_coordinates

    elevation_payload = _get_json(
        OPENTOPO_DATA_URL,
        params={"locations": f"{latitude:.6f},{longitude:.6f}"},
    )
    if (
        not isinstance(elevation_payload, dict)
        or elevation_payload.get("status") != "OK"
        or not isinstance(elevation_payload.get("results"), list)
        or len(elevation_payload["results"]) != 1
        or not isinstance(elevation_payload["results"][0], dict)
    ):
        raise VenueDataError("OpenTopoData devolvió una elevación no válida.")
    elevation = elevation_payload["results"][0].get("elevation")
    if (
        isinstance(elevation, bool)
        or not isinstance(elevation, (int, float))
        or not math.isfinite(elevation)
    ):
        raise VenueDataError("OpenTopoData devolvió una elevación no numérica.")

    return {
        "provider_team_id": str(team.get("idTeam") or ""),
        "venue_id": venue_id,
        "stadium_name": str(venue.get("strVenue") or "").strip() or None,
        "location": str(venue.get("strLocation") or "").strip() or None,
        "latitude": latitude,
        "longitude": longitude,
        "altitude_m": float(elevation),
        "elevation_dataset": str(elevation_payload["results"][0].get("dataset") or ""),
        "venue_source_url": f"{THESPORTSDB_BASE_URL}/lookupvenue.php?id={venue_id}",
        "elevation_source_url": (
            f"{OPENTOPO_DATA_URL}?locations={latitude:.6f},{longitude:.6f}"
        ),
    }
