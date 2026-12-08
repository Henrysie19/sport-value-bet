"""Cliente de solo lectura para The Odds API v4."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv


API_BASE_URL = "https://api.the-odds-api.com/v4"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"
DEFAULT_TIMEOUT = 15.0
SPORT_KEY_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,80}$")
REGION_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{2,20}$")
MARKET_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,40}$")


class OddsApiError(RuntimeError):
    """Error seguro de configuración, red o respuesta de The Odds API."""


@dataclass(frozen=True)
class ApiUsage:
    requests_remaining: int | None
    requests_used: int | None
    requests_last: int | None


def _api_key() -> str:
    load_dotenv(dotenv_path=ENV_FILE)
    key = os.getenv("THE_ODDS_API_KEY")
    if not key:
        raise OddsApiError(
            "Falta THE_ODDS_API_KEY. Configúrala en sport_value_bet/.env; no la pegues en el chat."
        )
    return key


def _safe_header_int(response: requests.Response, name: str) -> int | None:
    value = response.headers.get(name)
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _get_json(
    endpoint: str,
    params: dict[str, str],
    timeout: float,
) -> tuple[Any, ApiUsage]:
    if timeout <= 0:
        raise ValueError("timeout debe ser mayor que cero.")

    request_params = {**params, "apiKey": _api_key()}
    try:
        response = requests.get(
            f"{API_BASE_URL}/{endpoint.lstrip('/')}",
            params=request_params,
            timeout=timeout,
        )
    except requests.Timeout:
        raise OddsApiError("Tiempo de espera agotado al consultar The Odds API.") from None
    except requests.RequestException:
        raise OddsApiError("No fue posible conectar con The Odds API.") from None

    usage = ApiUsage(
        requests_remaining=_safe_header_int(response, "x-requests-remaining"),
        requests_used=_safe_header_int(response, "x-requests-used"),
        requests_last=_safe_header_int(response, "x-requests-last"),
    )
    if not response.ok:
        status_messages = {
            401: "La API key fue rechazada (HTTP 401); revísala en el archivo local .env.",
            403: "The Odds API denegó la solicitud (HTTP 403); revisa el plan y el acceso.",
            429: "Se alcanzó el límite de solicitudes del plan (HTTP 429).",
        }
        message = status_messages.get(
            response.status_code,
            f"The Odds API respondió con HTTP {response.status_code}.",
        )
        raise OddsApiError(message)

    try:
        payload = response.json()
    except ValueError:
        raise OddsApiError("The Odds API devolvió una respuesta JSON inválida.") from None

    return payload, usage


def list_sports(include_out_of_season: bool = False, timeout: float = DEFAULT_TIMEOUT) -> list[dict[str, Any]]:
    """Lista deportes disponibles; según el proveedor, este endpoint no consume cuota."""
    payload, _ = _get_json(
        "sports",
        {"all": str(include_out_of_season).lower()},
        timeout,
    )
    if not isinstance(payload, list) or any(not isinstance(item, dict) for item in payload):
        raise OddsApiError("La respuesta de deportes tiene un formato inesperado.")
    return payload


def fetch_odds(
    sport_key: str,
    regions: str,
    markets: str = "h2h",
    odds_format: str = "decimal",
    timeout: float = DEFAULT_TIMEOUT,
) -> tuple[list[dict[str, Any]], ApiUsage]:
    """Obtiene cuotas actuales para un deporte, región y mercado."""
    normalized_sport = sport_key.strip()
    normalized_regions = ",".join(part.strip() for part in regions.split(",") if part.strip())
    normalized_markets = ",".join(part.strip() for part in markets.split(",") if part.strip())
    if not SPORT_KEY_PATTERN.fullmatch(normalized_sport):
        raise ValueError("sport_key tiene un formato inválido.")
    if not normalized_regions or any(not REGION_PATTERN.fullmatch(part) for part in normalized_regions.split(",")):
        raise ValueError("Indica una o más regiones válidas, separadas por coma.")
    if not normalized_markets or any(not MARKET_PATTERN.fullmatch(part) for part in normalized_markets.split(",")):
        raise ValueError("Indica uno o más mercados válidos, separados por coma.")
    if odds_format != "decimal":
        raise ValueError("Esta primera versión solo admite odds_format='decimal'.")

    payload, usage = _get_json(
        f"sports/{normalized_sport}/odds",
        {
            "regions": normalized_regions,
            "markets": normalized_markets,
            "oddsFormat": odds_format,
            "dateFormat": "iso",
        },
        timeout,
    )
    if not isinstance(payload, list) or any(not isinstance(item, dict) for item in payload):
        raise OddsApiError("La respuesta de cuotas tiene un formato inesperado.")
    return payload, usage
