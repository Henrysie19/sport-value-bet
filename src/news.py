"""Cliente de búsqueda de noticias GNews, sin descargar artículos completos."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv


GNEWS_SEARCH_URL = "https://gnews.io/api/v4/search"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"
DEFAULT_TIMEOUT = 15.0
MAX_ARTICLES = 10
MAX_QUERY_LENGTH = 200
MAX_DESCRIPTION_LENGTH = 250


class GNewsError(RuntimeError):
    """Error seguro de configuración, red o respuesta de GNews."""


def _api_key() -> str:
    load_dotenv(dotenv_path=ENV_FILE)
    key = os.getenv("GNEWS_API_KEY")
    if not key:
        raise GNewsError(
            "Falta GNEWS_API_KEY. Configúrala en sport_value_bet/.env; "
            "no la pegues en el chat."
        )
    return key


def _team_query(home_team: str, away_team: str) -> str:
    teams = [home_team.strip(), away_team.strip()]
    if any(not team for team in teams):
        raise ValueError("El partido debe tener los dos nombres de equipo.")
    query = " OR ".join('"' + team.replace('"', "") + '"' for team in teams)
    if len(query) > MAX_QUERY_LENGTH:
        raise ValueError("La búsqueda de noticias supera 200 caracteres.")
    return query


def _parse_published_at(value: object) -> datetime:
    if not isinstance(value, str):
        raise GNewsError("GNews devolvió una fecha de publicación inválida.")
    try:
        published_at = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise GNewsError("GNews devolvió una fecha de publicación inválida.") from exc
    if published_at.tzinfo is None:
        raise GNewsError("GNews devolvió una fecha sin zona horaria.")
    return published_at


def fetch_match_news(
    home_team: str,
    away_team: str,
    *,
    timeout: float = DEFAULT_TIMEOUT,
) -> tuple[list[dict[str, Any]], str]:
    """Busca hasta diez artículos recientes que mencionen a cualquiera de los equipos."""
    if timeout <= 0:
        raise ValueError("timeout debe ser mayor que cero.")
    query = _team_query(home_team, away_team)
    params = {
        "q": query,
        "lang": "es",
        "max": str(MAX_ARTICLES),
        "sortby": "publishedAt",
        "apikey": _api_key(),
    }
    try:
        response = requests.get(GNEWS_SEARCH_URL, params=params, timeout=timeout)
    except requests.Timeout:
        raise GNewsError("Tiempo de espera agotado al consultar GNews.") from None
    except requests.RequestException:
        raise GNewsError("No fue posible conectar con GNews.") from None

    if not response.ok:
        status_messages = {
            401: "GNews rechazó la API key (HTTP 401); revísala en el .env local.",
            403: "GNews denegó la solicitud (HTTP 403); revisa el plan y la cuota diaria.",
            429: "Se alcanzó el límite de solicitudes del plan de GNews.",
        }
        raise GNewsError(
            status_messages.get(
                response.status_code,
                f"GNews respondió con HTTP {response.status_code}.",
            )
        )
    try:
        payload = response.json()
    except ValueError:
        raise GNewsError("GNews devolvió una respuesta JSON inválida.") from None
    if not isinstance(payload, dict) or not isinstance(payload.get("articles"), list):
        raise GNewsError("GNews devolvió una lista de artículos inválida.")

    articles: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for article in payload["articles"]:
        if not isinstance(article, dict):
            raise GNewsError("GNews devolvió un artículo con formato inválido.")
        title = article.get("title")
        url = article.get("url")
        source = article.get("source")
        parsed_url = urlparse(url) if isinstance(url, str) else None
        if (
            not isinstance(title, str)
            or not title.strip()
            or parsed_url is None
            or parsed_url.scheme not in {"http", "https"}
            or not parsed_url.netloc
            or not isinstance(source, dict)
            or not isinstance(source.get("name"), str)
            or not source["name"].strip()
        ):
            raise GNewsError("GNews devolvió un artículo sin título, fuente o URL válida.")
        if url in seen_urls:
            continue
        seen_urls.add(url)
        description = article.get("description")
        articles.append(
            {
                "article_url": url,
                "title": title.strip(),
                "description": (
                    description.strip()[:MAX_DESCRIPTION_LENGTH]
                    if isinstance(description, str) and description.strip()
                    else None
                ),
                "publisher": source["name"].strip(),
                "published_at": _parse_published_at(article.get("publishedAt")),
            }
        )
    return articles[:MAX_ARTICLES], query
