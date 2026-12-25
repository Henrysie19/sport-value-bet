"""CLI para ingerir fuentes gratuitas, actualizar fixtures y validar modelos."""

from __future__ import annotations

import argparse
import sys

import pandas as pd
from sqlalchemy.exc import SQLAlchemyError

from .sources import DataSourceError
from .workflow import (
    list_soccer_sports,
    ingest_history,
    refresh_fixtures,
    refresh_match_news,
    refresh_odds,
    refresh_team_venues,
    validate_history,
)


def _format_timestamp(value: object) -> str:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    return timestamp.tz_convert("America/Bogota").strftime("%Y-%m-%d %H:%M")


def _run_ingest_history() -> None:
    saved, colombia_reports, openligadb_reports, openfootball_reports = ingest_history()
    print(f"Resultados históricos insertados/actualizados: {saved}")
    for report in colombia_reports:
        print(
            f"Colombia Primera A {report.season}: "
            f"{report.imported_matches} importados; "
            f"{report.unscored_matches} sin marcador; "
            f"{report.excluded_knockout_results} excluidos por penales/tiempo extra; "
            f"SHA-256 {report.source_sha256}"
        )
    for report in openligadb_reports:
        print(
            f"{report.competition} {report.season}: "
            f"{report.imported_matches} importados; "
            f"{report.finished_rows} finalizados; "
            f"{report.matches_without_after90_result} sin marcador a 90 minutos."
        )
        if report.inconsistent_match_ids:
            print(
                "  Excluidos por marcadores finales inconsistentes: "
                + ", ".join(report.inconsistent_match_ids)
            )
    for report in openfootball_reports:
        print(
            f"{report.competition} {report.season}: "
            f"{report.imported_matches} resultados importados; "
            f"{report.unscored_matches} partidos sin resultado; "
            f"{report.excluded_knockout_results} excluidos por prórroga/penales."
        )


def _run_refresh_fixtures() -> None:
    fixtures, saved = refresh_fixtures()
    print(f"Fixtures próximos encontrados: {len(fixtures)}; insertados/actualizados: {saved}")
    if fixtures.empty:
        print("Las fuentes no entregaron fixtures futuros en esta consulta.")
        return
    display = fixtures.loc[
        :, ["commence_time", "competition", "home_team", "away_team", "source"]
    ].copy()
    display["commence_time"] = display["commence_time"].map(_format_timestamp)
    print(display.to_string(index=False))


def _run_validation() -> None:
    coverage, metrics, _, skipped = validate_history()
    print("Cobertura histórica:")
    print(coverage.to_string(index=False))
    if metrics.empty:
        print("No hay ligas con suficientes datos para calcular métricas.")
    else:
        print("\nBacktest cronológico (log loss y Brier menores son mejores):")
        print(metrics.to_string(index=False))
    for competition, reason in skipped.items():
        print(f"\nEvaluación omitida para {competition}: {reason}")


def _run_refresh_venues(limit: int, retry_unmatched: bool) -> None:
    saved, unmatched, errors, remaining = refresh_team_venues(
        limit=limit,
        retry_unmatched=retry_unmatched,
    )
    print(f"Perfiles de estadio procesados y guardados: {saved}.")
    if unmatched:
        print("Sin coincidencia exacta: " + ", ".join(unmatched))
    for error in errors:
        print(f"Error: {error}")
    print(f"Equipos pendientes de consultar: {remaining}.")


def _run_list_soccer_sports() -> None:
    sports = list_soccer_sports()
    if not sports:
        print("The Odds API no devolvió ligas de fútbol disponibles.")
        return
    for sport in sports:
        print(f"{sport.get('key', 'unknown')} | {sport.get('title', 'Sin nombre')}")


def _run_refresh_odds(sport_key: str, region: str) -> None:
    odds, saved, usage, matched = refresh_odds(sport_key, region=region)
    print(
        f"Cuotas normalizadas: {len(odds)}; snapshots guardados: {saved}; "
        f"eventos vinculados a fixtures: {matched}."
    )
    print(
        f"Última consulta: {usage.requests_last}; "
        f"créditos restantes: {usage.requests_remaining}; "
        f"créditos usados en el mes: {usage.requests_used}."
    )
    if odds.empty:
        print("El proveedor no devolvió cuotas para esta liga/región.")


def _run_refresh_news(source_id: str) -> None:
    articles, saved, query = refresh_match_news(source_id)
    print(
        f"Noticias recibidas: {len(articles)}; artículos nuevos/actualizados: {saved}."
    )
    print(f"Búsqueda: {query}")
    if articles.empty:
        print("GNews no encontró artículos para los equipos del fixture.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pipeline reproducible de resultados y predicción 1X2."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser(
        "ingest-history",
        help="Descarga fuentes, guarda snapshots y hace UPSERT del historial.",
    )
    subparsers.add_parser(
        "refresh-fixtures",
        help="Consulta fixtures futuros y los actualiza en PostgreSQL.",
    )
    subparsers.add_parser(
        "validate",
        help="Muestra cobertura y métricas de backtesting por competición.",
    )
    venue_parser = subparsers.add_parser(
        "refresh-venues",
        help="Consulta estadios y elevación de un lote de equipos.",
    )
    venue_parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Máximo de equipos a consultar en esta ejecución (predeterminado: 20).",
    )
    venue_parser.add_argument(
        "--retry-unmatched",
        action="store_true",
        help="Vuelve a consultar equipos previamente marcados sin coincidencia.",
    )
    subparsers.add_parser(
        "list-soccer-sports",
        help="Lista ligas de fútbol disponibles en The Odds API (sin consumir créditos).",
    )
    odds_parser = subparsers.add_parser(
        "refresh-odds",
        help="Consulta y almacena cuotas h2h para una liga y una región.",
    )
    odds_parser.add_argument("--sport-key", required=True, help="Clave devuelta por list-soccer-sports.")
    odds_parser.add_argument(
        "--region",
        default="eu",
        choices=["eu", "uk", "us", "us2", "au"],
        help="Una sola región para controlar el consumo de créditos (predeterminada: eu).",
    )
    news_parser = subparsers.add_parser(
        "refresh-news",
        help="Busca y registra noticias para un fixture de PostgreSQL.",
    )
    news_parser.add_argument("--source-id", required=True, help="ID de fixture guardado.")
    args = parser.parse_args()
    try:
        if args.command == "ingest-history":
            _run_ingest_history()
        elif args.command == "refresh-fixtures":
            _run_refresh_fixtures()
        elif args.command == "refresh-venues":
            _run_refresh_venues(args.limit, args.retry_unmatched)
        elif args.command == "list-soccer-sports":
            _run_list_soccer_sports()
        elif args.command == "refresh-odds":
            _run_refresh_odds(args.sport_key, args.region)
        elif args.command == "refresh-news":
            _run_refresh_news(args.source_id)
        else:
            _run_validation()
        return 0
    except (DataSourceError, RuntimeError, ValueError, OSError, SQLAlchemyError) as exc:
        print(f"Error en {args.command}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
