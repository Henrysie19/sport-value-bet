"""CLI para consultar deportes o capturar cuotas de The Odds API."""

from __future__ import annotations

import argparse
import sys

from .extract import OddsApiError, fetch_odds, list_sports
from .load import save_odds_snapshot
from .transform import normalize_odds


def main() -> int:
    parser = argparse.ArgumentParser(description="Consulta y normaliza cuotas deportivas.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    sports_parser = subparsers.add_parser("sports", help="Lista deportes disponibles.")
    sports_parser.add_argument("--all", action="store_true", help="Incluye deportes fuera de temporada.")

    odds_parser = subparsers.add_parser("odds", help="Consulta cuotas para un deporte.")
    odds_parser.add_argument("--sport", required=True, help="Clave de deporte obtenida con el comando sports.")
    odds_parser.add_argument("--regions", required=True, help="Región del plan, por ejemplo us o uk.")
    odds_parser.add_argument("--markets", default="h2h", help="Mercados separados por coma (por defecto h2h).")
    odds_parser.add_argument("--save", action="store_true", help="Guarda una captura CSV en data/.")

    args = parser.parse_args()
    try:
        if args.command == "sports":
            sports = list_sports(include_out_of_season=args.all)
            available_sports = [sport for sport in sports if args.all or sport.get("active")]
            for sport in available_sports:
                key = sport.get("key", "unknown")
                title = sport.get("title", "Sin nombre")
                group = sport.get("group", "Sin categoría")
                print(f"{key} | {title} | {group}")
            print(f"\nDeportes listados: {len(available_sports)}")
            return 0

        events, usage = fetch_odds(
            sport_key=args.sport,
            regions=args.regions,
            markets=args.markets,
        )
        odds = normalize_odds(events)
        if args.save and not odds.empty:
            path = save_odds_snapshot(odds)
            print(f"Captura guardada en {path}")
        print(odds.to_json(orient="records", date_format="iso", force_ascii=False, indent=2))
        if usage.requests_remaining is not None:
            print(f"Solicitudes restantes según proveedor: {usage.requests_remaining}", file=sys.stderr)
        return 0
    except (OddsApiError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
