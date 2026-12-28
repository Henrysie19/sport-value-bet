"""Captura automatica de cuotas de cierre (15-90 min antes del kickoff) para medicion precisa de CLV."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

import pandas as pd
from sqlalchemy import text

from src.database import create_schema, get_engine
from src.workflow import refresh_odds, sync_odds_fixture_links

COMPETITION_TO_SPORT_KEY: dict[str, str] = {
    "spain_la_liga": "soccer_spain_la_liga",
    "england_premier_league": "soccer_epl",
    "italy_serie_a": "soccer_italy_serie_a",
    "germany_bundesliga": "soccer_germany_bundesliga",
    "france_ligue_1": "soccer_france_ligue_1",
    "uefa_champions_league": "soccer_uefa_champs_league",
    "uefa_europa_league": "soccer_uefa_europa_league",
    "colombia_primera_a": "soccer_colombia_primera_a",
}


def find_closing_window_sport_keys(
    min_minutes_ahead: int = 15,
    max_minutes_ahead: int = 90,
) -> tuple[list[dict], set[str]]:
    now_utc = datetime.now(timezone.utc)
    window_start = now_utc + timedelta(minutes=min_minutes_ahead)
    window_end = now_utc + timedelta(minutes=max_minutes_ahead)

    engine = get_engine()
    with engine.connect() as conn:
        upcoming = pd.read_sql(
            text(
                """
                SELECT DISTINCT
                    f.source_id,
                    f.competition_key,
                    f.home_team,
                    f.away_team,
                    f.commence_time,
                    os.sport_key AS existing_sport_key
                FROM fixtures f
                JOIN forecasts fc ON fc.source_id = f.source_id
                LEFT JOIN odds_snapshots os ON os.source_id = f.source_id
                WHERE 1 = 1
                  AND f.commence_time BETWEEN :w_start AND :w_end
                ORDER BY f.commence_time ASC
                """
            ),
            conn,
            params={"w_start": window_start, "w_end": window_end},
        )

    sport_keys: set[str] = set()
    matches: list[dict] = []
    for row in upcoming.itertuples(index=False):
        sk = None
        if pd.notna(row.existing_sport_key) and str(row.existing_sport_key).strip():
            sk = str(row.existing_sport_key).strip()
        elif pd.notna(row.competition_key):
            ck = str(row.competition_key).strip()
            sk = COMPETITION_TO_SPORT_KEY.get(ck, f"soccer_{ck}" if not ck.startswith("soccer_") else ck)
        if sk:
            sport_keys.add(sk)
        matches.append(
            {
                "source_id": row.source_id,
                "match": f"{row.home_team} vs {row.away_team}",
                "commence_time": str(row.commence_time),
                "sport_key": sk or "desconocido",
            }
        )
    return matches, sport_keys


def main() -> None:
    create_schema()
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    matches, sport_keys = find_closing_window_sport_keys(min_minutes_ahead=15, max_minutes_ahead=90)
    if not matches:
        print(f"[{now_str}] Sin partidos en ventana de cierre (15-90 min). 0 creditos API consumidos.")
        return

    print(f"[{now_str}] {len(matches)} partido(s) en ventana de cierre. Ligas a refrescar: {sorted(sport_keys)}")
    for sk in sorted(sport_keys):
        try:
            _, saved, usage, _ = refresh_odds(sk, region="eu")
            print(f"  - {sk}: {saved} snapshots guardados (creditos restantes={usage.remaining})")
        except Exception as exc:
            print(f"  - {sk}: error refrescando cuotas ({exc})")

    linked_rows, updated_fixtures = sync_odds_fixture_links()
    print(
        f"[{now_str}] Cierre completado: snapshots_vinculados={linked_rows}, "
        f"fixtures_actualizados={updated_fixtures}"
    )


if __name__ == "__main__":
    main()
