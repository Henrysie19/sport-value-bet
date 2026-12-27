from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from sqlalchemy.engine import Engine

from src.database import read_fixtures, read_match_outcomes, save_match_outcomes
from src.paper_trading import settle_pending_portfolios
from src.sources import fetch_openfootball_history, fetch_thesportsdb_history


def get_pending_results_df(engine: Engine, only_with_bets: bool = False) -> pd.DataFrame:
    """Obtiene los partidos ya finalizados (kickoff + 2.5h) sin marcador en match_outcomes."""
    fixtures = read_fixtures(engine)
    empty_cols = [
        "source_id",
        "source",
        "competition",
        "kickoff_colombia",
        "home_team",
        "away_team",
        "has_pending_bet",
        "actual_home_goals",
        "actual_away_goals",
    ]
    if fixtures.empty:
        return pd.DataFrame(columns=empty_cols)

    fixtures = fixtures.copy()
    fixtures["_dt_utc"] = pd.to_datetime(fixtures["commence_time"], utc=True, errors="coerce")
    # Margen de 2.5 horas tras el inicio para filtrar partidos ya terminados
    cutoff_utc = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=150)
    finished_fixtures = fixtures[fixtures["_dt_utc"].notna() & (fixtures["_dt_utc"] <= cutoff_utc)].copy()

    outcomes = read_match_outcomes(engine)
    if not outcomes.empty and "source_id" in outcomes.columns:
        valid_outcomes = outcomes.dropna(subset=["actual_home_goals", "actual_away_goals"])
        finished_ids = set(valid_outcomes["source_id"].astype(str).tolist())
        finished_fixtures = finished_fixtures[
            ~finished_fixtures["source_id"].astype(str).isin(finished_ids)
        ].copy()

    # Consultar patas pendientes reales en SimulatedTicketLeg
    pending_bet_ids: set[str] = set()
    try:
        from sqlalchemy import select
        from src.database import SimulatedTicketLeg

        with engine.connect() as conn:
            rows = conn.execute(
                select(SimulatedTicketLeg.fixture_source_id)
                .where(SimulatedTicketLeg.leg_status == "PENDING")
                .distinct()
            ).all()
            pending_bet_ids = {str(r[0]) for r in rows if r[0]}
    except Exception:
        pending_bet_ids = set()

    finished_fixtures["has_pending_bet"] = finished_fixtures["source_id"].astype(str).isin(pending_bet_ids)

    if only_with_bets:
        finished_fixtures = finished_fixtures[finished_fixtures["has_pending_bet"]].copy()

    finished_fixtures["kickoff_colombia"] = (
        finished_fixtures["_dt_utc"]
        .dt.tz_convert("America/Bogota")
        .dt.strftime("%Y-%m-%d %H:%M")
    )
    finished_fixtures["actual_home_goals"] = None
    finished_fixtures["actual_away_goals"] = None

    finished_fixtures = finished_fixtures.sort_values(["has_pending_bet", "_dt_utc"], ascending=[False, True])
    return finished_fixtures[empty_cols].reset_index(drop=True)


def export_pending_results_csv(engine: Engine, only_with_bets: bool = False) -> bytes:
    """Genera un CSV descargable con los partidos pendientes listo para rellenar goles."""
    df = get_pending_results_df(engine, only_with_bets=only_with_bets)
    export_cols = [
        "source_id",
        "competition",
        "kickoff_colombia",
        "home_team",
        "away_team",
        "actual_home_goals",
        "actual_away_goals",
    ]
    if df.empty:
        return pd.DataFrame(columns=export_cols).to_csv(index=False).encode("utf-8")
    return df[export_cols].to_csv(index=False).encode("utf-8")


def _persist_scores_and_settle(engine: Engine, rows: list[dict[str, Any]]) -> int:
    """Guarda los marcadores en match_outcomes y liquida portafolios pendientes."""
    if not rows:
        return 0

    now_utc = datetime.now(timezone.utc)
    records = [
        {
            "source_id": str(item["source_id"]).strip(),
            "actual_home_goals": int(item["actual_home_goals"]),
            "actual_away_goals": int(item["actual_away_goals"]),
            "updated_at": now_utc,
        }
        for item in rows
    ]

    outcomes_df = pd.DataFrame(records)
    saved, _ = save_match_outcomes(outcomes_df, engine=engine)
    with engine.begin() as connection:
        settle_pending_portfolios(connection)
    return saved


def sync_finished_matches_from_apis(engine: Engine) -> dict[str, int]:
    """Sincroniza marcadores finalizados reutilizando fetch_openfootball_history y fetch_thesportsdb_history."""
    pending_df = get_pending_results_df(engine)
    if pending_df.empty:
        return {"pending": 0, "updated": 0}

    history_frames: list[pd.DataFrame] = []
    try:
        of_hist, _ = fetch_openfootball_history()
        if not of_hist.empty:
            history_frames.append(of_hist)
    except Exception:
        pass

    try:
        tsdb_hist = fetch_thesportsdb_history()
        if not tsdb_hist.empty:
            history_frames.append(tsdb_hist)
    except Exception:
        pass

    if not history_frames:
        return {"pending": len(pending_df), "updated": 0}

    all_hist = pd.concat(history_frames, ignore_index=True)
    h_col = "home_goals" if "home_goals" in all_hist.columns else "actual_home_goals"
    a_col = "away_goals" if "away_goals" in all_hist.columns else "actual_away_goals"

    valid_hist = all_hist.dropna(subset=["source_id", h_col, a_col]).copy()
    score_by_id: dict[str, tuple[int, int]] = {}
    score_by_teams: dict[tuple[str, str], list[tuple[pd.Timestamp, int, int]]] = {}

    for _, r in valid_hist.iterrows():
        sid = str(r["source_id"]).strip()
        hg = int(float(r[h_col]))
        ag = int(float(r[a_col]))
        score_by_id[sid] = (hg, ag)

        parts = sid.split(":")
        if sid.startswith("openfootball:") and len(parts) >= 6:
            dt_val = pd.to_datetime(parts[3], errors="coerce")
            score_by_teams.setdefault((parts[4], parts[5]), []).append((dt_val, hg, ag))

    to_save: list[dict[str, Any]] = []
    for _, row in pending_df.iterrows():
        sid = str(row["source_id"]).strip()
        if sid in score_by_id:
            hg, ag = score_by_id[sid]
            to_save.append({"source_id": sid, "actual_home_goals": hg, "actual_away_goals": ag})
            continue

        parts = sid.split(":")
        if sid.startswith("openfootball:") and len(parts) >= 6:
            target_dt = pd.to_datetime(parts[3], errors="coerce")
            for cand_dt, hg, ag in score_by_teams.get((parts[4], parts[5]), []):
                if pd.notna(target_dt) and pd.notna(cand_dt) and abs((cand_dt - target_dt).days) <= 5:
                    to_save.append({"source_id": sid, "actual_home_goals": hg, "actual_away_goals": ag})
                    break

    updated = _persist_scores_and_settle(engine, to_save)
    return {"pending": len(pending_df), "updated": updated}


def import_results_from_file(engine: Engine, file_bytes: bytes, filename: str) -> dict[str, Any]:
    """Procesa un archivo CSV o Excel (.xlsx) con marcadores reales y actualiza PostgreSQL."""
    if filename.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(file_bytes))
    else:
        text = None
        for encoding in ("utf-8-sig", "cp1252", "latin-1"):
            try:
                text = file_bytes.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            raise ValueError("No se pudo decodificar el archivo CSV. Guárdalo como UTF-8 o Excel (.xlsx).")

        lines = text.splitlines()
        sep = ";" if lines and ";" in lines[0] else ","
        df = pd.read_csv(io.StringIO(text), sep=sep)

    rename_map = {}
    if "fixture_source_id" in df.columns and "source_id" not in df.columns:
        rename_map["fixture_source_id"] = "source_id"
    if "home_goals" in df.columns and "actual_home_goals" not in df.columns:
        rename_map["home_goals"] = "actual_home_goals"
    if "away_goals" in df.columns and "actual_away_goals" not in df.columns:
        rename_map["away_goals"] = "actual_away_goals"
    if rename_map:
        df = df.rename(columns=rename_map)

    required_cols = {"source_id", "actual_home_goals", "actual_away_goals"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas obligatorias en el archivo: {', '.join(sorted(missing))}")

    valid_rows = df.dropna(subset=["source_id", "actual_home_goals", "actual_away_goals"]).copy()
    to_save: list[dict[str, Any]] = []

    for _, row in valid_rows.iterrows():
        sid = str(row["source_id"]).strip()
        h_goals = int(float(row["actual_home_goals"]))
        a_goals = int(float(row["actual_away_goals"]))
        if h_goals < 0 or a_goals < 0:
            continue
        to_save.append(
            {
                "source_id": sid,
                "actual_home_goals": h_goals,
                "actual_away_goals": a_goals,
            }
        )

    updated = _persist_scores_and_settle(engine, to_save)
    return {
        "rows_read": len(df),
        "valid_scores": len(to_save),
        "updated_in_db": updated,
    }


def run_daily_sync() -> dict[str, int]:
    """Punto de entrada CLI/GitHub Actions para sincronizar marcadores y liquidar apuestas."""
    from dotenv import load_dotenv
    from src.database import create_schema, get_engine

    load_dotenv()
    engine = get_engine()
    create_schema(engine)
    stats = sync_finished_matches_from_apis(engine)
    print(
        f"[results_sync] Partidos pendientes evaluados: {stats['pending']} | "
        f"Marcadores actualizados y liquidados: {stats['updated']}"
    )
    return stats


if __name__ == "__main__":
    run_daily_sync()
