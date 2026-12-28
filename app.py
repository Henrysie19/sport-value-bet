"""Dashboard Streamlit de fixtures y backtesting 1X2."""

from __future__ import annotations
from decimal import Decimal
from src.news import analizar_riesgo_noticias

from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix
from sqlalchemy.exc import SQLAlchemyError



from src.results_sync import (
    export_pending_results_csv,
    get_pending_results_df,
    import_results_from_file,
    sync_finished_matches_from_apis,
)
from src.database import (
        create_schema,
    read_fixtures,
    read_forecasts,
    read_historical_matches,
    read_match_news,
    read_match_outcomes,
    read_odds_snapshots,
    read_team_venues,
    save_match_outcomes,
    get_engine,
    insert_forecasts_once,
)
from src.modeling import RESULT_LABELS, predict_upcoming
from src.paper_trading import (
    PaperTradingSelection,
    build_bankroll_curve,
    build_weekly_audit_report,
    calculate_current_bankroll,
    compare_settled_strategies,
    freeze_ladder_portfolio,
    get_strategy_risk_status,
    read_paper_trading_records,
    reset_circuit_breaker,
    settle_pending_portfolios,
    suggested_journey_stake,
)
from src.risk_management import (
    DEFAULT_SHRINKAGE_WEIGHT,
    evaluate_selection_risk,
)
from src.sources import DataSourceError
from src.simulator import (
    MAX_SELECTIONS,
    BetSelection,
    LadderSimulation,
    simulate_betting_modes,
    simulate_ladder,
)
from src.transform import summarize_odds_value
from src.workflow import (
    link_odds_snapshots_to_fixtures,
    list_soccer_sports,
    normalize_odds_team_key,
    refresh_fixtures,
    refresh_match_news,
    refresh_odds,
    sync_odds_fixture_links,
    fixture_is_simulatable,
    refresh_team_venues,
    validate_history,
)


st.set_page_config(
    page_title="Sport Value Bet | Predictor 1X2",
    page_icon="⚽",
    layout="wide",
)

FIXTURE_LEAGUES = {
    "colombia_primera_a": ("Colombian Liga DIMAYOR", "4497"),
    "colombia_primera_b": ("Colombian Torneo DIMAYOR", "4951"),
    "colombia_cup": ("Copa Colombia", "5183"),
    "england_premier_league": ("English Premier League", None),
    "france_ligue_1": ("French Ligue 1", None),
    "italy_serie_a": ("Italian Serie A", None),
    "usa_mls": ("Major League Soccer", "4346"),
    "spain_la_liga": ("Spanish La Liga", None),
    "uefa_champions_league": ("UEFA Champions League", None),
    "uefa_europa_league": ("UEFA Europa League", None),
}


def _initialize_database() -> bool:
    try:
        create_schema()
        return True
    except (RuntimeError, SQLAlchemyError) as exc:
        st.error(f"No se pudo conectar con PostgreSQL: {exc}")
        st.code(
            "Copy-Item .env.example .env\n"
            "docker compose up -d postgres\n"
            "uv run python -m src.pipeline ingest-history",
            language="powershell",
        )
        return False


def _refresh_fixtures(
    competition_keys: list[str] | None = None,
    thesportsdb_league_ids: list[str] | None = None,
) -> None:
    try:
        fixtures, saved = refresh_fixtures(
            thesportsdb_league_ids=thesportsdb_league_ids,
            competition_keys=competition_keys,
        )
        history = read_historical_matches()
        predictions = predict_upcoming(history, fixtures) if not history.empty else pd.DataFrame()
        forecast_source_ids = (
            set(predictions["source_id"])
            if not predictions.empty
            else set()
        )
        without_forecast = fixtures.loc[
            ~fixtures["source_id"].isin(forecast_source_ids)
        ]
        if without_forecast.empty:
            forecast_warning = None
        else:
            missing_competitions = without_forecast.groupby(
                "competition", sort=True
            ).size()
            forecast_warning = (
                "Sin probabilidad por falta de al menos 50 resultados históricos "
                "válidos en la misma competición: "
                + ", ".join(
                    f"{competition} ({count} "
                    f"{'partido' if count == 1 else 'partidos'})"
                    for competition, count in missing_competitions.items()
                )
                + ". Ejecuta `uv run python -m src.pipeline ingest-history` para "
                "cargar las fuentes históricas disponibles."
            )
        forecasts_saved = insert_forecasts_once(predictions)
        st.session_state["fixture_refresh_error"] = None
        st.session_state["fixture_refresh_message"] = (
            f"Consulta completada: {len(fixtures)} partidos disponibles, "
            f"{saved} insertados/actualizados; "
            f"{forecasts_saved} pronósticos prepartido nuevos guardados."
        )
        st.session_state["fixture_forecast_warning"] = forecast_warning
    except (DataSourceError, RuntimeError, SQLAlchemyError, ValueError) as exc:
        st.session_state["fixture_refresh_error"] = str(exc)
        st.session_state["fixture_refresh_message"] = None
        st.session_state["fixture_forecast_warning"] = None


def _refresh_venues(retry_unmatched: bool) -> None:
    try:
        saved, unmatched, errors, remaining = refresh_team_venues(
            limit=20,
            retry_unmatched=retry_unmatched,
        )
        st.session_state["venue_refresh_error"] = None
        st.session_state["venue_refresh_summary"] = (
            f"Perfiles procesados: {saved}; coincidencias exactas no encontradas: "
            f"{len(unmatched)}; equipos pendientes: {remaining}."
        )
        st.session_state["venue_refresh_unmatched"] = unmatched
        st.session_state["venue_refresh_errors"] = errors
    except (RuntimeError, SQLAlchemyError, ValueError) as exc:
        st.session_state["venue_refresh_error"] = str(exc)
        st.session_state["venue_refresh_summary"] = None


def _load_odds_sports() -> None:
    try:
        sports = list_soccer_sports()
        st.session_state["odds_sports"] = sports
        st.session_state["odds_sports_error"] = None
        st.session_state["odds_sports_message"] = (
            f"Ligas de fútbol disponibles: {len(sports)}."
        )
    except (RuntimeError, ValueError) as exc:
        st.session_state["odds_sports"] = []
        st.session_state["odds_sports_error"] = str(exc)
        st.session_state["odds_sports_message"] = None


def _refresh_odds(sport_key: str, region: str) -> None:
    try:
        odds, saved, usage, matched = refresh_odds(sport_key, region=region)
        st.session_state["odds_refresh_error"] = None
        st.session_state["odds_refresh_summary"] = (
            f"Resultados de cuotas: {len(odds)}; snapshots guardados: {saved}; "
            f"eventos vinculados a partidos locales: {matched}. "
            f"Crédito de esta consulta: {usage.requests_last}; "
            f"créditos restantes: {usage.requests_remaining}."
        )
    except (RuntimeError, SQLAlchemyError, ValueError) as exc:
        st.session_state["odds_refresh_error"] = str(exc)
        st.session_state["odds_refresh_summary"] = None

@st.cache_data(ttl=3600, show_spinner=False)
def _cached_news_risk(texto_noticias: str) -> dict[str, str]:
    return analizar_riesgo_noticias(texto_noticias)


def _render_news_risk_badge(articles: pd.DataFrame) -> None:
    """Renderiza el badge de riesgo deportivo de Gemini a partir del DataFrame de noticias."""
    if articles.empty:
        return

    lineas = [
        f"- {row.get('title', '')}: {row.get('description') or ''}"
        for _, row in articles.iterrows()
    ]
    riesgo = _cached_news_risk("\n".join(lineas))
    alerta = riesgo.get("alerta", "NINGUNA")
    resumen = riesgo.get("resumen", "Sin novedades")

    if alerta == "ALTA":
        st.error(f"🚨 **Alerta de Noticias (Gemini): ALTA** — {resumen}")
    elif alerta == "MEDIA":
        st.warning(f"⚠️ **Alerta de Noticias (Gemini): MEDIA** — {resumen}")
    else:
        st.success(f"🟢 **Alerta de Noticias (Gemini): NINGUNA** — {resumen}")

def _refresh_news(source_id: str) -> None:
    try:
        articles, saved, query = refresh_match_news(source_id)
        st.session_state["news_refresh_error"] = None
        st.session_state["news_refresh_source_id"] = source_id
        st.session_state["news_refresh_summary"] = (
            f"Noticias recibidas: {len(articles)}; artículos nuevos/actualizados: "
            f"{saved}. Búsqueda: {query}"
        )
    except (RuntimeError, SQLAlchemyError, ValueError) as exc:
        st.session_state["news_refresh_error"] = str(exc)
        st.session_state["news_refresh_source_id"] = source_id
        st.session_state["news_refresh_summary"] = None


def _upcoming_table(
    fixtures: pd.DataFrame,
    forecasts: pd.DataFrame,
) -> pd.DataFrame:
    if fixtures.empty:
        return pd.DataFrame()
    now = pd.Timestamp(datetime.now(timezone.utc))
    upcoming = fixtures.copy()
    upcoming["commence_time"] = pd.to_datetime(
        upcoming["commence_time"], errors="coerce", utc=True
    )
    confirmed = (
        upcoming["local_kickoff"].notna()
        if "local_kickoff" in upcoming.columns
        else pd.Series(True, index=upcoming.index)
    )
    upcoming["kickoff_is_confirmed"] = confirmed
    upcoming = upcoming.loc[
        upcoming.apply(
            lambda row: fixture_is_simulatable(
                row["commence_time"],
                row.get("local_kickoff"),
                now,
                str(row["competition_key"]),
            ),
            axis=1,
        )
    ].copy()
    if upcoming.empty:
        return upcoming

    if not forecasts.empty:
        forecast_view = forecasts.copy()
        forecast_view["predicted_score"] = forecast_view.apply(
            lambda row: (
                f"{int(row['predicted_home_goals'])}-{int(row['predicted_away_goals'])}"
                if pd.notna(row["predicted_home_goals"])
                and pd.notna(row["predicted_away_goals"])
                else pd.NA
            ),
            axis=1,
        )
        upcoming = upcoming.merge(
            forecast_view,
            on="source_id",
            how="left",
            validate="one_to_one",
        )
    upcoming["predicted_result"] = upcoming.get("predicted_result", pd.NA)
    if "history_through" not in upcoming:
        upcoming["history_through"] = pd.NaT
    history_day = pd.to_datetime(
        upcoming["history_through"], errors="coerce", utc=True
    )
    upcoming["history_age_days"] = (
        upcoming["commence_time"] - history_day
    ).dt.days
    upcoming["stale_history_warning"] = upcoming["history_age_days"] > 365
    for label in RESULT_LABELS:
        column = f"{label}_probability"
        if column not in upcoming:
            upcoming[column] = pd.NA

    upcoming["kickoff_colombia"] = upcoming["commence_time"].dt.tz_convert(
        "America/Bogota"
    )
    upcoming["kickoff_display"] = upcoming.apply(
        lambda row: _format_kickoff_colombia(
            row["commence_time"],
            row.get("local_kickoff"),
        ),
        axis=1,
    )
    available = upcoming["predicted_result"].notna()
    if not available.any():
        st.info(
            "No hay pronósticos guardados para los fixtures disponibles. "
            "Usa «Actualizar fixtures ahora» para generar los que permita el historial."
        )
    if upcoming["stale_history_warning"].fillna(False).any():
        st.warning(
            "Algunas competiciones solo tienen historial antiguo (>365 días). "
            "Sus probabilidades deben interpretarse con cautela."
        )
    if not upcoming["kickoff_is_confirmed"].all():
        st.warning(
            "Algunos partidos solo tienen fecha, sin hora confirmada. Se muestran "
            "como «hora por confirmar» y no se pueden simular durante su día en Bogotá."
        )
    return upcoming


def _format_kickoff_colombia(
    commence_time: object,
    local_kickoff: object,
) -> str:
    timestamp = pd.Timestamp(commence_time)
    if pd.isna(local_kickoff):
        return (
            f"Fecha de calendario: {timestamp.tz_convert('America/Bogota'):%Y-%m-%d} "
            "— hora por confirmar"
        )
    return f"{timestamp.tz_convert('America/Bogota'):%Y-%m-%d %H:%M}"


def _filter_fixtures(fixtures: pd.DataFrame) -> pd.DataFrame:
    if fixtures.empty:
        return fixtures.copy()
    filtered = fixtures.copy()
    filtered["commence_time"] = pd.to_datetime(
        filtered["commence_time"], errors="coerce", utc=True
    )
    filtered = filtered.loc[filtered["commence_time"].notna()].copy()
    if filtered.empty:
        return filtered

    st.subheader("Filtros de partidos")
    competitions = sorted(filtered["competition"].dropna().unique())
    selected_competitions = st.multiselect(
        "Ligas",
        options=competitions,
        default=competitions,
        key="fixture_competition_filter",
    )
    filtered = filtered.loc[filtered["competition"].isin(selected_competitions)]
    if filtered.empty:
        st.info("No hay partidos en las ligas seleccionadas.")
        return filtered

    local_dates = filtered["commence_time"].dt.tz_convert("America/Bogota").dt.date
    start_date, end_date = st.date_input(
        "Rango de fechas (hora de Colombia)",
        value=(min(local_dates), max(local_dates)),
        key="fixture_date_filter",
    )
    filtered_dates = filtered["commence_time"].dt.tz_convert(
        "America/Bogota"
    ).dt.date
    filtered = filtered.loc[
        filtered_dates.between(start_date, end_date)
    ].copy()
    if filtered.empty:
        st.info("No hay partidos dentro del rango de fechas seleccionado.")
        return filtered

    teams = sorted(
        set(filtered["home_team"].dropna()) | set(filtered["away_team"].dropna())
    )
    selected_teams = st.multiselect(
        "Equipos (local o visitante)",
        options=teams,
        key="fixture_team_filter",
    )
    if selected_teams:
        filtered = filtered.loc[
            filtered["home_team"].isin(selected_teams)
            | filtered["away_team"].isin(selected_teams)
        ].copy()
    if filtered.empty:
        st.info("No hay partidos para los equipos seleccionados.")
        return filtered

    labels = {
        row.source_id: (
            f"{_format_kickoff_colombia(row.commence_time, getattr(row, 'local_kickoff', None))} | "
            f"{row.competition} | {row.home_team} vs {row.away_team} "
            f"({row.source_id})"
        )
        for row in filtered.itertuples(index=False)
    }
    selected_match = st.selectbox(
        "Partido específico",
        options=["Todos", *labels.values()],
        key="fixture_match_filter",
    )
    if selected_match != "Todos":
        selected_id = next(
            source_id for source_id, label in labels.items() if label == selected_match
        )
        filtered = filtered.loc[filtered["source_id"] == selected_id].copy()
    return filtered


def _result_name(home_goals: object, away_goals: object) -> str | None:
    if pd.isna(home_goals) or pd.isna(away_goals):
        return None
    if home_goals > away_goals:
        return "Gana local"
    if home_goals == away_goals:
        return "Empate"
    return "Gana visitante"


def _highlight_result_rows(row: pd.Series) -> list[str]:
    white_style = ["background-color: #ffffff"] * len(row)
    actual_result = row.get("Resultado real")
    predicted_result = row.get("Resultado estimado")
    actual_score = row.get("Marcador real")
    if (
        pd.isna(actual_result)
        or not isinstance(actual_result, str)
        or not actual_result.strip()
        or pd.isna(actual_score)
        or not isinstance(actual_score, str)
        or not actual_score.strip()
    ):
        return white_style
    if (
        pd.isna(predicted_result)
        or not isinstance(predicted_result, str)
        or not predicted_result.strip()
    ):
        return white_style
    if actual_result != predicted_result:
        return [f"background-color: #f8d7da"] * len(row)
    exact_score = row.get("Marcador real") == row.get("Marcador predicho")
    color = "#82d28b" if exact_score else "#e2f2e4"
    return [f"background-color: {color}"] * len(row)


def _render_manual_results(
    fixtures: pd.DataFrame,
    forecasts: pd.DataFrame,
    outcomes: pd.DataFrame,
) -> None:
    now = pd.Timestamp(datetime.now(timezone.utc))
    kickoff = pd.to_datetime(fixtures["commence_time"], errors="coerce", utc=True)
    past = fixtures.loc[
        ~fixtures.apply(
            lambda row: fixture_is_simulatable(
                kickoff.loc[row.name],
                row.get("local_kickoff"),
                now,
                str(row["competition_key"]),
            ),
            axis=1,
        )
    ].copy()
    st.subheader("Marcadores reales y aciertos")

    engine = get_engine()
    col_api, col_export = st.columns(2)

    with col_api:
        if st.button("🔄 Sincronizar resultados desde API (Gratis)", use_container_width=True):
            with st.spinner("Consultando OpenLigaDB..."):
                sync_stats = sync_finished_matches_from_apis(engine)
            st.cache_data.clear()
            st.success(
                f"Sincronización completada: {sync_stats['updated']} marcadores actualizados "
                f"(de {sync_stats['pending']} pendientes) y portafolios liquidados."
            )
            st.rerun()

    with col_export:
        only_bets_flag = bool(st.session_state.get("filter_only_pending_bets_manual", False))
        csv_bytes = export_pending_results_csv(engine, only_with_bets=only_bets_flag)
        st.download_button(
            label="⬇️ Descargar plantilla de pendientes (CSV)",
            data=csv_bytes,
            file_name="partidos_pendientes_resultados.csv",
            mime="text/csv",
            use_container_width=True,
        )


    uploaded_results = st.file_uploader(
        "📥 Subir archivo con marcadores reales (CSV o Excel .xlsx)",
        type=["csv", "xlsx"],
        help="Descarga la plantilla de pendientes, completa las columnas home_goals y away_goals y súbela aquí.",
    )

    if uploaded_results is not None:
        if st.button("✅ Procesar archivo y liquidar Paper Trading", type="primary"):
            try:
                summary = import_results_from_file(
                    engine,
                    uploaded_results.getvalue(),
                    uploaded_results.name,
                )
                st.cache_data.clear()
                st.success(
                    f"Archivo procesado: {summary['updated_in_db']} partidos actualizados en BD "
                    f"y portafolios de Paper Trading recalculados."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Error al procesar el archivo: {exc}")

    st.divider()

    if not past.empty:
        cutoff_utc = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=150)
        past = past[pd.to_datetime(past["commence_time"], utc=True, errors="coerce") <= cutoff_utc].copy()

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        only_pending_bets = st.checkbox(
            "Mostrar solo partidos con apuestas pendientes de liquidar",
            value=False,
            key="filter_only_pending_bets_manual",
        )
    with col_f2:
        only_missing_scores = st.checkbox(
            "Mostrar solo partidos sin marcador guardado",
            value=True,
            key="filter_only_missing_scores_manual",
        )

    if only_pending_bets and not past.empty:
        pending_ids = set(
            get_pending_results_df(engine, only_with_bets=True)["source_id"].astype(str).tolist()
        )
        past = past[past["source_id"].astype(str).isin(pending_ids)].copy()

    if only_missing_scores and not past.empty and not outcomes.empty:
        saved_ids = set(
            outcomes.dropna(subset=["actual_home_goals", "actual_away_goals"])["source_id"]
            .astype(str)
            .tolist()
        )
        past = past[~past["source_id"].astype(str).isin(saved_ids)].copy()

    if past.empty:
        st.info("No hay partidos pendientes con los filtros seleccionados.")
        return



    predictions = forecasts.drop(
        columns=["updated_at", "model_generated_at"], errors="ignore"
    )
    results = past.merge(predictions, on="source_id", how="left", validate="one_to_one")
    results = results.merge(
        outcomes.loc[:, ["source_id", "actual_home_goals", "actual_away_goals"]],
        on="source_id",
        how="left",
        validate="one_to_one",
    )
    results["kickoff_colombia"] = results.apply(
        lambda row: _format_kickoff_colombia(
            row["commence_time"],
            row.get("local_kickoff"),
        ),
        axis=1,
    )
    results["predicted_score"] = results.apply(
        lambda row: (
            f"{int(row['predicted_home_goals'])}-{int(row['predicted_away_goals'])}"
            if pd.notna(row.get("predicted_home_goals"))
            and pd.notna(row.get("predicted_away_goals"))
            else pd.NA
        ),
        axis=1,
    )
    results["actual_result"] = results.apply(
        lambda row: _result_name(
            row["actual_home_goals"], row["actual_away_goals"]
        ),
        axis=1,
    )
    results["actual_score"] = results.apply(
        lambda row: (
            f"{int(row['actual_home_goals'])}-{int(row['actual_away_goals'])}"
            if pd.notna(row["actual_home_goals"])
            and pd.notna(row["actual_away_goals"])
            else pd.NA
        ),
        axis=1,
    )
    editable = results.loc[
        :,
        [
            "source_id",
            "kickoff_colombia",
            "competition",
            "home_team",
            "away_team",
            "predicted_result",
            "predicted_score",
            "actual_home_goals",
            "actual_away_goals",
            "actual_result",
            "actual_score",
        ],
    ].rename(
        columns={
            "kickoff_colombia": "Inicio (Colombia)",
            "competition": "Liga",
            "home_team": "Local",
            "away_team": "Visitante",
            "predicted_result": "Resultado estimado",
            "predicted_score": "Marcador predicho",
            "actual_home_goals": "Goles local",
            "actual_away_goals": "Goles visitante",
            "actual_result": "Resultado real",
            "actual_score": "Marcador real",
        }
    )
    editor_revision = st.session_state.get("outcome_editor_revision", 0)
    edited = st.data_editor(
        editable,
        key=f"manual_outcomes_editor_{editor_revision}",
        hide_index=True,
        width="stretch",
        num_rows="fixed",
        disabled=[
            "source_id",
            "Inicio (Colombia)",
            "Liga",
            "Local",
            "Visitante",
            "Resultado estimado",
            "Marcador predicho",
            "Resultado real",
            "Marcador real",
        ],
        column_config={
            "source_id": None,
            "Goles local": st.column_config.NumberColumn(
                "Goles local", min_value=0, step=1, format="%d"
            ),
            "Goles visitante": st.column_config.NumberColumn(
                "Goles visitante", min_value=0, step=1, format="%d"
            ),
        },
    )
    if st.button("Guardar marcadores reales", key="save_match_outcomes"):
        changes = edited.loc[
            :, ["source_id", "Goles local", "Goles visitante"]
        ].rename(
            columns={
                "Goles local": "actual_home_goals",
                "Goles visitante": "actual_away_goals",
            }
        )
        try:
            saved, cleared = save_match_outcomes(changes)
        except (SQLAlchemyError, ValueError) as exc:
            st.error(f"No se pudieron guardar los marcadores: {exc}")
        else:
            try:
                with get_engine().begin() as connection:
                    settled_tickets = settle_pending_portfolios(connection)
            except (SQLAlchemyError, RuntimeError, ValueError) as exc:
                st.error(
                    "Los marcadores se guardaron, pero no se pudieron liquidar "
                    f"los tickets pendientes: {exc}"
                )
            else:
                st.success(
                    f"Marcadores guardados: {saved}; anotaciones eliminadas: "
                    f"{cleared}; tickets liquidados: {settled_tickets}."
                )
                st.session_state["outcome_editor_revision"] = editor_revision + 1
                st.rerun()

    results["Resultado estimado"] = results["predicted_result"].fillna("")
    results["Marcador predicho"] = results["predicted_score"].fillna("")
    results["Resultado real"] = results["actual_result"].fillna("")
    results["Marcador real"] = results["actual_score"].fillna("")
    styled = results.rename(
        columns={
            "kickoff_colombia": "Inicio (Colombia)",
            "competition": "Liga",
            "home_team": "Local",
            "away_team": "Visitante",
        }
    ).loc[
        :,
        [
            "Inicio (Colombia)",
            "Liga",
            "Local",
            "Visitante",
            "Resultado estimado",
            "Marcador predicho",
            "Resultado real",
            "Marcador real",
        ],
    ]
    st.dataframe(
        styled.style.apply(_highlight_result_rows, axis=1),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Blanco: partido sin marcador real registrado. "
        "Rojo claro: pronóstico 1X2 incorrecto. Verde claro: acierto 1X2. "
        "Verde intenso: acierto 1X2 y del marcador exacto. "
        "El marcador exacto es una estimación Poisson independiente del clasificador 1X2."
    )


def _calibration_chart(predictions: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Calibración ideal",
            line={"dash": "dash", "color": "gray"},
        )
    )
    edges = [index / 5 for index in range(6)]
    for label, result in zip(RESULT_LABELS, (0, 1, 2)):
        probabilities = predictions[f"{label}_probability"].astype(float)
        observed = predictions["target"].astype(int).eq(result)
        bins = pd.cut(probabilities, bins=edges, include_lowest=True)
        curve = (
            pd.DataFrame({"bin": bins, "probability": probabilities, "observed": observed})
            .groupby("bin", observed=False)
            .agg(mean_probability=("probability", "mean"), observed_rate=("observed", "mean"))
            .dropna()
        )
        if not curve.empty:
            figure.add_trace(
                go.Scatter(
                    x=curve["mean_probability"],
                    y=curve["observed_rate"],
                    mode="lines+markers",
                    name=label.replace("_", " ").title(),
                )
            )
    figure.update_layout(
        title="Calibración por resultado 1X2",
        xaxis_title="Probabilidad media predicha",
        yaxis_title="Frecuencia observada",
        xaxis={"range": [0, 1]},
        yaxis={"range": [0, 1]},
        height=440,
    )
    return figure


def _latest_odds_snapshots(
    odds: pd.DataFrame,
    fixtures: pd.DataFrame,
) -> pd.DataFrame:
    if odds.empty:
        return pd.DataFrame()
    latest = (
        odds.sort_values("retrieved_at")
        .drop_duplicates(
            ["sport_key", "provider_event_id", "bookmaker", "market", "outcome"],
            keep="last",
        )
        .copy()
    )
    return link_odds_snapshots_to_fixtures(latest, fixtures)


def _add_model_probabilities(
    latest: pd.DataFrame,
    forecasts: pd.DataFrame,
) -> pd.DataFrame:
    if latest.empty:
        return pd.DataFrame()
    latest = latest.copy()
    forecast_by_source = (
        forecasts.set_index("source_id").to_dict(orient="index")
        if not forecasts.empty
        else {}
    )
    model_probabilities: list[float | None] = []
    for row in latest.itertuples(index=False):
        source_id = getattr(row, "source_id")
        outcome_key = normalize_odds_team_key(str(row.outcome))
        home_key = normalize_odds_team_key(str(row.home_team))
        away_key = normalize_odds_team_key(str(row.away_team))
        forecast = (
            forecast_by_source.get(source_id)
            if isinstance(source_id, str)
            else None
        )
        if forecast is None:
            model_probabilities.append(None)
        elif outcome_key == home_key:
            model_probabilities.append(float(forecast["home_win_probability"]))
        elif outcome_key == away_key:
            model_probabilities.append(float(forecast["away_win_probability"]))
        elif outcome_key in {"draw", "tie", "empate"}:
            model_probabilities.append(float(forecast["draw_probability"]))
        else:
            model_probabilities.append(None)

    latest["model_probability"] = pd.Series(
        model_probabilities,
        index=latest.index,
        dtype="float64",
    )
    latest["model_market_difference"] = (
        latest["model_probability"] - latest["no_vig_probability"]
    )
    latest["bookmaker_display"] = latest["bookmaker_title"].fillna(
        latest["bookmaker"]
    )
    return latest


def _odds_display(latest: pd.DataFrame) -> pd.DataFrame:
    if latest.empty:
        return pd.DataFrame()
    latest = latest.copy()
    latest["kickoff_colombia"] = pd.to_datetime(
        latest["commence_time"], errors="coerce", utc=True
    ).dt.tz_convert("America/Bogota")
    latest["provider_updated_colombia"] = pd.to_datetime(
        latest["provider_updated_at"], errors="coerce", utc=True
    ).dt.tz_convert("America/Bogota")
    latest["retrieved_colombia"] = pd.to_datetime(
        latest["retrieved_at"], errors="coerce", utc=True
    ).dt.tz_convert("America/Bogota")
    latest["match"] = latest["home_team"] + " vs " + latest["away_team"]
    return latest.rename(
        columns={
            "kickoff_colombia": "Inicio (Colombia)",
            "bookmaker_display": "Casa",
            "outcome": "Resultado",
            "decimal_odds": "Cuota decimal",
            "no_vig_probability": "Prob. mercado sin margen",
            "model_probability": "Prob. modelo",
            "model_market_difference": "Diferencia modelo-mercado",
            "provider_updated_colombia": "Actualizada por proveedor (Colombia)",
            "retrieved_colombia": "Capturada (Colombia)",
        }
    ).loc[
        :,
        [
            "Inicio (Colombia)",
            "match",
            "Casa",
            "Resultado",
            "Cuota decimal",
            "Prob. mercado sin margen",
            "Prob. modelo",
            "Diferencia modelo-mercado",
            "Actualizada por proveedor (Colombia)",
            "Capturada (Colombia)",
        ],
    ].rename(columns={"match": "Partido"})


def _best_simulator_quote(
    odds: pd.DataFrame,
    source_id: str,
    result: str,
    home_team: str,
    away_team: str,
) -> tuple[float | None, str | None]:
    if odds.empty:
        return None, None
    available = odds.loc[
        (odds["source_id"] == source_id) & (odds["market"] == "h2h")
    ]
    if result == "1":
        matches = available.loc[
            available["outcome"].map(
                lambda value: normalize_odds_team_key(str(value))
            )
            == normalize_odds_team_key(home_team)
        ]
    elif result == "2":
        matches = available.loc[
            available["outcome"].map(
                lambda value: normalize_odds_team_key(str(value))
            )
            == normalize_odds_team_key(away_team)
        ]
    else:
        matches = available.loc[
            available["outcome"]
            .astype(str)
            .str.casefold()
            .isin({"draw", "tie", "empate"})
        ]
    if matches.empty:
        return None, None
    best_price = float(matches["decimal_odds"].max())
    best_rows = matches.loc[matches["decimal_odds"] == best_price]
    bookmakers = best_rows["bookmaker_title"].fillna(
        best_rows["bookmaker"]
    ).dropna().astype(str).unique()
    return best_price, " / ".join(sorted(bookmakers))


def _format_cop(amount: float) -> str:
    return f"${amount:,.0f} COP".replace(",", ".")


def _render_paper_trading_history(
    starting_bankroll: float,
    portfolios: pd.DataFrame,
    tickets: pd.DataFrame,
    legs: pd.DataFrame,
    benchmarks: pd.DataFrame,
    settled_tickets: int,
) -> None:
    recalculate = st.button(
        "🔄 Recalcular / Liquidar pendientes",
        key="paper_trading_recalculate",
    )
    if recalculate:
        st.success(f"Tickets liquidados en esta revisión: {settled_tickets}.")

    settled_portfolios = portfolios.loc[portfolios["status"] == "SETTLED"]
    total_invested = sum(
        (float(value) for value in settled_portfolios["total_stake_cop"]),
        start=0.0,
    )
    total_return = sum(
        (
            float(value)
            for value in settled_portfolios["total_return_cop"].dropna()
        ),
        start=0.0,
    )
    net_profit = sum(
        (float(value) for value in settled_portfolios["net_profit_cop"].dropna()),
        start=0.0,
    )
    settled_stake = sum(
        (float(value) for value in settled_portfolios["total_stake_cop"]),
        start=0.0,
    )
    roi = net_profit / settled_stake * 100 if settled_stake else None
    recovered_shields = 0
    for portfolio in settled_portfolios.itertuples(index=False):
        shield = tickets.loc[
            (tickets["portfolio_id"] == portfolio.id)
            & (tickets["tier_name"] == "Segura (Escudo)")
        ]
        if (
            not shield.empty
            and float(shield.iloc[0]["payout_cop"])
            >= float(portfolio.total_stake_cop)
        ):
            recovered_shields += 1
    survival_rate = (
        recovered_shields / len(settled_portfolios) * 100
        if not settled_portfolios.empty
        else None
    )

    metrics = st.columns(5)
    metrics[0].metric("Total Invertido Simulado", _format_cop(total_invested))
    metrics[1].metric("Retorno Total Acumulado", _format_cop(total_return))
    metrics[2].metric("Ganancia / Pérdida Neta", _format_cop(net_profit))
    metrics[3].metric("ROI Global", f"{roi:.2f}%" if roi is not None else "—")
    metrics[4].metric(
        "Supervivencia del Escudo (≥100%)",
        f"{survival_rate:.1f}%" if survival_rate is not None else "—",
    )
    st.caption(
        "El ROI y la supervivencia consideran solo portafolios liquidados; el total "
        "invertido incluye también los que siguen pendientes. El Escudo sobrevive "
        "cuando su pago recupera al menos el presupuesto total de la jornada."
    )

    curves = {}
    for strategy, label in (
        ("ladder", "Estrategia Escalera"),
        ("singles", "Sencillas iguales"),
        ("parlay", "Parlay puro"),
    ):
        curve = build_bankroll_curve(
            portfolios,
            benchmarks,
            starting_bankroll,
            strategy,
        )
        curves[label] = curve.set_index("timestamp")["bankroll_cop"]
    bankroll_chart = pd.concat(curves, axis=1).sort_index().ffill()
    st.subheader("Bankroll Tracker · comparación de estrategias")
    st.line_chart(bankroll_chart, width="stretch")
    st.caption(
        "Cada curva parte del saldo inicial y suma la utilidad o pérdida neta al "
        "liquidar cada jornada. Los benchmarks se calculan con las mismas selecciones, "
        "cuotas congeladas y presupuesto."
    )

    comparison = compare_settled_strategies(portfolios, benchmarks)
    if comparison.empty:
        st.info(
            "La comparación histórica aparecerá cuando una jornada esté liquidada "
            "y todos sus partidos tengan marcador registrado."
        )
    else:
        comparison_stake = sum(
            float(
                portfolios.loc[
                    portfolios["id"] == portfolio_id, "total_stake_cop"
                ].iloc[0]
            )
            for portfolio_id in comparison["portfolio_id"]
        )
        strategy_columns = [
            ("ladder", "Estrategia Escalera"),
            ("singles", "Sencillas iguales"),
            ("parlay", "Parlay puro"),
        ]
        comparison_metrics = st.columns(3)
        for column, (prefix, title) in zip(comparison_metrics, strategy_columns):
            net = float(comparison[f"{prefix}_net_profit_cop"].sum())
            strategy_roi = net / comparison_stake * 100 if comparison_stake else 0
            column.metric(
                f"{title} · utilidad comparada",
                _format_cop(net),
                delta=f"ROI {strategy_roi:.2f}%",
            )

        comparison_display = comparison.merge(
            portfolios.loc[:, ["id", "notes"]],
            left_on="portfolio_id",
            right_on="id",
            how="left",
            validate="one_to_one",
        )
        comparison_display["Fecha"] = pd.to_datetime(
            comparison_display["created_at"], errors="coerce", utc=True
        ).dt.tz_convert("America/Bogota")
        comparison_display["Casa"] = comparison_display["notes"].fillna("—")
        comparison_display = comparison_display.rename(
            columns={
                "ladder_return_cop": "Retorno Escalera (COP)",
                "ladder_net_profit_cop": "Utilidad Escalera (COP)",
                "singles_return_cop": "Retorno Sencillas (COP)",
                "singles_net_profit_cop": "Utilidad Sencillas (COP)",
                "parlay_return_cop": "Retorno Parlay (COP)",
                "parlay_net_profit_cop": "Utilidad Parlay (COP)",
            }
        )
        st.dataframe(
            comparison_display.loc[
                :,
                [
                    "portfolio_id",
                    "Fecha",
                    "Casa",
                    "Retorno Escalera (COP)",
                    "Utilidad Escalera (COP)",
                    "Retorno Sencillas (COP)",
                    "Utilidad Sencillas (COP)",
                    "Retorno Parlay (COP)",
                    "Utilidad Parlay (COP)",
                ],
            ].rename(columns={"portfolio_id": "Portafolio"}),
            hide_index=True,
            width="stretch",
        )

    portfolio_display = portfolios.copy()
    portfolio_display["Fecha"] = pd.to_datetime(
        portfolio_display["created_at"], errors="coerce", utc=True
    ).dt.tz_convert("America/Bogota")
    portfolio_display["Casa"] = portfolio_display["notes"].fillna("—")
    portfolio_display["Monto apostado (COP)"] = portfolio_display[
        "total_stake_cop"
    ].map(float)
    portfolio_display["Retorno (COP)"] = portfolio_display[
        "total_return_cop"
    ].map(lambda value: float(value) if pd.notna(value) else None)
    portfolio_display["Utilidad neta (COP)"] = portfolio_display[
        "net_profit_cop"
    ].map(lambda value: float(value) if pd.notna(value) else None)
    st.subheader("Portafolios congelados")
    if portfolio_display.empty:
        st.info("Aún no hay portafolios congelados en Paper Trading.")
    else:
        st.dataframe(
            portfolio_display.loc[
                :,
                [
                    "Fecha",
                    "Casa",
                    "Monto apostado (COP)",
                    "status",
                    "Retorno (COP)",
                    "Utilidad neta (COP)",
                ],
            ].rename(columns={"status": "Estado"}),
            hide_index=True,
            width="stretch",
        )

    for portfolio in portfolios.itertuples(index=False):
        with st.expander(
            f"Portafolio #{portfolio.id} — {portfolio.status}",
        ):
            portfolio_tickets = tickets.loc[
                tickets["portfolio_id"] == portfolio.id
            ]
            for ticket in portfolio_tickets.itertuples(index=False):
                st.markdown(f"**{ticket.tier_name}** · {ticket.status}")
                st.caption(
                    f"Monto: {_format_cop(float(ticket.stake_cop))} · "
                    f"Cuota combinada: {float(ticket.combined_odds):.2f} · "
                    f"Probabilidad modelo: {float(ticket.model_prob):.2%} · "
                    f"Retorno: {_format_cop(float(ticket.payout_cop))}"
                )
                ticket_legs = legs.loc[legs["ticket_id"] == ticket.id]
                if ticket_legs.empty:
                    st.caption("Nivel sin selecciones activas en esta simulación.")
                    continue
                leg_display = ticket_legs.rename(
                    columns={
                        "match_label": "Partido",
                        "kickoff_utc": "Inicio UTC",
                        "selection": "Selección 1X2",
                        "frozen_odds": "Cuota congelada",
                        "frozen_model_prob": "Prob. modelo congelada",
                        "leg_status": "Estado",
                    }
                ).loc[
                    :,
                    [
                        "Partido",
                        "Inicio UTC",
                        "Selección 1X2",
                        "Cuota congelada",
                        "Prob. modelo congelada",
                        "Estado",
                    ],
                ]
                st.dataframe(
                    leg_display,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Cuota congelada": st.column_config.NumberColumn(
                            format="%.2f"
                        ),
                        "Prob. modelo congelada": st.column_config.NumberColumn(
                            format="%.1%"
                        ),
                    },
                )


def _render_ladder_results(simulation: LadderSimulation) -> None:
    if simulation.safe_cap_applied:
        st.warning(
            "La cuota base es baja: el monto calculado para el Escudo supera el "
            "75% del presupuesto, así que se limitó a ese porcentaje."
        )

    levels = [
        ("🛡️ Segura (Escudo)", simulation.safe_ticket),
        ("⚙️ Mediana (Motor)", simulation.medium_ticket),
        ("🚀 Emergente (Cohete)", simulation.emerging_ticket),
    ]
    columns = st.columns(3)
    for column, (title, ticket) in zip(columns, levels):
        with column:
            with st.container(border=True):
                st.subheader(title)
                if ticket.selections:
                    st.caption(
                        "Partidos: "
                        + "; ".join(selection.label for selection in ticket.selections)
                    )
                    st.metric("Probabilidad del ticket", f"{ticket.probability:.2%}")
                    st.metric("Cuota total", f"{ticket.combined_odds:.2f}")
                else:
                    st.info("No aplica con esta cantidad de partidos.")
                    st.metric("Probabilidad del ticket", "—")
                    st.metric("Cuota total", "—")
                st.metric("Monto exacto a apostar", _format_cop(ticket.stake))
                st.metric(
                    "Pago potencial si acierta",
                    _format_cop(ticket.potential_payout),
                )

    st.subheader("Escenarios de Retorno")
    scenarios = pd.DataFrame(
        [
            {
                "Escenario": scenario.label,
                "Probabilidad": f"{scenario.probability:.2%}",
                "Pago total (COP)": _format_cop(scenario.total_payout),
                "Ganancia/pérdida neta (COP)": _format_cop(scenario.net_result),
            }
            for scenario in simulation.scenarios
        ]
    )
    st.dataframe(scenarios, hide_index=True, width="stretch")
    st.caption(
        "Los importes incluyen el retorno de las apuestas ganadoras. La escalera "
        "trata como excluyentes los resultados 1X2 del mismo partido y supone "
        "independencia entre partidos; no es una recomendación ni garantiza recuperar "
        "el presupuesto."
    )


def _render_betting_simulator(
    fixtures: pd.DataFrame,
    forecasts: pd.DataFrame,
    odds: pd.DataFrame,
) -> None:
    st.divider()
    st.header("Simulador de Apuestas")
    st.caption(
        "Simulación matemática educativa basada en probabilidades experimentales. "
        "No envía apuestas ni garantiza resultados."
    )
    try:
        with get_engine().begin() as connection:
            settled_tickets = settle_pending_portfolios(connection)
        (
            paper_portfolios,
            paper_tickets,
            paper_legs,
            paper_benchmarks,
        ) = read_paper_trading_records()
    except (SQLAlchemyError, RuntimeError, ValueError) as exc:
        st.error(f"No se pudo cargar Paper Trading: {exc}")
        return

    bankroll_column, info_column = st.columns([1, 2])
    with bankroll_column:
        starting_bankroll = st.number_input(
            "Saldo inicial simulado (COP)",
            min_value=0,
            value=200_000,
            step=10_000,
            format="%d",
            key="paper_starting_bankroll",
        )
    available_bankroll = calculate_current_bankroll(
        paper_portfolios,
        starting_bankroll,
    )
    suggested_budget = suggested_journey_stake(available_bankroll)
    previous_suggestion = st.session_state.get("_paper_last_suggested_budget")
    current_budget = st.session_state.get("bet_simulator_budget")
    if (
        current_budget is None
        or previous_suggestion is None
        or current_budget == previous_suggestion
    ):
        st.session_state["bet_simulator_budget"] = suggested_budget
    st.session_state["_paper_last_suggested_budget"] = suggested_budget
    with info_column:
        balance_metrics = st.columns(2)
        risk_status = get_strategy_risk_status(starting_bankroll=starting_bankroll)
        balance_metrics[0].metric(
            "Banca disponible",
            _format_cop(float(available_bankroll)),
            delta=f"Drawdown {risk_status['drawdown_pct']:.1%}" if risk_status['drawdown_pct'] > 0 else "En pico",
            delta_color="inverse",
        )
        if risk_status["is_paused"]:
            st.error(
                f"🛑 ESTRATEGIA PAUSADA (Circuit Breaker): {risk_status['pause_reason']}"
            )
            if st.button("🔄 Reactivar estrategia manualmente", key="reset_circuit_breaker_btn"):
                reset_circuit_breaker(starting_bankroll=starting_bankroll)
                st.rerun()
        elif risk_status["warning_reason"]:
            st.warning(f"⚠️ {risk_status['warning_reason']}")
        balance_metrics[1].metric(
            "Monto sugerido por jornada (5%)",
            _format_cop(suggested_budget),
        )
    budget = st.number_input(
        "Presupuesto total (COP)",
        min_value=0,
        step=100,
        format="%d",
        key="bet_simulator_budget",
    )
    st.caption(
        "El presupuesto sugerido se calcula sobre la banca disponible y se redondea "
        "a COP 100, con mínimo COP 5.000. Puedes editarlo; cada portafolio conserva "
        "el monto real congelado."
    )
    single_tab, ladder_tab, history_tab = st.tabs(
        [
            "Sencillas vs. Parlay",
            "Estrategia Escalera (Portafolio)",
            "📊 Historial Paper Trading",
        ]
    )
    with history_tab:
        _render_paper_trading_history(
            float(starting_bankroll),
            paper_portfolios,
            paper_tickets,
            paper_legs,
            paper_benchmarks,
            settled_tickets,
        )

    if fixtures.empty or forecasts.empty:
        with single_tab:
            st.info("No hay fixtures con pronósticos 1X2 disponibles para simular.")
        with ladder_tab:
            st.info("No hay fixtures con pronósticos 1X2 disponibles para simular.")
        return

    now = pd.Timestamp(datetime.now(timezone.utc))
    upcoming = fixtures.copy()
    upcoming["commence_time"] = pd.to_datetime(
        upcoming["commence_time"], errors="coerce", utc=True
    )
    upcoming = upcoming.loc[
        upcoming.apply(
            lambda row: fixture_is_simulatable(
                row["commence_time"],
                row.get("local_kickoff"),
                now,
                str(row["competition_key"]),
            ),
            axis=1,
        )
    ]
    probability_columns = [
        "home_win_probability",
        "draw_probability",
        "away_win_probability",
    ]
    forecast_view = forecasts.loc[
        :, ["source_id", *probability_columns]
    ].dropna(subset=probability_columns)
    eligible = upcoming.merge(
        forecast_view,
        on="source_id",
        how="inner",
        validate="one_to_one",
    )
    if eligible.empty:
        with single_tab:
            st.info("No hay próximos partidos con predicción 1X2 disponible.")
        with ladder_tab:
            st.info("No hay próximos partidos con predicción 1X2 disponible.")
        return

    fixture_labels = {
        row.source_id: (
            f"{row.home_team} vs {row.away_team} — "
            f"{_format_kickoff_colombia(row.commence_time, getattr(row, 'local_kickoff', None))}"
        )
        for row in eligible.itertuples(index=False)
    }
    selected_ids = st.multiselect(
        f"Selecciona partidos (máximo {MAX_SELECTIONS} para calcular "
        "todos los escenarios)",
        options=list(fixture_labels),
        format_func=lambda source_id: fixture_labels[source_id],
        max_selections=MAX_SELECTIONS,
        key="bet_simulator_fixtures",
    )

    latest_odds = _latest_odds_snapshots(odds, fixtures)
    fixture_by_id = eligible.set_index("source_id")
    selected_bets: list[BetSelection] = []
    selected_paper_selections: list[PaperTradingSelection] = []
    selected_results_by_fixture: dict[str, str] = {}
    missing_prices: list[str] = []
    for source_id in selected_ids:
        fixture = fixture_by_id.loc[source_id]
        with st.container(border=True):
            selection_rows = st.columns([2.4, 1.5, 1, 1.5, 1.7])
            result_column = selection_rows[1]
            probability_column = selection_rows[2]
            price_column = selection_rows[3]
            reference_column = selection_rows[4]
            selection_rows[0].markdown(
                f"**{fixture['home_team']} vs {fixture['away_team']}**"
            )
            result_labels = {
                "1": f"1 - {fixture['home_team']}",
                "X": "X - Empate",
                "2": f"2 - {fixture['away_team']}",
            }
            result = result_column.selectbox(
                "Resultado 1X2",
                options=["1", "X", "2"],
                format_func=result_labels.__getitem__,
                key=f"bet_simulator_result_{source_id}",
            )
            if result == "1":
                model_probability = float(fixture["home_win_probability"])
            elif result == "2":
                model_probability = float(fixture["away_win_probability"])
            else:
                model_probability = float(fixture["draw_probability"])
            selected_results_by_fixture[source_id] = result
            probability_column.metric("P_modelo", f"{model_probability:.2%}")

            reference_price, reference_bookmakers = _best_simulator_quote(
                latest_odds,
                source_id,
                result,
                str(fixture["home_team"]),
                str(fixture["away_team"]),
            )
            price = price_column.number_input(
                "Cuota decimal",
                min_value=1.01,
                value=reference_price,
                step=0.01,
                format="%.2f",
                placeholder="Ingresa la cuota",
                key=f"bet_simulator_odds_{source_id}_{result}",
            )
            if reference_price is None:
                reference_column.caption(
                    "Sin cuota observada; ingresa tu cuota local."
                )
            else:
                reference_column.caption(
                    f"Mejor snapshot: {reference_price:.2f} "
                    f"({reference_bookmakers or 'casa no identificada'})"
                )
            if price is None:
                missing_prices.append(fixture_labels[source_id])
            else:
                bet_label = (
                    f"{fixture['home_team']} vs {fixture['away_team']} "
                    f"({result_labels[result]})"
                )
                selected_bets.append(
                    BetSelection(
                        probability=model_probability,
                        decimal_odds=float(price),
                        label=bet_label,
                        fixture_source_id=str(source_id),
                        outcome=result,
                    )
                )
                selected_paper_selections.append(
                    PaperTradingSelection(
                        fixture_source_id=source_id,
                        match_label=(
                            f"{fixture['home_team']} vs {fixture['away_team']}"
                        ),
                        bet_label=bet_label,
                        kickoff_utc=fixture["commence_time"].to_pydatetime(),
                        selection=result,
                        frozen_odds=float(price),
                        frozen_model_prob=model_probability,
                    )
                )

    if not selected_ids:
        with single_tab:
            st.info("Selecciona al menos un partido para configurar la simulación.")
        with ladder_tab:
            st.info("Selecciona al menos un partido para configurar la escalera.")
        return

    if missing_prices:
        with single_tab:
            st.warning(
                "Ingresa una cuota decimal para cada selección sin cuota observada "
                "antes de calcular."
            )
        with ladder_tab:
            st.warning(
                "Ingresa una cuota decimal para cada selección sin cuota observada "
                "antes de calcular."
            )
        return

    with single_tab:
        try:
            simulation = simulate_betting_modes(selected_bets, float(budget))
        except ValueError as exc:
            st.error(f"No se pudo completar la simulación: {exc}")
        else:
            parlay_column, singles_column = st.columns(2)
            with parlay_column:
                st.subheader("Jugar en Parlay")
                metrics = st.columns(2)
                metrics[0].metric(
                    "Probabilidad de acertar todo",
                    f"{simulation.parlay.win_probability:.2%}",
                )
                metrics[1].metric(
                    "Cuota combinada",
                    f"{simulation.parlay.combined_odds:.2f}",
                )
                metrics = st.columns(2)
                metrics[0].metric(
                    "Pago si acierta",
                    _format_cop(simulation.parlay.payout_if_won),
                )
                metrics[1].metric(
                    "Ganancia neta si acierta",
                    _format_cop(simulation.parlay.net_profit_if_won),
                )
                st.metric(
                    "Valor esperado (EV)",
                    f"{simulation.parlay.expected_value_ratio:+.2%}",
                )

            with singles_column:
                st.subheader("Jugar en Sencillas")
                metrics = st.columns(2)
                metrics[0].metric(
                    "Probabilidad de salir con ganancia",
                    f"{simulation.singles.probability_net_profit:.2%}",
                )
                metrics[1].metric(
                    "Probabilidad de perder todo",
                    f"{simulation.singles.probability_lose_all:.2%}",
                )
                metrics = st.columns(2)
                metrics[0].metric(
                    "Monto por apuesta",
                    _format_cop(simulation.singles.stake_per_bet),
                )
                metrics[1].metric(
                    "Cuota promedio",
                    f"{simulation.singles.average_odds:.2f}",
                )
                metrics = st.columns(2)
                metrics[0].metric(
                    "Pago máximo posible",
                    _format_cop(simulation.singles.max_payout),
                )
                metrics[1].metric(
                    "Pago promedio esperado",
                    _format_cop(simulation.singles.expected_payout),
                )
                metrics = st.columns(2)
                metrics[0].metric(
                    "Ganancia neta esperada",
                    _format_cop(simulation.singles.expected_net_profit),
                )
                metrics[1].metric(
                    "Valor esperado (EV)",
                    f"{simulation.singles.expected_value_ratio:+.2%}",
                )
            st.caption(
                "Los escenarios exactos suponen independencia entre partidos; las "
                "correlaciones entre resultados no están modeladas. EV se expresa "
                "como retorno esperado relativo al monto invertido."
            )

    with ladder_tab:
        best_selection = max(
            selected_bets,
            key=lambda selection: selection.probability,
        )
        default_shield_fixture = best_selection.fixture_source_id
        shield_fixture_key = "bet_simulator_shield_fixture"
        shield_result_key = "bet_simulator_shield_result"
        if st.session_state.get(shield_fixture_key) not in selected_ids:
            st.session_state[shield_fixture_key] = default_shield_fixture
        shield_fixture_id = st.session_state[shield_fixture_key]
        if (
            st.session_state.get("_bet_simulator_shield_result_fixture")
            != shield_fixture_id
        ):
            st.session_state[shield_result_key] = selected_results_by_fixture[
                shield_fixture_id
            ]
            st.session_state["_bet_simulator_shield_result_fixture"] = (
                shield_fixture_id
            )
        shield_columns = st.columns([1.5, 1, 1.5])
        shield_source_id = shield_columns[0].selectbox(
            "Partido del Escudo",
            options=selected_ids,
            format_func=lambda source_id: fixture_labels[source_id],
            key=shield_fixture_key,
        )
        shield_fixture = fixture_by_id.loc[shield_source_id]
        shield_result_labels = {
            "1": f"1 - {shield_fixture['home_team']}",
            "X": "X - Empate",
            "2": f"2 - {shield_fixture['away_team']}",
        }
        shield_result = shield_columns[1].selectbox(
            "Resultado del Escudo",
            options=["1", "X", "2"],
            format_func=shield_result_labels.__getitem__,
            key=shield_result_key,
        )
        shield_probability = {
            "1": float(shield_fixture["home_win_probability"]),
            "X": float(shield_fixture["draw_probability"]),
            "2": float(shield_fixture["away_win_probability"]),
        }[shield_result]
        shield_reference_price, shield_reference_bookmakers = (
            _best_simulator_quote(
                latest_odds,
                shield_source_id,
                shield_result,
                str(shield_fixture["home_team"]),
                str(shield_fixture["away_team"]),
            )
        )
        shield_price = shield_columns[2].number_input(
            "Cuota decimal del Escudo",
            min_value=1.01,
            value=shield_reference_price,
            step=0.01,
            format="%.2f",
            placeholder="Ingresa la cuota",
            key=f"bet_simulator_shield_odds_{shield_source_id}_{shield_result}",
        )
        st.caption(
            "Por defecto se usa la selección principal con mayor probabilidad. "
            "Puedes cambiar partido y resultado (por ejemplo, elegir el equipo "
            "contrario). También puedes editar qué selecciones principales llevan "
            "Motor y Cohete."
        )
        if shield_reference_price is None:
            st.caption("El Escudo no tiene cuota observada; ingresa tu cuota local.")
        else:
            st.caption(
                f"Mejor snapshot del Escudo: {shield_reference_price:.2f} "
                f"({shield_reference_bookmakers or 'casa no identificada'})"
            )
        if shield_price is None:
            st.warning("Ingresa una cuota decimal para el Escudo antes de calcular.")
            return

        shield_bet_label = (
            f"Escudo: {shield_fixture['home_team']} vs "
            f"{shield_fixture['away_team']} "
            f"({shield_result_labels[shield_result]})"
        )
        shield_selection = BetSelection(
            probability=shield_probability,
            decimal_odds=float(shield_price),
            label=shield_bet_label,
            fixture_source_id=str(shield_source_id),
            outcome=shield_result,
        )
        shield_paper_selection = PaperTradingSelection(
            fixture_source_id=str(shield_source_id),
            match_label=(
                f"{shield_fixture['home_team']} vs {shield_fixture['away_team']}"
            ),
            bet_label=shield_bet_label,
            kickoff_utc=shield_fixture["commence_time"].to_pydatetime(),
            selection=shield_result,
            frozen_odds=float(shield_price),
            frozen_model_prob=shield_probability,
        )
        primary_selections = tuple(
            sorted(
                selected_bets,
                key=lambda selection: selection.probability,
                reverse=True,
            )
        )
        primary_by_label = {
            selection.label: selection for selection in primary_selections
        }
        primary_labels = list(primary_by_label)
        single_opposite_shield = len(primary_selections) == 1 and not any(
            selection.fixture_source_id == shield_selection.fixture_source_id
            and selection.outcome == shield_selection.outcome
            for selection in primary_selections
        )
        motor_active = len(primary_selections) >= 2 or single_opposite_shield
        if len(primary_selections) >= 2:
            default_motor_labels = [
                selection.label for selection in primary_selections[:2]
            ]
        elif single_opposite_shield:
            default_motor_labels = [
                selection.label for selection in primary_selections
            ]
        else:
            default_motor_labels = []
        default_emerging_labels = (
            primary_labels if len(primary_selections) >= 3 else []
        )
        motor_key = "bet_simulator_motor_selections"
        emerging_key = "bet_simulator_emerging_selections"
        for key, defaults in (
            (motor_key, default_motor_labels),
            (emerging_key, default_emerging_labels),
        ):
            current = st.session_state.get(key)
            if current is None or any(
                label not in primary_by_label for label in current
            ):
                st.session_state[key] = defaults
        if not motor_active:
            st.session_state[motor_key] = []
        if len(primary_selections) < 3:
            st.session_state[emerging_key] = []

        motor_column, emerging_column = st.columns(2)
        with motor_column:
            if motor_active:
                st.multiselect(
                    "Apuestas incluidas en Motor",
                    options=primary_labels,
                    key=motor_key,
                )
                st.caption(
                    "Por defecto incluye las dos selecciones principales con mayor "
                    "probabilidad."
                )
            else:
                st.info("Motor no aplica con esta cantidad de partidos.")
        with emerging_column:
            if len(primary_selections) >= 3:
                st.multiselect(
                    "Apuestas incluidas en Cohete",
                    options=primary_labels,
                    key=emerging_key,
                )
                st.caption(
                    "Por defecto incluye todas las selecciones principales."
                )
            else:
                st.info("Cohete no aplica con menos de tres partidos.")

        motor_bets = tuple(
            primary_by_label[label]
            for label in st.session_state[motor_key]
            if label in primary_by_label
        )
        emerging_bets = tuple(
            primary_by_label[label]
            for label in st.session_state[emerging_key]
            if label in primary_by_label
        )
        if float(budget) > 0 and motor_active and not motor_bets:
            st.warning("Selecciona al menos una apuesta para Motor.")
            return
        if (
            float(budget) > 0
            and len(primary_selections) >= 3
            and not emerging_bets
        ):
            st.warning("Selecciona al menos una apuesta para Cohete.")
            return
        try:
            ladder = simulate_ladder(
                selected_bets,
                float(budget),
                shield_selection=shield_selection,
                motor_selections=motor_bets,
                emerging_selections=emerging_bets,
            )
        except ValueError as exc:
            st.error(f"No se pudo completar la estrategia escalera: {exc}")
        else:
            _render_ladder_results(ladder)
            all_legs_to_audit = [
                ("Motor/Cohete", sel) for sel in selected_paper_selections
            ] + [("Escudo", shield_paper_selection)]
            audit_rows = []
            has_risk_warning = False
            for tier_tag, leg_item in all_legs_to_audit:
                tier_key = "shield" if tier_tag == "Escudo" else "single"
                implied_market = 1.0 / float(leg_item.frozen_odds)
                eval_res = evaluate_selection_risk(
                    model_prob=float(leg_item.frozen_model_prob),
                    market_no_vig_prob=implied_market,
                    odds=float(leg_item.frozen_odds),
                    bankroll_cop=Decimal(str(ladder.budget)),
                    tier=tier_key,
                    shrinkage_weight=DEFAULT_SHRINKAGE_WEIGHT,
                )
                if not eval_res.is_approved:
                    has_risk_warning = True
                audit_rows.append(
                    {
                        "Rol": tier_tag,
                        "Partido": leg_item.match_label,
                        "Sel.": leg_item.selection,
                        "Cuota": round(float(leg_item.frozen_odds), 2),
                        "Prob. Modelo": f"{float(leg_item.frozen_model_prob):.1%}",
                        "Prob. Shrinkage": f"{eval_res.adjusted_probability:.1%}",
                        "EV Ajustado": f"{eval_res.expected_ev_pct:+.1%}",
                        "Filtro Riesgo": "✅ Aprobada" if eval_res.is_approved else f"⚠️ {eval_res.rejection_reason}",
                    }
                )
            with st.expander("🛡️ Auditoría de Riesgo (Shrinkage + Cuota/EV Mínimo)", expanded=has_risk_warning):
                st.dataframe(pd.DataFrame(audit_rows), hide_index=True, width="stretch")
                if has_risk_warning:
                    st.warning(
                        "Al menos una selección tiene cuota o EV ajustado por debajo del umbral óptimo. "
                        "Puedes continuar en Paper Trading para registrar el dato, o ajustar tus selecciones."
                    )
            notes = st.text_input(
                "Casa de apuestas (opcional)",
                value="Wplay",
                max_chars=80,
                key="paper_trading_notes",
            )
            col_freeze_manual, col_freeze_auto = st.columns(2)
            with col_freeze_manual:
                if st.button(
                    "🔒 Congelar Portafolio en Paper Trading",
                    type="primary",
                    key="freeze_paper_trading_portfolio",
                    use_container_width=True,
                ):
                    try:
                        portfolio_id = freeze_ladder_portfolio(
                            ladder,
                            [*selected_paper_selections, shield_paper_selection],
                            notes=notes,
                        )
                    except (SQLAlchemyError, RuntimeError, ValueError) as exc:
                        st.error(f"No se pudo congelar el portafolio: {exc}")
                    else:
                        st.success(
                            f"Portafolio #{portfolio_id} congelado en Paper Trading ({notes or 'Manual'})."
                        )
            with col_freeze_auto:
                if st.button(
                    "🤖 Respaldo The Odds API (Auto-Congelar)",
                    key="freeze_paper_trading_auto_backup",
                    help="Congela el portafolio usando las cuotas actuales de The Odds API cuando no alcances a revisarlas en Wplay.",
                    use_container_width=True,
                ):
                    try:
                        portfolio_id = freeze_ladder_portfolio(
                            ladder,
                            [*selected_paper_selections, shield_paper_selection],
                            notes="TheOddsAPI (Auto-Backup)",
                        )
                    except (SQLAlchemyError, RuntimeError, ValueError) as exc:
                        st.error(f"No se pudo congelar el respaldo automático: {exc}")
                    else:
                        st.success(
                            f"Portafolio #{portfolio_id} congelado como respaldo automático (TheOddsAPI)."
                        )
    _render_weekly_audit_section(
        paper_portfolios=paper_portfolios,
        paper_legs=paper_legs,
        starting_bankroll=starting_bankroll,
    )


def _render_weekly_audit_section(
    paper_portfolios: pd.DataFrame,
    paper_legs: pd.DataFrame,
    starting_bankroll: float,
) -> None:
    with st.expander("📊 Reporte Semanal Anti-Autoengaño (CLV, ROI vs. EV y Z-Score)", expanded=False):
        report = build_weekly_audit_report(
            portfolios=paper_portfolios,
            legs=paper_legs,
            starting_bankroll=starting_bankroll,
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Jornadas / Apuestas", f"{report['settled_journeys']} / {report['settled_bets']}")
        c2.metric(
            "ROI Realizado vs. EV",
            f"{report['realized_roi_pct']:+.1%}",
            delta=f"EV esp. {report['expected_ev_pct']:+.1%}",
        )
        clv_text = f"{report['avg_clv_pct']:+.2%}" if report["avg_clv_pct"] is not None else "Sin cierre aún"
        c3.metric("CLV Promedio", clv_text, delta=f"{report['clv_samples']} muestras")
        c4.metric("Z-Score (Mín. 100 ap.)", f"{report['z_score']:+.2f}")

        if report["is_statistically_significant"]:
            st.success(report["significance_verdict"])
        else:
            st.info(
                f"🔬 {report['significance_verdict']} "
                "No modifiques parámetros ni aumentes el stake hasta superar las 100 apuestas liquidadas."
            )


def _render_odds_panel(
    odds: pd.DataFrame,
    forecasts: pd.DataFrame,
    fixtures: pd.DataFrame,
) -> None:
    with st.expander("Cuotas 1X2 y comparación de mercado"):
        st.caption(
            "La consulta es manual. Listar ligas no consume créditos; cada consulta "
            "solicita solo h2h y una región. Las cuotas se guardan como snapshots."
        )
        if st.button("Cargar ligas disponibles", key="load_odds_sports"):
            _load_odds_sports()
        if st.session_state.get("odds_sports_message"):
            st.success(st.session_state["odds_sports_message"])
        if st.session_state.get("odds_sports_error"):
            st.error(
                "No se pudieron cargar las ligas: "
                f"{st.session_state['odds_sports_error']}"
            )
        sports = st.session_state.get("odds_sports", [])
        if sports:
            sports_by_key = {sport["key"]: sport for sport in sports}
            selected_sport = st.selectbox(
                "Liga del proveedor",
                options=list(sports_by_key),
                format_func=lambda key: (
                    f"{sports_by_key[key].get('title', key)} ({key})"
                ),
                key="odds_sport_key",
            )
            region = st.selectbox(
                "Región de casas",
                options=["eu", "uk", "us", "us2", "au"],
                index=0,
                key="odds_region",
            )
            if st.button(
                "Consultar cuotas (h2h, una región)",
                key="refresh_odds_snapshot",
            ):
                _refresh_odds(selected_sport, region)
                st.rerun()
        else:
            st.info(
                "Configura THE_ODDS_API_KEY en el .env local y carga las ligas "
                "disponibles para comenzar."
            )
        if st.session_state.get("odds_refresh_summary"):
            st.success(st.session_state["odds_refresh_summary"])
        if st.session_state.get("odds_refresh_error"):
            st.error(
                "No se pudieron consultar las cuotas: "
                f"{st.session_state['odds_refresh_error']}"
            )
        if odds.empty:
            st.info("Todavía no hay snapshots de cuotas guardados.")
        else:
            latest = _add_model_probabilities(
                _latest_odds_snapshots(odds, fixtures),
                forecasts,
            )
            display = _odds_display(latest)
            quick_read = summarize_odds_value(latest)
            quick_read["Mejor Cuota (Casa)"] = quick_read.apply(
                lambda row: (
                    f"{row['best_decimal_odds']:.2f} ({row['best_bookmakers']})"
                    if row["best_bookmakers"]
                    else f"{row['best_decimal_odds']:.2f}"
                ),
                axis=1,
            )
            quick_read["Prob. Mercado (sin margen)"] = quick_read[
                "market_probability"
            ].map(lambda value: f"{value:.2%}" if pd.notna(value) else "—")
            quick_read["Prob. Tu Modelo"] = quick_read["model_probability"].map(
                lambda value: f"{value:.2%}" if pd.notna(value) else "—"
            )
            quick_read["Diferencia"] = quick_read["probability_edge"].map(
                lambda value: f"{value * 100:+.2f} pp" if pd.notna(value) else "—"
            )
            quick_read["Valor Esperado (EV)"] = quick_read[
                "expected_value_pct"
            ].map(lambda value: f"{value:+.1f}%" if pd.notna(value) else "—")
            quick_read = quick_read.rename(
                columns={
                    "match": "Partido",
                    "selection_status": "Selección con valor",
                    "quick_read": "Lectura rápida",
                }
            ).loc[
                :,
                [
                    "Partido",
                    "Selección con valor",
                    "Mejor Cuota (Casa)",
                    "Prob. Mercado (sin margen)",
                    "Prob. Tu Modelo",
                    "Diferencia",
                    "Valor Esperado (EV)",
                    "Lectura rápida",
                ],
            ]
            st.subheader("Lectura rápida por selección 1X2")
            st.caption(
                "El mercado es la mediana de probabilidades sin margen entre casas; "
                "la cuota es la mejor observada. EV = (probabilidad del modelo × "
                "cuota) − 1. EV positivo es una estimación experimental, no una "
                "recomendación ni garantía de resultado."
            )
            st.dataframe(quick_read, hide_index=True, width="stretch")
            st.dataframe(
                display,
                hide_index=True,
                width="stretch",
                column_config={
                    "Cuota decimal": st.column_config.NumberColumn(format="%.2f"),
                    "Prob. mercado sin margen": st.column_config.NumberColumn(
                        format="%.1%"
                    ),
                    "Prob. modelo": st.column_config.NumberColumn(format="%.1%"),
                    "Diferencia modelo-mercado": st.column_config.NumberColumn(
                        format="%.1%"
                    ),
                },
            )
        st.caption(
            "La probabilidad de mercado elimina el margen del bookmaker. La diferencia "
            "con el modelo es experimental, puede no existir si no se vinculó el "
            "evento, y no constituye una recomendación de apuesta."
        )


def _render_news_panel(fixtures: pd.DataFrame) -> None:
    with st.expander("Bitácora de noticias"):
        st.caption(
            "La búsqueda es manual y consulta titulares de cualquiera de los equipos "
            "del partido. Se guarda la fecha publicada, la fecha de consulta y el "
            "enlace a la fuente; las noticias no alteran el modelo."
        )
        if fixtures.empty:
            st.info("No hay fixtures filtrados para consultar noticias.")
            return

        fixture_labels = {
            row.source_id: (
                f"{row.home_team} vs {row.away_team} — "
                f"{row.commence_time.tz_convert('America/Bogota'):%Y-%m-%d %H:%M}"
            )
            for row in fixtures.itertuples(index=False)
        }
        source_id = st.selectbox(
            "Partido para la bitácora",
            options=list(fixture_labels),
            format_func=lambda key: fixture_labels[key],
            key="news_fixture_source_id",
        )
        if st.button("Buscar noticias del partido", key="refresh_match_news"):
            _refresh_news(source_id)
            st.rerun()
        if st.session_state.get("news_refresh_source_id") == source_id:
            if st.session_state.get("news_refresh_summary"):
                st.success(st.session_state["news_refresh_summary"])
            if st.session_state.get("news_refresh_error"):
                st.error(
                    "No se pudieron consultar noticias: "
                    f"{st.session_state['news_refresh_error']}"
                )
        try:
            articles = read_match_news(source_id)
        except SQLAlchemyError as exc:
            st.error(f"No se pudo leer la bitácora de noticias: {exc}")
            return
        if articles.empty:
            st.info(
                "No hay noticias guardadas para este partido. Configura GNEWS_API_KEY "
                "en el .env local y usa «Buscar noticias del partido»."
            )
            return

        _render_news_risk_badge(articles)

        articles["published_colombia"] = pd.to_datetime(
            articles["published_at"], errors="coerce", utc=True
        ).dt.tz_convert("America/Bogota")

        articles["published_colombia"] = pd.to_datetime(
            articles["published_at"], errors="coerce", utc=True
        ).dt.tz_convert("America/Bogota")
        articles["first_seen_colombia"] = pd.to_datetime(
            articles["first_seen_at"], errors="coerce", utc=True
        ).dt.tz_convert("America/Bogota")
        articles["last_seen_colombia"] = pd.to_datetime(
            articles["last_seen_at"], errors="coerce", utc=True
        ).dt.tz_convert("America/Bogota")
        display = articles.rename(
            columns={
                "published_colombia": "Publicada (Colombia)",
                "publisher": "Medio",
                "title": "Titular",
                "description": "Descripción breve",
                "article_url": "Enlace",
                "first_seen_colombia": "Primera consulta (Colombia)",
                "last_seen_colombia": "Última consulta (Colombia)",
            }
        ).loc[
            :,
            [
                "Publicada (Colombia)",
                "Medio",
                "Titular",
                "Descripción breve",
                "Enlace",
                "Primera consulta (Colombia)",
                "Última consulta (Colombia)",
            ],
        ]
        st.dataframe(
            display,
            hide_index=True,
            width="stretch",
            column_config={
                "Enlace": st.column_config.LinkColumn(
                    "Fuente", display_text="Abrir artículo"
                )
            },
        )
        st.caption(
            "El plan gratuito de GNews puede tener hasta 12 horas de retraso. "
            "Solo se conserva un extracto breve y el enlace; verifica la noticia "
            "en el medio original antes de sacar conclusiones."
        )


def _render_dashboard() -> None:
    fixtures = pd.DataFrame()
    forecasts = pd.DataFrame()
    venues = pd.DataFrame()
    st.title("Sport Value Bet")
    st.caption(
        "Predicciones 1X2 experimentales basadas en resultados previos. "
        "El marcador exacto es un pronóstico Poisson separado. "
        "No constituyen recomendaciones de apuesta."
    )
    if not _initialize_database():
        st.stop()

    st.subheader("Ligas a consultar")
    selected_additional_leagues = st.multiselect(
        "Ligas",
        options=list(FIXTURE_LEAGUES),
        default=list(FIXTURE_LEAGUES),
        format_func=lambda competition_key: FIXTURE_LEAGUES[competition_key][0],
        key="fixture_leagues",
    )
    selected_thesportsdb_ids = [
        FIXTURE_LEAGUES[competition_key][1]
        for competition_key in selected_additional_leagues
        if FIXTURE_LEAGUES[competition_key][1] is not None
    ]

    if "fixture_refresh_attempted" not in st.session_state:
        st.session_state["fixture_refresh_attempted"] = True
        _refresh_fixtures(
            selected_additional_leagues,
            selected_thesportsdb_ids,
        )

    if st.session_state.get("fixture_refresh_message"):
        st.success(st.session_state["fixture_refresh_message"])
    if st.session_state.get("fixture_refresh_error"):
        st.error(
            "No se pudieron actualizar los fixtures desde las fuentes: "
            f"{st.session_state['fixture_refresh_error']}"
        )
    if st.session_state.get("fixture_forecast_warning"):
        st.warning(st.session_state["fixture_forecast_warning"])

    if st.button("Actualizar fixtures ahora"):
        _refresh_fixtures(
            selected_additional_leagues,
            selected_thesportsdb_ids,
        )
        if st.session_state.get("fixture_refresh_message"):
            st.success(st.session_state["fixture_refresh_message"])
        if st.session_state.get("fixture_refresh_error"):
            st.error(
                "No se pudieron actualizar los fixtures desde las fuentes: "
                f"{st.session_state['fixture_refresh_error']}"
            )

    try:
        sync_odds_fixture_links()
        fixtures = read_fixtures()
        history = read_historical_matches()
        forecasts = read_forecasts()
        outcomes = read_match_outcomes()
        venues = read_team_venues()
        odds = read_odds_snapshots()
    except SQLAlchemyError as exc:
        st.error(f"No se pudieron leer los datos de PostgreSQL: {exc}")
        st.stop()

    with st.expander("Estadios y altitud"):
        st.caption(
            "Contexto del estadio consultado bajo demanda. La altitud se muestra "
            "como dato descriptivo; todavía no modifica las predicciones."
        )
        retry_unmatched = st.checkbox(
            "Reintentar equipos sin coincidencia exacta",
            key="retry_unmatched_venues",
        )
        if st.button("Consultar estadios y altitudes"):
            _refresh_venues(retry_unmatched)
            st.rerun()
        if st.session_state.get("venue_refresh_summary"):
            st.success(st.session_state["venue_refresh_summary"])
        if st.session_state.get("venue_refresh_error"):
            st.error(
                "No se pudieron consultar los estadios: "
                f"{st.session_state['venue_refresh_error']}"
            )
        for team_name in st.session_state.get("venue_refresh_unmatched", []):
            st.warning(f"No se encontró una sede exacta para {team_name}.")
        for error in st.session_state.get("venue_refresh_errors", []):
            st.error(error)
        st.caption(
            "Fuentes: TheSportsDB para equipo/estadio y OpenTopoData (SRTM 90 m) "
            "para elevación. La búsqueda se limita a 20 equipos por solicitud."
        )

    filtered_fixtures = _filter_fixtures(fixtures)
    fixtures_view = _upcoming_table(filtered_fixtures, forecasts)
    if fixtures_view.empty:
        st.info("No hay partidos futuros para los filtros seleccionados.")
    else:
        if not venues.empty:
            venue_view = venues.loc[
                venues["status"] == "matched",
                ["team_key", "stadium_name", "altitude_m"],
            ].rename(
                columns={
                    "stadium_name": "Estadio",
                    "altitude_m": "Altitud (m)",
                }
            )
            fixtures_view = fixtures_view.merge(
                venue_view,
                left_on="home_team_key",
                right_on="team_key",
                how="left",
                validate="many_to_one",
            ).drop(columns="team_key")
            fixtures_view["Estadio"] = fixtures_view["Estadio"].fillna("Sin dato")
        display = fixtures_view.rename(
            columns={
                "competition": "Competición",
                "home_team": "Local",
                "away_team": "Visitante",
                "kickoff_display": "Inicio (Colombia)",
                "predicted_result": "Resultado estimado",
                "predicted_score": "Marcador predicho",
                "home_win_probability": "Gana local",
                "draw_probability": "Empate",
                "away_win_probability": "Gana visitante",
                "source": "Fuente",
                "stale_history_warning": "Historial antiguo",
            }
        )
        visible_columns = [
            "Inicio (Colombia)",
            "Competición",
            "Local",
            "Visitante",
            "Estadio",
            "Altitud (m)",
            "Resultado estimado",
            "Marcador predicho",
            "Gana local",
            "Empate",
            "Gana visitante",
            "Historial antiguo",
            "Fuente",
        ]
        visible_columns = [column for column in visible_columns if column in display]
        st.subheader("Próximos partidos")
        st.dataframe(
            display[visible_columns],
            hide_index=True,
            width="stretch",
            column_config={
                "Gana local": st.column_config.NumberColumn(format="%.1%"),
                "Empate": st.column_config.NumberColumn(format="%.1%"),
                "Gana visitante": st.column_config.NumberColumn(format="%.1%"),
            },
        )
        st.caption(
            "Las probabilidades requieren al menos 50 partidos y las tres clases 1X2 "
            "en el historial disponible. El marcador exacto requiere al menos cinco "
            "partidos previos del local en casa y del visitante fuera."
        )

    _render_odds_panel(odds, forecasts, fixtures)
    _render_betting_simulator(filtered_fixtures, forecasts, odds)
    _render_news_panel(filtered_fixtures)

    st.divider()
    _render_manual_results(filtered_fixtures, forecasts, outcomes)

    st.divider()
    st.header("Evaluación temporal")
    if history.empty:
        st.info(
            "La base de datos no tiene resultados todavía. Ejecuta "
            "`uv run python -m src.pipeline ingest-history` para cargar el historial."
        )
        return
    try:
        coverage, metrics, predictions, skipped = validate_history()
    except (SQLAlchemyError, ValueError) as exc:
        st.error(f"No se pudo evaluar el historial: {exc}")
        return

    st.subheader("Cobertura importada")
    st.dataframe(coverage, hide_index=True, width="stretch")
    if not metrics.empty:
        st.subheader("Métricas de backtesting")
        st.caption(
            "Prueba en una temporada posterior (o en el último 20% cronológico si "
            "solo hay una). Menor log loss/Brier y mayor accuracy/macro-F1 son mejores."
        )
        st.dataframe(
            metrics.sort_values(["competition_key", "model"]),
            hide_index=True,
            width="stretch",
            column_config={
                "log_loss": st.column_config.NumberColumn(format="%.3f"),
                "brier_score": st.column_config.NumberColumn(format="%.3f"),
                "accuracy": st.column_config.NumberColumn(format="%.1%"),
                "macro_f1": st.column_config.NumberColumn(format="%.3f"),
            },
        )
        left, right = st.columns(2)
        with left:
            figure = px.bar(
                metrics,
                x="competition",
                y="log_loss",
                color="model",
                barmode="group",
                title="Log loss: modelo vs. baseline",
            )
            st.plotly_chart(figure, width="stretch")
        with right:
            st.plotly_chart(_calibration_chart(predictions), width="stretch")

        model_predictions = predictions.copy()
        predicted_classes = model_predictions[
            [f"{label}_probability" for label in RESULT_LABELS]
        ].to_numpy().argmax(axis=1)
        matrix = confusion_matrix(
            model_predictions["target"].astype(int),
            predicted_classes,
            labels=[0, 1, 2],
        )
        confusion_figure = px.imshow(
            matrix,
            text_auto=True,
            x=["Local", "Empate", "Visitante"],
            y=["Local", "Empate", "Visitante"],
            labels={"x": "Predicción", "y": "Resultado real", "color": "Partidos"},
            title="Matriz de confusión del modelo",
        )
        st.plotly_chart(confusion_figure, width="stretch")
    else:
        st.warning("No hay competiciones con suficientes datos para calcular métricas.")
    for competition, reason in skipped.items():
        st.warning(f"Backtest omitido para {competition}: {reason}")


if __name__ == "__main__":
    _render_dashboard()
