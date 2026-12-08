"""Normalización de cuotas y métricas para el modelo de fútbol."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from datetime import timezone
from typing import Any

import pandas as pd


HISTORY_COLUMNS = (
    "competition",
    "match_date",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
)
FIXTURE_COLUMNS = (
    "event_id",
    "competition",
    "commence_time",
    "home_team",
    "away_team",
)
ODDS_COLUMNS = (
    "sport_key",
    "event_id",
    "commence_time",
    "home_team",
    "away_team",
    "bookmaker",
    "bookmaker_title",
    "provider_updated_at",
    "market",
    "outcome",
    "decimal_odds",
    "point",
    "implied_probability",
    "no_vig_probability",
    "market_overround",
)
MODEL_COLUMNS = (
    "event_id",
    "outcome",
    "model_probability",
    "expected_home_goals",
    "expected_away_goals",
    "model_data_cutoff",
)
SCORELINE_COLUMNS = (
    "event_id",
    "predicted_home_goals",
    "predicted_away_goals",
    "predicted_score",
    "expected_home_goals",
    "expected_away_goals",
)
VALUE_COLUMNS = (
    "model_probability",
    "probability_edge",
    "expected_value",
    "expected_value_pct",
    "is_value_bet",
)
QUICK_READ_COLUMNS = (
    "event_id",
    "sport_key",
    "commence_time",
    "match",
    "outcome",
    "selection_status",
    "best_decimal_odds",
    "best_bookmakers",
    "market_probability",
    "model_probability",
    "probability_edge",
    "expected_value_pct",
    "quick_read",
)


def normalize_odds(events: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Aplana eventos/cuotas y calcula probabilidad implícita y margen por mercado."""
    rows: list[dict[str, Any]] = []
    for event in events:
        event_id = event.get("id")
        sport_key = event.get("sport_key")
        commence_time = event.get("commence_time")
        home_team = event.get("home_team")
        away_team = event.get("away_team")
        bookmakers = event.get("bookmakers", [])
        if not isinstance(event_id, str) or not isinstance(bookmakers, list):
            raise ValueError("Evento sin identificador o con bookmakers inválidos.")

        for bookmaker in bookmakers:
            if not isinstance(bookmaker, dict) or not isinstance(bookmaker.get("markets", []), list):
                raise ValueError(f"Bookmaker inválido en el evento {event_id}.")
            for market in bookmaker.get("markets", []):
                if not isinstance(market, dict) or not isinstance(market.get("outcomes", []), list):
                    raise ValueError(f"Mercado inválido en el evento {event_id}.")
                for outcome in market.get("outcomes", []):
                    if not isinstance(outcome, dict):
                        raise ValueError(f"Resultado inválido en el evento {event_id}.")
                    price = outcome.get("price")
                    if isinstance(price, bool) or not isinstance(price, (int, float)) or not math.isfinite(price) or price <= 1:
                        raise ValueError(f"Cuota decimal inválida en el evento {event_id}.")
                    rows.append(
                        {
                            "sport_key": sport_key,
                            "event_id": event_id,
                            "commence_time": commence_time,
                            "home_team": home_team,
                            "away_team": away_team,
                            "bookmaker": bookmaker.get("key"),
                            "bookmaker_title": bookmaker.get("title"),
                            "provider_updated_at": bookmaker.get("last_update"),
                            "market": market.get("key"),
                            "outcome": outcome.get("name"),
                            "decimal_odds": float(price),
                            "point": outcome.get("point"),
                        }
                    )

    if not rows:
        return pd.DataFrame(columns=ODDS_COLUMNS)

    result = pd.DataFrame(rows)
    result["implied_probability"] = 1 / result["decimal_odds"]
    market_keys = ["sport_key", "event_id", "bookmaker", "market"]
    result["market_overround"] = result.groupby(market_keys)["implied_probability"].transform("sum")
    result["no_vig_probability"] = result["implied_probability"] / result["market_overround"]
    result["commence_time"] = pd.to_datetime(result["commence_time"], errors="coerce", utc=True)
    result["provider_updated_at"] = pd.to_datetime(
        result["provider_updated_at"], errors="coerce", utc=True
    )
    return result.loc[:, ODDS_COLUMNS].sort_values(
        ["commence_time", "event_id", "bookmaker", "market", "outcome"],
        na_position="last",
    ).reset_index(drop=True)


def estimate_poisson_probabilities(
    matches_history: pd.DataFrame,
    fixtures: pd.DataFrame,
    *,
    min_team_matches: int = 5,
    max_goals: int = 10,
) -> pd.DataFrame:
    """Estima probabilidades 1X2 con fuerzas de ataque/defensa y Poisson.

    El historial debe tener las columnas HISTORY_COLUMNS y las fixtures
    FIXTURE_COLUMNS. Para cada partido solo usa resultados anteriores al inicio
    del evento y de la misma competición.
    """
    _require_columns(matches_history, HISTORY_COLUMNS, "historial")
    _require_columns(fixtures, FIXTURE_COLUMNS, "fixtures")
    if min_team_matches < 1:
        raise ValueError("min_team_matches debe ser al menos 1.")
    if max_goals < 5:
        raise ValueError("max_goals debe ser al menos 5.")
    if fixtures.empty:
        return pd.DataFrame(columns=MODEL_COLUMNS)
    if matches_history.empty:
        raise ValueError("El historial está vacío; no se puede estimar el modelo.")

    history = matches_history.loc[:, HISTORY_COLUMNS].copy()
    history["match_date"] = pd.to_datetime(history["match_date"], errors="coerce", utc=True)
    history["home_goals"] = pd.to_numeric(history["home_goals"], errors="coerce")
    history["away_goals"] = pd.to_numeric(history["away_goals"], errors="coerce")
    if (
        history["match_date"].isna().any()
        or history[["home_goals", "away_goals"]].isna().any().any()
        or (history[["home_goals", "away_goals"]] < 0).any().any()
        or not all(
            math.isfinite(float(value)) and float(value).is_integer()
            for value in history["home_goals"].tolist() + history["away_goals"].tolist()
        )
    ):
        raise ValueError("El historial contiene fechas o goles inválidos.")
    if history[["competition", "home_team", "away_team"]].isna().any().any():
        raise ValueError("El historial contiene competición o equipos vacíos.")

    fixture_rows = fixtures.loc[:, FIXTURE_COLUMNS].copy()
    fixture_rows["commence_time"] = pd.to_datetime(
        fixture_rows["commence_time"], errors="coerce", utc=True
    )
    if fixture_rows["commence_time"].isna().any():
        raise ValueError("Las fixtures contienen fechas de inicio inválidas.")
    if fixture_rows[["event_id", "competition", "home_team", "away_team"]].isna().any().any():
        raise ValueError("Las fixtures contienen identificadores, competición o equipos vacíos.")

    rows: list[dict[str, Any]] = []
    for fixture in fixture_rows.itertuples(index=False):
        prior = history.loc[
            (history["competition"] == fixture.competition)
            & (history["match_date"] < fixture.commence_time)
        ]
        if prior.empty:
            raise ValueError(
                f"No hay historial previo para la competición {fixture.competition!r} "
                f"antes del evento {fixture.event_id!r}."
            )

        home_matches = prior.loc[prior["home_team"] == fixture.home_team]
        away_matches = prior.loc[prior["away_team"] == fixture.away_team]
        if len(home_matches) < min_team_matches or len(away_matches) < min_team_matches:
            raise ValueError(
                f"Historial insuficiente para el evento {fixture.event_id!r}: "
                f"{fixture.home_team!r} como local={len(home_matches)}, "
                f"{fixture.away_team!r} como visitante={len(away_matches)}; "
                f"se requieren {min_team_matches} partidos por condición."
            )

        league_home_average = float(prior["home_goals"].mean())
        league_away_average = float(prior["away_goals"].mean())
        if league_home_average <= 0 or league_away_average <= 0:
            raise ValueError(
                f"El promedio de goles de la competición no permite ajustar Poisson "
                f"para el evento {fixture.event_id!r}."
            )

        home_attack = float(home_matches["home_goals"].mean()) / league_home_average
        home_defence = float(home_matches["away_goals"].mean()) / league_away_average
        away_attack = float(away_matches["away_goals"].mean()) / league_away_average
        away_defence = float(away_matches["home_goals"].mean()) / league_home_average
        expected_home_goals = league_home_average * home_attack * away_defence
        expected_away_goals = league_away_average * away_attack * home_defence

        score_probabilities = [
            (
                _poisson_probability(home_goals, expected_home_goals)
                * _poisson_probability(away_goals, expected_away_goals),
                home_goals,
                away_goals,
            )
            for home_goals in range(max_goals + 1)
            for away_goals in range(max_goals + 1)
        ]
        total_probability = sum(probability for probability, _, _ in score_probabilities)
        if total_probability <= 0 or not math.isfinite(total_probability):
            raise ValueError(f"No se pudo calcular la distribución para {fixture.event_id!r}.")

        home_win = sum(
            probability
            for probability, home_goals, away_goals in score_probabilities
            if home_goals > away_goals
        ) / total_probability
        draw = sum(
            probability
            for probability, home_goals, away_goals in score_probabilities
            if home_goals == away_goals
        ) / total_probability
        away_win = sum(
            probability
            for probability, home_goals, away_goals in score_probabilities
            if home_goals < away_goals
        ) / total_probability
        cutoff = fixture.commence_time.to_pydatetime().astimezone(timezone.utc)
        for outcome, probability in (
            (fixture.home_team, home_win),
            ("Draw", draw),
            (fixture.away_team, away_win),
        ):
            rows.append(
                {
                    "event_id": fixture.event_id,
                    "outcome": outcome,
                    "model_probability": probability,
                    "expected_home_goals": expected_home_goals,
                    "expected_away_goals": expected_away_goals,
                    "model_data_cutoff": cutoff,
                }
            )
    return pd.DataFrame(rows, columns=MODEL_COLUMNS)


def estimate_poisson_scorelines(
    matches_history: pd.DataFrame,
    fixtures: pd.DataFrame,
    *,
    min_team_matches: int = 5,
    max_goals: int = 10,
) -> pd.DataFrame:
    """Estima el marcador modal Poisson cuando cada equipo tiene historial suficiente."""
    _require_columns(matches_history, HISTORY_COLUMNS, "historial")
    _require_columns(fixtures, FIXTURE_COLUMNS, "fixtures")
    if min_team_matches < 1:
        raise ValueError("min_team_matches debe ser al menos 1.")
    if max_goals < 5:
        raise ValueError("max_goals debe ser al menos 5.")
    if fixtures.empty:
        return pd.DataFrame(columns=SCORELINE_COLUMNS)
    if matches_history.empty:
        raise ValueError("El historial está vacío; no se puede estimar el marcador.")

    history = matches_history.loc[:, HISTORY_COLUMNS].copy()
    history["match_date"] = pd.to_datetime(history["match_date"], errors="coerce", utc=True)
    history["home_goals"] = pd.to_numeric(history["home_goals"], errors="coerce")
    history["away_goals"] = pd.to_numeric(history["away_goals"], errors="coerce")
    goals = history[["home_goals", "away_goals"]]
    if (
        history["match_date"].isna().any()
        or goals.isna().any().any()
        or (goals < 0).any().any()
        or not all(
            math.isfinite(float(value)) and float(value).is_integer()
            for value in goals.to_numpy().flatten()
        )
    ):
        raise ValueError("El historial contiene fechas o goles inválidos.")
    if history[["competition", "home_team", "away_team"]].isna().any().any():
        raise ValueError("El historial contiene competición o equipos vacíos.")

    fixture_rows = fixtures.loc[:, FIXTURE_COLUMNS].copy()
    fixture_rows["commence_time"] = pd.to_datetime(
        fixture_rows["commence_time"], errors="coerce", utc=True
    )
    if fixture_rows["commence_time"].isna().any():
        raise ValueError("Las fixtures contienen fechas de inicio inválidas.")
    if fixture_rows[["event_id", "competition", "home_team", "away_team"]].isna().any().any():
        raise ValueError("Las fixtures contienen identificadores, competición o equipos vacíos.")

    rows: list[dict[str, Any]] = []
    for index, fixture in fixture_rows.iterrows():
        prior = history.loc[
            (history["competition"] == fixture["competition"])
            & (history["match_date"] < fixture["commence_time"])
        ]
        if prior.empty:
            continue
        home_matches = prior.loc[prior["home_team"] == fixture["home_team"]]
        away_matches = prior.loc[prior["away_team"] == fixture["away_team"]]
        if len(home_matches) < min_team_matches or len(away_matches) < min_team_matches:
            continue
        if prior["home_goals"].mean() <= 0 or prior["away_goals"].mean() <= 0:
            continue

        model = estimate_poisson_probabilities(
            matches_history,
            fixture_rows.loc[[index]],
            min_team_matches=min_team_matches,
            max_goals=max_goals,
        )
        expected_home_goals = float(model["expected_home_goals"].iloc[0])
        expected_away_goals = float(model["expected_away_goals"].iloc[0])
        score_probabilities = [
            (
                _poisson_probability(home_goals, expected_home_goals)
                * _poisson_probability(away_goals, expected_away_goals),
                home_goals,
                away_goals,
            )
            for home_goals in range(max_goals + 1)
            for away_goals in range(max_goals + 1)
        ]
        highest_probability = max(
            probability for probability, _, _ in score_probabilities
        )
        tied_scores = [
            (home_goals, away_goals)
            for probability, home_goals, away_goals in score_probabilities
            if math.isclose(
                probability,
                highest_probability,
                rel_tol=1e-12,
                abs_tol=1e-15,
            )
        ]
        predicted_home_goals, predicted_away_goals = min(
            tied_scores,
            key=lambda score: (
                abs(score[0] - expected_home_goals)
                + abs(score[1] - expected_away_goals),
                score[0],
                score[1],
            ),
        )
        rows.append(
            {
                "event_id": fixture["event_id"],
                "predicted_home_goals": predicted_home_goals,
                "predicted_away_goals": predicted_away_goals,
                "predicted_score": (
                    f"{predicted_home_goals}-{predicted_away_goals}"
                ),
                "expected_home_goals": expected_home_goals,
                "expected_away_goals": expected_away_goals,
            }
        )
    return pd.DataFrame(rows, columns=SCORELINE_COLUMNS)


def evaluate_value_bets(odds: pd.DataFrame, model_probabilities: pd.DataFrame) -> pd.DataFrame:
    """Cruza probabilidades del modelo con cuotas h2h y calcula edge y EV."""
    required_odds = ("event_id", "market", "outcome", "decimal_odds", "no_vig_probability")
    _require_columns(odds, required_odds, "cuotas")
    _require_columns(model_probabilities, ("event_id", "outcome", "model_probability"), "probabilidades")
    h2h_odds = odds.loc[odds["market"] == "h2h"].copy()
    if h2h_odds.empty:
        result = h2h_odds.copy()
        for column in VALUE_COLUMNS:
            result[column] = pd.Series(dtype="bool" if column == "is_value_bet" else "float64")
        return result

    if model_probabilities.duplicated(["event_id", "outcome"]).any():
        raise ValueError("Hay probabilidades duplicadas para un evento y resultado.")
    if h2h_odds[["event_id", "outcome", "decimal_odds", "no_vig_probability"]].isna().any().any():
        raise ValueError("Las cuotas h2h contienen valores vacíos.")
    if (
        (h2h_odds["decimal_odds"] <= 1).any()
        or not h2h_odds["decimal_odds"].map(math.isfinite).all()
        or (h2h_odds["no_vig_probability"] < 0).any()
        or (h2h_odds["no_vig_probability"] > 1).any()
        or not h2h_odds["no_vig_probability"].map(math.isfinite).all()
        or (model_probabilities["model_probability"] < 0).any()
        or (model_probabilities["model_probability"] > 1).any()
        or not model_probabilities["model_probability"].map(math.isfinite).all()
    ):
        raise ValueError("Cuota o probabilidad del modelo fuera de rango.")

    result = h2h_odds.merge(
        model_probabilities.loc[:, ["event_id", "outcome", "model_probability"]],
        on=["event_id", "outcome"],
        how="inner",
        validate="many_to_one",
    )
    if len(result) != len(h2h_odds):
        raise ValueError("Faltan probabilidades del modelo para uno o más resultados h2h.")
    result["probability_edge"] = result["model_probability"] - result["no_vig_probability"]
    result["expected_value"] = result["model_probability"] * result["decimal_odds"] - 1
    result["expected_value_pct"] = result["expected_value"] * 100
    result["is_value_bet"] = result["expected_value"] > 0
    return result


def summarize_odds_value(odds: pd.DataFrame) -> pd.DataFrame:
    """Resume cada resultado con mediana de mercado, mejor cuota y EV del modelo."""
    required = (
        "sport_key",
        "provider_event_id",
        "commence_time",
        "home_team",
        "away_team",
        "outcome",
        "bookmaker",
        "bookmaker_display",
        "decimal_odds",
        "no_vig_probability",
        "model_probability",
    )
    _require_columns(odds, required, "cuotas para lectura rápida")
    if odds.empty:
        return pd.DataFrame(columns=QUICK_READ_COLUMNS)

    records: list[dict[str, Any]] = []
    for (sport_key, provider_event_id), event in odds.groupby(
        ["sport_key", "provider_event_id"],
        sort=False,
        dropna=False,
    ):
        event_id = f"{sport_key}:{provider_event_id}"
        for outcome, outcome_rows in event.groupby("outcome", sort=False, dropna=False):
            bookmaker_rows = outcome_rows.drop_duplicates("bookmaker", keep="last")
            market_probability = float(bookmaker_rows["no_vig_probability"].median())
            best_decimal_odds = float(outcome_rows["decimal_odds"].max())
            best_rows = outcome_rows.loc[
                outcome_rows["decimal_odds"].map(
                    lambda value: math.isclose(
                        float(value), best_decimal_odds, rel_tol=0, abs_tol=1e-9
                    )
                )
            ]
            best_bookmakers = " / ".join(
                sorted(best_rows["bookmaker_display"].dropna().astype(str).unique())
            )
            model_values = outcome_rows["model_probability"].dropna().astype(float)
            if not model_values.empty and not model_values.map(
                lambda value: math.isclose(
                    value, float(model_values.iloc[0]), rel_tol=0, abs_tol=1e-9
                )
            ).all():
                raise ValueError(
                    f"Probabilidades del modelo inconsistentes para {event_id}, {outcome}."
                )
            records.append(
                {
                    "event_id": event_id,
                    "sport_key": sport_key,
                    "commence_time": outcome_rows["commence_time"].iloc[0],
                    "match": (
                        f"{outcome_rows['home_team'].iloc[0]} vs "
                        f"{outcome_rows['away_team'].iloc[0]}"
                    ),
                    "outcome": outcome,
                    "best_decimal_odds": best_decimal_odds,
                    "best_bookmakers": best_bookmakers,
                    "market_probability": market_probability,
                    "model_probability": (
                        float(model_values.iloc[0]) if not model_values.empty else math.nan
                    ),
                }
            )

    summary = pd.DataFrame(records)
    with_model = summary["model_probability"].notna()
    summary["probability_edge"] = math.nan
    summary["expected_value_pct"] = math.nan
    summary["is_value_bet"] = pd.Series(pd.NA, index=summary.index, dtype="boolean")
    if with_model.any():
        scored = evaluate_value_bets(
            summary.loc[
                with_model,
                ["event_id", "outcome", "best_decimal_odds", "market_probability"],
            ].rename(
                columns={
                    "best_decimal_odds": "decimal_odds",
                    "market_probability": "no_vig_probability",
                }
            ).assign(market="h2h"),
            summary.loc[with_model, ["event_id", "outcome", "model_probability"]],
        )
        score_columns = [
            "probability_edge",
            "expected_value_pct",
            "is_value_bet",
        ]
        summary.loc[with_model, score_columns] = scored[score_columns].to_numpy()

    positive = summary.loc[summary["expected_value_pct"] > 0]
    best_ev_by_event = positive.groupby("event_id")["expected_value_pct"].max().to_dict()
    selections: list[str] = []
    readings: list[str] = []
    for row in summary.itertuples(index=False):
        if pd.isna(row.model_probability):
            selections.append(f"{row.outcome} (sin modelo)")
            readings.append("Sin pronóstico 1X2 enlazado")
        elif row.expected_value_pct <= 0:
            selections.append(f"{row.outcome} (EV no positivo)")
            readings.append("EV no positivo según el modelo")
        else:
            selections.append(f"{row.outcome} (EV positivo)")
            if math.isclose(
                row.expected_value_pct,
                best_ev_by_event[row.event_id],
                rel_tol=0,
                abs_tol=1e-9,
            ):
                readings.append("Mayor EV positivo del partido; estimación experimental")
            else:
                readings.append("EV positivo según el modelo experimental")
    summary["selection_status"] = selections
    summary["quick_read"] = readings
    return summary.loc[:, QUICK_READ_COLUMNS].sort_values(
        ["expected_value_pct", "commence_time"],
        ascending=[False, True],
        na_position="last",
        ignore_index=True,
    )


def _require_columns(frame: pd.DataFrame, columns: Iterable[str], label: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Faltan columnas requeridas en {label}: {', '.join(missing)}.")


def _poisson_probability(goals: int, expected_goals: float) -> float:
    return math.exp(-expected_goals) * expected_goals**goals / math.factorial(goals)
