"""Features temporales unificadas (Dixon-Coles Poisson + Elo), backtesting y probabilidades 1X2."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import date
import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = (
    "elo_difference",
    "form_difference",
    "goal_difference_form",
    "scoring_difference",
    "conceding_difference",
    "rest_difference",
    "home_matches_log",
    "away_matches_log",
    "poisson_home_prob",
    "poisson_draw_prob",
    "poisson_away_prob",
    "poisson_xg_diff",
)
RESULT_LABELS = ("home_win", "draw", "away_win")
RESULT_NAMES = {
    0: "Gana local",
    1: "Empate",
    2: "Gana visitante",
}
HOME_ADVANTAGE_ELO = 60.0
ELO_K_FACTOR = 20.0
DIXON_COLES_RHO = -0.10
MAX_POISSON_GOALS = 6


@dataclass
class TeamState:
    elo: float = 1500.0
    points: deque[int] | None = None
    goals_for: deque[int] | None = None
    goals_against: deque[int] | None = None
    home_for: deque[int] | None = None
    home_against: deque[int] | None = None
    away_for: deque[int] | None = None
    away_against: deque[int] | None = None
    matches: int = 0
    home_matches: int = 0
    away_matches: int = 0
    last_played: date | None = None

    def __post_init__(self) -> None:
        if self.points is None:
            self.points = deque(maxlen=5)
        if self.goals_for is None:
            self.goals_for = deque(maxlen=5)
        if self.goals_against is None:
            self.goals_against = deque(maxlen=5)
        if self.home_for is None:
            self.home_for = deque(maxlen=8)
        if self.home_against is None:
            self.home_against = deque(maxlen=8)
        if self.away_for is None:
            self.away_for = deque(maxlen=8)
        if self.away_against is None:
            self.away_against = deque(maxlen=8)


@dataclass
class LeagueState:
    home_goals: deque[int] | None = None
    away_goals: deque[int] | None = None

    def __post_init__(self) -> None:
        if self.home_goals is None:
            self.home_goals = deque(maxlen=250)
        if self.away_goals is None:
            self.away_goals = deque(maxlen=250)

    @property
    def avg_home_goals(self) -> float:
        return max(float(np.mean(self.home_goals)), 0.6) if self.home_goals else 1.45

    @property
    def avg_away_goals(self) -> float:
        return max(float(np.mean(self.away_goals)), 0.5) if self.away_goals else 1.15


def _validate_history(matches: pd.DataFrame) -> pd.DataFrame:
    required = {
        "source_id",
        "competition_key",
        "season",
        "match_date",
        "match_day",
        "home_team",
        "away_team",
        "home_team_key",
        "away_team_key",
        "home_goals",
        "away_goals",
    }
    missing = sorted(required - set(matches.columns))
    if missing:
        raise ValueError(f"Faltan columnas históricas: {', '.join(missing)}.")
    if matches.empty:
        raise ValueError("No hay resultados históricos para entrenar.")
    frame = matches.copy()
    frame["match_date"] = pd.to_datetime(frame["match_date"], errors="coerce", utc=True)
    frame["match_day"] = pd.to_datetime(frame["match_day"], errors="coerce").dt.date
    frame["home_goals"] = pd.to_numeric(frame["home_goals"], errors="coerce")
    frame["away_goals"] = pd.to_numeric(frame["away_goals"], errors="coerce")
    if (
        frame[[
            "match_date",
            "match_day",
            "source_id",
            "competition_key",
            "home_team",
            "away_team",
            "home_team_key",
            "away_team_key",
        ]]
        .isna()
        .any()
        .any()
    ):
        raise ValueError("El historial contiene fechas, identificadores o equipos vacíos.")
    goals = frame[["home_goals", "away_goals"]]
    if (
        goals.isna().any().any()
        or (goals < 0).any().any()
        or not np.isfinite(goals.to_numpy(dtype=float)).all()
        or not np.equal(goals.to_numpy(dtype=float) % 1, 0).all()
    ):
        raise ValueError("El historial contiene goles inválidos.")
    if frame["source_id"].duplicated().any():
        raise ValueError("El historial contiene IDs de origen duplicados.")
    if (frame["home_team_key"] == frame["away_team_key"]).any():
        raise ValueError("Un partido tiene el mismo equipo como local y visitante.")
    frame["home_goals"] = frame["home_goals"].astype(int)
    frame["away_goals"] = frame["away_goals"].astype(int)
    return frame


def _state(states: dict[str, TeamState], key: str) -> TeamState:
    if key not in states:
        states[key] = TeamState()
    return states[key]


def _recent_average(values: deque[int] | None, default: float) -> float:
    if not values:
        return default
    return float(np.mean(values))


def _dixon_coles_matrix(
    lambda_home: float,
    lambda_away: float,
    rho: float = DIXON_COLES_RHO,
    max_goals: int = MAX_POISSON_GOALS,
) -> np.ndarray:
    lh = float(np.clip(lambda_home, 0.2, 4.5))
    la = float(np.clip(lambda_away, 0.2, 4.5))
    probs_h = np.array([math.exp(-lh) * (lh**i) / math.factorial(i) for i in range(max_goals + 1)])
    probs_a = np.array([math.exp(-la) * (la**j) / math.factorial(j) for j in range(max_goals + 1)])
    matrix = np.outer(probs_h, probs_a)

    tau_00 = max(0.0, 1.0 - lh * la * rho)
    tau_10 = max(0.0, 1.0 + la * rho)
    tau_01 = max(0.0, 1.0 + lh * rho)
    tau_11 = max(0.0, 1.0 - rho)

    matrix[0, 0] *= tau_00
    matrix[1, 0] *= tau_10
    matrix[0, 1] *= tau_01
    matrix[1, 1] *= tau_11

    total = matrix.sum()
    return matrix / total if total > 0 else matrix


def _compute_poisson_signals(
    home: TeamState,
    away: TeamState,
    league: LeagueState,
) -> tuple[float, float, float, float, str | None]:
    avg_h = league.avg_home_goals
    avg_a = league.avg_away_goals

    n_h = len(home.home_for) if home.home_for else 0
    n_a = len(away.away_for) if away.away_for else 0

    h_scored = (sum(home.home_for) + 2.0 * avg_h) / (n_h + 2.0) if home.home_for is not None else avg_h
    h_conceded = (sum(home.home_against) + 2.0 * avg_a) / (n_h + 2.0) if home.home_against is not None else avg_a
    a_scored = (sum(away.away_for) + 2.0 * avg_a) / (n_a + 2.0) if away.away_for is not None else avg_a
    a_conceded = (sum(away.away_against) + 2.0 * avg_h) / (n_a + 2.0) if away.away_against is not None else avg_h

    home_attack = h_scored / avg_h
    home_defense = h_conceded / avg_a
    away_attack = a_scored / avg_a
    away_defense = a_conceded / avg_h

    lambda_home = avg_h * home_attack * away_defense
    lambda_away = avg_a * away_attack * home_defense

    matrix = _dixon_coles_matrix(lambda_home, lambda_away)
    p_home = float(np.tril(matrix, -1).sum())
    p_draw = float(np.trace(matrix))
    p_away = float(np.triu(matrix, 1).sum())

    if home.home_matches >= 5 and away.away_matches >= 5:
        best_i, best_j = np.unravel_index(int(np.argmax(matrix)), matrix.shape)
        scoreline: str | None = f"{best_i}-{best_j}"
    else:
        scoreline = None

    return p_home, p_draw, p_away, float(lambda_home - lambda_away), scoreline


def _pregame_features(
    home_key: str,
    away_key: str,
    match_day: date,
    states: dict[str, TeamState],
    league: LeagueState | None = None,
) -> dict[str, Any]:
    if league is None:
        league = LeagueState()
    home = _state(states, home_key)
    away = _state(states, away_key)
    home_points = _recent_average(home.points, 1.0)
    away_points = _recent_average(away.points, 1.0)
    home_for = _recent_average(home.goals_for, 1.3)
    away_for = _recent_average(away.goals_for, 1.3)
    home_against = _recent_average(home.goals_against, 1.3)
    away_against = _recent_average(away.goals_against, 1.3)
    home_rest = (
        min(max((match_day - home.last_played).days, 0), 30)
        if home.last_played is not None
        else 7
    )
    away_rest = (
        min(max((match_day - away.last_played).days, 0), 30)
        if away.last_played is not None
        else 7
    )
    p_home, p_draw, p_away, xg_diff, expected_score = _compute_poisson_signals(
        home, away, league
    )
    return {
        "elo_difference": (home.elo + HOME_ADVANTAGE_ELO - away.elo) / 400.0,
        "form_difference": home_points - away_points,
        "goal_difference_form": (home_for - home_against) - (away_for - away_against),
        "scoring_difference": home_for - away_for,
        "conceding_difference": away_against - home_against,
        "rest_difference": (home_rest - away_rest) / 7.0,
        "home_matches_log": float(np.log1p(home.matches)),
        "away_matches_log": float(np.log1p(away.matches)),
        "poisson_home_prob": p_home,
        "poisson_draw_prob": p_draw,
        "poisson_away_prob": p_away,
        "poisson_xg_diff": xg_diff,
        "predicted_score": expected_score,
    }


def _apply_result(
    match: Any,
    states: dict[str, TeamState],
    league: LeagueState | None = None,
) -> None:
    home_key = match.home_team_key
    away_key = match.away_team_key
    home = _state(states, home_key)
    away = _state(states, away_key)
    expected_home = 1.0 / (
        1.0 + 10 ** ((away.elo - home.elo - HOME_ADVANTAGE_ELO) / 400.0)
    )
    if match.home_goals > match.away_goals:
        home_score = 1.0
        home_points, away_points = 3, 0
    elif match.home_goals == match.away_goals:
        home_score = 0.5
        home_points, away_points = 1, 1
    else:
        home_score = 0.0
        home_points, away_points = 0, 3
    rating_change = ELO_K_FACTOR * (home_score - expected_home)
    home.elo += rating_change
    away.elo -= rating_change
    home.points.append(home_points)
    away.points.append(away_points)
    home.goals_for.append(match.home_goals)
    home.goals_against.append(match.away_goals)
    away.goals_for.append(match.away_goals)
    away.goals_against.append(match.home_goals)

    if home.home_for is not None:
        home.home_for.append(match.home_goals)
    if home.home_against is not None:
        home.home_against.append(match.away_goals)
    if away.away_for is not None:
        away.away_for.append(match.away_goals)
    if away.away_against is not None:
        away.away_against.append(match.home_goals)

    home.matches += 1
    away.matches += 1
    home.home_matches += 1
    away.away_matches += 1
    home.last_played = match.match_day
    away.last_played = match.match_day

    if league is not None:
        if league.home_goals is not None:
            league.home_goals.append(match.home_goals)
        if league.away_goals is not None:
            league.away_goals.append(match.away_goals)


def _engineer_features(
    matches: pd.DataFrame,
    fixtures: pd.DataFrame | None = None,
) -> pd.DataFrame:
    history = _validate_history(matches)
    history["is_history_row"] = True
    history["target_row"] = np.where(
        history["home_goals"] > history["away_goals"],
        0,
        np.where(history["home_goals"] == history["away_goals"], 1, 2),
    )
    parts = [history]

    if fixtures is not None and not fixtures.empty:
        required = {
            "source_id",
            "competition_key",
            "competition",
            "season",
            "commence_time",
            "home_team",
            "away_team",
            "home_team_key",
            "away_team_key",
        }
        missing = sorted(required - set(fixtures.columns))
        if missing:
            raise ValueError(f"Faltan columnas de fixtures: {', '.join(missing)}.")
        upcoming = fixtures.copy()
        upcoming["match_date"] = pd.to_datetime(
            upcoming["commence_time"], errors="coerce", utc=True
        )
        if upcoming["match_date"].isna().any():
            raise ValueError("Las fixtures contienen fechas inválidas.")
        upcoming["match_day"] = upcoming["match_date"].dt.date
        upcoming["home_goals"] = np.nan
        upcoming["away_goals"] = np.nan
        upcoming["is_history_row"] = False
        upcoming["target_row"] = np.nan
        parts.append(upcoming)

    combined = pd.concat(parts, ignore_index=True, sort=False)
    engineered: list[dict[str, Any]] = []
    for _, competition_rows in combined.groupby("competition_key", sort=False):
        states: dict[str, TeamState] = {}
        league = LeagueState()
        competition_rows = competition_rows.sort_values(
            ["match_day", "match_date", "source_id"]
        )
        for _, day_rows in competition_rows.groupby("match_day", sort=True):
            for match in day_rows.itertuples(index=False):
                feature_values = _pregame_features(
                    match.home_team_key,
                    match.away_team_key,
                    match.match_day,
                    states,
                    league,
                )
                engineered.append(
                    {
                        "source_id": match.source_id,
                        "competition_key": match.competition_key,
                        "competition": match.competition,
                        "season": str(match.season),
                        "match_date": match.match_date,
                        "match_day": match.match_day,
                        "home_team": match.home_team,
                        "away_team": match.away_team,
                        "is_history": bool(match.is_history_row),
                        "target": (
                            int(match.target_row)
                            if bool(match.is_history_row)
                            else None
                        ),
                        **feature_values,
                    }
                )
            for match in day_rows.itertuples(index=False):
                if bool(match.is_history_row):
                    _apply_result(match, states, league)
    result = pd.DataFrame(engineered)
    return result.sort_values(["match_date", "source_id"]).reset_index(drop=True)


def build_pregame_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Calcula features usando solo resultados de días anteriores."""
    return _engineer_features(matches)


def _split_backtest(features: pd.DataFrame) -> tuple[pd.Series, pd.Series, str]:
    history = features.loc[features["is_history"]].copy()
    seasons = sorted(history["season"].unique())
    if len(seasons) >= 2:
        test_season = seasons[-1]
        train_mask = history["season"] < test_season
        test_mask = history["season"] == test_season
        method = f"temporadas anteriores -> {test_season}"
    else:
        ordered_days = sorted(history["match_day"].unique())
        if len(ordered_days) < 5:
            raise ValueError("No hay suficientes fechas distintas para el backtest.")
        cutoff_index = max(1, int(len(ordered_days) * 0.8))
        test_start = ordered_days[cutoff_index]
        train_mask = history["match_day"] < test_start
        test_mask = history["match_day"] >= test_start
        method = f"corte cronológico 80/20 desde {test_start}"
    return train_mask, test_mask, method


def _fit_classifier(train: pd.DataFrame) -> Any:
    ordered_train = train.sort_values(["match_day", "match_date", "source_id"])
    y = ordered_train["target"].astype(int).to_numpy()
    if set(np.unique(y)) != {0, 1, 2}:
        raise ValueError("El conjunto de entrenamiento debe contener los tres resultados 1X2.")

    X = ordered_train.loc[:, FEATURE_COLUMNS]
    base_estimator = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.5, max_iter=1000, random_state=42),
    )

    if len(ordered_train) >= 90:
        tscv = TimeSeriesSplit(n_splits=3)
        splits = list(tscv.split(X))
        if all(
            len(np.unique(y[tr])) == 3 and len(np.unique(y[va])) == 3
            for tr, va in splits
        ):
            calibrated = CalibratedClassifierCV(
                estimator=base_estimator,
                method="sigmoid",
                cv=splits,
            )
            calibrated.fit(X, y)
            return calibrated

    base_estimator.fit(X, y)
    return base_estimator


def _metric_row(
    model_name: str,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    y_train: np.ndarray,
    training: pd.DataFrame,
    testing: pd.DataFrame,
    split_method: str,
) -> dict[str, Any]:
    class_counts = np.bincount(y_train, minlength=3).astype(float)
    prior = class_counts / class_counts.sum()
    one_hot = np.eye(3)[y_true]
    return {
        "model": model_name,
        "competition_key": str(training["competition_key"].iloc[0]),
        "competition": str(training["competition"].iloc[0]),
        "split_method": split_method,
        "train_seasons": ", ".join(sorted(training["season"].unique())),
        "test_seasons": ", ".join(sorted(testing["season"].unique())),
        "train_matches": len(training),
        "test_matches": len(testing),
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1, 2])),
        "brier_score": float(np.mean(np.sum((one_hot - probabilities) ** 2, axis=1))),
        "accuracy": float(accuracy_score(y_true, probabilities.argmax(axis=1))),
        "macro_f1": float(
            f1_score(y_true, probabilities.argmax(axis=1), labels=[0, 1, 2], average="macro")
        ),
        "train_prior": prior,
    }


def evaluate_competition(matches: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compara el Meta-Modelo Unificado contra Poisson Dixon-Coles y Frecuencias."""
    features = build_pregame_features(matches)
    train_mask, test_mask, method = _split_backtest(features)
    history = features.loc[features["is_history"]].copy()
    training = history.loc[train_mask]
    testing = history.loc[test_mask]
    if len(training) < 50:
        raise ValueError(f"Backtest insuficiente: solo {len(training)} partidos de entrenamiento.")
    if testing.empty:
        raise ValueError("El backtest no tiene partidos de evaluación.")

    y_train = training["target"].astype(int).to_numpy()
    y_test = testing["target"].astype(int).to_numpy()
    model = _fit_classifier(training)
    model_probabilities = model.predict_proba(testing.loc[:, FEATURE_COLUMNS])
    poisson_probabilities = testing.loc[
        :, ["poisson_home_prob", "poisson_draw_prob", "poisson_away_prob"]
    ].to_numpy(dtype=float)

    prior = np.bincount(y_train, minlength=3).astype(float)
    prior /= prior.sum()
    baseline_probabilities = np.tile(prior, (len(testing), 1))

    metric_rows = [
        _metric_row(
            "Meta-Modelo (Poisson + Logística Calibrada)",
            y_test,
            model_probabilities,
            y_train,
            training,
            testing,
            method,
        ),
        _metric_row(
            "Baseline Poisson Dixon-Coles",
            y_test,
            poisson_probabilities,
            y_train,
            training,
            testing,
            method,
        ),
        _metric_row(
            "Baseline de frecuencias",
            y_test,
            baseline_probabilities,
            y_train,
            training,
            testing,
            method,
        ),
    ]
    metric_rows = [
        {key: value for key, value in row.items() if key != "train_prior"}
        for row in metric_rows
    ]
    predictions = testing.loc[
        :,
        [
            "source_id",
            "competition_key",
            "competition",
            "season",
            "match_date",
            "home_team",
            "away_team",
            "target",
            "predicted_score",
        ],
    ].copy()
    for index, label in enumerate(RESULT_LABELS):
        predictions[f"{label}_probability"] = model_probabilities[:, index]
        predictions[f"poisson_{label}_probability"] = poisson_probabilities[:, index]
        predictions[f"baseline_{label}_probability"] = baseline_probabilities[:, index]
    predictions["actual_result"] = predictions["target"].map(RESULT_NAMES)
    predictions["predicted_result"] = [
        RESULT_NAMES[int(value)] for value in model_probabilities.argmax(axis=1)
    ]
    return pd.DataFrame(metric_rows), predictions.reset_index(drop=True)


def predict_upcoming(
    matches: pd.DataFrame,
    fixtures: pd.DataFrame,
) -> pd.DataFrame:
    if fixtures.empty:
        return pd.DataFrame()
    combined_features = _engineer_features(matches, fixtures)
    history_features = combined_features.loc[combined_features["is_history"]]
    fixture_features = combined_features.loc[~combined_features["is_history"]]
    results: list[pd.DataFrame] = []

    for competition_key, upcoming in fixture_features.groupby("competition_key", sort=False):
        training = history_features.loc[
            history_features["competition_key"] == competition_key
        ]
        if len(training) < 50 or set(training["target"].astype(int).unique()) != {0, 1, 2}:
            continue
        model = _fit_classifier(training)
        probabilities = model.predict_proba(upcoming.loc[:, FEATURE_COLUMNS])
        latest_history_day = training["match_day"].max()
        predictions = upcoming.loc[
            :,
            [
                "source_id",
                "competition_key",
                "competition",
                "season",
                "match_date",
                "match_day",
                "home_team",
                "away_team",
                "home_matches_log",
                "away_matches_log",
                "predicted_score",
            ],
        ].copy()
        predictions["history_through"] = latest_history_day
        predictions["history_age_days"] = (
            pd.to_datetime(predictions["match_day"])
            - pd.to_datetime(latest_history_day)
        ).dt.days
        predictions["stale_history_warning"] = predictions["history_age_days"] > 365
        for index, label in enumerate(RESULT_LABELS):
            predictions[f"{label}_probability"] = probabilities[:, index]
        predictions["predicted_result"] = [
            RESULT_NAMES[int(value)] for value in probabilities.argmax(axis=1)
        ]
        results.append(predictions)
    if not results:
        return pd.DataFrame()
    return pd.concat(results, ignore_index=True).sort_values(
        ["match_date", "competition_key"], ignore_index=True
    )
