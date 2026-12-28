import unittest
from datetime import date, datetime, timezone, timedelta

import pandas as pd

from src.modeling import (
    FEATURE_COLUMNS,
    RESULT_LABELS,
    build_pregame_features,
    evaluate_competition,
    predict_upcoming,
)


def make_history(matches_per_season=60):
    rows = []
    teams = [f"team-{index}" for index in range(6)]
    for season in (2023, 2024):
        first_day = date(season, 1, 1)
        for index in range(matches_per_season):
            home_index = index % len(teams)
            away_index = (home_index + 1 + (index // len(teams)) % 5) % len(teams)
            result = index % 3
            home_goals, away_goals = ((2, 0), (1, 1), (0, 2))[result]
            match_day = first_day + timedelta(days=index)
            rows.append(
                {
                    "source": "test",
                    "source_id": f"test:{season}:{index}",
                    "competition_key": "test_league",
                    "competition": "Test League",
                    "season": str(season),
                    "match_date": datetime(
                        match_day.year,
                        match_day.month,
                        match_day.day,
                        18,
                        tzinfo=timezone.utc,
                    ),
                    "match_day": match_day,
                    "home_team": teams[home_index],
                    "away_team": teams[away_index],
                    "home_team_key": teams[home_index],
                    "away_team_key": teams[away_index],
                    "home_goals": home_goals,
                    "away_goals": away_goals,
                }
            )
    return pd.DataFrame(rows)


class PregameFeatureTests(unittest.TestCase):
    def test_same_day_results_do_not_leak_into_pregame_features(self):
        same_day = make_history(1).loc[lambda frame: frame["season"] == "2023"].copy()
        second_match = same_day.iloc[0].copy()
        second_match["source_id"] = "same-day:2"
        second_match["home_team"] = "team-extra-home"
        second_match["away_team"] = "team-extra-away"
        second_match["home_team_key"] = "team-extra-home"
        second_match["away_team_key"] = "team-extra-away"
        second_match["home_goals"] = 0
        second_match["away_goals"] = 2
        same_day = pd.concat([same_day, pd.DataFrame([second_match])], ignore_index=True)
        first_features = build_pregame_features(same_day)

        changed = same_day.copy()
        changed.loc[changed.index[0], ["home_goals", "away_goals"]] = [0, 5]
        changed_features = build_pregame_features(changed)

        first = first_features.loc[first_features["source_id"] == same_day.iloc[1]["source_id"]]
        second = changed_features.loc[
            changed_features["source_id"] == same_day.iloc[1]["source_id"]
        ]
        self.assertEqual(
            first.loc[:, FEATURE_COLUMNS].to_numpy().tolist(),
            second.loc[:, FEATURE_COLUMNS].to_numpy().tolist(),
        )


class EvaluationTests(unittest.TestCase):
    def test_backtest_is_chronological_and_probabilities_sum_to_one(self):
        metrics, predictions = evaluate_competition(make_history())

        self.assertEqual(set(metrics["model"]), {
            "Meta-Modelo (Poisson + Logística Calibrada)",
            "Baseline Poisson Dixon-Coles",
            "Baseline de frecuencias",
        })
        self.assertIn("2024", metrics.iloc[0]["test_seasons"])
        probability_columns = [f"{label}_probability" for label in RESULT_LABELS]
        self.assertTrue(
            ((predictions[probability_columns].sum(axis=1) - 1).abs() < 1e-9).all()
        )
        self.assertEqual(len(predictions), 60)

    def test_predictions_are_available_for_fixtures_with_sufficient_history(self):
        history = make_history()
        fixtures = pd.DataFrame(
            [
                {
                    "source_id": "fixture:1",
                    "competition_key": "test_league",
                    "competition": "Test League",
                    "season": "2025",
                    "commence_time": datetime(2025, 5, 1, tzinfo=timezone.utc),
                    "home_team": "team-0",
                    "away_team": "team-2",
                    "home_team_key": "team-0",
                    "away_team_key": "team-2",
                }
            ]
        )

        predictions = predict_upcoming(history, fixtures)

        self.assertEqual(len(predictions), 1)
        self.assertIn("predicted_score", predictions.columns)
        self.assertTrue(pd.notna(predictions.iloc[0]["predicted_score"]))
        probability_columns = [f"{label}_probability" for label in RESULT_LABELS]
        self.assertAlmostEqual(
            predictions.iloc[0][probability_columns].sum(),
            1.0,
            places=9,
        )
        self.assertTrue(bool(predictions.iloc[0]["stale_history_warning"]))


if __name__ == "__main__":
    unittest.main()
