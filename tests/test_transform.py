import unittest

import pandas as pd

from src.transform import (
    estimate_poisson_scorelines,
    estimate_poisson_probabilities,
    evaluate_value_bets,
    normalize_odds,
)


class NormalizeOddsTests(unittest.TestCase):
    def setUp(self):
        self.events = [
            {
                "id": "game-1",
                "sport_key": "basketball_nba",
                "commence_time": "2026-10-25T18:00:00Z",
                "home_team": "Home",
                "away_team": "Away",
                "bookmakers": [
                    {
                        "key": "book-a",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "Home", "price": 1.8},
                                    {"name": "Away", "price": 2.1},
                                ],
                            }
                        ],
                    }
                ],
            }
        ]

    def test_calculates_implied_probability_and_removes_overround(self):
        result = normalize_odds(self.events)

        self.assertEqual(len(result), 2)
        self.assertAlmostEqual(result["market_overround"].iloc[0], 1 / 1.8 + 1 / 2.1)
        self.assertAlmostEqual(result["no_vig_probability"].sum(), 1.0)
        home_outcome = result.loc[result["outcome"] == "Home"].iloc[0]
        self.assertAlmostEqual(home_outcome["implied_probability"], 1 / 1.8)
        self.assertEqual(home_outcome["bookmaker"], "book-a")
        self.assertIn("bookmaker_title", result.columns)
        self.assertIn("provider_updated_at", result.columns)

    def test_returns_well_shaped_empty_result(self):
        result = normalize_odds([])

        self.assertTrue(result.empty)
        self.assertIn("no_vig_probability", result.columns)

    def test_rejects_invalid_decimal_odds(self):
        self.events[0]["bookmakers"][0]["markets"][0]["outcomes"][0]["price"] = 1

        with self.assertRaises(ValueError):
            normalize_odds(self.events)


class PoissonModelTests(unittest.TestCase):
    def setUp(self):
        self.history = []
        for index in range(6):
            self.history.append(
                {
                    "competition": "league-a",
                    "match_date": f"2026-01-{index + 1:02}T12:00:00Z",
                    "home_team": "Home FC",
                    "away_team": f"Opponent {index}",
                    "home_goals": 2,
                    "away_goals": 1,
                }
            )
            self.history.append(
                {
                    "competition": "league-a",
                    "match_date": f"2026-02-{index + 1:02}T12:00:00Z",
                    "home_team": f"Opponent {index}",
                    "away_team": "Away FC",
                    "home_goals": 2,
                    "away_goals": 1,
                }
            )
        self.history.append(
            {
                "competition": "league-a",
                "match_date": "2026-10-26T12:00:00Z",
                "home_team": "Home FC",
                "away_team": "Away FC",
                "home_goals": 10,
                "away_goals": 0,
            }
        )
        self.fixtures = pd.DataFrame(
            [
                {
                    "event_id": "event-1",
                    "competition": "league-a",
                    "commence_time": "2026-10-25T12:00:00Z",
                    "home_team": "Home FC",
                    "away_team": "Away FC",
                }
            ]
        )

    def test_uses_only_prior_results_and_probabilities_sum_to_one(self):
        result = estimate_poisson_probabilities(pd.DataFrame(self.history), self.fixtures)

        self.assertEqual(set(result["outcome"]), {"Home FC", "Draw", "Away FC"})
        self.assertAlmostEqual(result["model_probability"].sum(), 1.0)
        self.assertAlmostEqual(result["expected_home_goals"].iloc[0], 2.0)
        self.assertAlmostEqual(result["expected_away_goals"].iloc[0], 1.0)
        self.assertTrue((result["model_data_cutoff"] == pd.Timestamp("2026-10-25T12:00:00Z")).all())

    def test_rejects_insufficient_team_history(self):
        with self.assertRaisesRegex(ValueError, "Historial insuficiente"):
            estimate_poisson_probabilities(
                pd.DataFrame(self.history),
                self.fixtures,
                min_team_matches=7,
            )

    def test_estimates_most_likely_score_using_only_prior_matches(self):
        result = estimate_poisson_scorelines(
            pd.DataFrame(self.history),
            self.fixtures,
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["predicted_score"], "2-1")
        self.assertEqual(result.iloc[0]["predicted_home_goals"], 2)
        self.assertEqual(result.iloc[0]["predicted_away_goals"], 1)

    def test_omits_scoreline_when_team_history_is_insufficient(self):
        result = estimate_poisson_scorelines(
            pd.DataFrame(self.history),
            self.fixtures,
            min_team_matches=7,
        )

        self.assertTrue(result.empty)
        self.assertIn("predicted_score", result.columns)

    def test_omits_scoreline_when_competition_has_no_average_goals(self):
        history = pd.DataFrame(self.history)
        history[["home_goals", "away_goals"]] = 0

        result = estimate_poisson_scorelines(history, self.fixtures)

        self.assertTrue(result.empty)


class ValueBetTests(unittest.TestCase):
    def test_computes_market_edge_and_expected_value_at_offered_odds(self):
        odds = pd.DataFrame(
            [
                {
                    "event_id": "event-1",
                    "market": "h2h",
                    "outcome": "Home FC",
                    "decimal_odds": 2.0,
                    "no_vig_probability": 0.5,
                },
                {
                    "event_id": "event-1",
                    "market": "h2h",
                    "outcome": "Draw",
                    "decimal_odds": 4.0,
                    "no_vig_probability": 0.25,
                },
                {
                    "event_id": "event-1",
                    "market": "h2h",
                    "outcome": "Away FC",
                    "decimal_odds": 4.0,
                    "no_vig_probability": 0.25,
                },
            ]
        )
        model = pd.DataFrame(
            [
                {"event_id": "event-1", "outcome": "Home FC", "model_probability": 0.6},
                {"event_id": "event-1", "outcome": "Draw", "model_probability": 0.25},
                {"event_id": "event-1", "outcome": "Away FC", "model_probability": 0.15},
            ]
        )

        result = evaluate_value_bets(odds, model).set_index("outcome")

        self.assertAlmostEqual(result.loc["Home FC", "probability_edge"], 0.1)
        self.assertAlmostEqual(result.loc["Home FC", "expected_value"], 0.2)
        self.assertAlmostEqual(result.loc["Home FC", "expected_value_pct"], 20.0)
        self.assertTrue(result.loc["Home FC", "is_value_bet"])
        self.assertFalse(result.loc["Away FC", "is_value_bet"])

    def test_rejects_missing_model_outcome(self):
        odds = pd.DataFrame(
            [
                {
                    "event_id": "event-1",
                    "market": "h2h",
                    "outcome": "Home FC",
                    "decimal_odds": 2.0,
                    "no_vig_probability": 0.5,
                }
            ]
        )
        model = pd.DataFrame(columns=["event_id", "outcome", "model_probability"])

        with self.assertRaisesRegex(ValueError, "Faltan probabilidades"):
            evaluate_value_bets(odds, model)


if __name__ == "__main__":
    unittest.main()
