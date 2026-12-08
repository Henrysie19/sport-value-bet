import unittest

from src.simulator import (
    MAX_SELECTIONS,
    BetSelection,
    simulate_betting_modes,
)


class BettingSimulatorTests(unittest.TestCase):
    def test_calculates_parlay_for_two_selections(self):
        result = simulate_betting_modes(
            [
                BetSelection(probability=0.5, decimal_odds=2.0),
                BetSelection(probability=0.4, decimal_odds=3.0),
            ],
            budget=10_000,
        )

        self.assertAlmostEqual(result.parlay.combined_odds, 6.0)
        self.assertAlmostEqual(result.parlay.win_probability, 0.2)
        self.assertAlmostEqual(result.parlay.payout_if_won, 60_000)
        self.assertAlmostEqual(result.parlay.net_profit_if_won, 50_000)
        self.assertAlmostEqual(result.parlay.expected_value_ratio, 0.2)

    def test_calculates_singles_scenarios_for_one_selection(self):
        result = simulate_betting_modes(
            [BetSelection(probability=0.6, decimal_odds=2.0)],
            budget=100,
        )

        self.assertAlmostEqual(result.singles.stake_per_bet, 100)
        self.assertAlmostEqual(result.singles.probability_net_profit, 0.6)
        self.assertAlmostEqual(result.singles.probability_lose_all, 0.4)
        self.assertAlmostEqual(result.singles.max_payout, 200)
        self.assertAlmostEqual(result.singles.expected_payout, 120)
        self.assertAlmostEqual(result.singles.expected_value_ratio, 0.2)

    def test_calculates_singles_scenarios_for_two_selections(self):
        result = simulate_betting_modes(
            [
                BetSelection(probability=0.5, decimal_odds=3.0),
                BetSelection(probability=0.5, decimal_odds=3.0),
            ],
            budget=120,
        )

        self.assertAlmostEqual(result.singles.probability_net_profit, 0.75)
        self.assertAlmostEqual(result.singles.probability_lose_all, 0.25)
        self.assertAlmostEqual(result.singles.max_payout, 360)
        self.assertAlmostEqual(result.singles.expected_payout, 180)
        self.assertAlmostEqual(result.singles.expected_net_profit, 60)

    def test_calculates_singles_scenarios_for_three_selections(self):
        result = simulate_betting_modes(
            [
                BetSelection(probability=0.5, decimal_odds=4.0),
                BetSelection(probability=0.4, decimal_odds=4.0),
                BetSelection(probability=0.6, decimal_odds=4.0),
            ],
            budget=100,
        )

        self.assertAlmostEqual(result.singles.probability_net_profit, 0.88)
        self.assertAlmostEqual(result.singles.probability_lose_all, 0.12)
        self.assertAlmostEqual(result.singles.max_payout, 400)
        self.assertAlmostEqual(result.singles.expected_payout, 200)
        self.assertAlmostEqual(result.singles.expected_value_ratio, 1.0)

    def test_singles_count_only_payouts_strictly_above_the_budget_as_profit(self):
        result = simulate_betting_modes(
            [
                BetSelection(probability=0.5, decimal_odds=3.0),
                BetSelection(probability=0.5, decimal_odds=3.0),
                BetSelection(probability=0.5, decimal_odds=3.0),
            ],
            budget=100,
        )

        self.assertAlmostEqual(result.singles.probability_net_profit, 0.5)

    def test_allows_zero_budget_and_returns_zero_payouts(self):
        result = simulate_betting_modes(
            [
                BetSelection(probability=0.5, decimal_odds=2.0),
                BetSelection(probability=0.5, decimal_odds=2.0),
            ],
            budget=0,
        )

        self.assertEqual(result.parlay.payout_if_won, 0)
        self.assertEqual(result.singles.max_payout, 0)
        self.assertEqual(result.singles.expected_payout, 0)
        self.assertEqual(result.singles.probability_net_profit, 0)
        self.assertAlmostEqual(result.singles.probability_lose_all, 0.25)
        self.assertAlmostEqual(result.singles.expected_value_ratio, 0)

    def test_rejects_empty_selection_list(self):
        with self.assertRaisesRegex(ValueError, "Selecciona al menos un partido"):
            simulate_betting_modes([], budget=10_000)

    def test_rejects_more_than_exact_scenario_limit(self):
        selections = [
            BetSelection(probability=0.5, decimal_odds=2.0)
            for _ in range(MAX_SELECTIONS + 1)
        ]

        with self.assertRaisesRegex(ValueError, "hasta 15 partidos"):
            simulate_betting_modes(selections, budget=10_000)

    def test_rejects_invalid_probability_and_odds(self):
        with self.assertRaisesRegex(ValueError, "entre 0 y 1"):
            simulate_betting_modes(
                [BetSelection(probability=1.1, decimal_odds=2.0)],
                budget=100,
            )
        with self.assertRaisesRegex(ValueError, "mayor que 1"):
            simulate_betting_modes(
                [BetSelection(probability=0.5, decimal_odds=1.0)],
                budget=100,
            )


if __name__ == "__main__":
    unittest.main()
