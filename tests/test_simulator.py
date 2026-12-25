import unittest

from src.simulator import (
    MAX_SELECTIONS,
    BetSelection,
    simulate_ladder,
    simulate_betting_modes,
)


class BettingSimulatorTests(unittest.TestCase):
    def test_ladder_with_one_selection_allocates_full_budget_to_safe_ticket(self):
        result = simulate_ladder(
            [BetSelection(probability=0.8, decimal_odds=2.0, label="Partido 1")],
            budget=1_000,
        )

        self.assertAlmostEqual(result.safe_ticket.stake, 1_000)
        self.assertEqual(result.medium_ticket.stake, 0)
        self.assertEqual(result.emerging_ticket.stake, 0)
        self.assertAlmostEqual(
            sum(
                ticket.stake
                for ticket in (
                    result.safe_ticket,
                    result.medium_ticket,
                    result.emerging_ticket,
                )
            ),
            result.budget,
        )
        self.assertEqual(len(result.scenarios), 2)
        self.assertAlmostEqual(sum(item.probability for item in result.scenarios), 1)

    def test_ladder_with_two_selections_puts_remainder_in_medium_ticket(self):
        result = simulate_ladder(
            [
                BetSelection(probability=0.9, decimal_odds=2.0, label="Partido 1"),
                BetSelection(probability=0.6, decimal_odds=3.0, label="Partido 2"),
            ],
            budget=10_000,
        )

        self.assertAlmostEqual(result.safe_ticket.stake, 5_000)
        self.assertAlmostEqual(result.medium_ticket.stake, 5_000)
        self.assertEqual(result.emerging_ticket.stake, 0)
        self.assertAlmostEqual(
            sum(
                ticket.stake
                for ticket in (
                    result.safe_ticket,
                    result.medium_ticket,
                    result.emerging_ticket,
                )
            ),
            result.budget,
        )
        self.assertAlmostEqual(result.medium_ticket.probability, 0.54)
        self.assertEqual(len(result.scenarios), 3)
        self.assertAlmostEqual(sum(item.probability for item in result.scenarios), 1)

    def test_ladder_with_three_selections_rounds_medium_and_assigns_residual(self):
        result = simulate_ladder(
            [
                BetSelection(probability=0.8, decimal_odds=2.5, label="Partido 1"),
                BetSelection(probability=0.6, decimal_odds=2.0, label="Partido 2"),
                BetSelection(probability=0.4, decimal_odds=4.0, label="Partido 3"),
            ],
            budget=10_000,
        )

        self.assertAlmostEqual(result.safe_ticket.stake, 4_000)
        self.assertAlmostEqual(result.medium_ticket.stake, 3_900)
        self.assertAlmostEqual(result.emerging_ticket.stake, 2_100)
        self.assertEqual(result.medium_ticket.stake % 100, 0)
        self.assertAlmostEqual(
            sum(
                ticket.stake
                for ticket in (
                    result.safe_ticket,
                    result.medium_ticket,
                    result.emerging_ticket,
                )
            ),
            result.budget,
        )
        self.assertAlmostEqual(result.emerging_ticket.probability, 0.192)
        self.assertEqual(len(result.scenarios), 4)
        self.assertAlmostEqual(sum(item.probability for item in result.scenarios), 1)

    def test_ladder_with_four_selections_sorts_by_probability_and_uses_all(self):
        result = simulate_ladder(
            [
                BetSelection(probability=0.4, decimal_odds=5.0, label="Partido 4"),
                BetSelection(probability=0.9, decimal_odds=2.0, label="Partido 1"),
                BetSelection(probability=0.6, decimal_odds=2.0, label="Partido 3"),
                BetSelection(probability=0.8, decimal_odds=3.0, label="Partido 2"),
            ],
            budget=10_100,
        )

        self.assertEqual(
            [selection.probability for selection in result.ordered_selections],
            [0.9, 0.8, 0.6, 0.4],
        )
        self.assertAlmostEqual(result.safe_ticket.stake, 5_050)
        self.assertAlmostEqual(result.medium_ticket.stake, 3_300)
        self.assertAlmostEqual(result.emerging_ticket.stake, 1_750)
        self.assertAlmostEqual(
            sum(
                ticket.stake
                for ticket in (
                    result.safe_ticket,
                    result.medium_ticket,
                    result.emerging_ticket,
                )
            ),
            result.budget,
        )
        self.assertEqual(len(result.emerging_ticket.selections), 4)

    def test_ladder_caps_safe_stake_for_low_base_odds(self):
        result = simulate_ladder(
            [
                BetSelection(probability=0.9, decimal_odds=1.2, label="Partido 1"),
                BetSelection(probability=0.7, decimal_odds=2.0, label="Partido 2"),
            ],
            budget=10_000,
        )

        self.assertTrue(result.safe_cap_applied)
        self.assertAlmostEqual(result.safe_ticket.stake, 7_500)
        self.assertAlmostEqual(result.medium_ticket.stake, 2_500)
        self.assertAlmostEqual(
            result.safe_ticket.stake + result.medium_ticket.stake,
            result.budget,
        )

    def test_ladder_allows_an_opposite_outcome_as_shield(self):
        result = simulate_ladder(
            [
                BetSelection(
                    probability=0.7,
                    decimal_odds=2.0,
                    label="Local",
                    fixture_source_id="fixture:1",
                    outcome="1",
                ),
                BetSelection(
                    probability=0.6,
                    decimal_odds=3.0,
                    label="Visitante",
                    fixture_source_id="fixture:2",
                    outcome="1",
                ),
            ],
            budget=10_000,
            shield_selection=BetSelection(
                probability=0.2,
                decimal_odds=4.0,
                label="Escudo: empate",
                fixture_source_id="fixture:1",
                outcome="X",
            ),
        )

        self.assertEqual(result.safe_ticket.selections[0].label, "Escudo: empate")
        self.assertAlmostEqual(result.safe_ticket.probability, 0.2)
        scenarios = {scenario.label: scenario.probability for scenario in result.scenarios}
        self.assertAlmostEqual(
            scenarios["Escudo acierta; Motor falla; Cohete no aplica"],
            0.2,
        )
        self.assertAlmostEqual(
            scenarios["Escudo falla; Motor acierta; Cohete no aplica"],
            0.42,
        )
        self.assertAlmostEqual(
            scenarios["Escudo falla; Motor falla; Cohete no aplica"],
            0.38,
        )
        self.assertAlmostEqual(sum(scenarios.values()), 1)

    def test_single_selection_keeps_the_main_bet_when_shield_is_opposite(self):
        result = simulate_ladder(
            [
                BetSelection(
                    probability=0.8,
                    decimal_odds=2.0,
                    label="Local",
                    fixture_source_id="fixture:1",
                    outcome="1",
                )
            ],
            budget=1_000,
            shield_selection=BetSelection(
                probability=0.1,
                decimal_odds=5.0,
                label="Escudo: visitante",
                fixture_source_id="fixture:1",
                outcome="2",
            ),
        )

        self.assertAlmostEqual(result.safe_ticket.stake, 200)
        self.assertAlmostEqual(result.medium_ticket.stake, 800)
        self.assertEqual(result.medium_ticket.selections[0].label, "Local")
        self.assertAlmostEqual(
            sum(scenario.probability for scenario in result.scenarios),
            1,
        )

    def test_ladder_allows_custom_motor_and_emerging_selections(self):
        primary = [
            BetSelection(probability=0.9, decimal_odds=2.0, label="Partido 1"),
            BetSelection(probability=0.7, decimal_odds=3.0, label="Partido 2"),
            BetSelection(probability=0.5, decimal_odds=4.0, label="Partido 3"),
        ]
        result = simulate_ladder(
            primary,
            budget=10_000,
            motor_selections=[primary[2]],
            emerging_selections=[primary[1], primary[2]],
        )

        self.assertEqual(
            [selection.label for selection in result.medium_ticket.selections],
            ["Partido 3"],
        )
        self.assertAlmostEqual(result.medium_ticket.probability, 0.5)
        self.assertEqual(
            [selection.label for selection in result.emerging_ticket.selections],
            ["Partido 2", "Partido 3"],
        )
        self.assertAlmostEqual(result.emerging_ticket.probability, 0.35)
        self.assertAlmostEqual(
            sum(scenario.probability for scenario in result.scenarios),
            1,
        )

    def test_ladder_rejects_tier_picks_not_in_primary_selections(self):
        with self.assertRaisesRegex(ValueError, "solo puede usar"):
            simulate_ladder(
                [BetSelection(probability=0.8, decimal_odds=2.0, label="Partido 1")],
                budget=1_000,
                motor_selections=[
                    BetSelection(
                        probability=0.2,
                        decimal_odds=5.0,
                        label="Partido ajeno",
                    )
                ],
            )

    def test_ladder_rejects_empty_active_tier(self):
        with self.assertRaisesRegex(ValueError, "Motor necesita"):
            simulate_ladder(
                [
                    BetSelection(probability=0.8, decimal_odds=2.0, label="Partido 1"),
                    BetSelection(probability=0.7, decimal_odds=2.5, label="Partido 2"),
                ],
                budget=1_000,
                motor_selections=[],
            )

    def test_ladder_allows_zero_budget(self):
        result = simulate_ladder(
            [
                BetSelection(probability=0.8, decimal_odds=2.0),
                BetSelection(probability=0.6, decimal_odds=3.0),
            ],
            budget=0,
        )

        self.assertEqual(result.safe_ticket.stake, 0)
        self.assertEqual(result.medium_ticket.stake, 0)
        self.assertEqual(result.emerging_ticket.stake, 0)
        self.assertEqual(
            sum(scenario.total_payout for scenario in result.scenarios),
            0,
        )

    def test_ladder_rejects_empty_selection_list(self):
        with self.assertRaisesRegex(ValueError, "Selecciona al menos un partido"):
            simulate_ladder([], budget=10_000)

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
