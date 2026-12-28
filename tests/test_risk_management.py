"""Pruebas unitarias para src.risk_management."""

from decimal import Decimal
import unittest

from src.risk_management import (
    calculate_clv,
    calculate_expected_value,
    calculate_kelly_stake,
    cap_journey_stakes,
    compute_no_vig_probabilities,
    evaluate_circuit_breaker,
    evaluate_selection_risk,
    evaluate_statistical_significance,
    shrink_probability,
)


class RiskManagementTests(unittest.TestCase):
    def test_no_vig_probabilities_sum_to_one(self):
        p_h, p_d, p_a = compute_no_vig_probabilities(2.00, 3.40, 3.80)
        self.assertAlmostEqual(p_h + p_d + p_a, 1.0, places=6)
        self.assertLess(p_h, 0.50)

    def test_shrinkage_and_expected_value(self):
        adj = shrink_probability(model_prob=0.60, market_no_vig_prob=0.50, weight=0.30)
        self.assertAlmostEqual(adj, 0.53, places=6)
        ev = calculate_expected_value(adj, odds=2.00)
        self.assertAlmostEqual(ev, 0.06, places=6)

    def test_selection_rejects_low_odds_and_low_ev(self):
        low_odds = evaluate_selection_risk(
            model_prob=0.80,
            market_no_vig_prob=0.72,
            odds=1.40,
            bankroll_cop=Decimal("200000"),
            tier="single",
        )
        self.assertFalse(low_odds.is_approved)
        self.assertIn("Cuota", low_odds.rejection_reason or "")

        low_ev_colombia = evaluate_selection_risk(
            model_prob=0.56,
            market_no_vig_prob=0.50,
            odds=2.00,
            bankroll_cop=Decimal("200000"),
            tier="single",
            competition_key="soccer_colombia_primera_a",
        )
        # EV = 0.536 * 2.0 - 1 = 0.072 < 0.08 requerido para Primera A
        self.assertFalse(low_ev_colombia.is_approved)
        self.assertIn("EV ajustado", low_ev_colombia.rejection_reason or "")

    def test_kelly_sizing_and_caps(self):
        full_k, frac_k, stake = calculate_kelly_stake(
            adjusted_prob=0.60,
            odds=2.00,
            bankroll_cop=Decimal("200000"),
            settled_journeys_count=60,
        )
        # Full Kelly = (0.30*2 - 1)/(2 - 1) = 0.20; 1/4 Kelly = 0.05 -> cap 3.0% = 6,000 COP
        self.assertAlmostEqual(full_k, 0.20, places=6)
        self.assertAlmostEqual(frac_k, 0.05, places=6)
        self.assertEqual(stake, Decimal("6000"))

        capped = cap_journey_stakes(
            [Decimal("6000"), Decimal("6000"), Decimal("6000")],
            bankroll_cop=Decimal("200000"),
        )
        self.assertLessEqual(sum(capped), Decimal("12000"))

    def test_circuit_breaker_triggers(self):
        ok = evaluate_circuit_breaker(
            current_bankroll_cop=Decimal("185000"),
            peak_bankroll_cop=Decimal("200000"),
            consecutive_losing_days=1,
        )
        self.assertFalse(ok.is_paused)
        self.assertEqual(ok.stake_multiplier, 1.0)

        warn = evaluate_circuit_breaker(
            current_bankroll_cop=Decimal("180000"),
            peak_bankroll_cop=Decimal("200000"),
            consecutive_losing_days=3,
        )
        self.assertFalse(warn.is_paused)
        self.assertEqual(warn.stake_multiplier, 0.5)

        paused_dd = evaluate_circuit_breaker(
            current_bankroll_cop=Decimal("169000"),
            peak_bankroll_cop=Decimal("200000"),
            consecutive_losing_days=2,
        )
        self.assertTrue(paused_dd.is_paused)
        self.assertIn("Drawdown crítico", paused_dd.pause_reason or "")

        paused_ev = evaluate_circuit_breaker(
            current_bankroll_cop=Decimal("180000"),
            peak_bankroll_cop=Decimal("200000"),
            consecutive_losing_days=1,
            settled_bets_count=35,
            realized_roi_pct=-0.20,
            expected_ev_pct=0.08,
        )
        self.assertTrue(paused_ev.is_paused)
        self.assertIn("Desviación severa", paused_ev.pause_reason or "")

    def test_clv_and_statistical_significance(self):
        self.assertAlmostEqual(calculate_clv(2.10, 2.00), 0.05, places=6)
        small = evaluate_statistical_significance([0.05, -0.02, 0.08] * 10)
        self.assertFalse(small.is_sufficient_sample)
        self.assertFalse(small.is_statistically_significant)


if __name__ == "__main__":
    unittest.main()
