import unittest
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pandas as pd
from sqlalchemy import create_engine, insert, select

from src.database import (
    Base,
    Fixture,
    MatchOutcome,
    SimulatedPortfolio,
)
from src.paper_trading import (
    PaperTradingSelection,
    TIER_NAMES,
    build_bankroll_curve,
    calculate_current_bankroll,
    compare_settled_strategies,
    freeze_ladder_portfolio,
    read_paper_trading_records,
    settle_pending_portfolios,
    suggested_journey_stake,
)
from src.simulator import BetSelection, simulate_ladder
from src.workflow import normalize_odds_team_key


class TeamNameNormalizationTests(unittest.TestCase):
    def test_normalizes_conflicting_provider_team_names(self):
        pairs = (
            ("FC Barcelona", "Barcelona"),
            ("AS Rom", "AS Roma"),
            ("FC Bayern München", "Bayern Munich"),
            ("Manchester United FC", "Manchester United"),
            ("SSC Napoli", "Napoli"),
            ("AEK Athen", "AEK Athens"),
            ("Inter Mailand", "Inter Milan"),
            ("FC Brügge", "Club Brugge"),
            ("Sporting CP", "Sporting Lisbon"),
            ("Atletico Madrid", "Atlético Madrid"),
            ("Paris St. Germain", "Paris Saint Germain"),
            ("Galatasaray Istanbul", "Galatasaray"),
            ("Slavia Prag", "Slavia Praha"),
            ("FK Bodö/Glimt", "Bodø/Glimt"),
            ("Fenerbahçe SK", "Fenerbahce"),
        )

        for fixture_name, odds_name in pairs:
            with self.subTest(fixture_name=fixture_name, odds_name=odds_name):
                self.assertEqual(
                    normalize_odds_team_key(fixture_name),
                    normalize_odds_team_key(odds_name),
                )


class PaperTradingTests(unittest.TestCase):
    NOW = datetime(2030, 1, 1, tzinfo=timezone.utc)

    def setUp(self):
        self.engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(self.engine)
        self.selections = [
            BetSelection(
                probability=0.9,
                decimal_odds=2.25,
                label="Equipo 1 vs Rival 1 (1 - Equipo 1)",
                fixture_source_id="fixture:1",
                outcome="1",
            ),
            BetSelection(
                probability=0.7,
                decimal_odds=3.5,
                label="Equipo 2 vs Rival 2 (1 - Equipo 2)",
                fixture_source_id="fixture:2",
                outcome="1",
            ),
            BetSelection(
                probability=0.5,
                decimal_odds=4.0,
                label="Equipo 3 vs Rival 3 (1 - Equipo 3)",
                fixture_source_id="fixture:3",
                outcome="1",
            ),
        ]
        self.simulation = simulate_ladder(self.selections, budget=10_000)
        self.frozen_selections = [
            PaperTradingSelection(
                fixture_source_id=f"fixture:{index}",
                match_label=f"Equipo {index} vs Rival {index}",
                bet_label=selection.label,
                kickoff_utc=self.NOW + timedelta(days=index),
                selection="1",
                frozen_odds=selection.decimal_odds,
                frozen_model_prob=selection.probability,
            )
            for index, selection in enumerate(self.selections, start=1)
        ]
        fixtures = [
            {
                "source_id": f"fixture:{index}",
                "source": "test",
                "competition_key": "test",
                "competition": "Test league",
                "season": "2030",
                "commence_time": self.NOW + timedelta(days=index),
                "local_kickoff": None,
                "home_team": f"Equipo {index}",
                "away_team": f"Rival {index}",
                "home_team_key": f"equipo-{index}",
                "away_team_key": f"rival-{index}",
                "status": "scheduled",
                "matchday": "1",
                "source_url": "https://example.test/fixture",
            }
            for index in range(1, 4)
        ]
        with self.engine.begin() as connection:
            connection.execute(insert(Fixture), fixtures)

    def tearDown(self):
        self.engine.dispose()

    def _freeze(self):
        return freeze_ladder_portfolio(
            self.simulation,
            self.frozen_selections,
            notes="Wplay",
            now_utc=self.NOW,
            engine=self.engine,
        )

    def _save_results(self, scores):
        records = [
            {
                "source_id": f"fixture:{index}",
                "actual_home_goals": home_goals,
                "actual_away_goals": away_goals,
            }
            for index, (home_goals, away_goals) in scores.items()
        ]
        with self.engine.begin() as connection:
            connection.execute(insert(MatchOutcome), records)

    def _settle(self):
        with self.engine.begin() as connection:
            return settle_pending_portfolios(connection)

    def _portfolio_and_tickets(self, portfolio_id):
        portfolios, tickets, legs, _ = read_paper_trading_records(self.engine)
        portfolio = portfolios.loc[portfolios["id"] == portfolio_id].iloc[0]
        portfolio_tickets = tickets.loc[tickets["portfolio_id"] == portfolio_id]
        return portfolio, portfolio_tickets, legs

    def test_freezes_custom_odds_and_three_tiers_atomically(self):
        portfolio_id = self._freeze()

        portfolio, tickets, legs = self._portfolio_and_tickets(portfolio_id)

        self.assertEqual(portfolio["status"], "PENDING")
        self.assertEqual(portfolio["notes"], "Wplay")
        self.assertEqual(portfolio["total_stake_cop"], Decimal("10000.00"))
        self.assertEqual(tickets["tier_name"].tolist(), list(TIER_NAMES))
        frozen_legs = legs.loc[
            legs["ticket_id"].isin(tickets["id"])
        ].drop_duplicates("fixture_source_id")
        self.assertEqual(
            dict(zip(frozen_legs["fixture_source_id"], frozen_legs["frozen_odds"])),
            {
                "fixture:1": Decimal("2.2500"),
                "fixture:2": Decimal("3.5000"),
                "fixture:3": Decimal("4.0000"),
            },
        )
        self.assertEqual(len(tickets), 3)

    def test_freezes_custom_motor_and_emerging_legs(self):
        simulation = simulate_ladder(
            self.selections,
            budget=10_000,
            motor_selections=[self.selections[2]],
            emerging_selections=[self.selections[1], self.selections[2]],
        )
        portfolio_id = freeze_ladder_portfolio(
            simulation,
            self.frozen_selections,
            now_utc=self.NOW,
            engine=self.engine,
        )

        _, tickets, legs = self._portfolio_and_tickets(portfolio_id)
        ticket_id_by_tier = dict(zip(tickets["tier_name"], tickets["id"]))
        motor_fixtures = set(
            legs.loc[legs["ticket_id"] == ticket_id_by_tier["Mediana (Motor)"]][
                "fixture_source_id"
            ]
        )
        emerging_fixtures = set(
            legs.loc[legs["ticket_id"] == ticket_id_by_tier["Emergente (Cohete)"]][
                "fixture_source_id"
            ]
        )

        self.assertEqual(motor_fixtures, {"fixture:3"})
        self.assertEqual(emerging_fixtures, {"fixture:2", "fixture:3"})

    def test_refuses_to_freeze_after_a_fixture_has_started(self):
        with self.engine.begin() as connection:
            connection.execute(
                Fixture.__table__.update()
                .where(Fixture.source_id == "fixture:1")
                .values(commence_time=self.NOW)
            )

        with self.assertRaisesRegex(ValueError, "ya inició"):
            self._freeze()
        with self.engine.connect() as connection:
            self.assertEqual(
                connection.execute(select(SimulatedPortfolio.id)).all(),
                [],
            )

    def test_freezes_and_settles_a_shield_on_the_opposite_outcome(self):
        shield = BetSelection(
            probability=0.05,
            decimal_odds=10.0,
            label="Escudo: Equipo 1 vs Rival 1 (2 - Rival 1)",
            fixture_source_id="fixture:1",
            outcome="2",
        )
        simulation = simulate_ladder(
            self.selections,
            budget=10_000,
            shield_selection=shield,
        )
        frozen_shield = PaperTradingSelection(
            fixture_source_id="fixture:1",
            match_label="Equipo 1 vs Rival 1",
            bet_label=shield.label,
            kickoff_utc=self.NOW + timedelta(days=1),
            selection="2",
            frozen_odds=10.0,
            frozen_model_prob=0.05,
        )
        portfolio_id = freeze_ladder_portfolio(
            simulation,
            [*self.frozen_selections, frozen_shield],
            now_utc=self.NOW,
            engine=self.engine,
        )
        self._save_results({1: (0, 1), 2: (0, 1), 3: (0, 1)})

        self.assertEqual(self._settle(), 3)
        _, tickets, legs = self._portfolio_and_tickets(portfolio_id)
        statuses = dict(zip(tickets["tier_name"], tickets["status"]))
        self.assertEqual(statuses["Segura (Escudo)"], "WON")
        self.assertEqual(statuses["Mediana (Motor)"], "LOST")
        self.assertEqual(statuses["Emergente (Cohete)"], "LOST")
        shield_leg = legs.loc[
            (legs["ticket_id"] == tickets.loc[
                tickets["tier_name"] == "Segura (Escudo)", "id"
            ].iloc[0])
            & (legs["fixture_source_id"] == "fixture:1")
        ].iloc[0]
        self.assertEqual(shield_leg["selection"], "2")

    def test_a_lost_shield_loses_the_entire_ladder(self):
        portfolio_id = self._freeze()
        self._save_results({1: (0, 1)})

        self.assertEqual(self._settle(), 3)
        portfolio, tickets, _ = self._portfolio_and_tickets(portfolio_id)
        _, _, _, benchmarks = read_paper_trading_records(self.engine)

        self.assertEqual(portfolio["status"], "SETTLED")
        self.assertEqual(set(tickets["status"]), {"LOST"})
        self.assertEqual(portfolio["total_return_cop"], Decimal("0.00"))
        self.assertEqual(portfolio["net_profit_cop"], Decimal("-10000.00"))
        self.assertTrue(benchmarks.empty)

        self._save_results({2: (1, 0), 3: (1, 0)})
        self._settle()
        _, _, _, benchmarks = read_paper_trading_records(self.engine)
        self.assertEqual(len(benchmarks), 1)
        self.assertEqual(benchmarks.iloc[0]["parlay_return_cop"], 0)

    def test_only_the_shield_winning_returns_its_frozen_payout(self):
        portfolio_id = self._freeze()
        self._save_results({1: (1, 0), 2: (0, 1), 3: (1, 0)})

        self._settle()
        portfolio, tickets, _ = self._portfolio_and_tickets(portfolio_id)

        statuses = dict(zip(tickets["tier_name"], tickets["status"]))
        self.assertEqual(statuses["Segura (Escudo)"], "WON")
        self.assertEqual(statuses["Mediana (Motor)"], "LOST")
        self.assertEqual(statuses["Emergente (Cohete)"], "LOST")
        safe = tickets.loc[tickets["tier_name"] == "Segura (Escudo)"].iloc[0]
        self.assertAlmostEqual(
            float(portfolio["total_return_cop"]),
            float(safe["payout_cop"]),
        )
        self.assertAlmostEqual(
            float(portfolio["net_profit_cop"]),
            float(safe["payout_cop"]) - 10_000,
            places=2,
        )

    def test_shield_and_motor_winning_pays_only_those_tickets(self):
        portfolio_id = self._freeze()
        self._save_results({1: (1, 0), 2: (1, 0), 3: (0, 1)})

        self._settle()
        portfolio, tickets, _ = self._portfolio_and_tickets(portfolio_id)

        statuses = dict(zip(tickets["tier_name"], tickets["status"]))
        self.assertEqual(statuses["Segura (Escudo)"], "WON")
        self.assertEqual(statuses["Mediana (Motor)"], "WON")
        self.assertEqual(statuses["Emergente (Cohete)"], "LOST")
        winning_payout = tickets.loc[
            tickets["status"] == "WON", "payout_cop"
        ].sum()
        self.assertAlmostEqual(
            float(portfolio["total_return_cop"]),
            float(winning_payout),
        )

    def test_all_three_tiers_win_and_settlement_is_idempotent(self):
        portfolio_id = self._freeze()
        self._save_results({1: (1, 0), 2: (1, 0), 3: (1, 0)})

        self.assertEqual(self._settle(), 3)
        portfolio, tickets, _ = self._portfolio_and_tickets(portfolio_id)
        expected_return = sum(
            (
                (
                    Decimal(str(ticket.stake_cop))
                    * Decimal(str(ticket.combined_odds))
                ).quantize(Decimal("0.01"))
                for ticket in tickets.itertuples(index=False)
            ),
            start=Decimal("0"),
        )
        self.assertEqual(set(tickets["status"]), {"WON"})
        self.assertAlmostEqual(
            float(portfolio["total_return_cop"]),
            float(expected_return),
        )
        self.assertEqual(self._settle(), 0)
        settled_again, _, _ = self._portfolio_and_tickets(portfolio_id)
        self.assertAlmostEqual(
            float(settled_again["total_return_cop"]),
            float(expected_return),
        )
        portfolios, _, _, benchmarks = read_paper_trading_records(self.engine)
        comparison = compare_settled_strategies(portfolios, benchmarks)
        self.assertEqual(len(benchmarks), 1)
        self.assertEqual(comparison.iloc[0]["singles_return_cop"], 32_500)
        self.assertEqual(comparison.iloc[0]["parlay_return_cop"], 315_000)
        self.assertEqual(
            comparison.iloc[0]["ladder_return_cop"],
            float(expected_return),
        )

    def test_partial_results_keep_unresolved_tickets_pending(self):
        portfolio_id = self._freeze()
        self._save_results({1: (1, 0)})

        self._settle()
        portfolio, tickets, _ = self._portfolio_and_tickets(portfolio_id)

        self.assertEqual(portfolio["status"], "PARTIAL")
        statuses = dict(zip(tickets["tier_name"], tickets["status"]))
        self.assertEqual(statuses["Segura (Escudo)"], "WON")
        self.assertEqual(statuses["Mediana (Motor)"], "PENDING")
        self.assertEqual(statuses["Emergente (Cohete)"], "PENDING")
        self.assertIsNone(portfolio["total_return_cop"])

    def test_suggested_stake_is_five_percent_rounded_with_a_floor(self):
        self.assertEqual(suggested_journey_stake(200_000), 10_000)
        self.assertEqual(suggested_journey_stake(202_000), 10_100)
        self.assertEqual(suggested_journey_stake(50_000), 5_000)

    def test_available_bankroll_counts_results_and_reserved_pending_stakes(self):
        portfolios = pd.DataFrame(
            [
                {
                    "status": "SETTLED",
                    "net_profit_cop": 5_000,
                    "total_stake_cop": 20_000,
                },
                {
                    "status": "PENDING",
                    "net_profit_cop": None,
                    "total_stake_cop": 10_000,
                },
                {
                    "status": "PARTIAL",
                    "net_profit_cop": None,
                    "total_stake_cop": 5_000,
                },
            ]
        )

        balance = calculate_current_bankroll(portfolios, 200_000)

        self.assertEqual(balance, Decimal("190000.00"))

    def test_bankroll_curves_start_at_the_initial_balance(self):
        portfolios = pd.DataFrame(
            [
                {
                    "id": 1,
                    "status": "SETTLED",
                    "created_at": self.NOW,
                    "settled_at": self.NOW + timedelta(days=1),
                    "total_stake_cop": 20_000,
                    "total_return_cop": 25_000,
                    "net_profit_cop": 5_000,
                }
            ]
        )
        benchmarks = pd.DataFrame(
            [
                {
                    "portfolio_id": 1,
                    "calculated_at": self.NOW + timedelta(days=1),
                    "singles_net_profit_cop": 2_000,
                    "parlay_net_profit_cop": -20_000,
                }
            ]
        )

        curve = build_bankroll_curve(
            portfolios,
            benchmarks,
            200_000,
            "ladder",
        )

        self.assertEqual(curve["bankroll_cop"].iloc[0], 200_000)
        self.assertEqual(curve["bankroll_cop"].iloc[-1], 205_000)


if __name__ == "__main__":
    unittest.main()
