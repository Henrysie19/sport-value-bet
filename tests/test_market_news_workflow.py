import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import pandas as pd

from src.extract import ApiUsage
from src.workflow import (
    fixture_is_simulatable,
    link_odds_snapshots_to_fixtures,
    link_odds_to_fixtures,
    refresh_match_news,
    refresh_odds,
    sync_odds_fixture_links,
)


class MarketNewsWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.kickoff = pd.Timestamp("2026-12-10T20:00:00Z")
        self.fixtures = pd.DataFrame(
            [
                {
                    "source_id": "fixture:1",
                    "commence_time": self.kickoff,
                    "home_team": "Independiente Medellín",
                    "away_team": "Atlético Nacional",
                }
            ]
        )

        self.events = [
            {
                "id": "odds-event-1",
                "sport_key": "soccer_colombia_primera_a",
                "commence_time": self.kickoff.isoformat(),
                "home_team": "Independiente Medellin",
                "away_team": "Atletico Nacional",
                "bookmakers": [
                    {
                        "key": "book-a",
                        "title": "Bookmaker A",
                        "last_update": "2026-12-06T15:00:00Z",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "Independiente Medellin", "price": 2.2},
                                    {"name": "Draw", "price": 3.0},
                                    {"name": "Atletico Nacional", "price": 3.4},
                                ],
                            }
                        ],
                    }
                ],
            }
        ]

    def test_date_only_fixture_is_simulatable_only_before_its_bogota_day(self):
        now = pd.Timestamp("2026-12-12T22:00:00Z")
        scheduled_noon_rome = pd.Timestamp("2026-12-13T11:00:00Z")
        actual_time_from_odds = pd.Timestamp("2026-12-12T19:30:00Z")

        self.assertTrue(
            fixture_is_simulatable(
                scheduled_noon_rome,
                None,
                now,
                "italy_serie_a",
            )
        )
        self.assertFalse(
            fixture_is_simulatable(
                scheduled_noon_rome,
                None,
                pd.Timestamp("2026-12-13T12:00:00Z"),
                "italy_serie_a",
            )
        )
        self.assertFalse(
            fixture_is_simulatable(actual_time_from_odds, actual_time_from_odds, now)
        )

    def test_links_odds_only_on_exact_teams_and_close_kickoff(self):
        odds = pd.DataFrame(
            [
                {
                    "sport_key": "soccer_colombia_primera_a",
                    "event_id": "odds-event-1",
                    "commence_time": self.kickoff,
                    "home_team": "Independiente Medellin",
                    "away_team": "Atletico Nacional",
                }
            ]
        )

        linked = link_odds_to_fixtures(odds, self.fixtures)

        self.assertEqual(linked.iloc[0]["source_id"], "fixture:1")

        odds.loc[0, "away_team"] = "Millonarios"
        self.assertTrue(link_odds_to_fixtures(odds, self.fixtures)["source_id"].isna().all())

    def test_links_team_name_variants_and_existing_unmatched_snapshots(self):
        fixtures = pd.DataFrame(
            [
                {
                    "source_id": "openligadb:87480",
                    "commence_time": "2026-12-08T20:00:00Z",
                    "home_team": "FC Barcelona",
                    "away_team": "Manchester City",
                },
                {
                    "source_id": "openligadb:87489",
                    "commence_time": "2026-12-09T20:00:00Z",
                    "home_team": "FC Arsenal",
                    "away_team": "Real Madrid",
                },
                {
                    "source_id": "openligadb:87494",
                    "commence_time": "2026-12-09T20:00:00Z",
                    "home_team": "LASK",
                    "away_team": "Fenerbahçe SK",
                },
            ]
        )
        snapshots = pd.DataFrame(
            [
                {
                    "source_id": None,
                    "sport_key": "soccer_uefa_champs_league",
                    "provider_event_id": "odds-barcelona",
                    "commence_time": "2026-12-08T20:00:00Z",
                    "home_team": "Barcelona",
                    "away_team": "Manchester City",
                },
                {
                    "source_id": None,
                    "sport_key": "soccer_uefa_champs_league",
                    "provider_event_id": "odds-arsenal",
                    "commence_time": "2026-12-09T20:00:00Z",
                    "home_team": "Arsenal",
                    "away_team": "Real Madrid",
                },
                {
                    "source_id": None,
                    "sport_key": "soccer_uefa_champs_league",
                    "provider_event_id": "odds-lask",
                    "commence_time": "2026-12-09T20:00:00Z",
                    "home_team": "LASK",
                    "away_team": "Fenerbahce",
                },
            ]
        )

        linked = link_odds_snapshots_to_fixtures(snapshots, fixtures)

        self.assertEqual(
            linked["source_id"].tolist(),
            ["openligadb:87480", "openligadb:87489", "openligadb:87494"],
        )
        self.assertTrue(snapshots["source_id"].isna().all())

    def test_links_odds_even_when_team_order_is_reversed(self):
        odds = pd.DataFrame(
            [
                {
                    "sport_key": "soccer_test",
                    "event_id": "reversed-event",
                    "commence_time": self.kickoff,
                    "home_team": "Atlético Nacional",
                    "away_team": "Independiente Medellín",
                }
            ]
        )

        linked = link_odds_to_fixtures(odds, self.fixtures)

        self.assertEqual(linked.iloc[0]["source_id"], "fixture:1")

    def test_links_odds_to_date_only_fixture_within_36_hours(self):
        fixtures = self.fixtures.copy()
        fixtures["local_kickoff"] = None
        fixtures.loc[0, "commence_time"] = pd.Timestamp("2026-12-13T11:00:00Z")
        odds = pd.DataFrame(
            [
                {
                    "sport_key": "soccer_italy_serie_a",
                    "event_id": "cagliari-venezia",
                    "commence_time": pd.Timestamp("2026-12-13T17:00:00Z"),
                    "home_team": "Independiente Medellin",
                    "away_team": "Atletico Nacional",
                }
            ]
        )

        linked = link_odds_to_fixtures(odds, fixtures)

        self.assertEqual(linked.iloc[0]["source_id"], "fixture:1")

    @patch("src.workflow.update_odds_snapshot_fixture_links", return_value=1)
    @patch("src.workflow.update_fixture_kickoffs", return_value=1)
    @patch("src.workflow.read_fixtures")
    @patch("src.workflow.read_odds_snapshots")
    @patch("src.workflow.create_schema")
    def test_syncs_existing_unmatched_snapshots_with_local_fixtures(
        self,
        create_schema,
        read_odds,
        read_fixtures,
        update_kickoffs,
        update_links,
    ):
        read_fixtures.return_value = self.fixtures
        read_odds.return_value = pd.DataFrame(
            [
                {
                    "snapshot_id": 42,
                    "source_id": None,
                    "sport_key": "soccer_colombia_primera_a",
                    "provider_event_id": "odds-event-1",
                    "commence_time": self.kickoff,
                    "retrieved_at": self.kickoff + pd.Timedelta(hours=1),
                    "home_team": "Independiente Medellin",
                    "away_team": "Atletico Nacional",
                }
            ]
        )

        updated, matched = sync_odds_fixture_links()

        self.assertEqual(updated, 1)
        self.assertEqual(matched, 1)
        changed_links = update_links.call_args.args[0]
        self.assertEqual(changed_links.iloc[0]["snapshot_id"], 42)
        self.assertEqual(changed_links.iloc[0]["source_id"], "fixture:1")
        kickoff_updates = update_kickoffs.call_args.args[0]
        self.assertEqual(kickoff_updates.iloc[0]["source_id"], "fixture:1")
        self.assertEqual(
            pd.Timestamp(kickoff_updates.iloc[0]["commence_time"]),
            self.kickoff,
        )

    def test_links_irregular_club_aliases_between_fixture_and_odds_providers(self):
        names = (
            ("FC Barcelona", "Barcelona"),
            ("AS Rom", "AS Roma"),
            ("FC Bayern München", "Bayern Munich"),
            ("Inter Mailand", "Inter Milan"),
            ("FC Brügge", "Club Brugge"),
            ("Sporting CP", "Sporting Lisbon"),
            ("AEK Athen", "AEK Athens"),
            ("Paris St. Germain", "Paris Saint Germain"),
            ("Slavia Prag", "Slavia Praha"),
            ("FK Bodö/Glimt", "Bodø/Glimt"),
        )
        fixtures = pd.DataFrame(
            [
                {
                    "source_id": f"fixture:{index}",
                    "commence_time": self.kickoff,
                    "home_team": fixture_name,
                    "away_team": "Opponent FC",
                }
                for index, (fixture_name, _) in enumerate(names)
            ]
        )
        odds = pd.DataFrame(
            [
                {
                    "sport_key": "soccer_test",
                    "event_id": f"event:{index}",
                    "commence_time": self.kickoff,
                    "home_team": odds_name,
                    "away_team": "Opponent",
                }
                for index, (_, odds_name) in enumerate(names)
            ]
        )

        linked = link_odds_to_fixtures(odds, fixtures)

        self.assertEqual(
            linked["source_id"].tolist(),
            [f"fixture:{index}" for index in range(len(names))],
        )

    @patch("src.workflow.update_fixture_kickoffs", return_value=1)
    @patch("src.workflow.insert_odds_snapshots", return_value=3)
    @patch("src.workflow.read_fixtures")
    @patch("src.workflow.fetch_odds")
    @patch("src.workflow.create_schema")
    def test_refreshes_normalized_odds_and_records_credit_usage(
        self,
        create_schema,
        fetch_odds,
        read_fixtures,
        insert_odds,
        update_kickoffs,
    ):
        usage = ApiUsage(requests_remaining=499, requests_used=1, requests_last=1)
        fetch_odds.return_value = (self.events, usage)
        read_fixtures.return_value = self.fixtures

        odds, saved, returned_usage, matched = refresh_odds(
            "soccer_colombia_primera_a",
            region="eu",
        )

        self.assertEqual(saved, 3)
        self.assertEqual(returned_usage, usage)
        self.assertEqual(matched, 1)
        self.assertTrue((odds["source_id"] == "fixture:1").all())
        self.assertEqual(odds.iloc[0]["bookmaker_title"], "Bookmaker A")
        self.assertIsNotNone(odds.iloc[0]["retrieved_at"].tzinfo)
        fetch_odds.assert_called_once_with(
            sport_key="soccer_colombia_primera_a",
            regions="eu",
            markets="h2h",
            odds_format="decimal",
        )
        insert_odds.assert_called_once()
        update_kickoffs.assert_called_once()
        create_schema.assert_called_once()

    @patch("src.workflow.upsert_match_news", return_value=1)
    @patch("src.workflow.fetch_match_news")
    @patch("src.workflow.read_fixtures")
    @patch("src.workflow.create_schema")
    def test_refreshes_news_log_for_a_known_fixture(
        self,
        create_schema,
        read_fixtures,
        fetch_news,
        upsert_news,
    ):
        article = {
            "article_url": "https://news.example/article",
            "title": "Previa del clásico",
            "description": "Información de los equipos.",
            "publisher": "Medio deportivo",
            "published_at": datetime(2026, 12, 6, 15, tzinfo=timezone.utc),
        }
        read_fixtures.return_value = self.fixtures
        fetch_news.return_value = ([article], '"Independiente Medellín" OR "Atlético Nacional"')

        articles, saved, query = refresh_match_news("fixture:1")

        self.assertEqual(saved, 1)
        self.assertEqual(len(articles), 1)
        self.assertEqual(query, '"Independiente Medellín" OR "Atlético Nacional"')
        stored = upsert_news.call_args.args[0].iloc[0]
        self.assertEqual(stored["source_id"], "fixture:1")
        self.assertEqual(len(stored["article_key"]), 64)
        self.assertIsNotNone(stored["first_seen_at"].tzinfo)
        create_schema.assert_called_once()


if __name__ == "__main__":
    unittest.main()
