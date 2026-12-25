import unittest
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
from sqlalchemy import create_engine

from src.database import (
    Base,
    _outcome_changes,
    read_historical_matches,
    read_fixtures,
    upsert_fixtures,
    update_fixture_kickoffs,
    upsert_historical_matches,
    upsert_team_venues,
)


class ManualOutcomeValidationTests(unittest.TestCase):
    def test_parses_valid_scores_and_clears_blank_scores(self):
        changes = pd.DataFrame(
            [
                {
                    "source_id": "fixture:1",
                    "actual_home_goals": 2.0,
                    "actual_away_goals": 1.0,
                },
                {
                    "source_id": "fixture:2",
                    "actual_home_goals": pd.NA,
                    "actual_away_goals": pd.NA,
                },
            ]
        )

        records, clear_ids = _outcome_changes(changes)

        self.assertEqual(
            records,
            [
                {
                    "source_id": "fixture:1",
                    "actual_home_goals": 2,
                    "actual_away_goals": 1,
                }
            ],
        )
        self.assertEqual(clear_ids, ["fixture:2"])

    def test_rejects_partial_or_non_integer_scores(self):
        partial = pd.DataFrame(
            [{"source_id": "fixture:1", "actual_home_goals": 2, "actual_away_goals": pd.NA}]
        )
        fractional = pd.DataFrame(
            [{"source_id": "fixture:1", "actual_home_goals": 1.5, "actual_away_goals": 0}]
        )

        with self.assertRaisesRegex(ValueError, "ambos marcadores"):
            _outcome_changes(partial)
        with self.assertRaisesRegex(ValueError, "enteros no negativos"):
            _outcome_changes(fractional)


class TeamVenueValidationTests(unittest.TestCase):
    def test_rejects_matched_profile_with_invalid_coordinates_before_database_write(self):
        venue = pd.DataFrame(
            [
                {
                    "team_key": "team-1",
                    "team_name": "Team One",
                    "provider_team_id": "1",
                    "venue_id": "10",
                    "stadium_name": "Stadium",
                    "location": "City",
                    "latitude": 91.0,
                    "longitude": 2.0,
                    "altitude_m": 100.0,
                    "elevation_dataset": "srtm90m",
                    "venue_source_url": "https://example.test/venue",
                    "elevation_source_url": "https://example.test/elevation",
                    "status": "matched",
                }
            ]
        )

        with self.assertRaisesRegex(ValueError, "Latitud inválida"):
            upsert_team_venues(venue)


class HistoricalMatchBatchingTests(unittest.TestCase):
    def test_upserts_history_in_batches_without_losing_rows(self):
        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        matches = pd.DataFrame(
            [
                {
                    "source_id": f"test:{index}",
                    "source": "test",
                    "competition_key": "test_league",
                    "competition": "Test League",
                    "season": "2026",
                    "match_date": datetime(2026, 1, 1, tzinfo=timezone.utc),
                    "match_day": date(2026, 1, 1),
                    "home_team": f"Home {index}",
                    "away_team": f"Away {index}",
                    "home_team_key": f"home-{index}",
                    "away_team_key": f"away-{index}",
                    "home_goals": 1,
                    "away_goals": 0,
                    "source_url": "https://example.test/matches",
                }
                for index in range(1_001)
            ]
        )

        try:
            saved = upsert_historical_matches(matches, engine)
            stored = read_historical_matches(engine=engine)
        finally:
            engine.dispose()

        self.assertEqual(saved, 1_001)
        self.assertEqual(len(stored), 1_001)


class FixtureKickoffUpdateTests(unittest.TestCase):
    def test_updates_estimated_fixture_with_exact_odds_api_kickoff(self):
        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        try:
            fixture = pd.DataFrame(
                [
                    {
                        "source_id": "fixture:1",
                        "source": "openfootball",
                        "competition_key": "italy_serie_a",
                        "competition": "Italian Serie A",
                        "season": "2026-27",
                        "commence_time": datetime(
                            2026, 12, 13, 11, tzinfo=timezone.utc
                        ),
                        "local_kickoff": None,
                        "home_team": "Cagliari Calcio",
                        "away_team": "Venezia FC",
                        "home_team_key": "cagliari calcio",
                        "away_team_key": "venezia fc",
                        "status": "scheduled",
                        "matchday": "Matchday 15",
                        "source_url": "https://example.test/fixture",
                    }
                ]
            )
            upsert_fixtures(fixture, engine)
            exact_kickoff = datetime(2026, 12, 12, 19, 30, tzinfo=timezone.utc)
            updates = pd.DataFrame(
                [
                    {
                        "source_id": "fixture:1",
                        "commence_time": exact_kickoff,
                        "local_kickoff": exact_kickoff.astimezone(
                            ZoneInfo("America/Bogota")
                        ),
                    }
                ]
            )

            updated = update_fixture_kickoffs(updates, engine)
            stored = read_fixtures(engine)
        finally:
            engine.dispose()

        self.assertEqual(updated, 1)
        stored_kickoff = pd.Timestamp(stored.iloc[0]["commence_time"])
        if stored_kickoff.tzinfo is None:
            stored_kickoff = stored_kickoff.tz_localize("UTC")
        self.assertEqual(
            stored_kickoff,
            pd.Timestamp(exact_kickoff),
        )


if __name__ == "__main__":
    unittest.main()
