import unittest
from unittest.mock import patch

import pandas as pd

from src.venues import VenueDataError
from src.workflow import refresh_team_venues


class RefreshTeamVenuesTests(unittest.TestCase):
    @patch("src.workflow.upsert_team_venues")
    @patch("src.workflow.fetch_team_venue")
    @patch("src.workflow.read_team_venues")
    @patch("src.workflow.read_fixtures")
    @patch("src.workflow.read_historical_matches")
    @patch("src.workflow.create_schema")
    def test_refreshes_missing_team_profiles_in_a_bounded_batch(
        self,
        create_schema,
        read_history,
        read_fixtures,
        read_venues,
        fetch_venue,
        upsert_venues,
    ):
        read_history.return_value = pd.DataFrame(
            [
                {
                    "home_team_key": "team-a",
                    "home_team": "Team A",
                    "away_team_key": "team-b",
                    "away_team": "Team B",
                },
                {
                    "home_team_key": "team-a",
                    "home_team": "Team A",
                    "away_team_key": "team-c",
                    "away_team": "Team C",
                },
            ]
        )
        read_fixtures.return_value = pd.DataFrame()
        read_venues.return_value = pd.DataFrame(
            [{"team_key": "team-b", "status": "matched"}]
        )
        fetch_venue.return_value = {
            "provider_team_id": "1",
            "venue_id": "10",
            "stadium_name": "A Stadium",
            "location": "A City",
            "latitude": 1.0,
            "longitude": 2.0,
            "altitude_m": 100.0,
            "elevation_dataset": "srtm90m",
            "venue_source_url": "https://example.test/venue",
            "elevation_source_url": "https://example.test/elevation",
        }
        upsert_venues.return_value = 1

        saved, unmatched, errors, remaining = refresh_team_venues(limit=1)

        self.assertEqual(saved, 1)
        self.assertEqual(unmatched, [])
        self.assertEqual(errors, [])
        self.assertEqual(remaining, 1)
        fetch_venue.assert_called_once_with("Team A")
        stored = upsert_venues.call_args.args[0]
        self.assertEqual(stored.iloc[0]["team_key"], "team-a")
        self.assertEqual(stored.iloc[0]["status"], "matched")
        create_schema.assert_called_once()

    @patch("src.workflow.upsert_team_venues")
    @patch("src.workflow.fetch_team_venue", return_value=None)
    @patch("src.workflow.read_team_venues")
    @patch("src.workflow.read_fixtures")
    @patch("src.workflow.read_historical_matches")
    @patch("src.workflow.create_schema")
    def test_records_unmatched_and_can_retry_it(
        self,
        _create_schema,
        read_history,
        read_fixtures,
        read_venues,
        fetch_venue,
        upsert_venues,
    ):
        read_history.return_value = pd.DataFrame(
            [
                {
                    "home_team_key": "team-a",
                    "home_team": "Team A",
                    "away_team_key": "team-b",
                    "away_team": "Team B",
                }
            ]
        )
        read_fixtures.return_value = pd.DataFrame()
        read_venues.return_value = pd.DataFrame(
            [{"team_key": "team-a", "status": "unmatched"}]
        )
        upsert_venues.return_value = 1

        saved, unmatched, errors, remaining = refresh_team_venues(
            limit=1,
            retry_unmatched=True,
        )

        self.assertEqual(saved, 1)
        self.assertEqual(unmatched, ["Team A"])
        self.assertEqual(errors, [])
        self.assertEqual(remaining, 1)
        fetch_venue.assert_called_once_with("Team A")
        _create_schema.assert_called_once()
        self.assertEqual(upsert_venues.call_args.args[0].iloc[0]["status"], "unmatched")

    @patch("src.workflow.upsert_team_venues")
    @patch(
        "src.workflow.fetch_team_venue",
        side_effect=VenueDataError("API rate limit reached"),
    )
    @patch("src.workflow.read_team_venues")
    @patch("src.workflow.read_fixtures")
    @patch("src.workflow.read_historical_matches")
    @patch("src.workflow.create_schema")
    def test_stops_batch_after_api_failure_and_keeps_failed_team_pending(
        self,
        _create_schema,
        read_history,
        read_fixtures,
        read_venues,
        fetch_venue,
        upsert_venues,
    ):
        read_history.return_value = pd.DataFrame(
            [
                {
                    "home_team_key": "team-a",
                    "home_team": "Team A",
                    "away_team_key": "team-b",
                    "away_team": "Team B",
                }
            ]
        )
        read_fixtures.return_value = pd.DataFrame()
        read_venues.return_value = pd.DataFrame(columns=["team_key", "status"])

        saved, unmatched, errors, remaining = refresh_team_venues(limit=20)

        self.assertEqual(saved, 0)
        self.assertEqual(unmatched, [])
        self.assertEqual(errors, ["Team A: API rate limit reached"])
        self.assertEqual(remaining, 2)
        fetch_venue.assert_called_once_with("Team A")
        upsert_venues.assert_not_called()
        _create_schema.assert_called_once()


if __name__ == "__main__":
    unittest.main()
