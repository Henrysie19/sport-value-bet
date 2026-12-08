import unittest

import pandas as pd

from src.database import _outcome_changes, upsert_team_venues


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


if __name__ == "__main__":
    unittest.main()
