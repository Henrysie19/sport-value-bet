import unittest
from unittest.mock import Mock, patch

import pandas as pd

from src.sources import (
    _openligadb_current_candidates,
    parse_openfootball_season,
    parse_openligadb_history,
)


class ParseOpenFootballSeasonTests(unittest.TestCase):
    def test_imports_scored_results_and_reports_unscored_and_knockout_rows(self):
        source = """= Colombia Primera A 2024
# Matches 3
Mon Jan 1 2024
América de Cali v Atlético Nacional 2-1
Tue Jan 2 2024
Millonarios v Junior 1-1 pen.
Wed Jan 3 2024
Deportivo Cali v Deportes Tolima
"""

        matches, report = parse_openfootball_season(source, 2024, "sha256-value")

        self.assertEqual(len(matches), 1)
        self.assertEqual(matches.iloc[0]["home_goals"], 2)
        self.assertEqual(matches.iloc[0]["away_goals"], 1)
        self.assertEqual(matches.iloc[0]["home_team_key"], "america de cali")
        self.assertEqual(report.source_match_rows, 3)
        self.assertEqual(report.imported_matches, 1)
        self.assertEqual(report.unscored_matches, 1)
        self.assertEqual(report.excluded_knockout_results, 1)
        self.assertEqual(report.source_sha256, "sha256-value")


class ParseOpenLigaDBHistoryTests(unittest.TestCase):
    def test_uses_after_90_minutes_result_and_ignores_unfinished_matches(self):
        payload = [
            {
                "matchID": 1,
                "matchIsFinished": True,
                "matchDateTimeUTC": "2024-06-01T20:00:00Z",
                "team1": {"teamId": 10, "teamName": "Home FC"},
                "team2": {"teamId": 20, "teamName": "Away FC"},
                "matchResults": [
                    {
                        "resultTypeKind": "After90Minutes",
                        "pointsTeam1": 1,
                        "pointsTeam2": 1,
                    },
                    {
                        "resultTypeKind": "AfterExtraTime",
                        "pointsTeam1": 2,
                        "pointsTeam2": 1,
                    },
                ],
            },
            {
                "matchID": 2,
                "matchIsFinished": False,
                "matchDateTimeUTC": "2024-06-02T20:00:00Z",
            },
        ]

        matches, report = parse_openligadb_history(
            payload,
            competition_key="uefa_test",
            competition="UEFA Test",
            season=2024,
            source_url="https://example.test/matches",
        )

        self.assertEqual(len(matches), 1)
        self.assertEqual(matches.iloc[0]["home_goals"], 1)
        self.assertEqual(matches.iloc[0]["away_goals"], 1)
        self.assertEqual(report.imported_matches, 1)
        self.assertEqual(report.finished_rows, 1)
        self.assertEqual(report.matches_without_after90_result, 0)

    def test_excludes_match_with_conflicting_after_90_scores_and_reports_its_id(self):
        payload = [
            {
                "matchID": 87778,
                "matchIsFinished": True,
                "matchDateTimeUTC": "2026-10-15T16:45:00Z",
                "team1": {"teamId": 10, "teamName": "Home FC"},
                "team2": {"teamId": 20, "teamName": "Away FC"},
                "matchResults": [
                    {
                        "resultTypeKind": "After90Minutes",
                        "pointsTeam1": 2,
                        "pointsTeam2": 1,
                    },
                    {
                        "resultTypeKind": "After90Minutes",
                        "pointsTeam1": 0,
                        "pointsTeam2": 0,
                    },
                ],
            }
        ]

        matches, report = parse_openligadb_history(
            payload,
            competition_key="uefa_test",
            competition="UEFA Test",
            season=2026,
            source_url="https://example.test/matches",
        )

        self.assertTrue(matches.empty)
        self.assertEqual(report.inconsistent_match_ids, ("87778",))


class OpenLigaDBFixtureTests(unittest.TestCase):
    def test_selects_current_season_when_api_returns_season_as_string(self):
        available_response = Mock()
        available_response.json.return_value = [
            {
                "leagueName": "Champions League 2026/2027",
                "leagueSeason": "2026",
                "leagueShortcut": "ucl",
            }
        ]
        matches_response = Mock()
        matches_response.json.return_value = [
            {
                "matchID": 23,
                "matchDateTimeUTC": "2026-12-09T20:00:00Z",
                "matchDateTime": "2026-12-09T21:00:00",
                "team1": {"teamId": 10, "teamName": "Home FC"},
                "team2": {"teamId": 20, "teamName": "Away FC"},
                "group": {"groupName": "Round 6"},
            }
        ]

        with patch(
            "src.sources._get_response",
            side_effect=[available_response, matches_response],
        ):
            fixtures = _openligadb_current_candidates(
                "uefa_champions_league",
                "UEFA Champions League",
                2026,
                pd.Timestamp("2026-12-06T00:00:00Z"),
            )

        self.assertEqual(len(fixtures), 1)
        self.assertEqual(fixtures[0]["source_id"], "openligadb:23")


if __name__ == "__main__":
    unittest.main()
