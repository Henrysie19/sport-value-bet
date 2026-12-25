import unittest
from unittest.mock import Mock, patch

import pandas as pd

from src.sources import (
    _openligadb_current_candidates,
    _parse_openfootball_season_data,
    _get_response,
    _parse_thesportsdb_kickoff,
    parse_openfootball_season,
    parse_openligadb_history,
    parse_thesportsdb_history,
)


class ParseOpenFootballSeasonTests(unittest.TestCase):
    def test_date_only_fixture_has_no_confirmed_local_kickoff(self):
        source = """= Italian Serie A 2026/27
# Matches 1
Sun Dec 13 2026
Cagliari Calcio v Venezia FC
"""

        _, fixtures, _ = _parse_openfootball_season_data(
            source,
            competition_key="italy_serie_a",
            competition="Italian Serie A",
            season="2026-27",
            source_url="https://example.test/italy.txt",
            timezone_name="Europe/Rome",
            now=pd.Timestamp("2026-12-12T12:00:00Z").to_pydatetime(),
        )

        self.assertEqual(len(fixtures), 1)
        self.assertIsNone(fixtures.iloc[0]["local_kickoff"])
        self.assertEqual(
            pd.Timestamp(fixtures.iloc[0]["commence_time"]).tz_convert(
                "America/Bogota"
            ).date().isoformat(),
            "2026-12-13",
        )

    def test_early_european_kickoff_converts_to_previous_bogota_date(self):
        source = """= Italian Serie A 2026/27
# Matches 1
Sun Dec 13 2026
  01:00  Cagliari Calcio v Venezia FC
"""

        _, fixtures, _ = _parse_openfootball_season_data(
            source,
            competition_key="italy_serie_a",
            competition="Italian Serie A",
            season="2026-27",
            source_url="https://example.test/italy.txt",
            timezone_name="Europe/Rome",
            now=pd.Timestamp("2026-12-12T12:00:00Z").to_pydatetime(),
        )

        kickoff = pd.Timestamp(fixtures.iloc[0]["commence_time"])
        self.assertEqual(kickoff.isoformat(), "2026-12-13T00:00:00+00:00")
        self.assertEqual(
            kickoff.tz_convert("America/Bogota").date().isoformat(),
            "2026-12-12",
        )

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

    def test_parses_results_and_full_future_fixtures_with_year_rollover(self):
        source = """= English Premier League 2026/27
# Matches 4

▪ Matchday 1
Fri Dec 11 2026
  20:00  Arsenal FC              v Chelsea FC             2-1 (1-0)
Sat Dec 12
  15:00  Liverpool FC             v Everton FC
Sun Jan 3
  16:00  Manchester City FC       v Tottenham Hotspur FC
Mon Feb 1
  20:00  Aston Villa FC           v Newcastle United FC
"""

        history, fixtures, report = _parse_openfootball_season_data(
            source,
            competition_key="england_premier_league",
            competition="English Premier League",
            season="2026-27",
            source_url="https://example.test/2026-27.txt",
            timezone_name="Europe/London",
            now=pd.Timestamp("2026-12-12T13:00:00Z").to_pydatetime(),
        )

        self.assertEqual(len(history), 1)
        self.assertEqual(history.iloc[0]["home_goals"], 2)
        self.assertEqual(len(fixtures), 3)
        self.assertEqual(fixtures.iloc[0]["matchday"], "Matchday 1")
        self.assertEqual(
            pd.to_datetime(fixtures.iloc[2]["commence_time"], utc=True).year,
            2027,
        )
        self.assertEqual(report.source_rows, 4)
        self.assertEqual(report.imported_matches, 1)
        self.assertEqual(report.upcoming_fixtures, 3)

    def test_imports_historic_score_between_home_and_away_team(self):
        source = """= English Premier League 2022/23
# Matches 2
Fri Aug 5 2022
  20:00  Arsenal FC               2-1 (1-0)  Chelsea FC
Sat Aug 6
  15:00  Team A                   1-1 (0-0)  Team B a.e.t.
"""

        history, _, report = _parse_openfootball_season_data(
            source,
            competition_key="england_premier_league",
            competition="English Premier League",
            season="2022-23",
            source_url="https://example.test/2022-23.txt",
            timezone_name="Europe/London",
            now=pd.Timestamp("2027-01-01T00:00:00Z").to_pydatetime(),
        )

        self.assertEqual(len(history), 1)
        self.assertEqual(history.iloc[0]["away_team"], "Chelsea FC")
        self.assertEqual(report.source_rows, 2)
        self.assertEqual(report.excluded_knockout_results, 1)


class SourceRequestTests(unittest.TestCase):
    @patch("src.sources.time_module.sleep")
    @patch("src.sources.requests.get")
    def test_retries_http_429_before_returning_success(
        self,
        mock_get,
        mock_sleep,
    ):
        limited = Mock(status_code=429, headers={"Retry-After": "1"})
        success = Mock(status_code=200, headers={}, content=b"{}")
        success.raise_for_status.return_value = None
        mock_get.side_effect = [limited, success]

        response = _get_response("https://example.test/source")

        self.assertIs(response, success)
        self.assertEqual(mock_get.call_count, 2)
        mock_sleep.assert_called_once()


class TheSportsDBKickoffTests(unittest.TestCase):
    def test_colombian_fixture_uses_local_bogota_time_instead_of_inconsistent_timestamp(self):
        kickoff, local_kickoff = _parse_thesportsdb_kickoff(
            {
                "idEvent": "2647306",
                "strTimestamp": "2026-12-13T23:30:00Z",
                "dateEvent": "2026-12-13",
                "dateEventLocal": "2026-12-13",
                "strTime": "23:30:00",
                "strTimeLocal": "16:00:00",
            },
            "colombia_primera_a",
        )

        self.assertEqual(
            kickoff.isoformat(),
            "2026-12-13T21:00:00+00:00",
        )
        self.assertEqual(local_kickoff.hour, 16)
        self.assertEqual(str(local_kickoff.tzinfo), "America/Bogota")

    def test_mls_fixture_keeps_provider_utc_timestamp(self):
        kickoff, local_kickoff = _parse_thesportsdb_kickoff(
            {
                "idEvent": "2646431",
                "strTimestamp": "2026-12-12T23:30:00Z",
                "dateEvent": "2026-12-12",
                "strTimeLocal": "18:30:00",
            },
            "usa_mls",
        )

        self.assertEqual(kickoff.isoformat(), "2026-12-12T23:30:00+00:00")
        self.assertIsNotNone(local_kickoff)


class ParseTheSportsDBHistoryTests(unittest.TestCase):
    def test_imports_finished_events_and_skips_unfinished_events(self):
        payload = {
            "events": [
                {
                    "idEvent": "100",
                    "strTimestamp": "2026-10-10T20:30:00Z",
                    "strHomeTeam": "Team A",
                    "strAwayTeam": "Team B",
                    "intHomeScore": 2,
                    "intAwayScore": 1,
                    "strSeason": "2026",
                },
                {
                    "idEvent": "101",
                    "strTimestamp": "2026-10-11T20:30:00Z",
                    "strHomeTeam": "Team C",
                    "strAwayTeam": "Team D",
                    "intHomeScore": None,
                    "intAwayScore": None,
                    "strSeason": "2026",
                },
            ]
        }

        matches = parse_thesportsdb_history(
            payload,
            league_id="4346",
            competition_key="usa_mls",
            competition="Major League Soccer",
            requested_season="2026",
            source_url="https://example.test/season",
        )

        self.assertEqual(len(matches), 1)
        self.assertEqual(matches.iloc[0]["source_id"], "thesportsdb:100")
        self.assertEqual(matches.iloc[0]["competition_key"], "usa_mls")
        self.assertEqual(matches.iloc[0]["home_goals"], 2)
        self.assertEqual(matches.iloc[0]["away_goals"], 1)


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
