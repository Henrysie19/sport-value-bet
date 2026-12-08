import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.extract_history import (
    DEFAULT_SEASONS,
    FBREF_LEAGUE,
    fetch_fbref_history,
    normalize_fbref_schedule,
)


def make_schedule():
    index = pd.MultiIndex.from_tuples(
        [
            (FBREF_LEAGUE, 2024, "FC Bayern München", "2023-09-20 Bayern Munich-Inter"),
            (FBREF_LEAGUE, 2024, "Inter", "2023-09-20 Bayern Munich-Inter"),
            (FBREF_LEAGUE, 2024, "Bayern Munich", "2023-09-25 Bayern Munich-PSG"),
            (FBREF_LEAGUE, 2024, "PSG", "2023-09-25 Bayern Munich-PSG"),
            (FBREF_LEAGUE, 2024, "FC Bayern München", "2023-09-22 Dortmund-Bayern Munich"),
        ],
        names=["league", "season", "team", "game"],
    )
    return pd.DataFrame(
        {
            "date": ["2023-09-20"] * 2 + ["2023-09-25"] * 2 + ["2023-09-22"],
            "venue": ["Home", "Away", "Home", "Away", "Away"],
            "GF": [2, 1, np.nan, np.nan, 2],
            "GA": [1, 2, np.nan, np.nan, 1],
            "opponent": ["Inter", "FC Bayern München", "PSG", "Bayern Munich", "Dortmund"],
        },
        index=index,
    )


class NormalizeFBrefScheduleTests(unittest.TestCase):
    def test_returns_model_schema_and_compact_dtypes(self):
        history = normalize_fbref_schedule(make_schedule())

        self.assertEqual(
            tuple(history.columns),
            ("competition", "match_date", "home_team", "away_team", "home_goals", "away_goals"),
        )
        self.assertEqual(len(history), 2)
        ucl_match = history.loc[history["away_team"] == "Inter"].iloc[0]
        domestic_match = history.loc[history["home_team"] == "Dortmund"].iloc[0]
        self.assertEqual(ucl_match["home_team"], "Bayern Munich")
        self.assertEqual(ucl_match["home_goals"], 2)
        self.assertEqual(ucl_match["away_goals"], 1)
        self.assertEqual(domestic_match["away_team"], "Bayern Munich")
        self.assertEqual(domestic_match["home_goals"], 1)
        self.assertEqual(domestic_match["away_goals"], 2)
        self.assertEqual(str(history["competition"].dtype), "category")
        self.assertEqual(str(history["home_team"].dtype), "category")
        self.assertEqual(str(history["away_team"].dtype), "category")
        self.assertEqual(str(history["home_goals"].dtype), "int16")
        self.assertEqual(str(history["away_goals"].dtype), "int16")
        self.assertTrue(history["match_date"].dt.tz is not None)

    def test_rejects_inconsistent_duplicate_match_scores(self):
        schedule = make_schedule()
        schedule.loc[(FBREF_LEAGUE, 2024, "Inter", "2023-09-20 Bayern Munich-Inter"), "GF"] = 3

        with self.assertRaisesRegex(ValueError, "marcadores distintos"):
            normalize_fbref_schedule(schedule)


class FetchChampionsLeagueHistoryTests(unittest.TestCase):
    def test_reads_source_league_and_seasons_from_environment(self):
        constructor = mock.Mock()
        constructor.return_value.read_team_match_stats.return_value = make_schedule()
        constructor.available_leagues.return_value = [FBREF_LEAGUE]
        soccerdata = SimpleNamespace(FBref=constructor)

        environment = {
            "HISTORY_SPORT": "football",
            "HISTORY_SOURCE": "fbref",
            "HISTORY_LEAGUE": FBREF_LEAGUE,
            "HISTORY_SEASONS": "2324,2425,2526",
        }
        with (
            patch("src.extract_history.load_dotenv"),
            patch.dict(os.environ, environment),
            patch.dict(sys.modules, {"soccerdata": soccerdata}),
        ):
            history = fetch_fbref_history()

        constructor.assert_called_once_with(
            leagues=FBREF_LEAGUE,
            seasons=["2324", "2425", "2526"],
        )
        constructor.return_value.read_team_match_stats.assert_called_once_with(
            stat_type="schedule"
        )
        self.assertEqual(len(history), 2)

    def test_reports_fbref_empty_season_response_clearly(self):
        constructor = mock.Mock()
        constructor.available_leagues.return_value = [FBREF_LEAGUE]
        constructor.return_value.read_team_match_stats.side_effect = ValueError(
            "No objects to concatenate"
        )
        soccerdata = SimpleNamespace(FBref=constructor)

        with (
            patch("src.extract_history.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "HISTORY_SPORT": "football",
                    "HISTORY_SOURCE": "fbref",
                    "HISTORY_LEAGUE": FBREF_LEAGUE,
                    "HISTORY_SEASONS": ",".join(DEFAULT_SEASONS),
                },
            ),
            patch.dict(sys.modules, {"soccerdata": soccerdata}),
        ):
            with self.assertRaisesRegex(RuntimeError, "Comprueba el acceso a FBref"):
                fetch_fbref_history()


if __name__ == "__main__":
    unittest.main()
