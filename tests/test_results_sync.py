import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

from src.results_sync import import_results_from_file, sync_finished_matches_from_apis


class TestResultsSync(unittest.TestCase):
    @patch("src.results_sync._persist_scores_and_settle")
    @patch("src.results_sync.fetch_thesportsdb_history")
    @patch("src.results_sync.fetch_openfootball_history")
    @patch("src.results_sync.get_pending_results_df")
    def test_sync_finished_matches_from_apis_updates_and_settles(
        self,
        mock_pending_df: MagicMock,
        mock_fetch_of: MagicMock,
        mock_fetch_tsdb: MagicMock,
        mock_persist: MagicMock,
    ) -> None:
        sid_of = "openfootball:france_ligue_1:2026-27:2026-12-12:aj auxerre:toulouse fc"
        sid_tsdb = "thesportsdb:2489585"

        mock_pending_df.return_value = pd.DataFrame(
            [
                {"source_id": sid_of},
                {"source_id": sid_tsdb},
            ]
        )
        mock_fetch_of.return_value = (
            pd.DataFrame(
                [{"source_id": sid_of, "home_goals": 2, "away_goals": 1}]
            ),
            [],
        )
        mock_fetch_tsdb.return_value = pd.DataFrame(
            [{"source_id": sid_tsdb, "home_goals": 1, "away_goals": 1}]
        )
        mock_persist.return_value = 2
        mock_engine = MagicMock()

        stats = sync_finished_matches_from_apis(mock_engine)

        self.assertEqual(stats["pending"], 2)
        self.assertEqual(stats["updated"], 2)
        mock_persist.assert_called_once()
        saved_rows = mock_persist.call_args.args[1]
        self.assertEqual(len(saved_rows), 2)

    @patch("src.results_sync._persist_scores_and_settle")
    def test_import_results_from_csv_with_semicolon(self, mock_persist: MagicMock) -> None:
        csv_content = (
            "source_id;home_team;away_team;actual_home_goals;actual_away_goals\n"
            "openfootball:france_ligue_1:2026-27:2026-12-12:aj auxerre:toulouse fc;Auxerre;Toulouse;2;0\n"
            "thesportsdb:2489585;Auxerre;Toulouse;;\n"
        ).encode("utf-8")

        mock_persist.return_value = 1
        mock_engine = MagicMock()

        result = import_results_from_file(mock_engine, csv_content, "resultados.csv")

        self.assertEqual(result["rows_read"], 2)
        self.assertEqual(result["valid_scores"], 1)
        self.assertEqual(result["updated_in_db"], 1)
        mock_persist.assert_called_once()

    def test_import_results_missing_columns_raises_value_error(self) -> None:
        bad_csv = b"id,local,visitante\n1,A,B\n"
        mock_engine = MagicMock()

        with self.assertRaises(ValueError):
            import_results_from_file(mock_engine, bad_csv, "malo.csv")


if __name__ == "__main__":
    unittest.main()
