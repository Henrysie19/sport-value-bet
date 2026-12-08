import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.load import save_odds_snapshot


class SaveOddsSnapshotTests(unittest.TestCase):
    def test_saves_timestamped_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            data = pd.DataFrame([{"event_id": "event-1", "decimal_odds": 2.0}])
            timestamp = datetime(2026, 10, 25, 12, 0, tzinfo=timezone.utc)

            path = save_odds_snapshot(data, Path(directory), timestamp)

            self.assertTrue(path.is_file())
            self.assertEqual(path.name, "odds_20261025T120000_000000Z.csv")
            self.assertEqual(pd.read_csv(path).iloc[0]["event_id"], "event-1")

    def test_rejects_empty_snapshot_and_naive_timestamp(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                save_odds_snapshot(pd.DataFrame(), Path(directory))
            with self.assertRaises(ValueError):
                save_odds_snapshot(
                    pd.DataFrame([{"event_id": "event-1"}]),
                    Path(directory),
                    datetime(2026, 10, 25),
                )

    def test_does_not_overwrite_existing_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            data = pd.DataFrame([{"event_id": "event-1", "decimal_odds": 2.0}])
            timestamp = datetime(2026, 10, 25, 12, 0, tzinfo=timezone.utc)
            first_path = save_odds_snapshot(data, Path(directory), timestamp)

            with self.assertRaises(FileExistsError):
                save_odds_snapshot(data, Path(directory), timestamp)

            self.assertTrue(first_path.is_file())


if __name__ == "__main__":
    unittest.main()
