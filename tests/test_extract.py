import unittest
from unittest.mock import patch

import requests

from src.extract import OddsApiError, _get_json, fetch_odds


class FakeResponse:
    ok = True
    status_code = 200
    headers = {
        "x-requests-remaining": "42",
        "x-requests-used": "3",
        "x-requests-last": "1",
    }

    def json(self):
        return [{"id": "event-1"}]


class ErrorResponse:
    ok = False
    status_code = 401
    headers = {}


class ExtractTests(unittest.TestCase):
    @patch("src.extract._api_key", return_value="test-secret")
    @patch("src.extract.requests.get", return_value=FakeResponse())
    def test_fetches_odds_and_reports_usage_without_exposing_key(self, get, api_key):
        events, usage = fetch_odds("basketball_nba", "us", "h2h")

        self.assertEqual(events, [{"id": "event-1"}])
        self.assertEqual(usage.requests_remaining, 42)
        self.assertEqual(get.call_args.args[0], "https://api.the-odds-api.com/v4/sports/basketball_nba/odds")
        self.assertEqual(get.call_args.kwargs["params"]["apiKey"], "test-secret")
        self.assertEqual(get.call_args.kwargs["params"]["oddsFormat"], "decimal")

    def test_rejects_invalid_parameters_before_network_call(self):
        with self.assertRaises(ValueError):
            fetch_odds("../sports", "us")
        with self.assertRaises(ValueError):
            fetch_odds("basketball_nba", "")
        with self.assertRaises(ValueError):
            fetch_odds("basketball_nba", "us", odds_format="fractional")

    @patch("src.extract._api_key", return_value="test-secret")
    @patch("src.extract.requests.get", return_value=ErrorResponse())
    def test_authentication_error_does_not_include_key(self, get, api_key):
        with self.assertRaises(OddsApiError) as context:
            _get_json("sports", {}, 10)

        self.assertIn("HTTP 401", str(context.exception))
        self.assertNotIn("test-secret", str(context.exception))

    @patch("src.extract._api_key", return_value="test-secret")
    @patch("src.extract.requests.get", side_effect=requests.Timeout())
    def test_reports_timeout_without_request_url(self, get, api_key):
        with self.assertRaisesRegex(OddsApiError, "Tiempo de espera agotado"):
            _get_json("sports", {}, 10)


if __name__ == "__main__":
    unittest.main()
