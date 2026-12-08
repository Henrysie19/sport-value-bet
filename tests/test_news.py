import unittest
from unittest.mock import patch

import requests

from src.news import GNewsError, fetch_match_news


class GNewsResponse:
    ok = True
    status_code = 200

    def json(self):
        return {
            "articles": [
                {
                    "title": "Noticia del partido",
                    "description": "D" * 300,
                    "url": "https://news.example/article",
                    "publishedAt": "2026-12-06T10:00:00Z",
                    "source": {"name": "Medio deportivo"},
                },
                {
                    "title": "Noticia del partido",
                    "description": "Duplicado",
                    "url": "https://news.example/article",
                    "publishedAt": "2026-12-06T10:00:00Z",
                    "source": {"name": "Medio deportivo"},
                },
            ]
        }


class GNewsClientTests(unittest.TestCase):
    @patch("src.news._api_key", return_value="test-secret")
    @patch("src.news.requests.get", return_value=GNewsResponse())
    def test_searches_both_teams_and_limits_saved_metadata(self, get, _api_key):
        articles, query = fetch_match_news("Local FC", "Visitante FC")

        self.assertEqual(query, '"Local FC" OR "Visitante FC"')
        self.assertEqual(len(articles), 1)
        self.assertEqual(articles[0]["publisher"], "Medio deportivo")
        self.assertEqual(len(articles[0]["description"]), 250)
        self.assertEqual(articles[0]["published_at"].utcoffset().total_seconds(), 0)
        self.assertEqual(get.call_args.args[0], "https://gnews.io/api/v4/search")
        self.assertEqual(get.call_args.kwargs["params"]["lang"], "es")
        self.assertEqual(get.call_args.kwargs["params"]["max"], "10")
        self.assertEqual(get.call_args.kwargs["params"]["apikey"], "test-secret")
        _api_key.assert_called_once()

    @patch("src.news._api_key", return_value="test-secret")
    @patch("src.news.requests.get")
    def test_rejects_long_queries_before_network_call(self, get, _api_key):
        with self.assertRaisesRegex(ValueError, "200 caracteres"):
            fetch_match_news("A" * 110, "B" * 100)

        get.assert_not_called()
        _api_key.assert_not_called()

    @patch("src.news._api_key", return_value="test-secret")
    @patch("src.news.requests.get", side_effect=requests.Timeout())
    def test_reports_timeout_without_exposing_credentials(self, get, _api_key):
        with self.assertRaisesRegex(GNewsError, "Tiempo de espera agotado") as context:
            fetch_match_news("Local FC", "Visitante FC")

        self.assertNotIn("test-secret", str(context.exception))
        get.assert_called_once()
        _api_key.assert_called_once()


if __name__ == "__main__":
    unittest.main()
