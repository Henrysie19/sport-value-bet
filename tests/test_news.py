import unittest
from unittest.mock import MagicMock, patch

import requests

from src.news import (
    DEFAULT_NEWS_RISK,
    GNewsError,
    analizar_riesgo_noticias,
    fetch_match_news,
)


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


class GeminiNewsRiskTests(unittest.TestCase):
    def test_returns_default_on_empty_text(self):
        self.assertEqual(analizar_riesgo_noticias("   "), DEFAULT_NEWS_RISK)

    @patch("src.news.os.getenv", return_value="")
    def test_returns_default_when_api_key_missing(self, _getenv):
        self.assertEqual(
            analizar_riesgo_noticias("Delantero titular lesionado antes del clásico"),
            DEFAULT_NEWS_RISK,
        )

    @patch("src.news.genai.Client")
    @patch("src.news.os.getenv", return_value="fake-gemini-key")
    def test_parses_valid_json_and_caps_summary_to_20_words(self, _getenv, mock_client_cls):
        mock_response = MagicMock()
        mock_response.text = (
            '{"alerta": "alta", "resumen": "'
            + " ".join(f"palabra{i}" for i in range(25))
            + '"}'
        )
        mock_client_cls.return_value.models.generate_content.return_value = mock_response

        result = analizar_riesgo_noticias("Tres titulares lesionados en el equipo local.")
        self.assertEqual(result["alerta"], "ALTA")
        self.assertEqual(len(result["resumen"].split()), 20)

    @patch("src.news.genai.Client")
    @patch("src.news.os.getenv", return_value="fake-gemini-key")
    def test_returns_default_on_api_exception(self, _getenv, mock_client_cls):
        mock_client_cls.return_value.models.generate_content.side_effect = RuntimeError("429 Quota")
        self.assertEqual(
            analizar_riesgo_noticias("Noticia cualquiera"),
            DEFAULT_NEWS_RISK,
        )


if __name__ == "__main__":
    unittest.main()
