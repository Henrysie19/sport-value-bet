import unittest
from unittest.mock import patch

from src.venues import (
    VenueDataError,
    fetch_team_venue,
    parse_venue_coordinates,
)


class VenueCoordinateTests(unittest.TestCase):
    def test_parses_decimal_and_dms_coordinates(self):
        self.assertEqual(
            parse_venue_coordinates("4.6483, -74.2479"),
            (4.6483, -74.2479),
        )
        latitude, longitude = parse_venue_coordinates(
            "6°15′24.48″N 75°35′24.62″W"
        )
        self.assertAlmostEqual(latitude, 6.2568)
        self.assertAlmostEqual(longitude, -75.5901722, places=6)

    def test_rejects_out_of_range_or_unrecognized_coordinates(self):
        self.assertIsNone(parse_venue_coordinates("91, 0"))
        self.assertIsNone(parse_venue_coordinates("not coordinates"))

    def test_rejects_invalid_dms_minutes(self):
        with self.assertRaises(VenueDataError):
            parse_venue_coordinates("6°60′24″N 75°35′24″W")


class FetchTeamVenueTests(unittest.TestCase):
    @patch("src.venues._get_json")
    def test_fetches_exact_team_venue_and_elevation(self, get_json):
        get_json.side_effect = [
            {
                "teams": [
                    {
                        "strSport": "Soccer",
                        "strTeam": "Manchester City",
                        "strTeamAlternate": "Man City",
                        "idTeam": "133613",
                        "idVenue": "151",
                    }
                ]
            },
            {
                "venues": [
                    {
                        "idVenue": "151",
                        "strVenue": "Etihad Stadium",
                        "strLocation": "Manchester, England",
                        "strMap": "53.4831,-2.2004",
                    }
                ]
            },
            {
                "status": "OK",
                "results": [{"elevation": 38, "dataset": "srtm90m"}],
            },
        ]

        venue = fetch_team_venue("Manchester City")

        self.assertEqual(venue["stadium_name"], "Etihad Stadium")
        self.assertEqual(venue["altitude_m"], 38.0)
        self.assertEqual(venue["latitude"], 53.4831)
        self.assertEqual(venue["venue_id"], "151")
        self.assertIn("lookupvenue.php", venue["venue_source_url"])
        self.assertIn("opentopodata.org", venue["elevation_source_url"])
        self.assertEqual(get_json.call_count, 3)

    @patch("src.venues._get_json")
    def test_does_not_choose_between_ambiguous_team_matches(self, get_json):
        get_json.return_value = {
            "teams": [
                {
                    "strSport": "Soccer",
                    "strTeam": "United FC",
                    "idVenue": "1",
                },
                {
                    "strSport": "Soccer",
                    "strTeam": "United FC",
                    "idVenue": "2",
                },
            ]
        }

        self.assertIsNone(fetch_team_venue("United FC"))
        get_json.assert_called_once()

    @patch("src.venues._get_json")
    def test_reports_invalid_elevation_response(self, get_json):
        get_json.side_effect = [
            {
                "teams": [
                    {
                        "strSport": "Soccer",
                        "strTeam": "Manchester City",
                        "idVenue": "151",
                    }
                ]
            },
            {
                "venues": [
                    {
                        "idVenue": "151",
                        "strMap": "53.4831,-2.2004",
                    }
                ]
            },
            {
                "status": "OK",
                "results": [{"elevation": None, "dataset": "srtm90m"}],
            },
        ]

        with self.assertRaisesRegex(VenueDataError, "elevación no numérica"):
            fetch_team_venue("Manchester City")


if __name__ == "__main__":
    unittest.main()
