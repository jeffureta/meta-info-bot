import json
import unittest
from unittest import mock

from metactl.web_lookup import FreeWebLookup


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class TestFreeWebLookup(unittest.TestCase):
    def test_parses_wikipedia_and_duckduckgo_and_truncates(self) -> None:
        wiki_payload = {
            "pages": [
                {
                    "title": "Tagaytay",
                    "key": "Tagaytay",
                    "excerpt": "<b>Tagaytay</b> is a city in Cavite, Philippines. " + ("x" * 400),
                }
            ]
        }
        ddg_payload = {
            "Heading": "Tagaytay",
            "AbstractText": "Tagaytay overlooks Taal Volcano and Taal Lake.",
            "AbstractURL": "https://duckduckgo.com/Tagaytay",
            "RelatedTopics": [],
        }

        def fake_urlopen(req, timeout=10):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if "wikipedia.org" in url:
                return _FakeResponse(wiki_payload)
            return _FakeResponse(ddg_payload)

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            results, warnings = FreeWebLookup.search("Tagaytay", max_results=3)

        self.assertEqual(warnings, [])
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["source"], "wikipedia")
        self.assertNotIn("<b>", results[0]["snippet"])
        self.assertLessEqual(len(results[0]["snippet"]), 260)
        self.assertEqual(results[1]["source"], "duckduckgo")

    def test_graceful_degradation_on_network_error(self) -> None:
        with mock.patch("urllib.request.urlopen", side_effect=OSError("offline")):
            results, warnings = FreeWebLookup.search("Tagaytay", max_results=3)
        self.assertEqual(results, [])
        self.assertTrue(len(warnings) >= 1)


if __name__ == "__main__":
    unittest.main()
