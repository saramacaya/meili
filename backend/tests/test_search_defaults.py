"""Place search looks around Valencia when the app sends no location.

Runs offline: Google calls are replaced by stubs that record what was sent.
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("GOOGLE_PLACES_API_KEY", "test-key")

import main  # noqa: E402
import search_defaults  # noqa: E402
from search_defaults import search_circle  # noqa: E402

VALENCIA = (search_defaults.DEFAULT_SEARCH_LATITUDE, search_defaults.DEFAULT_SEARCH_LONGITUDE)


def _center(circle):
    c = circle["circle"]["center"]
    return (c["latitude"], c["longitude"])


def _run(monkeypatch, **request_fields):
    """Call /places/autocomplete with stubbed Google; return (response, sent payloads)."""
    sent = []

    async def fake_autocomplete(payload):
        sent.append(("autocomplete", payload))
        near = "locationRestriction" in payload
        return {"suggestions": [{"placePrediction": {
            "placeId": "near" if near else "any",
            "text": {"text": "Café"},
            "structuredFormat": {"mainText": {"text": "Café"},
                                 "secondaryText": {"text": "València" if near else "Elsewhere"}},
            "types": ["cafe"],
        }}]}

    async def fake_text_search(payload):
        sent.append(("text", payload))
        return {"places": []}

    monkeypatch.setattr(main, "GOOGLE_PLACES_API_KEY", "test-key")
    monkeypatch.setattr(main, "_google_autocomplete_request", fake_autocomplete)
    monkeypatch.setattr(main, "_google_text_search_request", fake_text_search)
    req = main.PlaceAutocompleteRequest(input="cafe", **request_fields)
    return asyncio.run(main.autocomplete_places(req)), sent


def test_no_location_means_valencia():
    circle, from_user = search_circle(None, None)
    assert _center(circle) == VALENCIA
    assert from_user is False


def test_half_a_location_counts_as_none():
    circle, from_user = search_circle(40.0, None)
    assert _center(circle) == VALENCIA
    assert from_user is False


def test_user_location_wins():
    circle, from_user = search_circle(41.39, 2.17)
    assert _center(circle) == (41.39, 2.17)
    assert circle["circle"]["radius"] == search_defaults.USER_SEARCH_RADIUS_M
    assert from_user is True


def test_search_without_location_looks_in_valencia_first(monkeypatch):
    res, sent = _run(monkeypatch)
    calls = [p for kind, p in sent if kind == "autocomplete"]
    restricted = [p for p in calls if "locationRestriction" in p]
    biased = [p for p in calls if "locationBias" in p]
    assert len(restricted) == 1 and _center(restricted[0]["locationRestriction"]) == VALENCIA
    assert len(biased) == 1 and _center(biased[0]["locationBias"]) == VALENCIA
    # Nothing is measured from Valencia: no origin sent, no distances returned.
    assert all("origin" not in p for p in calls)
    assert res["distance_from"] is None
    assert all(s.get("distance_meters") is None for s in res["suggestions"])
    # The Valencia match comes first.
    assert res["suggestions"][0]["place_id"] == "near"


def test_search_with_location_unchanged(monkeypatch):
    res, sent = _run(monkeypatch, latitude=41.39, longitude=2.17)
    calls = [p for kind, p in sent if kind == "autocomplete"]
    assert all(_center(p.get("locationRestriction") or p["locationBias"]) == (41.39, 2.17) for p in calls)
    assert all(p["origin"] == {"latitude": 41.39, "longitude": 2.17} for p in calls)
    assert res["distance_from"] == "origin"


def test_forgiving_text_search_also_uses_valencia(monkeypatch):
    _, sent = _run(monkeypatch)
    text_calls = [p for kind, p in sent if kind == "text"]
    assert text_calls, "few matches should trigger the full-text search"
    assert _center(text_calls[0]["locationBias"]) == VALENCIA
