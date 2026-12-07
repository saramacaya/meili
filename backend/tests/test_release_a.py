"""Release A of the Meili score plan: diagnostics must never change scores.

Run:  cd backend && python -m pytest -q tests
"""
import copy
import json
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import main
import score_calibration
import score_diagnostics
import tile_cache
from local_time import to_local
from sun_position import sun_altitude

CET = timezone(timedelta(hours=1))
BEIJING = timezone(timedelta(hours=8))

# Plaza de las Aulas (Castelló) -> Grao, three candidate routes (lon, lat).
A, B = (-0.0386, 39.9865), (0.0165, 39.9745)


def _line(a, b, bend=0.0, n=60):
    return [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n + bend * (i * (n - i)) / n ** 2)
            for i in range(n + 1)]


def _request(departure):
    return main.RouteComparisonRequest(
        routes=[
            {"route_id": "fastest", "geometry": _line(A, B), "estimated_time_minutes": 70, "distance_meters": 5200},
            {"route_id": "north", "geometry": _line(A, B, 0.02), "estimated_time_minutes": 98, "distance_meters": 7300},
            {"route_id": "south", "geometry": _line(A, B, -0.01), "estimated_time_minutes": 72, "distance_meters": 5300},
        ],
        departure_datetime=departure,
    )


def _place(lon, lat, i):
    return {"type": "node", "id": 1000 + i, "lat": lat, "lon": lon,
            "tags": {"amenity": "cafe", "name": f"cafe {i}", "opening_hours": "Mo-Su 08:00-22:00"}}


@pytest.fixture
def offline(monkeypatch):
    """compare_routes with map data, storage and outside services stubbed."""
    writes = []
    places = [_place(*_line(A, B)[i], i) for i in range(0, 61, 6)]
    area = {"osm_error": None, "valencia_error": None, "valencia_covered": False, "complete": True,
            "still_downloading": False, "debug": {}, "osm_tiles": set()}
    monkeypatch.setattr(tile_cache, "load_stored_area", lambda *a, **k: {"coverage": 1.0, "valencia_coverage": 1.0})
    monkeypatch.setattr(tile_cache, "load_area", lambda *a, **k: dict(area))
    monkeypatch.setattr(tile_cache, "route_slice", lambda *a, **k: {
        "official_lamps": [], "lit_ways": [], "street_lamps": [], "places": copy.deepcopy(places)})
    monkeypatch.setattr(tile_cache, "corridor_filter", lambda *a, **k: [])
    monkeypatch.setattr(tile_cache.STORE, "storage_get_strict", lambda path: (False, None))
    monkeypatch.setattr(tile_cache.STORE, "storage_put", lambda path, data: writes.append(path))

    def no_nasa(**kwargs):
        raise HTTPException(status_code=503, detail="test: no NASA data")
    monkeypatch.setattr(main, "analyse_nasa_route_samples", no_nasa)
    monkeypatch.setattr(main, "_area_baseline", lambda *a, **k: None)
    monkeypatch.setattr(main, "_coverage_status", lambda *a, **k: {"status": "covered"})
    monkeypatch.setattr(main.local_context_gatherer, "load_records_near", lambda *a, **k: [])
    monkeypatch.setattr(main.local_context_gatherer, "ensure_context",
                        lambda *a, **k: {"status": "none_found", "areas_checked": []})
    monkeypatch.setattr(score_calibration, "load_samples", lambda cell: [])
    monkeypatch.setattr(score_calibration, "record", lambda *a, **k: None)
    for cache in (main.ROUTE_RESULT_CACHE, main.HEAVY_ROUTE_CACHE, main.COMPARISON_CACHE):
        cache.clear()
    score_diagnostics.RECENT.clear()
    score_diagnostics._trip_routes.clear()
    return writes


def _scores(response):
    return {r["route_id"]: (r.get("status"), r.get("route_value_score"),
                            [s.get("street_value_score") for s in r.get("sections") or []],
                            sorted(r.get("labels") or []))
            for r in response["routes"]}


def _clear_caches():
    for cache in (main.ROUTE_RESULT_CACHE, main.HEAVY_ROUTE_CACHE, main.COMPARISON_CACHE):
        cache.clear()


def test_diagnostics_never_change_scores(offline, monkeypatch):
    departure = datetime(2026, 11, 19, 22, 0, tzinfo=CET)
    with_diagnostics = main.compare_routes(_request(departure))
    assert with_diagnostics["result"] == "complete"
    assert all("score_debug" in r for r in with_diagnostics["routes"])

    _clear_caches()

    def broken(**kwargs):
        raise RuntimeError("diagnostics bug")
    monkeypatch.setattr(score_diagnostics, "route_debug", broken)
    monkeypatch.setattr(score_diagnostics, "after_request", broken)
    without = main.compare_routes(_request(departure))
    assert without["result"] == "complete"
    assert all("score_debug" not in r for r in without["routes"])
    assert _scores(with_diagnostics) == _scores(without)


def test_fields_the_app_reads_are_present(offline):
    response = main.compare_routes(_request(datetime(2026, 11, 19, 10, 0, tzinfo=CET)))
    assert "labels" in response and "display_route_ids" in response and "coverage" in response
    for route in response["routes"]:
        for key in ("route_id", "route_value_score", "sections", "data_confidence", "labels",
                    "component_summaries", "component_details", "weakest_section_index", "neighbourhood"):
            assert key in route, key
        assert route["data_confidence"]["level"] in ("high", "medium", "low", "very_low")
        assert "social_context" in route["component_details"]
        for section in route["sections"]:
            assert {"street_value_score", "map_colour", "section_index"} <= set(section)


def test_score_debug_contents(offline):
    response = main.compare_routes(_request(datetime(2026, 11, 19, 22, 0, tzinfo=CET)))
    debug = response["routes"][0]["score_debug"]
    for key in ("raw", "raw_before_reports", "centre", "centre_source", "period", "daylight",
                "local_hour", "confidence_factor", "has_local_reports", "scoring_version",
                "rough_guide_would_fire", "lighting_evidence", "places"):
        assert key in debug, key
    assert debug["period"] == "night" and debug["local_hour"] == 22
    assert debug["centre_source"] == "default" and debug["shown"] == response["routes"][0]["route_value_score"]
    assert debug["places"]["places"] > 0


def test_phone_time_zone_does_not_change_scores(offline):
    spain = main.compare_routes(_request(datetime(2026, 11, 19, 9, 43, tzinfo=CET)))
    _clear_caches()
    score_diagnostics._trip_routes.clear()
    beijing = main.compare_routes(_request(datetime(2026, 11, 19, 16, 43, tzinfo=BEIJING)))
    assert _scores(spain) == _scores(beijing)
    assert beijing["routes"][0]["score_debug"]["local_hour"] == 9


def test_one_history_record_per_trip(monkeypatch):
    calls = []
    monkeypatch.setattr(score_diagnostics, "_write_record", lambda cell, record: calls.append(len(record["routes"])))
    score_diagnostics._trip_routes.clear()
    geometry = [_line(A, B)]
    departure = datetime(2026, 11, 19, 22, 0, tzinfo=CET)
    item = {"debug": {"period": "night", "local_hour": 22}, "snapshot": {"raw_v1": 50}}
    kwargs = dict(cell="c", route_geometries=geometry, departure=departure, neighbourhood=None)
    score_diagnostics.after_request(route_debugs=[item], **kwargs)          # short first request
    score_diagnostics.after_request(route_debugs=[item] * 3, **kwargs)      # full request: replaces it
    score_diagnostics.after_request(route_debugs=[item] * 3, **kwargs)      # repeat: skipped
    score_diagnostics.after_request(route_debugs=[item],
                                    **dict(kwargs, departure=departure + timedelta(minutes=5)))  # same slot
    import time as _time
    _time.sleep(0.2)
    assert calls == [1, 3]


def test_history_never_overwritten_when_read_fails(monkeypatch):
    writes = []

    def failing_read(path):
        raise ConnectionError("storage down")
    monkeypatch.setattr(tile_cache.STORE, "storage_get_strict", failing_read)
    monkeypatch.setattr(tile_cache.STORE, "storage_put", lambda path, data: writes.append(path))
    score_diagnostics._write_record("c", {"trip": "t", "routes": []})

    class Inline:
        def __init__(self, target, **kwargs):
            self.target = target

        def start(self):
            self.target()
    monkeypatch.setattr(score_calibration.threading, "Thread", Inline)
    score_calibration._recorded.clear()
    score_calibration.record("c", [("route-key", 55.0)])
    assert writes == []


def test_diagnose_page_needs_key_and_hides_private_data(offline, monkeypatch):
    main.compare_routes(_request(datetime(2026, 11, 19, 22, 0, tzinfo=CET)))
    client = TestClient(main.app)
    monkeypatch.delenv("DIAGNOSE_TOKEN", raising=False)
    assert client.get("/diagnose?scores=1&key=x").status_code == 503
    monkeypatch.setenv("DIAGNOSE_TOKEN", "secret-test-token")
    assert client.get("/diagnose?scores=1&key=wrong").status_code == 403
    page = client.get("/diagnose?scores=1&key=secret-test-token")
    assert page.status_code == 200
    body = page.json()
    assert body["recent_scorings"] and body["recent_scorings"][0]["period"] == "night"
    text = json.dumps(body)
    for private in ("latitude", "longitude", "trip", "route_key", "avoid", "+01:00", "secret-test-token"):
        assert private not in text, private


def test_health_reports_commit_and_version(monkeypatch):
    monkeypatch.setenv("RENDER_GIT_COMMIT", "432e5db0123456789")
    body = TestClient(main.app).get("/health").json()
    assert body["commit"] == "432e5db" and body["scoring_version"] == 1


def test_sun_and_local_time():
    # Castelló, 19 Nov 2026: sun up at 15:00, set by 18:00 (sunset ~17:37 CET).
    assert sun_altitude(39.98, -0.03, datetime(2026, 11, 19, 15, 0, tzinfo=CET)) > 15
    assert sun_altitude(39.98, -0.03, datetime(2026, 11, 19, 18, 0, tzinfo=CET)) < -2
    phone = datetime(2026, 11, 19, 16, 43, tzinfo=BEIJING)
    assert to_local(phone, -0.04, 39.98).strftime("%H:%M") == "09:43"
    assert to_local(phone, -9.14, 38.72).strftime("%H:%M") == "08:43"   # Lisbon


# ---- What Meili may say about a place (finding_text) -----------------------

from finding_text import has_group_reference, public_summary  # noqa: E402
import social_context_analysis  # noqa: E402


@pytest.mark.parametrize("text", [
    "Residents blame migrants for thefts near the square.",
    "Locals say homeless people gather at the station at night.",
    "A forum user mentions groups of foreigners drinking in the park.",
])
def test_group_references_are_never_shown(text):
    assert has_group_reference(text)
    assert public_summary(text, "negative", "resident_complaint", "late_night") == \
        "Residents describe safety concerns here at night."


@pytest.mark.parametrize("text, expected", [
    ("News reports state that an 82-year-old woman died after being run over.",
     "A local news report describes a safety incident here at night."),
    ("A man was stabbed and taken to hospital.", "A local news report describes a safety incident here at night."),
])
def test_people_and_graphic_details_get_a_neutral_sentence(text, expected):
    assert public_summary(text, "negative", "confirmed_incident", "late_night") == expected


@pytest.mark.parametrize("text", [
    "Residents on a forum say the side streets feel unsafe and are poorly lit at night.",
    "A local news report describes a street robbery near the Grao.",
    "Visitors describe the promenade as lively in the evening.",
])
def test_ordinary_findings_are_shown_as_written(text):
    assert not has_group_reference(text)
    assert public_summary(text, "negative", "resident_complaint") == text


def test_findings_about_groups_or_victims_count_but_their_text_is_never_shown(monkeypatch):
    monkeypatch.setattr(social_context_analysis, "load_all_opinions", lambda: {})
    geometry = _line(A, B)
    def record(rid, text):
        return {"record_id": rid, "rating_eligible": True, "area": "El Grau", "neighbourhood": "El Grau",
                "overall_sentiment": "negative", "evidence_tier": "confirmed_incident",
                "time_context": "unspecified", "opinion_summary": text, "post_date": "2026-06-01",
                "confidence": 2, "origin": "auto", "verification_weight": 0.6,
                "locations": [{"type": "circle", "latitude": B[1], "longitude": B[0] - 0.01,
                               "radius_meters": 800, "precision": "neighbourhood"}]}
    result = social_context_analysis.analyse_social_context(
        route_geometry=geometry, departure_datetime=datetime(2026, 11, 19, 22, 0, tzinfo=CET),
        route_duration_seconds=4200,
        extra_records=[record("g", "Residents blame migrants for robberies."),
                       record("v", "A woman was stabbed and died in hospital.")])
    ids = [m["record_id"] for m in result["matched_records"]]
    assert "g" in ids and "v" in ids
    assert result["score_adjustment_points"] < 0
    shown = json.dumps(result).lower()
    for word in ("migrant", "woman", "stabbed", "died", "hospital"):
        assert word not in shown, word
