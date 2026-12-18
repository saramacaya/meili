"""Release B of the Meili score plan: score version 2 (env MEILI_SCORING_VERSION=2).

Golden tests from plan section 7, adapted to Sara's 20 Nov decision that
nights score lower (50 = a typical walk here in daylight).

Run:  cd backend && python -m pytest -q tests
"""
from datetime import datetime, timedelta, timezone

import pytest

import main
import score_diagnostics
import scoring_v2 as v2
from test_release_a import _request, _scores, offline  # noqa: F401  (fixture)

CET = timezone(timedelta(hours=1))
DAY = datetime(2026, 11, 20, 12, 0, tzinfo=CET)
NIGHT = datetime(2026, 11, 20, 23, 0, tzinfo=CET)
LINE = [(-0.38 + i * 0.001, 39.47) for i in range(30)]   # Valencia, ~2.5 km


def _sample(kind):
    """One lighting sample. kind: lit_official, lit_osm, unlit_osm, lamp, nasa_dark, none."""
    s = {"official_valencia_lamps": {"source_score": None}, "osm_lit": {"source_score": None,
         "lighting_evidence": "unknown"}, "osm_individual_lamps": {"source_score": None},
         "nasa_background": {"available": False}, "combined_lighting_evidence": {"score": None}}
    if kind == "lit_official":
        s["official_valencia_lamps"]["source_score"] = 100.0
        s["combined_lighting_evidence"]["score"] = 90.0
    elif kind == "lit_osm":
        s["osm_lit"].update(source_score=100.0, lighting_evidence="lit")
        s["combined_lighting_evidence"]["score"] = 67.5
    elif kind == "unlit_osm":
        s["osm_lit"].update(source_score=0.0, lighting_evidence="unlit")
        s["combined_lighting_evidence"]["score"] = 32.5
    elif kind == "lamp":
        s["osm_individual_lamps"]["source_score"] = 100.0
        s["combined_lighting_evidence"]["score"] = 55.0
    elif kind == "nasa_dark":
        s["nasa_background"]["available"] = True
        s["combined_lighting_evidence"]["score"] = 45.0
    return s


def _lighting(kinds, n=40):
    kinds = kinds if isinstance(kinds, list) else [kinds]
    return {"sample_results": [_sample(kinds[i % len(kinds)]) for i in range(n)]}


def _activity(score, places=10, known=10, unavailable=False):
    return {"activity_segments": [{"activity_score": score} for _ in range(10)],
            "route_activity_score": score, "total_relevant_places": places,
            "places_with_opening_hours_count": known, "data_unavailable": unavailable,
            "confirmed_open_count": 3}


def _score(lighting, activity, tier, when=DAY, local=None, expected_activity=None, centre=None):
    c = {"centre": v2.default_centre(tier) if centre is None else centre, "tier": tier,
         "expected_activity": expected_activity, "source": "default"}
    return v2.score_route(
        lighting_analysis=lighting, active_places_analysis=activity,
        social_context_analysis={"section_local": local} if local else {},
        departure=when, duration_seconds=1800, route_geometry=LINE, centre=c)


TYPICAL = {"official": "lit_official", "osm": "lit_osm"}


# ---------------------------------------------------------------- 50 = typical

@pytest.mark.parametrize("tier", ["official", "osm", "none"])
@pytest.mark.parametrize("when", [DAY, NIGHT])
def test_typical_walk_is_50(tier, when):
    lighting = _lighting(TYPICAL[tier]) if tier in TYPICAL else _lighting("none")
    result = _score(lighting, _activity(v2.EXPECTED_ACTIVITY_DAY), tier, when)
    assert abs(result["route_shown"] - 50) <= 5


def test_no_data_is_typical_and_rough_guide():
    result = _score(_lighting("none"), _activity(0, places=0, known=0, unavailable=True), "osm")
    assert abs(result["route_shown"] - 50) <= 5
    assert result["rough_guide"] is True


def test_nights_score_lower_for_a_quiet_walk():
    quiet = _activity(5)
    day = _score(_lighting("lit_osm"), quiet, "osm", DAY)["route_shown"]
    night = _score(_lighting("lit_osm"), quiet, "osm", NIGHT)["route_shown"]
    assert night < day


# ---------------------------------------------------------------- differences

def test_night_lit_busy_beats_dark_empty_by_10():
    lit_busy = _score(_lighting("lit_osm"), _activity(70), "osm", NIGHT)["route_shown"]
    dark_empty = _score(_lighting("unlit_osm"), _activity(0), "osm", NIGHT)["route_shown"]
    assert lit_busy - dark_empty >= 10


def test_ordinary_daytime_routes_within_10():
    a = _score(_lighting(["lit_osm", "none"]), _activity(20), "osm", DAY)["route_shown"]
    b = _score(_lighting(["lit_osm", "unlit_osm", "none"]), _activity(32), "osm", DAY)["route_shown"]
    assert abs(a - b) <= 10


def test_nothing_below_30_without_reports():
    for when in (DAY, NIGHT):
        result = _score(_lighting("unlit_osm"), _activity(0), "official", when)
        assert result["route_shown"] >= 30
        assert all(s["shown"] >= 30 for s in result["sections"])


def test_dark_rural_road_at_night_never_green():
    for lighting in (_lighting("none"), _lighting("nasa_dark"), _lighting("unlit_osm")):
        result = _score(lighting, _activity(100), "none", NIGHT, centre=20.0)
        assert result["route_shown"] < v2.GREEN_FROM
        assert all(s["shown"] < v2.GREEN_FROM for s in result["sections"])


def test_lit_route_at_night_can_be_green():
    result = _score(_lighting("lit_official"), _activity(80), "osm", NIGHT)
    assert result["route_shown"] >= v2.GREEN_FROM


def test_route_of_identical_sections_equals_section_score():
    result = _score(_lighting("lit_osm"), _activity(10), "osm", NIGHT)
    assert all(s["shown"] == result["route_shown"] for s in result["sections"])


@pytest.mark.parametrize("when", [DAY, NIGHT])
def test_monotonic(when):
    previous = -1.0
    for activity in (0, 10, 25, 50, 80):
        shown = _score(_lighting("lit_osm"), _activity(activity), "osm", when)["route_shown"]
        assert shown >= previous
        previous = shown
    darker = _score(_lighting(["unlit_osm", "lit_osm"]), _activity(25), "osm", when)["route_shown"]
    lighter = _score(_lighting(["lamp", "lit_osm"]), _activity(25), "osm", when)["route_shown"]
    assert lighter >= darker


def test_same_request_twice_same_score():
    a = _score(_lighting(["lit_osm", "none"]), _activity(18), "osm", NIGHT)
    b = _score(_lighting(["lit_osm", "none"]), _activity(18), "osm", NIGHT)
    assert a["route_shown"] == b["route_shown"]


def test_timezone_of_phone_does_not_matter():
    utc = NIGHT.astimezone(timezone.utc)
    beijing = NIGHT.astimezone(timezone(timedelta(hours=8)))
    a = _score(_lighting("lit_osm"), _activity(20), "osm", utc)["route_shown"]
    b = _score(_lighting("lit_osm"), _activity(20), "osm", beijing)["route_shown"]
    assert a == b


# ---------------------------------------------------------------- reports

def test_daytime_reports_alone_never_below_45():
    concern = [{"weight": 0.35, "target": 0.0}] * 10
    result = _score(_lighting("lit_osm"), _activity(25), "osm", DAY, local=concern)
    assert result["has_score_changing_reports"]
    assert result["route_shown"] >= 45


def test_night_reports_can_go_lower_than_30():
    concern = [{"weight": 0.35, "target": 0.0}] * 10
    result = _score(_lighting("unlit_osm"), _activity(0), "osm", NIGHT, local=concern)
    assert result["route_shown"] < 30
    assert result["route_shown"] >= 15


def test_text_only_reports_do_not_widen_range():
    faint = [{"weight": 0.001, "target": 0.0}] * 10
    result = _score(_lighting("unlit_osm"), _activity(0), "official", NIGHT, local=faint)
    assert not result["has_score_changing_reports"]
    assert result["route_shown"] >= 30


# ---------------------------------------------------------------- labels

def _route(rid, score, minutes, **extra):
    return {"route_id": rid, "route_value_score": score, "estimated_time_minutes": minutes,
            "score_before_confidence": score, "period": "day", **extra}


def test_one_point_lead_means_similar_and_fastest_default():
    labels = v2.assign_route_labels([_route("a", 56, 30), _route("b", 55, 20)])
    assert labels["routes_similar"] is True
    assert labels["default_route_id"] == "b"
    assert labels["safest_route_id"] is None
    assert "safest" not in labels["labels_by_route_id"]["a"]


def test_clear_lead_is_best_rated():
    labels = v2.assign_route_labels([_route("a", 62, 30), _route("b", 55, 20)])
    assert labels["safest_route_id"] == "a" == labels["default_route_id"]
    assert labels["routes_similar"] is False
    assert labels["labels_by_route_id"]["a"] == ["safest"]


def test_rough_guide_route_never_best_rated():
    labels = v2.assign_route_labels([_route("a", 70, 30, rough_guide=True), _route("b", 50, 25)])
    assert labels["safest_route_id"] != "a"


def test_night_similar_average_but_weak_stretch_is_not_similar():
    labels = v2.assign_route_labels([
        _route("dark", 51, 20, period="night", weakest_section_score=32),
        _route("lit", 50, 24, period="night", weakest_section_score=48),
    ])
    assert labels["routes_similar"] is False
    assert labels["default_route_id"] == "lit"
    assert labels["default_reason"] == "no_weak_stretch_at_night"


def test_single_route():
    labels = v2.assign_route_labels([_route("only", 60, 20)])
    assert labels["default_route_id"] == "only"
    assert labels["safest_route_id"] is None
    assert labels["default_reason"] == "only_route"


def test_history_centre_uses_daytime_records_of_the_same_tier():
    records = ([{"period": "day", "routes": [{"raw_v2_history": 60.0, "tier_v2": "osm"}]}] * 12
               + [{"period": "night", "routes": [{"raw_v2_history": 30.0, "tier_v2": "osm"}]}] * 20
               + [{"period": "day", "routes": [{"raw_v2_history": 80.0, "tier_v2": "official"}]}] * 20)
    centre = v2.history_centre_from_records(records, "osm")
    assert centre == {"centre": 60.0, "trips": 12}
    picked = v2.centre_for_request(tier="osm", neighbourhood=None, history_centre=centre)
    assert picked["source"] == "city_history" and picked["centre"] == 60.0


# ---------------------------------------------------------------- whole endpoint

def test_version_1_adds_only_night_facts(offline):  # noqa: F811
    response = main.compare_routes(_request(NIGHT))
    route = response["routes"][0]
    assert "night_facts" in route and route["night_facts"]["period"] == "night"
    assert "rough_guide" not in route
    assert "routes_similar" not in response["labels"]


def test_version_2_end_to_end(offline, monkeypatch):  # noqa: F811
    monkeypatch.setattr(score_diagnostics, "SCORING_VERSION", 2)
    monkeypatch.setattr(main, "_area_baseline_v2", lambda *a, **k: None)
    for when in (DAY, NIGHT):
        for cache in (main.ROUTE_RESULT_CACHE, main.HEAVY_ROUTE_CACHE, main.COMPARISON_CACHE):
            cache.clear()
        response = main.compare_routes(_request(when))
        assert response["result"] == "complete"
        labels = response["labels"]
        assert "routes_similar" in labels and labels["default_route_id"]
        for route in response["routes"]:
            assert 15 <= route["route_value_score"] <= 85
            assert isinstance(route["rough_guide"], bool)
            assert route["score_scale"]["scoring_version"] == 2
            assert route["score_debug"]["v2"]["centre_source"] == "default"
            assert all(15 <= s["street_value_score"] <= 85 for s in route["sections"])
            assert route["data_confidence"]["level"] in ("high", "medium", "low", "very_low")
        assert set(response["display_route_ids"]) <= {r["route_id"] for r in response["routes"]}


def test_neighbourhood_baseline_v2_uses_all_probes(offline, monkeypatch):  # noqa: F811
    from test_release_a import A, B, _line
    original = main.filter_shared_places_for_route
    monkeypatch.setattr(main, "filter_shared_places_for_route",
                        lambda **k: original(**{**k, "route_coordinates": _line(A, B)}))
    baseline = main._area_baseline_v2(_request(NIGHT), 100, "osm")
    assert baseline["probe_count"] == 4
    assert baseline["tier"] == "osm" and baseline["area_center_v2"] is not None
