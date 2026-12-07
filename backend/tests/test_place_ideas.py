"""Ideas near you (place_ideas.py). Runs offline: OpenStreetMap, the AI and
R2 are replaced by stubs that record what was asked."""
import json
import os
import sys
import threading
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import place_ideas as pi  # noqa: E402

CELL = (39.47, -0.38)
USER = (39.474567, -0.378912)   # an exact position: must never be sent on or stored


def _el(kind, id_, name, lat, lon, **tags):
    element = {"type": kind, "id": id_, "tags": {"name": name, **tags}}
    if kind == "node":
        element.update(lat=lat, lon=lon)
    else:
        element["center"] = {"lat": lat, "lon": lon}
    return element


OSM = {"elements": [
    _el("way", 1, "Torres de Serranos", 39.4793, -0.3759, historic="city_gate",
        wikidata="Q1", wikipedia="es:Torres de Serranos", start_date="1392"),
    _el("way", 2, "Mercat Central", 39.4736, -0.3789, amenity="marketplace", wikidata="Q2"),
    _el("node", 3, "Mercat Central", 39.4737, -0.3790, amenity="marketplace"),   # duplicate name
    _el("relation", 4, "Jardins del Real", 39.4806, -0.3677, leisure="park", wikidata="Q3"),
    _el("node", 5, "Jardinet", 39.4710, -0.3810, leisure="park"),
    _el("way", 6, "Jardí privat", 39.4712, -0.3805, leisure="garden", access="private"),
    _el("node", 7, "ab", 39.4711, -0.3806, tourism="attraction"),                 # name too short
    _el("way", 8, "Platja de la Malvarrosa", 39.4786, -0.3240, natural="beach"),  # ~5 km: too far
    _el("node", 9, "Plaça de la Reina", 39.4750, -0.3756, place="square"),
    _el("node", 10, "Bus stop", 39.4700, -0.3800, highway="bus_stop"),           # not an idea
]}


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    pi._memory.clear()
    pi._ai_started.clear()
    pi._new_lookups.clear()
    pi.LOG.clear()
    store: dict = {}
    monkeypatch.setattr(pi.r2_storage, "get_bytes", lambda path: store.get(path))
    monkeypatch.setattr(pi.r2_storage, "put_bytes",
                        lambda path, body, content_type=None: store.__setitem__(path, body) or True)
    monkeypatch.setattr(pi, "ai_available", lambda: False)
    return store


@pytest.fixture
def osm_calls(monkeypatch):
    calls = []

    def fake_fetch(cell):
        calls.append(cell)
        return OSM
    monkeypatch.setattr(pi, "_fetch_osm", fake_fetch)
    return calls


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(pi.router)
    return TestClient(app)


def _post(client, lat=USER[0], lng=USER[1]):
    return client.post("/places/ideas", json={"latitude": lat, "longitude": lng})


# ------------------------------------------------------------ privacy

def test_area_cell_is_about_1_km():
    assert pi.area_cell(*USER) == CELL
    assert pi.cell_key(pi.area_cell(0.001, -0.001)) == "0.00_0.00"   # never "-0.00"


def test_query_uses_only_the_rounded_point():
    query = pi.overpass_query(pi.area_cell(*USER))
    assert "39.47,-0.38" in query
    assert "39.4745" not in query and "-0.3789" not in query


def test_exact_position_is_never_sent_or_stored(client, osm_calls, clean_state):
    _post(client)
    assert osm_calls == [CELL]
    stored = b"".join(clean_state.values()).decode()
    assert "39.474567" not in stored and "-0.378912" not in stored
    assert list(clean_state) == ["v1/ideas/39.47_-0.38.json"]


# ------------------------------------------------------ OpenStreetMap

def test_classify():
    assert pi.classify({"natural": "beach"}) == "beach"
    assert pi.classify({"tourism": "viewpoint"}) == "viewpoint"
    assert pi.classify({"tourism": "museum", "historic": "palace"}) == "museum"
    assert pi.classify({"leisure": "garden"}) == "park"
    assert pi.classify({"leisure": "garden", "garden:type": "residential"}) is None
    assert pi.classify({"amenity": "marketplace"}) == "market"
    assert pi.classify({"place": "square"}) == "square"
    assert pi.classify({"highway": "pedestrian", "area": "yes"}) == "square"
    assert pi.classify({"highway": "pedestrian"}) is None
    assert pi.classify({"historic": "city_gate"}) == "landmark"
    assert pi.classify({"leisure": "park", "access": "private"}) is None
    assert pi.classify({"highway": "bus_stop"}) is None


def test_candidates_are_ranked_deduplicated_and_nearby():
    found = pi.candidates_from_overpass(OSM, CELL)
    names = [p["name"] for p in found]
    assert names[0] == "Torres de Serranos"                     # wikidata + wikipedia + landmark
    assert names.count("Mercat Central") == 1
    assert next(p for p in found if p["name"] == "Mercat Central")["id"] == "way/2"
    assert "Jardí privat" not in names and "ab" not in names and "Bus stop" not in names
    assert "Platja de la Malvarrosa" not in names                # outside 2.5 km
    assert names.index("Jardins del Real") < names.index("Jardinet")   # notable park first
    assert {p["kind"] for p in found} <= set(pi.KINDS)


def test_ranked_places_keep_the_list_varied():
    parks = [{"id": f"node/{i}", "name": f"Park {i}", "latitude": 39.47, "longitude": -0.38,
              "kind": "park", "score": 10 - i} for i in range(5)]
    sight = {"id": "way/9", "name": "Gate", "latitude": 39.47, "longitude": -0.38,
             "kind": "landmark", "score": 1}
    chosen = pi.ranked_places(parks + [sight])
    assert sum(p["kind"] == "park" for p in chosen) == pi.MAX_SAME_KIND
    assert chosen[-1]["name"] == "Gate"
    assert set(chosen[0]) == {"id", "name", "latitude", "longitude", "kind", "blurb"}


def test_walks_join_somewhere_to_walk_with_something_to_see():
    places = pi.ranked_places(pi.candidates_from_overpass(OSM, CELL))
    walks = pi.ranked_walks(places)
    assert walks and len(walks) <= pi.MAX_WALKS
    by_id = {p["id"]: p for p in places}
    for walk in walks:
        start, end = by_id[walk["from_id"]], by_id[walk["to_id"]]
        assert start["kind"] in pi.WALK_ENDS and end["kind"] in pi.SIGHT_ENDS
        d = pi.distance_m((start["latitude"], start["longitude"]), (end["latitude"], end["longitude"]))
        assert pi.WALK_MIN_M <= d <= pi.WALK_MAX_M


# ----------------------------------------------------------------- AI

def test_clean_line():
    assert pi.clean_line("  Modernista Market Hall.  ", 70) == "modernista market hall"
    assert pi.clean_line("a safe and well-lit square", 70) is None
    assert pi.clean_line("busy at night", 70) is None
    assert pi.clean_line("open daily from 9:00", 70) is None
    assert pi.clean_line("entry costs 5 €", 70) is None
    assert pi.clean_line(None, 70) is None
    long = pi.clean_line("a long line about gardens and palms and fountains and statues", 30)
    assert len(long) <= 30 and not long.endswith(" ")


def test_ai_answer_is_checked_against_the_real_list():
    candidates = pi.candidates_from_overpass(OSM, CELL)
    raw = "```json\n" + json.dumps({
        "places": [
            {"id": "way/2", "blurb": "Modernista market hall with local produce"},
            {"id": "node/999", "blurb": "a place the ai made up"},
            {"id": "way/1", "blurb": "gothic city gate, safe at night"},
            {"id": "way/2", "blurb": "duplicate"},
        ],
        "walks": [
            {"from": "node/999", "to": "way/1", "title": "made up"},
            {"from": "way/2", "to": "node/9", "title": "too short"},   # ~150 m
            {"from": "relation/4", "to": "way/1", "title": "Gardens to the old gate"},
        ],
    }) + "\n```"
    places, walks = pi.apply_ai_answer(raw, candidates)
    ids = [p["id"] for p in places]
    assert ids[:2] == ["way/2", "way/1"]
    assert "node/999" not in ids and ids.count("way/2") == 1
    assert places[0]["blurb"] == "modernista market hall with local produce"
    assert places[1]["blurb"] is None                       # safety wording removed
    assert len(places) >= pi.MIN_PLACES_AFTER_AI or len(places) == len(candidates)
    assert walks == [{"from_id": "relation/4", "to_id": "way/1", "title": "gardens to the old gate"}]


def test_ai_answer_that_is_not_json_is_rejected():
    with pytest.raises(ValueError):
        pi.apply_ai_answer("sorry, I can't help", pi.candidates_from_overpass(OSM, CELL))
    with pytest.raises(ValueError):
        pi.apply_ai_answer('{"places": [{"id": "node/999"}]}', pi.candidates_from_overpass(OSM, CELL))


# ------------------------------------------------------------ endpoint

def test_first_request_looks_up_then_reuses_the_saved_copy(client, osm_calls):
    first = _post(client).json()
    assert first["status"] == "success" and first["area"] == "39.47,-0.38"
    assert first["places"] and first["described_by_ai"] is False
    assert first["attribution"] == "© OpenStreetMap contributors"
    pi._memory.clear()                                      # e.g. after a restart: read from R2
    second = _post(client, 39.4712, -0.3801).json()         # same ~1 km area
    assert second["places"] == first["places"]
    assert len(osm_calls) == 1


def test_ai_description_is_used_when_quick(client, osm_calls, monkeypatch):
    monkeypatch.setattr(pi, "ai_available", lambda: True)
    monkeypatch.setattr(pi, "_ai_complete", lambda system, user: json.dumps(
        {"places": [{"id": "way/1", "blurb": "14th-century city gate"}], "walks": []}))
    body = _post(client).json()
    assert body["described_by_ai"] is True
    assert body["places"][0]["blurb"] == "14th-century city gate"


def test_slow_ai_does_not_hold_up_the_answer(client, osm_calls, monkeypatch, clean_state):
    monkeypatch.setattr(pi, "ai_available", lambda: True)
    monkeypatch.setattr(pi, "AI_WAIT_SECONDS", 0.2)
    release = threading.Event()

    def slow_ai(system, user):
        release.wait(5)
        return json.dumps({"places": [{"id": "way/2", "blurb": "covered market hall"}], "walks": []})
    monkeypatch.setattr(pi, "_ai_complete", slow_ai)
    started = time.monotonic()
    body = _post(client).json()
    assert time.monotonic() - started < 2
    assert body["described_by_ai"] is False and body["places"]
    release.set()
    for _ in range(50):
        saved = json.loads(clean_state["v1/ideas/39.47_-0.38.json"])
        if saved["described_by_ai"]:
            break
        time.sleep(0.05)
    assert saved["described_by_ai"] is True and saved["places"][0]["blurb"] == "covered market hall"


def test_saved_copy_without_ai_gets_described_in_the_background(client, osm_calls, monkeypatch):
    _post(client)                                           # saved without AI
    calls = []
    monkeypatch.setattr(pi, "ai_available", lambda: True)
    monkeypatch.setattr(pi, "_ai_complete",
                        lambda system, user: calls.append(user) or '{"places": [{"id": "way/1"}]}')
    body = _post(client).json()
    assert body["described_by_ai"] is False                 # answered at once from the saved copy
    for _ in range(50):
        if calls:
            break
        time.sleep(0.05)
    assert len(calls) == 1 and len(osm_calls) == 1
    assert "39.4745" not in calls[0]                        # the AI only sees places, not the user


def test_map_data_failure(client, monkeypatch):
    def broken(cell):
        raise RuntimeError("OpenStreetMap servers failed")
    monkeypatch.setattr(pi, "_fetch_osm", broken)
    assert _post(client).status_code == 503


def test_old_answer_beats_none_when_map_data_fails(client, osm_calls, monkeypatch):
    first = _post(client).json()
    key = "39.47_-0.38"
    pi._memory[key]["created_at"] = time.time() - pi.CACHE_SECONDS - 10   # now stale

    def broken(cell):
        raise RuntimeError("down")
    monkeypatch.setattr(pi, "_fetch_osm", broken)
    response = _post(client)
    assert response.status_code == 200 and response.json()["places"] == first["places"]


def test_new_areas_per_hour_are_limited(client, osm_calls, monkeypatch):
    monkeypatch.setattr(pi, "MAX_NEW_AREAS_PER_HOUR", 1)
    assert _post(client).status_code == 200
    assert _post(client, 40.42, -3.70).status_code == 503   # a second new area this hour
    assert _post(client).status_code == 200                  # saved areas still answer


def test_invalid_position_is_rejected(client):
    assert _post(client, 91, 0).status_code == 422
    assert client.post("/places/ideas", json={"latitude": 39.47}).status_code == 422
