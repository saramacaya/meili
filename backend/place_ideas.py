"""Places and walks to suggest near someone ("ideas near you" on home).

Where the ideas come from:

  1. OpenStreetMap (Overpass): named parks, gardens, landmarks, museums,
     viewpoints, beaches, markets and squares within 2.5 km of the area.
     Real places with real coordinates.
  2. AI (the provider already set for local context, e.g. Gemini with
     GEMINI_API_KEY): picks the best few from that list and writes one short
     line about each. It can only choose from the list, by id, so it never
     invents a place or moves one. Without an AI key, or when the AI is slow
     or fails, a simple ranking is used instead (and the AI result replaces
     it in the saved copy when it arrives).
  3. Saved per area (about 1 km x 1 km) in Cloudflare R2 for 30 days, so each
     area is looked up once, not once per user.

Privacy: the app rounds the location to 2 decimals (about 1 km) before
sending it; this module rounds again, and nothing finer is logged or stored.
No user id is stored. Map data: (c) OpenStreetMap contributors, ODbL.

Environment (all optional):
  MEILI_IDEAS_AI=off               never use AI, always the simple ranking
  MEILI_IDEAS_AI_WAIT=6            seconds a request waits for the AI
  MEILI_IDEAS_MAX_NEW_PER_HOUR=120 new areas looked up per hour (abuse guard)
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import unicodedata
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

import r2_storage

router = APIRouter()

CELL_DECIMALS = 2                 # ~1.1 km north-south, ~0.85 km east-west in Spain
SEARCH_RADIUS_M = 2500
MAX_PLACES = 8
MIN_PLACES_AFTER_AI = 6           # AI picks are topped up from the ranking
MAX_WALKS = 2
MAX_SAME_KIND = 3                 # keep the list varied (not six parks)
CANDIDATES_FOR_AI = 15
WALK_MIN_M, WALK_MAX_M = 500, 3000
CACHE_SECONDS = 30 * 24 * 3600
EMPTY_CACHE_SECONDS = 24 * 3600   # areas with nothing found are retried sooner
CACHE_PREFIX = "v1/ideas/"
MEMORY_LIMIT = 64
FORMAT_VERSION = 1
ATTRIBUTION = "© OpenStreetMap contributors"

AI_WAIT_SECONDS = float(os.getenv("MEILI_IDEAS_AI_WAIT", "6"))
MAX_NEW_AREAS_PER_HOUR = int(os.getenv("MEILI_IDEAS_MAX_NEW_PER_HOUR", "120"))

KINDS = ("landmark", "museum", "viewpoint", "beach", "park", "market", "square")
KIND_WEIGHT = {"landmark": 3.0, "viewpoint": 3.0, "beach": 3.0, "museum": 2.5,
               "park": 2.0, "market": 2.0, "square": 1.5}
WALK_ENDS = {"park", "beach", "viewpoint", "square"}         # nice to walk to or through
SIGHT_ENDS = {"landmark", "museum", "market"}               # something to see at the end

# Tags passed to the AI so it can describe a place from facts, not guesses.
AI_DETAIL_TAGS = ("tourism", "historic", "leisure", "natural", "amenity", "heritage",
                  "start_date", "architect", "wikipedia", "description")

# Ideas never say anything about safety, light, crowds, hours or prices:
# meili's scores appear only after a route is analysed.
_NOT_ALLOWED_IN_TEXT = re.compile(
    r"\b(safe\w*|unsafe|secur\w*|danger\w*|crime\w*|criminal\w*|police|risk\w*|sketchy|dodgy|"
    r"lit|light(s|ing)?|dark\w*|night\w*|quiet|deserted|empty|busy|crowd\w*|avoid\w*|"
    r"open(s|ing)? (daily|from|until|till)|closed|hours?|price\w*|cheap|expensive|free entry|"
    r"rated|rating|reviews?|stars?)\b|€|\$|\d{1,2}[:.]\d{2}",
    re.IGNORECASE,
)


# ------------------------------------------------------------------ helpers

def area_cell(latitude: float, longitude: float) -> tuple[float, float]:
    """The ~1 km cell a point falls in (2 decimals). +0.0 turns -0.0 into 0.0."""
    return (round(latitude, CELL_DECIMALS) + 0.0, round(longitude, CELL_DECIMALS) + 0.0)


def cell_key(cell: tuple[float, float]) -> str:
    return f"{cell[0]:.2f}_{cell[1]:.2f}"


def distance_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Metres between two (latitude, longitude) points (equirectangular, fine under ~50 km)."""
    lat = math.radians((a[0] + b[0]) / 2)
    return math.hypot((a[1] - b[1]) * 111_320 * math.cos(lat), (a[0] - b[0]) * 110_540)


def _plain(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text)
                   if unicodedata.category(c) != "Mn").lower().strip()


def clean_line(text: Any, max_chars: int) -> Optional[str]:
    """One tidy lowercase line, or None when empty or it says something ideas must not say."""
    if not isinstance(text, str):
        return None
    line = " ".join(text.replace("\n", " ").split()).strip(" \"'.").lower()
    if not line or _NOT_ALLOWED_IN_TEXT.search(line):
        return None
    if len(line) > max_chars:
        line = line[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return line or None


# --------------------------------------------------------- 1. OpenStreetMap

def overpass_query(cell: tuple[float, float], radius_m: int = SEARCH_RADIUS_M) -> str:
    around = f"(around:{radius_m},{cell[0]:.2f},{cell[1]:.2f})"
    filters = (
        '["tourism"~"^(attraction|museum|gallery|viewpoint|zoo|aquarium|theme_park)$"]',
        '["historic"~"^(monument|castle|city_gate|citywalls|fort|palace|tower|ruins|archaeological_site)$"]',
        '["historic"]["wikidata"]',                       # memorials etc. only when notable
        '["leisure"~"^(park|garden|nature_reserve|marina)$"]',
        '["natural"="beach"]',
        '["amenity"="marketplace"]',
        '["amenity"="place_of_worship"]["wikidata"]',     # cathedrals, notable churches
        '["place"="square"]',
        '["highway"="pedestrian"]["area"="yes"]',
    )
    body = "".join(f'nwr["name"]{f}{around};' for f in filters)
    return f"[out:json][timeout:25];({body});out tags center;"


def classify(tags: dict) -> Optional[str]:
    """Which kind of idea an OpenStreetMap element is, or None to skip it."""
    if tags.get("access") in ("private", "no", "customers"):
        return None
    tourism, leisure, amenity = tags.get("tourism"), tags.get("leisure"), tags.get("amenity")
    if tags.get("natural") == "beach":
        return "beach"
    if tourism == "viewpoint":
        return "viewpoint"
    if tourism in ("museum", "gallery"):
        return "museum"
    if leisure in ("park", "nature_reserve", "garden"):
        if leisure == "garden" and tags.get("garden:type") in ("residential", "community", "private"):
            return None
        return "park"
    if amenity == "marketplace":
        return "market"
    if tags.get("place") == "square" or (tags.get("highway") == "pedestrian" and tags.get("area") == "yes"):
        return "square"
    if (tourism in ("attraction", "zoo", "aquarium", "theme_park") or tags.get("historic")
            or leisure == "marina" or amenity == "place_of_worship"):
        return "landmark"
    return None


def candidates_from_overpass(data: dict, cell: tuple[float, float],
                             radius_m: int = SEARCH_RADIUS_M) -> list[dict]:
    """Named, classified, de-duplicated places, best first."""
    best: dict[str, dict] = {}
    for element in data.get("elements", []):
        tags = element.get("tags") or {}
        name = " ".join(str(tags.get("name", "")).split())
        if len(name) < 3:
            continue
        kind = classify(tags)
        if not kind:
            continue
        point = element.get("center") or element
        lat, lng = point.get("lat"), point.get("lon")
        if lat is None or lng is None:
            continue
        km = distance_m(cell, (lat, lng)) / 1000
        if km * 1000 > radius_m * 1.2:
            continue
        score = (KIND_WEIGHT[kind] + (3 if tags.get("wikidata") else 0)
                 + (2 if tags.get("wikipedia") else 0) + (1 if tags.get("heritage") else 0)
                 - 0.8 * km)
        if kind == "park" and element.get("type") == "node":
            score -= 1   # parks mapped as a single point are usually tiny
        place = {
            "id": f"{element.get('type', 'node')}/{element.get('id')}",
            "name": name,
            "latitude": round(float(lat), 6),
            "longitude": round(float(lng), 6),
            "kind": kind,
            "score": round(score, 3),
            "details": {k: str(tags[k])[:120] for k in AI_DETAIL_TAGS if tags.get(k)},
        }
        key = _plain(name)
        if key not in best or place["score"] > best[key]["score"]:
            best[key] = place
    return sorted(best.values(), key=lambda p: p["score"], reverse=True)


def ranked_places(candidates: list[dict], limit: int = MAX_PLACES,
                  already: Optional[list[dict]] = None) -> list[dict]:
    """Top places by score, at most MAX_SAME_KIND of one kind, after any already chosen."""
    chosen = list(already or [])
    taken = {p["id"] for p in chosen}
    per_kind: dict[str, int] = {}
    for p in chosen:
        per_kind[p["kind"]] = per_kind.get(p["kind"], 0) + 1
    for p in candidates:
        if len(chosen) >= limit:
            break
        if p["id"] in taken or per_kind.get(p["kind"], 0) >= MAX_SAME_KIND:
            continue
        chosen.append(_public(p))
        taken.add(p["id"])
        per_kind[p["kind"]] = per_kind.get(p["kind"], 0) + 1
    return chosen


def ranked_walks(places: list[dict]) -> list[dict]:
    """Up to MAX_WALKS pairs: somewhere nice to walk to/through + something to see."""
    by_id = {p["id"]: p for p in places}
    order = {p["id"]: i for i, p in enumerate(places)}
    pairs = []
    for a in places:
        for b in places:
            if a["id"] >= b["id"]:
                continue
            kinds = {a["kind"], b["kind"]}
            if not (kinds & WALK_ENDS and kinds & SIGHT_ENDS):
                continue
            d = distance_m((a["latitude"], a["longitude"]), (b["latitude"], b["longitude"]))
            if WALK_MIN_M <= d <= WALK_MAX_M:
                pairs.append((order[a["id"]] + order[b["id"]], a["id"], b["id"]))
    walks, used = [], set()
    for _, a_id, b_id in sorted(pairs):
        if a_id in used and b_id in used:
            continue
        # Walk towards the sight (the more interesting end).
        start, end = (a_id, b_id) if by_id[a_id]["kind"] in WALK_ENDS else (b_id, a_id)
        walks.append({"from_id": start, "to_id": end, "title": None})
        used.update((a_id, b_id))
        if len(walks) >= MAX_WALKS:
            break
    return walks


def _public(place: dict) -> dict:
    return {"id": place["id"], "name": place["name"], "latitude": place["latitude"],
            "longitude": place["longitude"], "kind": place["kind"], "blurb": place.get("blurb")}


# ------------------------------------------------------------------- 2. AI

AI_PROMPT = (
    "You help a walking app suggest places to walk to. You get a list of real places from "
    "OpenStreetMap near one point: id | name | kind | distance from the point | position | details. "
    "Choose up to 6 that a resident or visitor would most enjoy walking to, best first, and mix the "
    "kinds (not only parks). For each, write a blurb: one short lowercase line, at most 60 characters, "
    "saying what the place is, e.g. \"modernista market hall with local produce\" or \"palm-lined park "
    "in the old riverbed\". Use only facts from the details or that you are certain of; if you don't know "
    "the place, describe just its kind, e.g. \"city park\". Never mention safety, crime, police, lighting, "
    "darkness, night, how busy or quiet it is, opening hours, prices, ratings or reviews. "
    "Then suggest up to 2 walks between two of your chosen places that go well together and are "
    "0.5 to 3 km apart, each with a short lowercase title (at most 30 characters), e.g. \"old town to the market\". "
    "Return JSON only: {\"places\": [{\"id\": \"...\", \"blurb\": \"...\"}], "
    "\"walks\": [{\"from\": \"...\", \"to\": \"...\", \"title\": \"...\"}]}"
)


def ai_available() -> bool:
    if os.getenv("MEILI_IDEAS_AI", "").strip().lower() in ("off", "0", "false", "no"):
        return False
    try:
        import local_context_gatherer as lcg
    except Exception:  # noqa: BLE001
        return False
    provider = lcg.AI_PROVIDER
    if provider == "anthropic":
        return bool(os.getenv("ANTHROPIC_API_KEY"))
    if provider == "ollama":
        return bool(os.getenv("OLLAMA_URL"))
    env = lcg.AI_KEYS.get(provider)
    return bool(env and os.getenv(env)) or (provider == "github" and bool(os.getenv("GITHUB_TOKEN")))


def _ai_complete(system: str, user: str) -> str:
    """The same AI call the local-context reports use (provider, model, retries)."""
    import local_context_gatherer as lcg
    return lcg._ai_complete(system, user)


def ai_input(candidates: list[dict], cell: tuple[float, float]) -> str:
    lines = []
    for p in candidates[:CANDIDATES_FOR_AI]:
        km = distance_m(cell, (p["latitude"], p["longitude"])) / 1000
        details = ", ".join(f"{k}={v}" for k, v in p.get("details", {}).items()) or "-"
        lines.append(f"{p['id']} | {p['name']} | {p['kind']} | {km:.1f} km | "
                     f"{p['latitude']:.4f},{p['longitude']:.4f} | {details}")
    return "\n".join(lines)


def apply_ai_answer(raw: str, candidates: list[dict]) -> tuple[list[dict], list[dict]]:
    """Checks the AI's answer against the real list. Unknown ids, unsafe wording and
    walks of the wrong length are dropped. Raises ValueError if nothing usable is left."""
    try:
        data = json.loads(raw[raw.find("{"):raw.rfind("}") + 1])
    except (ValueError, TypeError) as error:
        raise ValueError(f"AI answer is not JSON: {error}") from error
    by_id = {p["id"]: p for p in candidates}
    places: list[dict] = []
    for item in (data.get("places") or [])[:MAX_PLACES]:
        if not isinstance(item, dict) or item.get("id") not in by_id:
            continue
        if any(p["id"] == item["id"] for p in places):
            continue
        place = _public(by_id[item["id"]])
        place["blurb"] = clean_line(item.get("blurb"), 70)
        places.append(place)
    if not places:
        raise ValueError("AI chose no known places")
    places = ranked_places(candidates, max(MIN_PLACES_AFTER_AI, len(places)), already=places)
    chosen = {p["id"]: p for p in places}
    walks: list[dict] = []
    for item in data.get("walks") or []:
        if len(walks) >= MAX_WALKS:
            break
        if not isinstance(item, dict):
            continue
        a, b = chosen.get(item.get("from")), chosen.get(item.get("to"))
        if not a or not b or a["id"] == b["id"]:
            continue
        d = distance_m((a["latitude"], a["longitude"]), (b["latitude"], b["longitude"]))
        if not WALK_MIN_M <= d <= WALK_MAX_M:
            continue
        if any({w["from_id"], w["to_id"]} == {a["id"], b["id"]} for w in walks):
            continue
        walks.append({"from_id": a["id"], "to_id": b["id"], "title": clean_line(item.get("title"), 40)})
    if not walks:
        walks = ranked_walks(places)
    return places, walks


# ------------------------------------------------------------- 3. storage

_memory: "OrderedDict[str, dict]" = OrderedDict()
_memory_lock = threading.Lock()
_cell_locks = [threading.Lock() for _ in range(64)]   # striped: bounded memory
_new_lookups: deque = deque()
_ai_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ideas-ai")
_ai_started: dict[str, float] = {}   # cell -> when its AI description last started
AI_RETRY_SECONDS = 3600              # a failed description is retried after an hour
LOG: deque = deque(maxlen=30)     # recent lookups, without coordinates


def _log(event: str, **details: Any) -> None:
    LOG.appendleft({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "event": event, **details})


def _load(key: str) -> Optional[dict]:
    with _memory_lock:
        if key in _memory:
            _memory.move_to_end(key)
            return _memory[key]
    raw = r2_storage.get_bytes(CACHE_PREFIX + key + ".json")
    if not raw:
        return None
    try:
        entry = json.loads(raw)
    except ValueError:
        return None
    if entry.get("v") != FORMAT_VERSION:
        return None
    _remember(key, entry)
    return entry


def _remember(key: str, entry: dict) -> None:
    with _memory_lock:
        _memory[key] = entry
        _memory.move_to_end(key)
        while len(_memory) > MEMORY_LIMIT:
            _memory.popitem(last=False)


def _save(key: str, entry: dict) -> None:
    _remember(key, entry)
    r2_storage.put_bytes(CACHE_PREFIX + key + ".json", json.dumps(entry).encode(), "application/json")


def _is_fresh(entry: dict, now: float) -> bool:
    max_age = CACHE_SECONDS if entry.get("places") else EMPTY_CACHE_SECONDS
    return now - float(entry.get("created_at", 0)) < max_age


def _cell_lock(key: str) -> threading.Lock:
    return _cell_locks[hash(key) % len(_cell_locks)]


def _allow_new_lookup(now: float) -> bool:
    with _memory_lock:
        while _new_lookups and now - _new_lookups[0] > 3600:
            _new_lookups.popleft()
        if len(_new_lookups) >= MAX_NEW_AREAS_PER_HOUR:
            return False
        _new_lookups.append(now)
        return True


def _fetch_osm(cell: tuple[float, float]) -> dict:
    import tile_cache   # hedged Overpass request through Meili's proxy, then direct
    return tile_cache._overpass(overpass_query(cell))


def _describe(key: str, cell: tuple[float, float], entry: dict) -> dict:
    """Runs the AI on a saved entry's candidates and saves the described version."""
    try:
        raw = _ai_complete(AI_PROMPT, ai_input(entry["candidates"], cell))
        places, walks = apply_ai_answer(raw, entry["candidates"])
    except Exception as error:  # noqa: BLE001
        _log("ai failed", area=key, error=f"{type(error).__name__}: {str(error)[:120]}")
        raise
    described = dict(entry, places=places, walks=walks, described_by_ai=True)
    _save(key, described)
    _log("ai described", area=key, places=len(places), walks=len(walks))
    return described


def _start_description(key: str, cell: tuple[float, float], entry: dict):
    """Starts the AI for a cell unless it already ran in the last hour; returns its future or None."""
    now = time.time()
    with _memory_lock:
        if now - _ai_started.get(key, 0.0) < AI_RETRY_SECONDS:
            return None
        _ai_started[key] = now
        if len(_ai_started) > 1000:   # forget old starts; keeps memory bounded
            for old in [k for k, t in _ai_started.items() if now - t >= AI_RETRY_SECONDS]:
                del _ai_started[old]
    return _ai_pool.submit(_describe, key, cell, entry)


def _response(entry: dict, key: str) -> dict:
    return {
        "status": "success",
        "area": key.replace("_", ","),
        "places": entry.get("places", []),
        "walks": entry.get("walks", []),
        "described_by_ai": bool(entry.get("described_by_ai")),
        "attribution": ATTRIBUTION,
    }


def get_ideas(latitude: float, longitude: float) -> dict:
    cell = area_cell(latitude, longitude)
    key = cell_key(cell)
    now = time.time()
    with _cell_lock(key):   # one lookup per area at a time; others wait and reuse it
        saved = _load(key)
        if saved and _is_fresh(saved, now):
            if not saved.get("described_by_ai") and saved.get("candidates") and ai_available():
                _start_description(key, cell, saved)   # improves the saved copy for next time
            return _response(saved, key)

        if not _allow_new_lookup(now):
            if saved:
                return _response(saved, key)
            raise HTTPException(status_code=503, detail="Ideas are busy right now. Try again later.")

        try:
            candidates = candidates_from_overpass(_fetch_osm(cell), cell)
        except Exception as error:  # noqa: BLE001
            _log("openstreetmap failed", area=key, error=f"{type(error).__name__}: {str(error)[:120]}")
            if saved:
                return _response(saved, key)   # an old answer beats none
            raise HTTPException(status_code=503, detail="Map data is unavailable right now.")

        places = ranked_places(candidates)
        entry = {
            "v": FORMAT_VERSION,
            "created_at": now,
            "places": places,
            "walks": ranked_walks(places),
            "described_by_ai": False,
            "candidates": candidates[:CANDIDATES_FOR_AI],
        }
        _save(key, entry)
        _log("looked up", area=key, found=len(candidates))
        with _memory_lock:
            _ai_started.pop(key, None)   # fresh candidates: allow a new description

    if entry["candidates"] and ai_available():
        future = _start_description(key, cell, entry)
        if future is not None:
            try:
                entry = future.result(timeout=AI_WAIT_SECONDS)
            except FutureTimeout:
                pass   # the saved copy is updated when it finishes
            except Exception:  # noqa: BLE001  (already logged; the ranking is used)
                pass
    return _response(entry, key)


# ------------------------------------------------------------- endpoint

class IdeasRequest(BaseModel):
    # The app sends these rounded to 2 decimals (about 1 km).
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)


@router.post("/places/ideas")
def place_ideas(request: IdeasRequest):
    """Places and walks worth suggesting around an approximate point."""
    return get_ideas(request.latitude, request.longitude)
