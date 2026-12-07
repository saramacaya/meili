"""Score diagnostics (Release A of the Meili score plan, 19 Nov 2026).

Makes the numbers behind every route score visible WITHOUT changing any score:

* route_debug(): a small `score_debug` block added to each scored route.
* after_request(): remembers the last 50 scorings in memory (for the
  diagnostics page) and writes one "v2 history" record per trip to storage
  (v2/score-history/<cell>.json.gz). Each record keeps every section's raw
  ingredients (lighting, activity before any lift, daylight, report effect),
  so new formulas can later be checked against real walks.
* report(): the private diagnostics page, /diagnose?scores=1&key=...
  (key = Render env DIAGNOSE_TOKEN).

Everything here is best effort: callers wrap it in try/except, and nothing in
this module changes the analysis or the scores it receives.

Privacy: the page shows a ~20 km city cell id, the day, the local hour and
numbers. Never coordinates, route keys, avoided places, report text, the
phone's time zone or exact times. Trips are identified only by a hash.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import statistics
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import score_calibration
import tile_cache
from local_time import to_local

SCORING_VERSION = int(os.getenv("MEILI_SCORING_VERSION", "1") or "1")
HISTORY_PREFIX = "v2/score-history"
HISTORY_RECORD_LIMIT = 300          # per city cell
TRIP_SLOT_SECONDS = 15 * 60
TRIP_MEMORY_SECONDS = 6 * 3600
RECENT_LIMIT = 50

RECENT: "deque[dict]" = deque(maxlen=RECENT_LIMIT)
_trip_routes: dict[str, tuple[float, int]] = {}   # trip id -> (time, routes recorded)
_lock = threading.Lock()
_write_lock = threading.Lock()


def commit() -> str:
    return (os.getenv("RENDER_GIT_COMMIT") or "")[:7] or "unknown"


# ------------------------------------------------------------------ helpers

def _round(value: Any, digits: int = 1) -> Optional[float]:
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def _median(values: list) -> Optional[float]:
    values = [float(v) for v in values if v is not None]
    return round(statistics.median(values), 1) if values else None


def _period(daylight: Optional[float]) -> str:
    if daylight is None:
        return "unknown"
    if daylight >= 0.95:
        return "day"
    if daylight <= 0.05:
        return "night"
    return "twilight"


def centre_info(samples: list[float], area_center: Optional[float]) -> dict[str, Any]:
    """Which 'typical' the calibration used (same rules as score_calibration)."""
    n = len(samples)
    if n >= 10:
        source = "city_history"
    elif area_center is not None:
        source = "neighbourhood"
    else:
        source = "default"
    return {
        "centre": _round(score_calibration._center(samples, area_center)),
        "centre_source": source,
        "history_walks": n,
        "percentile_blend": n >= score_calibration.MIN_SAMPLES,
    }


def lighting_evidence(lighting_analysis: dict) -> dict[str, Any]:
    """Per-sample lighting evidence by source tier, and shares of the route."""
    samples = lighting_analysis.get("sample_results") or []
    tiers = {"official": 0, "osm_lit": 0, "osm_lamps": 0, "nasa_only": 0, "none": 0}
    unlit = 0
    for sample in samples:
        official = sample.get("official_valencia_lamps") or {}
        osm_lit = sample.get("osm_lit") or {}
        lamps = sample.get("osm_individual_lamps") or {}
        nasa = sample.get("nasa_background") or {}
        if osm_lit.get("lighting_evidence") == "unlit":
            unlit += 1
        if official.get("source_score") is not None:
            tiers["official"] += 1
        elif osm_lit.get("source_score") is not None:
            tiers["osm_lit"] += 1
        elif lamps.get("source_score") is not None:
            tiers["osm_lamps"] += 1
        elif nasa.get("available"):
            tiers["nasa_only"] += 1
        else:
            tiers["none"] += 1
    total = len(samples)
    pct = (lambda count: round(100 * count / total) if total else None)
    evidence = total - tiers["nasa_only"] - tiers["none"]
    return {
        "samples": total,
        "tier_pct": {name: pct(count) for name, count in tiers.items()},
        "mapped_unlit_pct": pct(unlit),
        "no_lighting_data_pct": pct(tiers["nasa_only"] + tiers["none"]),
        # Plan B.8: NASA-only lighting counts 25% as lighting coverage.
        "weighted_coverage_pct": (round(100 * (evidence + 0.25 * tiers["nasa_only"]) / total)
                                  if total else None),
    }


def places_evidence(active_places_analysis: dict) -> dict[str, Any]:
    total = int(active_places_analysis.get("total_relevant_places") or 0)
    known = int(active_places_analysis.get("places_with_opening_hours_count") or 0)
    return {
        "places": total,
        "places_known_hours": known,
        # Plan B.8: zero places = nothing to know = full coverage.
        "known_hours_pct": round(100 * known / total) if total else 100,
    }


def rough_guide_check(light: dict, places: dict) -> dict[str, Any]:
    """Plan B.8 confidence, computed only to measure how often it would fire."""
    lighting = light.get("weighted_coverage_pct")
    if lighting is None:
        lighting = 0
    factor = max(0.25, min(1.0, (0.6 * lighting + 0.4 * places["known_hours_pct"]) / 100))
    return {"factor_plan_b": round(factor, 2), "rough_guide_would_fire": factor < 0.5}


def section_ingredients(valuation: dict, active_places_analysis: dict) -> dict[str, list]:
    """Each section's raw ingredients (before calibration; activity before any lift)."""
    sections = valuation.get("sections") or []
    segments = active_places_analysis.get("activity_segments") or []
    activity = []
    for index in range(len(sections)):
        segment = segments[index] if index < len(segments) else {}
        activity.append(_round(segment.get("raw_activity_score", segment.get("activity_score"))))
    return {
        "lighting": [_round(s.get("lighting_score")) for s in sections],
        "activity": activity,
        "daylight": [_round(s.get("daylight"), 2) for s in sections],
        "report_adjustment": [_round(s.get("social_context_adjustment_points"), 2) for s in sections],
        "raw": [_round(s.get("raw_street_value_score", s.get("street_value_score"))) for s in sections],
    }


# --------------------------------------------------------------- per route

def route_debug(*, valuation: dict, lighting_analysis: dict, active_places_analysis: dict,
                history_raw: float, raw_route_score: float, shown_route: float,
                factor: float, has_local_reports: bool, calibration_samples: list[float],
                area_center: Optional[float], departure: datetime,
                middle_point: tuple[float, float]) -> dict[str, Any]:
    """The `score_debug` block for one scored route, plus the snapshot for history."""
    ingredients = section_ingredients(valuation, active_places_analysis)
    adjustments = [a or 0.0 for a in ingredients["report_adjustment"]]
    raws = [r for r in ingredients["raw"] if r is not None]
    raw_before_reports = (
        round(sum(r - a for r, a in zip(raws, adjustments)) / len(raws), 1) if raws else None
    )
    daylight = valuation.get("daylight")
    if daylight is None:
        values = [d for d in ingredients["daylight"] if d is not None]
        daylight = round(sum(values) / len(values), 2) if values else None
    try:
        local_hour = to_local(departure, middle_point[0], middle_point[1]).hour
    except Exception:  # noqa: BLE001
        local_hour = None
    light = lighting_evidence(lighting_analysis)
    places = places_evidence(active_places_analysis)
    debug = {
        "scoring_version": SCORING_VERSION,
        "raw": _round(raw_route_score),
        "raw_before_reports": raw_before_reports,
        "history_raw": _round(history_raw),
        "shown": _round(shown_route),
        **centre_info(calibration_samples, area_center),
        "period": _period(daylight),
        "daylight": daylight,
        "local_hour": local_hour,
        "confidence_factor": _round(factor, 2),
        "has_local_reports": bool(has_local_reports),
        "lighting_evidence": light,
        "places": places,
        **rough_guide_check(light, places),
    }
    snapshot = {
        "raw_v1": debug["raw"], "raw_before_reports": raw_before_reports,
        "history_raw_v1": debug["history_raw"], "shown_v1": debug["shown"],
        "factor_v1": debug["confidence_factor"], "has_local_reports": debug["has_local_reports"],
        "lighting_evidence": light, "places": places,
        "factor_plan_b": debug["factor_plan_b"],
        "rough_guide_would_fire": debug["rough_guide_would_fire"],
        "sections": ingredients,
    }
    return {"debug": debug, "snapshot": snapshot}


# ------------------------------------------------------------- per request

def trip_id(route_geometries: list, departure: datetime) -> str:
    """Same trip = same start and end (~100 m) in the same 15-minute slot."""
    first = route_geometries[0]
    start, end = first[0], first[-1]
    slot = int(departure.timestamp() // TRIP_SLOT_SECONDS)
    text = f"{start[0]:.3f},{start[1]:.3f}|{end[0]:.3f},{end[1]:.3f}|{slot}"
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def after_request(*, cell: str, route_geometries: list, departure: datetime,
                  route_debugs: list[dict], neighbourhood: Optional[dict]) -> None:
    """Remember this scoring for the diagnostics page and the v2 history."""
    if not route_debugs:
        return
    now = time.time()
    debugs = [item["debug"] for item in route_debugs]
    first = debugs[0]
    utc_now = datetime.now(timezone.utc)
    RECENT.appendleft({
        "utc_day": utc_now.date().isoformat(),
        "local_hour": first.get("local_hour"),
        "cell": cell,
        "period": first.get("period"),
        "centre": first.get("centre"),
        "centre_source": first.get("centre_source"),
        "history_walks": first.get("history_walks"),
        "percentile_blend": first.get("percentile_blend"),
        "scoring_version": SCORING_VERSION,
        "routes": [{
            "raw": d.get("raw"), "raw_before_reports": d.get("raw_before_reports"),
            "shown": d.get("shown"), "confidence_factor": d.get("confidence_factor"),
            "has_local_reports": d.get("has_local_reports"),
            "no_lighting_data_pct": (d.get("lighting_evidence") or {}).get("no_lighting_data_pct"),
            "known_hours_pct": (d.get("places") or {}).get("known_hours_pct"),
            "rough_guide_would_fire": d.get("rough_guide_would_fire"),
        } for d in debugs],
    })

    trip = trip_id(route_geometries, departure)
    with _lock:
        for key, (stamp, _) in list(_trip_routes.items()):
            if now - stamp > TRIP_MEMORY_SECONDS:
                del _trip_routes[key]
        previous = _trip_routes.get(trip)
        # The app first asks with fewer routes, then with all: keep the fuller one.
        if previous and previous[1] >= len(route_debugs):
            return
        _trip_routes[trip] = (now, len(route_debugs))

    record = {
        "schema": 2,
        "trip": trip,
        "scoring_version": SCORING_VERSION,
        "utc_day": utc_now.date().isoformat(),
        "utc_hour": utc_now.hour,
        "local_hour": first.get("local_hour"),
        "period": first.get("period"),
        "daylight": first.get("daylight"),
        "centre_v1": first.get("centre"),
        "centre_source": first.get("centre_source"),
        "history_walks": first.get("history_walks"),
        "neighbourhood": ({k: neighbourhood.get(k) for k in
                           ("expected_activity", "area_center", "probe_count", "seconds")}
                          if neighbourhood else None),
        "routes": [item["snapshot"] for item in route_debugs],
    }
    threading.Thread(target=_write_record, args=(cell, record), daemon=True,
                     name="score-history-v2").start()


def _history_path(cell: str) -> str:
    return f"{HISTORY_PREFIX}/{cell}.json.gz"


def _write_record(cell: str, record: dict) -> None:
    with _write_lock:
        try:
            found, data = tile_cache.STORE.storage_get_strict(_history_path(cell))
        except Exception:  # noqa: BLE001  (read failed: skip, never overwrite history)
            return
        records = list((data or {}).get("records") or []) if found else []
        records = [r for r in records if r.get("trip") != record["trip"]] + [record]
        try:
            tile_cache.STORE.storage_put(_history_path(cell), {
                "schema": 2, "records": records[-HISTORY_RECORD_LIMIT:],
                "updated_at": time.time(),
            })
        except Exception:  # noqa: BLE001
            pass


# ------------------------------------------------------------- the page

def _cell_stats(records: list[dict]) -> dict[str, Any]:
    by_period: dict[str, list[dict]] = {}
    for record in records:
        by_period.setdefault(record.get("period") or "unknown", []).append(record)
    out = {}
    for period, items in by_period.items():
        routes = [r for item in items for r in (item.get("routes") or [])]
        lighting = [v for r in routes for v in (r.get("sections") or {}).get("lighting", [])]
        activity = [v for r in routes for v in (r.get("sections") or {}).get("activity", [])]
        out[period] = {
            "trips": len(items),
            "routes": len(routes),
            "median_raw_v1": _median([r.get("raw_v1") for r in routes]),
            "median_raw_before_reports": _median([r.get("raw_before_reports") for r in routes]),
            "median_shown_v1": _median([r.get("shown_v1") for r in routes]),
            "median_section_lighting": _median(lighting),
            "median_section_activity": _median(activity),
            "median_no_lighting_data_pct": _median(
                [(r.get("lighting_evidence") or {}).get("no_lighting_data_pct") for r in routes]),
            "median_known_hours_pct": _median([(r.get("places") or {}).get("known_hours_pct") for r in routes]),
            "rough_guide_would_fire_pct": (round(100 * sum(1 for r in routes if r.get("rough_guide_would_fire"))
                                                 / len(routes)) if routes else None),
            "neighbourhood_baseline_pct": round(100 * sum(1 for i in items if i.get("neighbourhood")) / len(items)),
            "median_probe_seconds": _median([(i.get("neighbourhood") or {}).get("seconds") for i in items]),
        }
    return out


def check_key(key: str) -> Optional[int]:
    """None if the key is right, else the HTTP status to answer with."""
    token = os.getenv("DIAGNOSE_TOKEN") or ""
    if not token:
        return 503
    if not hmac.compare_digest((key or "").encode(), token.encode()):
        return 403
    return None


def report() -> dict[str, Any]:
    """Recent scorings + v2 history stats for the cells seen recently."""
    recent = list(RECENT)
    cells = []
    for entry in recent:
        if entry.get("cell") and entry["cell"] not in cells:
            cells.append(entry["cell"])
    stats = {}
    for cell in cells[:10]:
        try:
            found, data = tile_cache.STORE.storage_get_strict(_history_path(cell))
            stats[cell] = _cell_stats(list((data or {}).get("records") or [])) if found else {}
        except Exception as error:  # noqa: BLE001
            stats[cell] = {"error": type(error).__name__}
    return {
        "scoring_version": SCORING_VERSION,
        "commit": commit(),
        "recent_scorings": recent,
        "history_by_cell": stats,
        "note": ("raw = Meili's internal score before calibration; centre = the raw score "
                 "shown as 50; centre_source = what set it (city_history / neighbourhood / default)."),
    }
