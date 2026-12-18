"""Meili score version 2 (Release B of the score plan, 19 Nov 2026).

Used only when the Render env var MEILI_SCORING_VERSION is 2. With 1 (the
default) nothing in this module changes a score; main.py only adds the
informative `night_facts` field.

What changes compared with version 1 (plan section 6, Release B):

* 50 means "a typical walk here in daylight" for every ingredient, for routes
  and for sections alike (B.1). Sara, 20 Nov: nights score lower, so the same
  centre is used at every hour and a walk after dark that is darker and
  quieter than a typical daytime walk scores lower.
* Activity is judged against what is typical here in daylight, once, in both
  directions (B.2); missing data counts as the expected value, not 50 (B.3).
* Lighting with no evidence (or NASA only) counts as what is typical for the
  area's data tier, plus NASA's small effect (B.3).
* In daylight lighting differences count 25% and activity differences 50% (B.4).
* No city percentile ranking (B.5); one mapping for routes and sections, the
  same slope up and down, 30-75 without score-changing reports, 15-85 with (B.6).
* At night nothing is green unless at least half of it has lighting evidence
  (B.7); `night_facts` says what is mapped unlit, unknown and open.
* Confidence uses lighting tiers and known opening hours; `rough_guide` when it
  is low (B.8).
* Reports: in daylight, reports alone can't take a route below 45; praise and
  concerns weigh the same (B.9, to confirm with Sara before switching).
* Labels: "best rated" only with a lead of 5+ points; otherwise the routes are
  "similar" and the fastest is the default, unless at night one route has a
  much weaker stretch or more mapped-unlit length (B.10).

Everything here is pure (no I/O) except load_history_centre, which reads the
v2 score history through tile_cache with a cache.

The provisional defaults below can be tuned without a code change through
Render env vars (names in _env_float calls), once Release A's diagnostics show
real numbers.
"""

from __future__ import annotations

import math
import os
import statistics
import threading
import time
from datetime import datetime, timedelta
from typing import Any, Optional

from sun_position import daylight_factor


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "") or default)
    except ValueError:
        return default


LIGHTING_WEIGHT = 0.60
ACTIVITY_WEIGHT = 0.40
SECTION_COUNT = 10

# Typical lighting score per data tier (what a normal street there scores).
EXPECTED_LIGHTING = {
    "none": _env_float("MEILI_V2_LIGHTING_NONE", 50.0),
    "osm": _env_float("MEILI_V2_LIGHTING_OSM", 67.0),
    "official": _env_float("MEILI_V2_LIGHTING_OFFICIAL", 90.0),
}
# Typical daytime activity (0-100) when no neighbourhood baseline is known.
EXPECTED_ACTIVITY_DAY = _env_float("MEILI_V2_ACTIVITY_DAY", 25.0)
SHORTFALL_SCALE = 40.0          # as area_baseline.lift_activity

DAYLIGHT_LIGHTING_SHARE = 0.25
DAYLIGHT_ACTIVITY_SHARE = 0.50

CURVE_SCALE = 15.0
RANGE_PLAIN = (30.0, 75.0)
RANGE_WITH_REPORTS = (15.0, 85.0)
REPORT_CHANGE_POINTS = 1.0      # a report "changes the score" above this many shown points
DAY_REPORT_FLOOR = 45.0

GREEN_FROM = 60.0
NIGHT_GREEN_MIN_LIT_SHARE = 0.5
NIGHT_MAX_WITHOUT_LIGHT = 59.0

ROUGH_GUIDE_BELOW = _env_float("MEILI_V2_ROUGH_GUIDE_BELOW", 0.5)
NASA_ONLY_COVERAGE = 0.25

LABEL_MIN_LEAD = 5.0
NIGHT_WEAKEST_GAP = 10.0
NIGHT_UNLIT_GAP_PCT = 15.0

HISTORY_MIN_TRIPS = 10


# --------------------------------------------------------------- helpers

def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def period_of(daylight: Optional[float]) -> str:
    if daylight is None:
        return "unknown"
    if daylight >= 0.95:
        return "day"
    if daylight <= 0.05:
        return "night"
    return "twilight"


def expected_lighting(tier: str) -> float:
    return EXPECTED_LIGHTING.get(tier, EXPECTED_LIGHTING["none"])


def lighting_tier(valencia_covered: bool, osm_lighting_items: int) -> str:
    """The area's lighting data tier: official lamp data, OSM lighting tags, or none."""
    if valencia_covered:
        return "official"
    if osm_lighting_items > 0:
        return "osm"
    return "none"


def default_centre(tier: str) -> float:
    """Raw score of a typical walk in daylight: typical lighting, typical activity."""
    return round(LIGHTING_WEIGHT * expected_lighting(tier) + ACTIVITY_WEIGHT * 50.0, 1)


# --------------------------------------------------------------- lighting

def _sample_evidence(sample: dict) -> tuple[bool, bool, bool]:
    """(has non-NASA evidence, positive lit evidence, mapped as unlit)."""
    official = sample.get("official_valencia_lamps") or {}
    osm_lit = sample.get("osm_lit") or {}
    lamps = sample.get("osm_individual_lamps") or {}
    official_score = official.get("source_score")
    lit_score = osm_lit.get("source_score")
    lamp_score = lamps.get("source_score")
    has = any(v is not None for v in (official_score, lit_score, lamp_score))
    unlit = osm_lit.get("lighting_evidence") == "unlit"
    positive = (
        (official_score is not None and official_score >= 50)
        or (lit_score is not None and lit_score >= 50 and not unlit)
        or (lamp_score is not None and lamp_score > 0)
    )
    return has, positive, unlit


def sample_lighting(sample: dict, expected: float) -> float:
    """One sample's lighting score; no evidence (or NASA only) = typical + NASA's effect."""
    has, _, _ = _sample_evidence(sample)
    score = (sample.get("combined_lighting_evidence") or {}).get("score")
    if has and score is not None:
        return float(score)
    nasa_effect = 0.0
    if score is not None:      # only NASA moved it away from neutral 50
        nasa_effect = float(score) - 50.0
    return _clamp(expected + nasa_effect)


def lighting_sections(lighting_analysis: dict, expected: float) -> dict[str, list[float]]:
    """Per section: lighting score, share with positive lit evidence, unlit share, no-data share."""
    samples = lighting_analysis.get("sample_results") or []
    buckets: list[list[tuple[float, bool, bool, bool]]] = [[] for _ in range(SECTION_COUNT)]
    for index, sample in enumerate(samples):
        progress = index / max(1, len(samples) - 1)
        k = min(SECTION_COUNT - 1, int(progress * SECTION_COUNT))
        has, positive, unlit = _sample_evidence(sample)
        buckets[k].append((sample_lighting(sample, expected), has, positive, unlit))
    out = {"lighting": [], "lit_share": [], "unlit_share": [], "no_data_share": []}
    for bucket in buckets:
        if not bucket:
            out["lighting"].append(expected)
            out["lit_share"].append(0.0)
            out["unlit_share"].append(0.0)
            out["no_data_share"].append(1.0)
            continue
        n = len(bucket)
        out["lighting"].append(sum(b[0] for b in bucket) / n)
        out["lit_share"].append(sum(1 for b in bucket if b[2]) / n)
        out["unlit_share"].append(sum(1 for b in bucket if b[3]) / n)
        out["no_data_share"].append(sum(1 for b in bucket if not b[1]) / n)
    return out


def lighting_coverage(lighting_analysis: dict) -> float:
    """0-100: share of samples with lighting evidence; NASA-only counts 25%."""
    samples = lighting_analysis.get("sample_results") or []
    if not samples:
        return 0.0
    total = 0.0
    for sample in samples:
        has, _, _ = _sample_evidence(sample)
        if has:
            total += 1.0
        elif (sample.get("nasa_background") or {}).get("available"):
            total += NASA_ONLY_COVERAGE
    return 100.0 * total / len(samples)


# --------------------------------------------------------------- activity

def recentre_activity(score: float, expected: float) -> float:
    """Activity judged against what is typical here (typical = 50), both directions."""
    score = _clamp(float(score))
    expected = _clamp(float(expected), 0.0, 99.0)
    if score >= expected:
        return 50.0 + 50.0 * (score - expected) / (100.0 - expected)
    return _clamp(50.0 - 50.0 * (expected - score) / max(expected, SHORTFALL_SCALE))


def activity_sections(active_places_analysis: dict, expected: float) -> list[float]:
    """Per section, re-centred; sections without map data = typical (50)."""
    if active_places_analysis.get("data_unavailable"):
        return [50.0] * SECTION_COUNT
    segments = active_places_analysis.get("activity_segments") or []
    raws = [float(s.get("raw_activity_score", s.get("activity_score", 0.0))) for s in segments]
    if not raws:
        raws = [float(active_places_analysis.get("raw_route_activity_score")
                      or active_places_analysis.get("route_activity_score") or 0.0)] * SECTION_COUNT
    if len(raws) != SECTION_COUNT:
        raws = [raws[min(len(raws) - 1, int(i * len(raws) / SECTION_COUNT))] for i in range(SECTION_COUNT)]
    out = [recentre_activity(r, expected) for r in raws]
    for index in active_places_analysis.get("unavailable_sections") or []:
        if 0 <= index < SECTION_COUNT:
            out[index] = 50.0
    return out


def activity_coverage(active_places_analysis: dict) -> float:
    """0-100: share of places with known opening hours (no places = nothing to know),
    times the share of the route whose map data loaded."""
    if active_places_analysis.get("data_unavailable"):
        return 0.0
    total = int(active_places_analysis.get("total_relevant_places") or 0)
    known = int(active_places_analysis.get("places_with_opening_hours_count") or 0)
    hours = 100.0 * known / total if total else 100.0
    missing = len(active_places_analysis.get("unavailable_sections") or [])
    return hours * (SECTION_COUNT - missing) / SECTION_COUNT


def confidence_factor(lighting_pct: float, activity_pct: float) -> float:
    return round(max(0.25, min(1.0, (0.6 * lighting_pct + 0.4 * activity_pct) / 100.0)), 2)


# --------------------------------------------------------------- daylight

def daylight_by_section(route_geometry: Optional[list], departure: datetime,
                        duration_seconds: float, force: Optional[float] = None) -> list[float]:
    if force is not None:
        return [float(force)] * SECTION_COUNT
    if not route_geometry:
        return [0.0] * SECTION_COUNT
    points = list(route_geometry)
    out = []
    for k in range(SECTION_COUNT):
        progress = (k + 0.5) / SECTION_COUNT
        lon, lat = points[min(len(points) - 1, int(progress * len(points)))][:2]
        moment = departure + timedelta(seconds=duration_seconds * progress)
        try:
            out.append(daylight_factor(float(lat), float(lon), moment))
        except (TypeError, ValueError, OverflowError):
            out.append(0.0)
    return out


# --------------------------------------------------------------- raw scores

def raw_sections(*, lighting_analysis: dict, active_places_analysis: dict,
                 social_context_analysis: Optional[dict], departure: datetime,
                 duration_seconds: float, route_geometry: Optional[list],
                 tier: str, expected_activity: Optional[float],
                 force_daylight: Optional[float] = None) -> dict[str, Any]:
    """Ten raw section scores (before calibration), with and without reports."""
    expected_light = expected_lighting(tier)
    expected_act = EXPECTED_ACTIVITY_DAY if expected_activity is None else float(expected_activity)
    light = lighting_sections(lighting_analysis, expected_light)
    activity = activity_sections(active_places_analysis, expected_act)
    daylight = daylight_by_section(route_geometry, departure, duration_seconds, force_daylight)
    local = (social_context_analysis or {}).get("section_local") or []
    sections = []
    for k in range(SECTION_COUNT):
        l_share = 1.0 - (1.0 - DAYLIGHT_LIGHTING_SHARE) * daylight[k]
        a_share = 1.0 - (1.0 - DAYLIGHT_ACTIVITY_SHARE) * daylight[k]
        eff_light = expected_light + (light["lighting"][k] - expected_light) * l_share
        eff_act = 50.0 + (activity[k] - 50.0) * a_share
        base = LIGHTING_WEIGHT * eff_light + ACTIVITY_WEIGHT * eff_act
        raw = base
        if k < len(local):
            weight = float(local[k].get("weight", 0.0))
            target = float(local[k].get("target", 50.0))
            raw = _clamp(base + weight * (target - base))
        sections.append({
            "lighting": light["lighting"][k], "activity": activity[k], "daylight": daylight[k],
            "lit_share": light["lit_share"][k], "unlit_share": light["unlit_share"][k],
            "no_data_share": light["no_data_share"][k],
            "raw_before_reports": base, "raw": raw,
        })
    return {
        "sections": sections,
        "raw": sum(s["raw"] for s in sections) / SECTION_COUNT,
        "raw_before_reports": sum(s["raw_before_reports"] for s in sections) / SECTION_COUNT,
        "daylight": sum(daylight) / SECTION_COUNT,
        "lit_share": sum(s["lit_share"] for s in sections) / SECTION_COUNT,
        "unlit_share": sum(s["unlit_share"] for s in sections) / SECTION_COUNT,
        "no_data_share": sum(s["no_data_share"] for s in sections) / SECTION_COUNT,
    }


# --------------------------------------------------------------- calibration

def curve(raw: float, centre: float, factor: float = 1.0) -> float:
    score = 100.0 / (1.0 + math.exp(-(raw - centre) / CURVE_SCALE))
    return 50.0 + (score - 50.0) * factor


def shown_score(raw: float, raw_before_reports: float, centre: float, factor: float,
                daylight: float, lit_share: float) -> tuple[float, bool]:
    """The displayed score, and whether reports changed it.

    Same mapping for routes and sections. Reports widen the range only when
    they actually change the score; in daylight reports alone can't take a
    score below 45; at night nothing is green without lighting evidence on
    at least half of it.
    """
    with_reports = curve(raw, centre, factor)
    without = curve(raw_before_reports, centre, factor)
    reports_changed = abs(with_reports - without) >= REPORT_CHANGE_POINTS
    low, high = RANGE_WITH_REPORTS if reports_changed else RANGE_PLAIN
    score = _clamp(with_reports, low, high)
    if reports_changed and period_of(daylight) == "day":
        floor = min(DAY_REPORT_FLOOR, _clamp(without, *RANGE_PLAIN))
        score = max(score, floor)
    if period_of(daylight) == "night" and lit_share < NIGHT_GREEN_MIN_LIT_SHARE:
        score = min(score, NIGHT_MAX_WITHOUT_LIGHT)
    return round(score, 1), reports_changed


# --------------------------------------------------------------- centre

def centre_for_request(*, tier: str, neighbourhood: Optional[dict],
                       history_centre: Optional[dict]) -> dict[str, Any]:
    """What shows as 50 for every candidate route of one request (B.1)."""
    if neighbourhood and neighbourhood.get("area_center_v2") is not None:
        return {"centre": float(neighbourhood["area_center_v2"]), "source": "neighbourhood",
                "expected_activity": neighbourhood.get("expected_activity_day"), "tier": tier}
    if history_centre and history_centre.get("trips", 0) >= HISTORY_MIN_TRIPS:
        return {"centre": float(history_centre["centre"]), "source": "city_history",
                "trips": history_centre["trips"], "expected_activity": None, "tier": tier}
    return {"centre": default_centre(tier), "source": "default", "expected_activity": None, "tier": tier}


_history_cache: dict[str, tuple[float, Optional[dict]]] = {}
_history_lock = threading.Lock()
HISTORY_CACHE_SECONDS = 600


def history_centre_from_records(records: list[dict], tier: str) -> Optional[dict]:
    """Median version-2 daytime raw (default expected activity, before reports) per trip."""
    values = []
    for record in records:
        # raw_v2_history is computed with the version-2 formula under both
        # versions (recorded since Release B was deployed), so all such
        # records count; older records without it are ignored.
        if record.get("period") != "day":
            continue
        raws = [r.get("raw_v2_history") for r in record.get("routes") or []
                if r.get("raw_v2_history") is not None and r.get("tier_v2", tier) == tier]
        if raws:
            values.append(statistics.median(raws))
    if not values:
        return None
    return {"centre": round(statistics.median(values), 1), "trips": len(values)}


def load_history_centre(cell: str, tier: str) -> Optional[dict]:
    """Best effort: the cell's v2 history, cached 10 min; None on any error."""
    key = f"{cell}:{tier}"
    with _history_lock:
        cached = _history_cache.get(key)
        if cached and time.time() - cached[0] < HISTORY_CACHE_SECONDS:
            return cached[1]
    result = None
    try:
        import score_diagnostics
        import tile_cache
        found, data = tile_cache.STORE.storage_get_strict(score_diagnostics._history_path(cell))
        if found and data:
            result = history_centre_from_records(list(data.get("records") or []), tier)
    except Exception:  # noqa: BLE001
        result = None
    with _history_lock:
        _history_cache[key] = (time.time(), result)
        while len(_history_cache) > 300:
            _history_cache.pop(next(iter(_history_cache)))
    return result


# --------------------------------------------------------------- one route

def score_route(*, lighting_analysis: dict, active_places_analysis: dict,
                social_context_analysis: dict, departure: datetime, duration_seconds: float,
                route_geometry: list, centre: dict) -> dict[str, Any]:
    """Shown route and section scores plus the extra v2 fields."""
    tier = centre["tier"]
    raw = raw_sections(
        lighting_analysis=lighting_analysis, active_places_analysis=active_places_analysis,
        social_context_analysis=social_context_analysis, departure=departure,
        duration_seconds=duration_seconds, route_geometry=route_geometry,
        tier=tier, expected_activity=centre.get("expected_activity"))
    # What the v2 history stores: default expected activity, before reports (B.11).
    history = raw_sections(
        lighting_analysis=lighting_analysis, active_places_analysis=active_places_analysis,
        social_context_analysis=None, departure=departure, duration_seconds=duration_seconds,
        route_geometry=route_geometry, tier=tier, expected_activity=None)
    light_pct = lighting_coverage(lighting_analysis)
    act_pct = activity_coverage(active_places_analysis)
    factor = confidence_factor(light_pct, act_pct)
    c = centre["centre"]

    sections = []
    any_reports = False
    for s in raw["sections"]:
        shown, changed = shown_score(s["raw"], s["raw_before_reports"], c, factor,
                                     s["daylight"], s["lit_share"])
        any_reports = any_reports or changed
        sections.append({**s, "shown": shown})
    route_shown, route_changed = shown_score(raw["raw"], raw["raw_before_reports"], c, factor,
                                             raw["daylight"], raw["lit_share"])
    # Labels are decided on the score before the confidence pull (B.10).
    before_conf, _ = shown_score(raw["raw"], raw["raw_before_reports"], c, 1.0,
                                 raw["daylight"], raw["lit_share"])
    return {
        "route_shown": route_shown,
        "score_before_confidence": before_conf,
        "sections": sections,
        "raw": round(raw["raw"], 1),
        "raw_before_reports": round(raw["raw_before_reports"], 1),
        "raw_history": round(history["raw_before_reports"], 1),
        "has_score_changing_reports": route_changed or any_reports,
        "daylight": round(raw["daylight"], 2),
        "period": period_of(raw["daylight"]),
        "lit_share": raw["lit_share"],
        "unlit_share": raw["unlit_share"],
        "no_data_share": raw["no_data_share"],
        "confidence": {"factor": factor, "lighting_coverage_pct": round(light_pct),
                       "activity_coverage_pct": round(act_pct)},
        "rough_guide": factor < ROUGH_GUIDE_BELOW,
    }


def night_facts(lighting_analysis: dict, active_places_analysis: dict,
                period: Optional[str] = None) -> dict[str, Any]:
    """Plain facts for after dark, kept apart from the score (B.7). Score-neutral."""
    samples = lighting_analysis.get("sample_results") or []
    n = len(samples) or 1
    unlit = sum(1 for s in samples if _sample_evidence(s)[2])
    no_data = sum(1 for s in samples if not _sample_evidence(s)[0])
    lit = sum(1 for s in samples if _sample_evidence(s)[1])
    facts = {
        "mapped_unlit_pct": round(100 * unlit / n) if samples else None,
        "no_lighting_data_pct": round(100 * no_data / n) if samples else None,
        "lit_evidence_pct": round(100 * lit / n) if samples else None,
        "open_places": int(active_places_analysis.get("confirmed_open_count") or 0)
        + int(active_places_analysis.get("estimated_open_count") or 0),
    }
    if period:
        facts["period"] = period
    return facts


# --------------------------------------------------------------- labels

def assign_route_labels(routes: list[dict[str, Any]]) -> dict[str, Any]:
    """Version 2 labels (B.10). Same keys as street_scoring.assign_route_labels,
    plus routes_similar, default_reason and best_rated_route_id.

    Each route: route_id, route_value_score, estimated_time_minutes and, from
    version 2 scoring, score_before_confidence, rough_guide, period,
    weakest_section_score, unlit_share.
    """
    empty = {"labels_by_route_id": {}, "safest_route_id": None, "fastest_route_id": None,
             "balanced_route_id": None, "default_route_id": None,
             "best_rated_route_id": None, "routes_similar": False, "default_reason": None}
    if not routes:
        return empty

    def score(r):
        return float(r.get("score_before_confidence", r["route_value_score"]))

    labels: dict[str, list[str]] = {r["route_id"]: [] for r in routes}
    fastest = min(routes, key=lambda r: (r["estimated_time_minutes"], -score(r)))
    labels[fastest["route_id"]].append("fastest")

    if len(routes) == 1:
        only = routes[0]
        return {**empty, "labels_by_route_id": labels, "fastest_route_id": only["route_id"],
                "default_route_id": only["route_id"], "default_reason": "only_route"}

    eligible = [r for r in routes if not r.get("rough_guide")]
    ranked = sorted(eligible or routes, key=lambda r: (-score(r), r["estimated_time_minutes"]))
    top = ranked[0]
    others = [r for r in routes if r["route_id"] != top["route_id"]]
    lead = score(top) - max(score(r) for r in others)
    best = top if (eligible and lead >= LABEL_MIN_LEAD) else None

    night = any(r.get("period") == "night" for r in routes)
    night_pick = None
    if best is None and night:
        # At night, similar averages can hide a much weaker stretch or more
        # mapped-unlit length: then the other route is not "similar".
        def weakness(r):
            return float(r.get("weakest_section_score", score(r)))
        strongest = max(routes, key=lambda r: (weakness(r), -float(r.get("unlit_share", 0.0))))
        for r in routes:
            if r["route_id"] == strongest["route_id"]:
                continue
            gap = weakness(strongest) - weakness(r)
            unlit_gap = 100.0 * (float(r.get("unlit_share", 0.0)) - float(strongest.get("unlit_share", 0.0)))
            if gap >= NIGHT_WEAKEST_GAP or unlit_gap >= NIGHT_UNLIT_GAP_PCT:
                night_pick = strongest
                break

    result = {**empty, "labels_by_route_id": labels, "fastest_route_id": fastest["route_id"]}
    if best is not None:
        labels[best["route_id"]].append("safest")
        result.update(safest_route_id=best["route_id"], best_rated_route_id=best["route_id"],
                      default_route_id=best["route_id"], default_reason="best_rated")
    elif night_pick is not None:
        result.update(default_route_id=night_pick["route_id"], default_reason="no_weak_stretch_at_night")
    else:
        result.update(routes_similar=True, default_route_id=fastest["route_id"],
                      default_reason="routes_similar_fastest")

    # Balanced: only when a best-rated route exists and another route is a real
    # middle ground (better than the fastest, quicker than the best-rated).
    if best is not None and best["route_id"] != fastest["route_id"]:
        middle = [r for r in routes
                  if r["route_id"] not in (best["route_id"], fastest["route_id"])
                  and r["estimated_time_minutes"] < best["estimated_time_minutes"]
                  and score(r) >= score(fastest) + LABEL_MIN_LEAD]
        if middle:
            pick = max(middle, key=lambda r: (score(r), -r["estimated_time_minutes"]))
            labels[pick["route_id"]].append("balanced")
            result["balanced_route_id"] = pick["route_id"]
    result["method_note"] = (
        "Version 2: a route is 'best rated' only with a lead of 5 or more points and enough data; "
        "otherwise the routes count as similar and the fastest is selected, except at night when "
        "one route avoids a much weaker or more unlit stretch."
    )
    return result
