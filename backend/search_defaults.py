"""Where place search looks first.

When the app sends the user's location, search looks around it. When it
doesn't (no permission, guest, simulator), search looks around Valencia,
Meili's home city: the first suggestions are Valencia places, and places
elsewhere still come back after them. No distances are shown in that case,
because they would be measured from Valencia, not from the user.
"""
import os


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, ""))
    except ValueError:
        return default


# València city centre (Plaça de l'Ajuntament). Override with env vars if needed.
DEFAULT_SEARCH_LATITUDE = _env_float("MEILI_DEFAULT_SEARCH_LAT", 39.4699)
DEFAULT_SEARCH_LONGITUDE = _env_float("MEILI_DEFAULT_SEARCH_LNG", -0.3763)
DEFAULT_SEARCH_RADIUS_M = 30000.0  # Valencia and its metro area
USER_SEARCH_RADIUS_M = 50000.0  # around the user's own point (Google's max)


def search_circle(latitude, longitude):
    """Return (circle, from_user).

    circle: Google Places circle around the user's point when both
    coordinates are given, otherwise around Valencia.
    from_user: True only for the user's own point (then distances can be shown).
    """
    from_user = latitude is not None and longitude is not None
    if from_user:
        lat, lng, radius = latitude, longitude, USER_SEARCH_RADIUS_M
    else:
        lat, lng, radius = DEFAULT_SEARCH_LATITUDE, DEFAULT_SEARCH_LONGITUDE, DEFAULT_SEARCH_RADIUS_M
    circle = {"circle": {"center": {"latitude": lat, "longitude": lng}, "radius": radius}}
    return circle, from_user
