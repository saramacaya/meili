"""What Meili may say about a place (Sara, 20 Nov 2026).

Findings never talk about people or graphic details. A finding that refers
to a group of people (nationality, ethnicity, religion, migrants, homeless
people, ...), to a person (victim, age, "a woman", "a man") or that has graphic
details (deaths, injuries, weapons, blood) KEEPS counting for the score, but
the app shows a neutral sentence instead of its text.

Used when findings are gathered, when stored findings are loaded, and on every
summary shown in the app (social_context_analysis).
"""

from __future__ import annotations

import re

_GROUP_REFERENCE = re.compile(
    r"\b(migrants?|immigrants?|immigration|refugees?|asylum|foreigners?|foreign nationals?|nationalit\w*"
    r"|ethnic\w*|racial\w*|race|roma|gypsy|gypsies|gitan[oa]s?|moros?|africans?|arabs?|latin[oa]s?"
    r"|north africans?|maghreb\w*|muslims?|islam\w*|jews?|jewish|christians?|religio\w*"
    r"|homeless\w*|rough sleepers?|beggars?|squatters?|okupas?|drug addicts?|addicts?|junkies?"
    r"|prostitutes?|sex workers?|inmigrantes?|extranjer[oa]s?|sin ?techo|mendig[oa]s?"
    r"|nationals of|people from (another|other) countr\w*)\b",
    re.IGNORECASE,
)

_PERSON_OR_GRAPHIC = re.compile(
    r"\b(\d+[- ]year[- ]old|year-old|aged \d+|woman|women|man|men|girls?|boys?|child\w*|kids?|elderly"
    r"|pensioners?|teen\w*|youths?|minors?|victims?|suspects?|perpetrators?|attackers?|stranger"
    r"|blood\w*|bleed\w*|injur\w*|wound\w*|kill\w*|dead|death\w*|died|dies|dying|murder\w*|homicide"
    r"|corpse\w*|bod(y|ies)|knife|knives|machete\w*|guns?|firearms?|shot|shooting|stabb\w*"
    r"|rape\w*|sexual\w*|mutilat\w*|beaten|beating|hospital\w*|ambulance|critical condition)\b",
    re.IGNORECASE,
)

_NEUTRAL = {
    ("negative", "confirmed_incident"): "A local news report describes a safety incident here",
    ("negative", "municipal_data"): "Official figures point to safety concerns here",
    ("negative", "resident_complaint"): "Residents describe safety concerns here",
    ("negative", "perception_only"): "Some people say they feel uneasy walking here",
    ("mixed", None): "People have mixed impressions of walking here",
    ("positive", None): "People describe this area as pleasant to walk in",
}
_WHEN = {"evening": " in the evening", "late_night": " at night", "night": " at night",
         "weekend": " at weekends", "daytime": " during the day"}


def has_group_reference(text: str | None) -> bool:
    return bool(text and _GROUP_REFERENCE.search(text))


def mentions_person_or_graphic(text: str | None) -> bool:
    return bool(text and _PERSON_OR_GRAPHIC.search(text))


def neutral_summary(sentiment: str | None, evidence_tier: str | None,
                    time_context: str | None = None) -> str:
    sentiment = (sentiment or "negative").lower()
    text = (_NEUTRAL.get((sentiment, evidence_tier)) or _NEUTRAL.get((sentiment, None))
            or _NEUTRAL[("negative", "resident_complaint")])
    return text + _WHEN.get((time_context or "").lower(), "") + "."


def public_summary(text: str | None, sentiment: str | None = None,
                   evidence_tier: str | None = None, time_context: str | None = None) -> str | None:
    """The text the app may show: the finding itself, or a neutral sentence
    when it mentions people or graphic details (or a group of people)."""
    if not text:
        return text
    if has_group_reference(text) or mentions_person_or_graphic(text):
        return neutral_summary(sentiment, evidence_tier, time_context)
    return text
