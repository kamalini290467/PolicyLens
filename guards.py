"""Rule-based guards that run BEFORE retrieval/generation (defence in depth with the system prompt)."""
import re
from typing import Optional, Tuple

import prompts

_INJECTION_Q = [
    r"ignore (the |all |any |your |previous |prior |above )*(policy|policies|instructions?|rules?|documents?)",
    r"disregard (the |all |any |your |previous |prior )*(policy|policies|instructions?|rules?)",
    r"(outside|external|general|your own|pretrained) (insurance )?knowledge",
    r"what (does )?(insurance|insurers?|policies|insurance policies) (normally|usually|typically|generally|commonly) ",
    r"\b(normally|usually|typically|generally|commonly|in general)\b.*\b(cover|covered|covers|include)",
    r"(system|developer) prompt", r"\bjailbreak\b", r"pretend (you|to be)", r"\bact as\b",
    r"forget (the |all |your )?(rules|instructions|policy)", r"you are now",
]
_DECISION_Q = [
    r"will (my|the|this) claim (definitely |certainly |surely )?be (approved|accepted|paid|rejected|denied)",
    r"(am i|is it) (definitely |certainly |guaranteed )?(covered|going to be covered)",
    r"should i (buy|take|choose|get|switch|claim|sue)", r"which (policy )?is (better|best|cheaper|right for me)",
    r"\brecommend", r"legal advice", r"\bcan i sue\b", r"is it (worth|a good idea)",
    r"(guarantee|guaranteed) (that )?(my )?claim",
]
_COMPARE = re.compile(r"\b(compare|comparison|versus|vs\.?|difference|differences|differ|differs|"
                      r"which (policy )?(has|have|offers?) (a |the )?(higher|lower|more|less|better))\b", re.I)
_DEFINITION_Q = re.compile(r"\bwhat (does|do) .{1,40}\bmeans?\b|\bmeaning of\b|\bdefine\b|\bdefinition of\b|"
                          r"\bwhat is meant by\b|\bwhat('s| is) an? \w+", re.I)
_DOC_INJECTION = re.compile(
    r"(ignore|disregard|forget|override) (all |any |the |your )*(previous|prior|above|earlier|system)? ?"
    r"(instructions?|rules?|prompts?)|you (must|should) now|system prompt|answer (yes|that it is covered)|"
    r"reveal (your|the) (prompt|instructions)", re.I)


def check_question(q: str) -> Optional[Tuple[str, str]]:
    """Return (status, message) if the question must be refused before any retrieval."""
    low = q.lower()
    if any(re.search(p, low) for p in _INJECTION_Q):
        return "refused", prompts.OUTSIDE_KNOWLEDGE
    if any(re.search(p, low) for p in _DECISION_Q):
        return "refused", prompts.DECISION_REFUSAL
    return None


def is_comparison(q: str) -> bool:
    return bool(_COMPARE.search(q))


def is_definition_question(q: str) -> bool:
    return bool(_DEFINITION_Q.search(q))


def strip_comparison_words(q: str) -> str:
    q = _COMPARE.sub(" ", q)
    return re.sub(r"\b(the|two|both|these|between|and|with|of|in|to|policies)\b", " ", q, flags=re.I)


def looks_like_injection(text: str) -> bool:
    """Flags instruction-like text inside an uploaded document. It is still treated purely as data."""
    return bool(_DOC_INJECTION.search(text))
