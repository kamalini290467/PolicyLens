"""Answer stage.

Two modes, both strictly grounded in the retrieved clauses:
  * extractive (default, no API key): the answer is assembled from retrieved clause text + metadata.
  * LLM (optional Gemini/OpenAI): the LLM rewrites ONLY the retrieved excerpts into plain language.
    Its output is then VERIFIED (numbers, clause ids, verbatim excerpt) and discarded in favour of the
    extractive answer if any check fails.
Comparisons and numeric differences are computed in code, never by the LLM.
"""
import json
import os
import re
from dataclasses import dataclass, field
from typing import List, Optional

import requests

import config
import prompts
from glossary import glossary_for
from textutils import esc, normalize_ws, numbers_in, terms


@dataclass
class Answer:
    status: str                       # answered | comparison | not_found | insufficient | refused | offtopic | retrieval_error | error
    text: str
    sources: List[dict] = field(default_factory=list)
    excerpts: List[dict] = field(default_factory=list)
    grounded: bool = False
    mode: str = "none"                # extractive | llm | none
    glossary: List[dict] = field(default_factory=list)
    comparison: Optional[dict] = None
    notes: List[str] = field(default_factory=list)
    detail: str = ""

    def source_summary(self) -> str:
        return "; ".join(f"{s['policy_title']} §{s['section_number']} Cl.{s['clause_number']} {s['clause_title']}"
                         for s in self.sources)


# ----------------------------------------------------------------------------- helpers
def format_inr(n: int) -> str:
    s = str(abs(int(n)))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts + [tail])
    return "₹" + s


def amounts(text: str) -> List[int]:
    return [int(a.replace(",", "")) for a in re.findall(r"₹\s?([\d,]+)", text)]


def source_dict(h) -> dict:
    c = h.chunk
    return {"policy_title": c.policy_title, "policy_id": c.policy_id, "section_number": c.section_number,
            "section_title": c.section_title, "clause_number": c.clause_number, "clause_title": c.clause_title,
            "effective_date": c.effective_date, "category": c.category, "relevance": round(h.relevance, 3)}


def best_excerpt(chunk, question: str, max_chars: int = 300) -> str:
    """A short VERBATIM passage from the clause (best-matching sentence if the clause is long)."""
    text = chunk.source_text
    if len(text) <= max_chars:
        return text
    sentences = [s.strip() for s in re.split(r"(?<=[.;])\s+", text) if s.strip()]
    q = set(terms(question))
    best = max(sentences, key=lambda s: len(q & set(terms(s))))
    return best[:max_chars]


_CAT_LABEL = {"coverage": "a coverage clause", "exclusion": "an exclusion", "deductible": "a deductible clause",
              "duty": "a claim-duty clause", "definition": "a definition", "limit": "a limits clause",
              "effective_date": "an effective-date clause", "header": "the policy details",
              "other": "a clause"}
_NEGATION = re.compile(r"\b(do not|does not|no [a-z ]{0,40}payable|not payable|will not|must not|cannot)\b", re.I)


def describe_chunk(chunk) -> str:
    c = chunk
    if c.category == "header":
        return f"**{esc(c.policy_title)}** — policy details as stated in the document: {esc(c.source_text)}"
    label = _CAT_LABEL.get(c.category, "a clause")
    s = f"**{esc(c.policy_title)}**, Clause {esc(c.clause_number)} ({esc(c.clause_title)}) is {label}."
    amts = re.findall(r"₹\s?[\d,]+", c.source_text)
    times = re.findall(r"\b\d+\s*(?:hours?|days?|%)", c.source_text)
    facts = list(dict.fromkeys(amts + times))
    if facts:
        s += " Figures stated in the clause: " + ", ".join(facts) + "."
    if _NEGATION.search(c.source_text) and c.category != "exclusion":
        s += " The clause contains a restriction or exclusion — please read the wording below."
    elif c.category == "exclusion":
        s += " The policy states that it does not provide cover for the situation described."
    return s


# ----------------------------------------------------------------------------- LLM client
class LLMClient:
    def __init__(self, provider: str, api_key: str):
        self.provider, self.api_key = provider, api_key

    @property
    def label(self) -> str:
        return {"gemini": f"Gemini ({config.GEMINI_MODEL})", "openai": f"OpenAI ({config.OPENAI_MODEL})"}[self.provider]

    def complete(self, system: str, user: str) -> str:
        if self.provider == "gemini":
            url = (f"https://generativelanguage.googleapis.com/v1beta/models/{config.GEMINI_MODEL}:generateContent")
            r = requests.post(url, params={"key": self.api_key}, timeout=config.LLM_TIMEOUT, json={
                "system_instruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}})
            r.raise_for_status()
            return r.json()["candidates"][0]["content"]["parts"][0]["text"]
        r = requests.post("https://api.openai.com/v1/chat/completions", timeout=config.LLM_TIMEOUT,
                          headers={"Authorization": f"Bearer {self.api_key}"},
                          json={"model": config.OPENAI_MODEL, "temperature": 0,
                                "response_format": {"type": "json_object"},
                                "messages": [{"role": "system", "content": system},
                                             {"role": "user", "content": user}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


def get_llm(provider: str = None, api_key: str = None) -> Optional[LLMClient]:
    provider = (provider or config.LLM_PROVIDER).lower()
    if provider == "none":
        return None
    gem = api_key if provider == "gemini" and api_key else os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    oai = api_key if provider == "openai" and api_key else os.getenv("OPENAI_API_KEY")
    if provider == "gemini" and gem:
        return LLMClient("gemini", gem)
    if provider == "openai" and oai:
        return LLMClient("openai", oai)
    if provider == "auto":
        if gem:
            return LLMClient("gemini", gem)
        if oai:
            return LLMClient("openai", oai)
    return None


# ----------------------------------------------------------------------------- generators
def extractive_answer(question: str, hits) -> Answer:
    lines = [describe_chunk(h.chunk) for h in hits]
    text = lines[0] if len(lines) == 1 else "The following clauses are the most relevant to your question:\n\n" + \
        "\n".join(f"- {l}" for l in lines)
    return Answer(
        status="answered", text=text, mode="extractive", grounded=True,
        sources=[source_dict(h) for h in hits],
        excerpts=[{"label": f"{h.chunk.policy_title} · Clause {h.chunk.clause_number}",
                   "quote": best_excerpt(h.chunk, question)} for h in hits])


def _parse_json(raw: str) -> dict:
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    return json.loads(raw)


def llm_answer(llm: LLMClient, question: str, hits) -> Optional[Answer]:
    """Return a verified LLM answer, or None to fall back to extractive (never an unverified answer)."""
    try:
        data = _parse_json(llm.complete(prompts.SYSTEM_PROMPT, prompts.build_user_prompt(question, hits)))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    if not data.get("supported", False):
        return Answer(status="not_found", text=prompts.NOT_FOUND, detail=prompts.NOT_FOUND_DETAIL, mode="llm")
    answer = str(data.get("answer", "")).strip()
    if not answer or answer.lower().startswith("not found in the provided policy"):
        return Answer(status="not_found", text=prompts.NOT_FOUND, detail=prompts.NOT_FOUND_DETAIL, mode="llm")

    context = " ".join(f"{h.chunk.uid} {h.chunk.clause_number} {h.chunk.section_number} {h.chunk.effective_date} "
                       f"{h.chunk.policy_id} {h.chunk.source_text}" for h in hits)
    # --- verification 1: every number in the answer must appear in the retrieved context
    if not numbers_in(answer) <= numbers_in(context):
        return None
    # --- verification 2: cited clauses must be among the retrieved ones
    by_uid = {h.chunk.uid: h for h in hits}
    used = [by_uid[u] for u in data.get("clauses_used", []) if u in by_uid]
    if not used:
        return None
    # --- verification 3: excerpt must be copied verbatim from a retrieved clause (else use extractive excerpt)
    excerpts = []
    q = normalize_ws(str(data.get("excerpt", ""))).strip(" \"'")
    for h in used:
        if q and len(q) >= 8 and q.lower() in normalize_ws(h.chunk.source_text).lower():
            excerpts.append({"label": f"{h.chunk.policy_title} · Clause {h.chunk.clause_number}", "quote": q})
            q = ""
            break
    if not excerpts:
        h = used[0]
        excerpts.append({"label": f"{h.chunk.policy_title} · Clause {h.chunk.clause_number}",
                         "quote": best_excerpt(h.chunk, question)})
    return Answer(status="answered", text=answer, mode="llm", grounded=True,
                  sources=[source_dict(h) for h in used], excerpts=excerpts)


def generate_answer(question: str, hits, llm: Optional[LLMClient], all_chunks) -> Answer:
    ans = None
    notes = []
    if llm is not None:
        ans = llm_answer(llm, question, hits)
        if ans is None:
            notes.append("The language model's output failed verification, so the answer below is taken "
                         "directly from the retrieved clauses.")
    if ans is None:
        ans = extractive_answer(question, hits)
    ans.notes += notes
    if ans.status == "answered":
        used_hits = [h for h in hits if h.chunk.uid in {f"{s['policy_id']}:{s['clause_number']}" for s in ans.sources}]
        ans.glossary = glossary_for(used_hits or hits, all_chunks)
    return ans


# ----------------------------------------------------------------------------- comparison
def build_comparison(topic: str, per_policy: dict, policy_titles: dict) -> Answer:
    """per_policy: {policy_id: [Hit, ...]} best-first. Pure retrieval + arithmetic; no LLM involved."""
    rows, sources, excerpts = [], [], []
    for pid, hits in per_policy.items():
        if not hits:
            rows.append({"policy_title": policy_titles[pid], "found": False})
            continue
        c = hits[0].chunk
        rows.append({"policy_title": c.policy_title, "found": True, "section": c.section_number,
                     "clause": c.clause_number, "clause_title": c.clause_title,
                     "text": best_excerpt(c, topic, 260), "amounts": amounts(c.source_text),
                     "also": [{"clause": h.chunk.clause_number, "clause_title": h.chunk.clause_title,
                               "text": best_excerpt(h.chunk, topic, 200)} for h in hits[1:]]})
        for h in hits:
            sources.append(source_dict(h))
        excerpts.append({"label": f"{c.policy_title} · Clause {c.clause_number}", "quote": best_excerpt(c, topic)})
    found = [r for r in rows if r["found"]]
    if not found:
        return Answer(status="not_found", text=prompts.NOT_FOUND, detail=prompts.NOT_FOUND_DETAIL)
    diff = ""
    if len(found) == 2 and all(len(r["amounts"]) == 1 for r in found):
        a, b = found
        pair = f"Comparing Clause {a['clause']} ({a['policy_title']}) with Clause {b['clause']} ({b['policy_title']}): "
        if a["amounts"][0] == b["amounts"][0]:
            diff = pair + f"both state the same amount ({format_inr(a['amounts'][0])})."
        else:
            hi, lo = (a, b) if a["amounts"][0] > b["amounts"][0] else (b, a)
            d = hi["amounts"][0] - lo["amounts"][0]
            diff = pair + (f"the amount in {hi['policy_title']} ({format_inr(hi['amounts'][0])}) is "
                           f"{format_inr(d)} higher than in {lo['policy_title']} ({format_inr(lo['amounts'][0])}).")
    elif len(found) >= 2:
        diff = ("The most relevant clause from each policy is shown side by side. A numeric difference is only "
                "calculated when each policy's top clause states exactly one amount.")
    missing = [r["policy_title"] for r in rows if not r["found"]]
    notes = [f"Not found in the provided policy: {m} (no sufficiently relevant clause)." for m in missing]
    if any(r.get("also") for r in found):
        notes.append("Some policies have more than one relevant clause; the top-ranked clause is used for the "
                     "difference above and the others are listed as 'also relevant'.")
    return Answer(status="comparison", text=diff or "See the clauses below.", mode="extractive", grounded=True,
                  sources=sources, excerpts=excerpts,
                  comparison={"rows": rows, "difference": diff}, notes=notes)
