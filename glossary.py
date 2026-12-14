"""Plain-language glossary. Policy-defined meaning is always preferred; otherwise clearly labelled 'general'."""
from typing import List

GENERAL_GLOSSARY = {
    "Deductible": ("The amount you pay yourself before the insurer pays the remaining eligible amount.",
                   ["deductible"]),
    "Exclusion": ("A situation, event, item, or type of loss that the policy does not cover.",
                  ["do not cover", "does not cover", "does not provide cover", "exclusion", "not payable"]),
    "Limit": ("The maximum amount the insurer may pay for a covered claim or benefit.",
              ["up to", "maximum", "limit"]),
    "Waiting period": ("A stated period after the policy begins when a particular benefit is not yet available.",
                       ["waiting period"]),
    "Third-party liability": ("Cover for your legal responsibility if you accidentally injure someone else "
                              "or damage their property.", ["third-party", "third party", "legal liability"]),
    "Insured declared value": ("The stated value of a vehicle used as the maximum payment limit in certain claims.",
                               ["insured declared value"]),
    "Pre-existing condition": ("A health condition for which the traveler had recent advice, diagnosis, "
                               "treatment, or medication before the policy started.", ["pre-existing"]),
    "Claim notification": ("Telling the insurer about an accident, loss, or event that may lead to a claim.",
                           ["notify us", "notification", "must notify"]),
}


def glossary_for(hits, all_chunks) -> List[dict]:
    """Return glossary entries relevant to the retrieved clauses.
    source == 'policy'  -> definition quoted from the same policy's Definitions section
    source == 'general' -> generic glossary text, NOT from the policy (labelled as such in the UI)"""
    out, seen = [], set()
    for h in hits:
        c = h.chunk
        if c.category == "header":
            continue
        blob = f"{c.clause_title} {c.source_text}".lower()
        defs = [d for d in all_chunks if d.policy_id == c.policy_id and d.category == "definition"]
        # 1) terms defined by this very policy
        for d in defs:
            t = d.clause_title.lower()
            if t in blob and d.uid != c.uid and (t, c.policy_id) not in seen:
                seen.add((t, c.policy_id))
                out.append({"term": d.clause_title, "source": "policy", "definition": d.source_text,
                            "label": f"Defined in {c.policy_title}, Clause {d.clause_number}"})
        # 2) general glossary (only if the policy itself does not define the term)
        for term, (text, triggers) in GENERAL_GLOSSARY.items():
            if any(t in blob for t in triggers):
                if any(d.clause_title.lower() == term.lower() for d in defs):
                    continue
                if (term.lower(), "general") in seen:
                    continue
                seen.add((term.lower(), "general"))
                out.append({"term": term, "source": "general", "definition": text,
                            "label": "General glossary definition — not stated in the policy"})
    return out[:4]
