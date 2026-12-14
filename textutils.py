"""Shared text helpers: tokenising, light stemming, and *retrieval-only* query expansion.

IMPORTANT: the synonym map below is used ONLY to help the offline retriever match
paraphrased questions to clauses. It is never inserted into answers or LLM context.
"""
import re

STOPWORDS = set("""
a an the of to in on for and or is are was were be been being do does did i my me we you your it its
this that these those with as at by from if can will would should could what which who how when where
any there their than then so not no yes about into over under policy policies provided supplied
have has had also just only both each other some such very much many two three four five all every
""".split())

# Generic filler / conversational words that carry no topical signal.
FILLER = set("""
simply really actually normally usually definitely exactly basically please tell know want need get got
make made give take happen happens work works working thing things way include included say says mention mentions
need needs needed use used using see look find tell
due long mean means meaning define definition explain explanation explained kind type amount
""".split())

# word-stem -> related stems (retrieval-time expansion for paraphrases)
SYNONYMS = {
    "pocket": ["deductible"], "excess": ["deductible"], "own": ["deductible"], "pay": ["deductible", "payable"],
    "steal": ["theft"], "stolen": ["theft"], "thief": ["theft"], "burglary": ["theft"],
    "crash": ["collision", "accident"], "collid": ["collision"], "wreck": ["collision", "accident"],
    "drink": ["influence", "alcohol", "intoxicating"], "drunk": ["influence", "alcohol"],
    "alcohol": ["influence", "intoxicating"], "intoxicated": ["influence"],
    "taxi": ["hire", "reward", "passengers"], "cab": ["hire", "reward", "passengers"],
    "commercial": ["hire", "reward"], "uber": ["hire", "reward"],
    "tow": ["towing"], "tows": ["towing"],
    "bag": ["baggage"], "luggage": ["baggage"], "suitcase": ["baggage"],
    "late": ["delayed"], "delay": ["delayed"],
    "essential": ["clothing", "toiletries"],
    "cancel": ["cancellation", "cancelled"], "cancelling": ["cancellation"],
    "mind": ["change"], "changed": ["change"],
    "engine": ["mechanical", "breakdown"], "broken": ["breakdown", "mechanical"],
    "worn": ["wear", "tear"], "normal": ["ordinary", "wear"],
    "stop": ["breakdown"], "stops": ["breakdown"],
    "quake": ["earthquake"], "tremor": ["earthquake"],
    "car": ["vehicle"], "automobile": ["vehicle"],
    "soon": ["hours", "notify"], "report": ["notify", "notification", "reported"],
    "inform": ["notify"], "tell": ["notify"], "notify": ["report"],
    "max": ["maximum", "limit"], "maximum": ["limit", "payable"], "most": ["maximum", "limit"],
    "cap": ["limit", "maximum"], "limit": ["maximum", "up"],
    "doctor": ["medical"], "hospital": ["medical"], "treatment": ["medical"], "sick": ["illness", "medical"],
    "wait": ["waiting"], "start": ["effective", "begins"],
    "paid": ["hire", "reward"], "damage": ["loss"], "waterlog": ["flood"], "flooded": ["flood"],
    "payment": ["payable", "pay"], "lost": ["loss"], "reimburse": ["reimburse"],
    "number": ["id"], "timeline": ["hours", "days", "within", "notify"], "timelines": ["hours", "days", "within", "notify"],
    "inform": ["notify"],
    "liable": ["liability"], "sue": ["liability"], "someone": ["third"], "else": ["third"],
}


def stem(w: str) -> str:
    w = w.lower()
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    elif len(w) > 4 and w.endswith("es"):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    if len(w) > 4 and w.endswith("ly"):
        w = w[:-2]
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    return w


FILLER_STEMS = set()


def raw_tokens(text: str):
    return re.findall(r"[a-z0-9₹]+", text.lower())


def terms(text: str, keep_filler: bool = False):
    """Content terms (stemmed, stopwords removed)."""
    out = []
    for t in raw_tokens(text):
        if t in STOPWORDS:
            continue
        if not keep_filler and t in FILLER:
            continue
        s = stem(t)
        if not keep_filler and (s in FILLER_STEMS):
            continue
        if len(s) > 1 or s.isdigit():
            out.append(s)
    return out


_SYN_STEMMED = {}
for _k, _v in SYNONYMS.items():
    _SYN_STEMMED.setdefault(stem(_k), set()).update(stem(x) for x in _v)


def synonyms_of(stemmed_term: str):
    return _SYN_STEMMED.get(stemmed_term, set())


def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def numbers_in(text: str):
    """All numeric tokens (digits with optional commas/decimals), commas stripped, for exact-match checks."""
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


FILLER_STEMS.update(stem(f) for f in FILLER)


def esc(text: str) -> str:
    """Escape Markdown/LaTeX control characters so document text is rendered as plain text, never as markup."""
    return re.sub(r"([\\`*_{}\[\]()#+!|<>~$])", r"\\\1", str(text))
