"""Clause-aware chunking. Every chunk keeps full source metadata so citations are never lost."""
import re
from dataclasses import dataclass, asdict
from typing import List, Tuple

from textutils import normalize_ws

META_RE = re.compile(
    r"^(policy title|policy number|policy id|effective date|policy period|applies to)\s*:\s*(.+)$", re.I)
SECTION_RE = re.compile(r"^(?:section\s+)?(\d+)\s*[.:)\-]\s*([A-Za-z].*)$", re.I)
CLAUSE_RE = re.compile(r"^(\d+\.\d+)[.)]?\s+(\S.*)$")

CATEGORY_RULES = [
    ("exclusion", ("exclusion", "not covered")),
    ("deductible", ("deductible", "excess")),
    ("duty", ("claim dut", "duties", "notification", "obligation")),
    ("definition", ("definition",)),
    ("effective_date", ("effective date", "start of cover")),
    ("limit", ("limit",)),
    ("coverage", ("cover", "benefit", "liability", "assistance")),
]


@dataclass
class Chunk:
    policy_title: str
    policy_id: str
    section_number: str
    section_title: str
    clause_number: str
    clause_title: str
    effective_date: str
    source_text: str
    category: str = "other"
    flagged: bool = False      # instruction-like text detected in the source (still treated as data)

    @property
    def uid(self) -> str:
        return f"{self.policy_id}:{self.clause_number}"

    @property
    def embed_text(self) -> str:
        """Text that gets embedded (adds structural context; the displayed source stays untouched)."""
        return (f"{self.policy_title}. Section {self.section_number} {self.section_title}. "
                f"Clause {self.clause_number} {self.clause_title}. {self.source_text}")

    def to_dict(self):
        return asdict(self)


@dataclass
class PolicyMeta:
    title: str
    policy_id: str
    effective_date: str
    source_name: str
    n_chunks: int = 0
    fictional_label: bool = False


def _match(hay: str):
    for cat, keys in CATEGORY_RULES:
        if any(k in hay for k in keys):
            return cat
    return None


def _category(section_title: str, clause_title: str) -> str:
    """The clause title can flag an exclusion; otherwise the SECTION heading decides (so
    'Definitions > Deductible' is a definition, not a deductible clause)."""
    ct = clause_title.lower()
    if "exclusion" in ct:
        return "exclusion"
    return _match(section_title.lower()) or _match(ct) or "other"


def _clean_line(line: str) -> str:
    line = re.sub(r"^[#>\s]+", "", line.strip())
    return line.replace("**", "").replace("__", "").strip()


def parse_policy(text: str, source_name: str) -> Tuple[PolicyMeta, List[Chunk]]:
    meta = {}
    section_no, section_title = "", ""
    clauses = []          # [section_no, section_title, clause_no, clause_title, [lines]]
    cur = None
    loose_lines = []      # text that isn't under any clause (used for the fallback)
    fictional = "fictional" in text[:600].lower()

    for raw in text.splitlines():
        line = _clean_line(raw)
        if not line or set(line) <= set("*-=_ "):
            continue
        if line.startswith("***") or line.endswith("***"):
            continue
        m = META_RE.match(line)
        if m and cur is None:
            key = m.group(1).lower().replace("policy number", "policy id")
            meta[key] = m.group(2).strip()
            continue
        m = CLAUSE_RE.match(line)
        if m:
            cur = [section_no, section_title, m.group(1), m.group(2).strip(), []]
            clauses.append(cur)
            continue
        m = SECTION_RE.match(line)
        if m and len(line) < 90:
            section_no, section_title = m.group(1), m.group(2).strip()
            cur = None
            continue
        if cur is not None:
            cur[4].append(line)
        else:
            loose_lines.append(line)

    title = meta.get("policy title") or (loose_lines[0] if loose_lines else source_name.rsplit(".", 1)[0])
    pid = meta.get("policy id") or "DOC-" + re.sub(r"[^A-Za-z0-9]+", "", source_name.rsplit(".", 1)[0])[:12].upper()
    eff = meta.get("effective date", "Not stated")

    chunks: List[Chunk] = []
    # Header chunk so questions like "what is the policy number / effective date" are answerable
    header_bits = [f"Policy title: {title}", f"Policy ID: {pid}", f"Effective date: {eff}"]
    for k in ("policy period", "applies to"):
        if k in meta:
            header_bits.append(f"{k.capitalize()}: {meta[k]}")
    chunks.append(Chunk(title, pid, "Header", "Policy details", "0", "Policy Details", eff,
                        ". ".join(header_bits) + ".", "header"))

    for sec_no, sec_title, cl_no, cl_title, body in clauses:
        body_text = normalize_ws(" ".join(body))
        if not body_text:      # clause heading with no body -> nothing to cite
            continue
        chunks.append(Chunk(title, pid, sec_no or "?", sec_title or "Unspecified", cl_no, cl_title, eff,
                            body_text, _category(sec_title, cl_title)))

    if len(chunks) == 1:       # no numbered clauses found -> paragraph fallback (flagged "?")
        paras = [normalize_ws(p) for p in re.split(r"\n\s*\n", text) if len(p.strip()) > 40]
        for i, p in enumerate(paras, 1):
            chunks.append(Chunk(title, pid, "?", "Unstructured text", f"P{i}", f"Paragraph {i}", eff, p))

    if len(chunks) == 1:
        raise ValueError("No usable clauses or paragraphs could be extracted from this document.")

    pm = PolicyMeta(title, pid, eff, source_name, len(chunks), fictional)
    return pm, chunks
