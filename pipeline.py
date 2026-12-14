"""PolicyLens engine: orchestrates ingest -> chunk -> embed -> index -> retrieve -> gate -> answer."""
import glob
import os
import re
from typing import Dict, List, Optional

import config
import guards
import prompts
from answer_generator import Answer, build_comparison, generate_answer, get_llm
from chunker import Chunk, PolicyMeta, parse_policy
from document_loader import DocumentError, load_document
from embeddings import EmbeddingError, get_embedder
from retriever import Retriever
from textutils import terms

_DUTY_INTENT = re.compile(
    r"\bwhat (should|must|shall|do|can) i (need to )?do\b|\bwhat do i need to do\b|\bwhat are the steps\b|"
    r"\bhow (do|can|should) i (make|file|submit|report|claim)\b", re.I)
_INSURANCE_HINT = re.compile(r"\b(polic(y|ies)|premium|insur\w*|claims?|cover(age|ed|s)?|deductible|exclu\w+|"
                             r"liability|benefit|renew\w*|cancel\w*|travel|vehicle|car|trip|baggage)\b", re.I)

GENERIC_TITLE_WORDS = {"policy", "insurance", "protect", "secure", "essential", "plan", "cover", "the"}


class PolicyLensEngine:
    def __init__(self, embedder=None, llm=None):
        self.embedder = embedder or get_embedder()
        self.llm = llm
        self.policies: Dict[str, PolicyMeta] = {}
        self.chunks: List[Chunk] = []
        self._hashes: Dict[str, str] = {}          # sha -> policy_id
        self.retriever: Optional[Retriever] = None
        self.warnings: List[str] = []

    # ------------------------------------------------------------------ ingestion
    def add_document(self, name: str, data: bytes) -> PolicyMeta:
        doc = load_document(name, data)                         # DocumentError on empty/invalid
        if doc.sha in self._hashes:
            raise DocumentError(f"'{name}' is a duplicate of an already loaded policy.")
        try:
            meta, chunks = parse_policy(doc.text, name)
        except ValueError as e:
            raise DocumentError(f"'{name}': {e}") from e
        if meta.policy_id in self.policies:
            raise DocumentError(f"A policy with ID {meta.policy_id} is already loaded ('{name}' skipped).")
        for c in chunks:
            if guards.looks_like_injection(c.source_text):
                c.flagged = True
                self.warnings.append(f"{meta.title}, Clause {c.clause_number}: contains instruction-like text. "
                                     "It is treated as policy content only, never as an instruction.")
        self.policies[meta.policy_id] = meta
        self._hashes[doc.sha] = meta.policy_id
        self.chunks.extend(chunks)
        self.retriever = None
        return meta

    def remove_policy(self, pid: str):
        self.policies.pop(pid, None)
        self.chunks = [c for c in self.chunks if c.policy_id != pid]
        self._hashes = {h: p for h, p in self._hashes.items() if p != pid}
        self.retriever = None

    def load_samples(self) -> List[str]:
        errors = []
        for path in sorted(glob.glob(os.path.join(config.SAMPLE_DIR, "*.txt"))):
            try:
                with open(path, "rb") as f:
                    self.add_document(os.path.basename(path), f.read())
            except DocumentError as e:
                errors.append(str(e))
        return errors

    def build_index(self):
        if not self.chunks:
            self.retriever = None
            return
        self.retriever = Retriever(self.chunks, self.embedder)

    @property
    def backend_info(self) -> dict:
        from vector_store import HAVE_FAISS
        return {"embedder": self.embedder.label, "vector_store": "FAISS" if HAVE_FAISS else "NumPy cosine",
                "llm": self.llm.label if self.llm else "None (extractive RAG mode)",
                "threshold": self.retriever.threshold if self.retriever else config.relevance_threshold(self.embedder.name)}

    # ------------------------------------------------------------------ policy-name detection
    def _aliases(self) -> Dict[str, set]:
        """alias word/phrase -> {policy_ids}. Built from titles/ids, so uploaded policies work too."""
        al: Dict[str, set] = {}
        for pid, m in self.policies.items():
            words = re.findall(r"[A-Za-z]+", m.title)
            al.setdefault(m.title.lower(), set()).add(pid)
            al.setdefault(pid.lower(), set()).add(pid)
            if words:
                al.setdefault(words[0].lower(), set()).add(pid)
            for w in words:
                wl = w.lower()
                if len(wl) >= 5 and wl not in GENERIC_TITLE_WORDS:
                    al.setdefault(wl, set()).add(pid)
        return al

    def _mentioned(self, q: str):
        """Return (policy_ids, words_to_strip). A name that identifies ONE policy (e.g. 'SafeDrive') wins over
        a word shared by several (e.g. 'motor')."""
        low = q.lower()
        unique, shared, words = set(), set(), []
        for alias, pids in self._aliases().items():
            if re.search(rf"\b{re.escape(alias)}\b", low):
                (unique if len(pids) == 1 else shared).update(pids)
                words.append(alias)
        found = unique or shared
        for pid in found:                      # also strip every word of the matched titles from the topic query
            words += [w.lower() for w in re.findall(r"[A-Za-z]+", self.policies[pid].title)]
        return found, words

    @staticmethod
    def _strip_words(q: str, words: List[str]) -> str:
        for w in sorted(words, key=len, reverse=True):
            q = re.sub(rf"\b{re.escape(w)}\b", " ", q, flags=re.I)
        return re.sub(r"\s+", " ", q).strip()

    # ------------------------------------------------------------------ ask
    def ask(self, question: str, selected_ids: Optional[List[str]] = None) -> Answer:
        question = (question or "").strip()
        if not question:
            return Answer(status="error", text="Please type a question.")
        refusal = guards.check_question(question)
        if refusal:
            return Answer(status="refused", text=refusal[1])
        if not self.policies:
            return Answer(status="error", text="No policies are loaded. Add a policy from the sidebar first.")
        if self.retriever is None:
            try:
                self.build_index()
            except (EmbeddingError, Exception) as e:
                return Answer(status="retrieval_error", text=prompts.RETRIEVAL_FAILED, detail=str(e))

        # ---- scope: sidebar selection is a hard restriction -------------------------------
        selected = [p for p in (selected_ids or list(self.policies)) if p in self.policies]
        if not selected:
            return Answer(status="error", text="No policy is selected. Choose at least one policy in the sidebar.")
        mentioned, alias_words = self._mentioned(question)
        notes, scope = [], selected
        if mentioned:
            inter = [p for p in selected if p in mentioned]
            if inter:
                scope = inter
            else:
                names = ", ".join(self.policies[p].title for p in mentioned)
                notes.append(f"You mentioned {names}, which is not selected, so only the selected policies were searched.")

        topic = self._strip_words(question, alias_words) or question
        compare = guards.is_comparison(question)
        if compare:
            topic = self._strip_words(guards.strip_comparison_words(topic), []) or topic
            if len(scope) >= 2:
                return self._compare(topic, scope, notes)
            notes.append("A comparison needs at least two selected policies; showing the single-policy answer.")

        if len(terms(topic)) < 1:
            return Answer(status="insufficient", text=prompts.INSUFFICIENT, notes=notes)

        boost = {}
        if _DUTY_INTENT.search(question):
            boost["duty"] = 0.12
        if guards.is_definition_question(question):
            boost["definition"] = 0.25
        boost = boost or None
        res = self.retriever.retrieve(topic, scope, category_boost=boost)
        if res.status == "error":
            return Answer(status="retrieval_error", text=prompts.RETRIEVAL_FAILED, detail=res.message, notes=notes)
        if res.status == "no_overlap" and not _INSURANCE_HINT.search(question):
            return Answer(status="offtopic", text=prompts.OFF_TOPIC, notes=notes)
        if res.status != "ok" or not res.hits:
            return Answer(status="not_found", text=prompts.NOT_FOUND, detail=prompts.NOT_FOUND_DETAIL, notes=notes)

        hits = res.hits
        if not guards.is_definition_question(question):         # prefer substantive clauses over bare definitions
            non_def = [h for h in hits if h.chunk.category not in ("definition", "header")]
            hits = non_def or hits
        try:
            ans = generate_answer(question, hits, self.llm, self.chunks)
        except Exception as e:                                    # LLM / network failure -> extractive, never guess
            from answer_generator import extractive_answer
            ans = extractive_answer(question, hits)
            ans.notes.append(f"Language model unavailable ({type(e).__name__}); showing retrieved clauses only.")
        ans.notes = notes + ans.notes
        if len({h.chunk.policy_id for h in hits}) > 1 and not mentioned:
            ans.notes.append("Your question did not name a policy, so clauses from several policies are shown.")
        return ans

    def _compare(self, topic: str, scope: List[str], notes: List[str]) -> Answer:
        per_policy = {}
        for pid in scope:
            res = self.retriever.retrieve(topic, [pid], max_sources=3)
            if res.status == "error":
                return Answer(status="retrieval_error", text=prompts.RETRIEVAL_FAILED, detail=res.message)
            hits = []
            if res.status == "ok":
                subst = [h for h in res.hits if h.chunk.category not in ("definition", "header")]
                hits = subst or res.hits
            per_policy[pid] = hits
        titles = {p: self.policies[p].title for p in scope}
        ans = build_comparison(topic, per_policy, titles)
        ans.notes = notes + ans.notes
        return ans
