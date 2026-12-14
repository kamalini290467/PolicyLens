# PolicyLens 🔎 — source-grounded RAG for (fictional) insurance policies

Ask plain-English questions about 2–3 policy documents. Every answer is built from **retrieved clauses**
and cites policy → section → clause → verbatim excerpt. If the policies don't support an answer, PolicyLens says:

> **Not found in the provided policy.**

> ⚠️ All bundled policies (SafeDrive Motor Protect, CityRide Motor Essential, Horizon Travel Secure) are **fictional demo
> documents**. PolicyLens provides information only — no coverage decisions, legal advice or recommendations.

## How "RAG-first" is it?
Retrieval does the work; generation is a thin, optional, *verified* layer:

| Stage | Who does it | LLM involved? |
|---|---|---|
| Parse → clause-aware chunks with metadata | `chunker.py` | no |
| Embed + vector index + hybrid scoring | `embeddings.py`, `vector_store.py`, `retriever.py` | no |
| Policy scoping, intent boosts, relevance gate (refuse if low) | `pipeline.py`, `guards.py` | no |
| Comparison table + numeric difference | `answer_generator.build_comparison` | **no** (code) |
| Answer text + excerpt | extractive from retrieved clause (default) | optional |
| Plain-language rewrite | Gemini/OpenAI, *only* over retrieved clauses | optional, **verified** |

Without an API key the app runs fully in extractive-RAG mode. With a key, the LLM output is rejected (and replaced by the
extractive answer) if any number isn't in the retrieved text, any cited clause wasn't retrieved, or the excerpt isn't verbatim.

## Pipeline
```
Policy files → text extraction → clause/section chunks (+metadata) → embeddings → vector index
Question → guards (injection / decision requests) → policy scoping → query embedding → search
        → hybrid relevance score → THRESHOLD GATE ──(below)──► "Not found in the provided policy."
        → top clauses → answer stage (extractive or verified LLM) → Answer + Source + Excerpt + glossary
```
Chunk metadata kept end-to-end: `policy_title, policy_id, section_number, clause_number, clause_title, effective_date, source_text`.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # or requirements-lite.txt (no PyTorch)
streamlit run app.py
```
Optional LLM (otherwise extractive mode): set `GEMINI_API_KEY` or `OPENAI_API_KEY`, or paste a key in *Settings* (session only).

| Env var | Default | Purpose |
|---|---|---|
| `POLICYLENS_EMBEDDER` | `auto` | `auto` / `st` (sentence-transformers) / `local` (offline TF-IDF) |
| `RELEVANCE_THRESHOLD` | per backend (0.40 ST, 0.50 local) | minimum score for a clause to be used |
| `POLICYLENS_LLM` | `auto` | `auto` / `gemini` / `openai` / `none` |
| `GEMINI_MODEL`, `OPENAI_MODEL` | `gemini-2.0-flash`, `gpt-4o-mini` | model names (change if deprecated) |

## Anti-hallucination layers (defence in depth)
1. **Relevance gate** — nothing below the threshold is ever passed on; low score ⇒ fixed "Not found" message, LLM never called.
2. **Pre-retrieval guards** — "ignore the policy / what insurance normally covers" and "will my claim be approved / which policy should I buy" are refused.
3. **Policy scoping** — sidebar selection is a hard filter; policy names in the question narrow it further.
4. **Grounded prompt** — spec system prompt + document text wrapped as *data*, never instructions (prompt-injection safe); instruction-like text in uploads is flagged in the sidebar.
5. **Output verification** — numbers, clause ids and excerpts checked against retrieved text; failure ⇒ extractive fallback.
6. **Fail-safe errors** — embedding/index/LLM failures show "I couldn't retrieve supporting information from the provided policy." or fall back to retrieved text. No unsupported answers.
7. **Rendering safety** — document text is Markdown-escaped before display.

## Testing
```bash
python evaluate.py --embedder local --verbose   # 25-question set + 10 adversarial cases
python evaluate.py --sweep                      # pass-rate vs. relevance threshold (use to calibrate!)
python test_pipeline.py                         # 17 safety/robustness tests (mock LLM, injection, bad files, failures)
```
`test_questions.json` holds exactly 25 questions (`question, expected_answer, expected_policy, expected_section,
expected_clause, answerable` + `expected_sources` used by the evaluator). `test_adversarial.json` adds extra unsupported /
injection / off-topic probes. Last run results are in `data/eval_report.json`.

## Demo script (sidebar scenario buttons)
Direct → Paraphrased → Multi-clause → Comparison → Unsupported ("aliens" ⇒ *Not found in the provided policy.*).

## Uploading your own (fictional) policy
`.txt/.md/.pdf/.docx`. Best format: `Policy title:`, `Policy ID:`, `Effective date:` header lines, then `Section 1: Title` and
numbered clauses `1.1 Clause Title` followed by the clause text. Unstructured text falls back to paragraph chunks.

## Honest limitations
* The offline TF-IDF embedder (+ small retrieval-only synonym map) is a fallback so the app runs anywhere; it was calibrated on this
  test set. Prefer sentence-transformers and **re-calibrate the threshold with `--sweep`** — scores differ by model.
* Extractive answers describe and quote the clause; they don't reason (e.g. they won't decide that "15 hours > 12 hours"). The optional LLM
  layer paraphrases but is still not allowed to add facts or decide coverage.
* Retrieval quality on long, unstructured, real-world policies would need more work (OCR, tables, cross-references).
