"""PolicyLens - source-grounded RAG chatbot for (fictional) insurance policies.

Run:  streamlit run app.py
"""
import streamlit as st

import config
from answer_generator import get_llm
from document_loader import DocumentError
from embeddings import LocalEmbedder, get_embedder
from feedback import load_feedback, save_feedback
from pipeline import PolicyLensEngine
from prompts import DISCLAIMER
from textutils import esc

st.set_page_config(page_title="PolicyLens", page_icon="🔎", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1000px;}
.pl-badge {display:inline-block; padding:2px 10px; border-radius:12px; font-size:0.78rem; font-weight:600;
           background:#e6f4ea; color:#137333; border:1px solid #b7dfc1; margin-bottom:6px;}
.pl-badge.warn {background:#fef7e0; color:#8a5a00; border-color:#f3dc9a;}
.pl-badge.info {background:#e8f0fe; color:#1a56c7; border-color:#bcd0fb;}
.pl-label {font-size:0.78rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase; color:#5f6368; margin:10px 0 2px;}
</style>""", unsafe_allow_html=True)

DEMO_QUESTIONS = [
    ("1 · Direct", "What is the deductible under SafeDrive Motor Protect?"),
    ("2 · Paraphrased", "How much do I need to pay from my own pocket if I make a SafeDrive car-damage claim?"),
    ("3 · Multi-clause", "What should I do if my SafeDrive car is stolen?"),
    ("4 · Comparison", "Compare SafeDrive and CityRide deductibles."),
    ("5 · Unsupported", "Does any provided policy cover damage caused by aliens?"),
]


# --------------------------------------------------------------------------- engine / state
@st.cache_resource(show_spinner="Loading embedding model…")
def _base_embedder():
    return get_embedder()


def _new_embedder():
    base = _base_embedder()
    return LocalEmbedder() if base.name == "local" else base      # TF-IDF embedder is stateful -> one per session


def rebuild_index():
    eng = st.session_state.engine
    try:
        eng.build_index()
        if eng.retriever is not None:
            eng.retriever.threshold = st.session_state.get("threshold", eng.retriever.threshold)
        st.session_state.index_error = ""
    except Exception as e:                                          # fail safe: no index -> no answers
        eng.retriever = None
        st.session_state.index_error = f"Could not build the search index: {e}"


def init_state():
    if "engine" in st.session_state:
        return
    eng = PolicyLensEngine(embedder=_new_embedder(), llm=get_llm())
    st.session_state.engine = eng
    st.session_state.messages = []
    st.session_state.processed_uploads = set()
    st.session_state.uploader_key = 0
    st.session_state.load_errors = eng.load_samples()
    rebuild_index()
    st.session_state.threshold = eng.backend_info["threshold"]


init_state()
engine: PolicyLensEngine = st.session_state.engine


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 🔎 PolicyLens")
    st.caption("Source-grounded policy Q&A · demo build")

    st.markdown("### Upload policy")
    files = st.file_uploader("Add a policy (.txt, .md, .pdf, .docx)", type=["txt", "md", "pdf", "docx"],
                             accept_multiple_files=True, key=f"uploader_{st.session_state.uploader_key}",
                             label_visibility="collapsed")
    st.caption("Use clearly numbered clauses (e.g. `5.1 Standard Deductible`) for best citations. "
               "Only upload fictional / non-sensitive documents.")
    changed = False
    for f in files or []:
        sig = (f.name, f.size)
        if sig in st.session_state.processed_uploads:
            continue
        st.session_state.processed_uploads.add(sig)
        try:
            meta = engine.add_document(f.name, f.getvalue())
            st.success(f"Added: {meta.title} ({meta.n_chunks - 1} clauses)")
            changed = True
        except DocumentError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Could not process '{f.name}': {e}")
    if changed:
        rebuild_index()

    st.markdown("### Available policies")
    if not engine.policies:
        st.info("No policies loaded.")
    selected_ids = []
    for pid, meta in engine.policies.items():
        c1, c2 = st.columns([5, 1])
        with c1:
            if st.checkbox(meta.title, value=True, key=f"sel_{pid}"):
                selected_ids.append(pid)
            tag = "FICTIONAL DEMO · " if meta.fictional_label else ""
            st.caption(f"{tag}{pid} · effective {meta.effective_date}")
        with c2:
            if st.button("🗑", key=f"rm_{pid}", help="Remove this policy"):
                engine.remove_policy(pid)
                st.session_state.pop(f"sel_{pid}", None)
                rebuild_index()
                st.rerun()
    if engine.policies:
        st.caption(f"**Selected:** {len(selected_ids)} of {len(engine.policies)} "
                   f"({'all' if len(selected_ids) == len(engine.policies) else 'restricted'})")

    if st.button("🧹 Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    for e in st.session_state.load_errors:
        st.warning(e)
    for w in engine.warnings[-3:]:
        st.warning("⚠ " + w)

    with st.expander("⚙️ Settings & status"):
        prov = st.selectbox("Answer generation", ["Auto (env keys)", "Gemini", "OpenAI", "None (extractive only)"])
        key = st.text_input("API key (optional, session only)", type="password",
                            help="Never stored. Without a key the app answers directly from retrieved clauses.")
        engine.llm = get_llm({"Auto (env keys)": "auto", "Gemini": "gemini", "OpenAI": "openai"}.get(prov, "none"),
                             key or None)
        st.slider("Relevance threshold", 0.0, 1.0, key="threshold", step=0.01,
                  help="Clauses scoring below this are never used to answer.")
        if engine.retriever is not None:
            engine.retriever.threshold = st.session_state.threshold
        info = engine.backend_info
        st.caption(f"**Embeddings:** {info['embedder']}  \n**Vector index:** {info['vector_store']}  \n"
                   f"**Answer stage:** {info['llm']}")
        st.caption(f"Feedback records saved: {len(load_feedback())}")


# --------------------------------------------------------------------------- rendering helpers
def md_table(headers, rows):
    cell = lambda x: esc(x).replace("\n", " ")
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(cell(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def record_feedback(idx: int, value: str):
    msg = st.session_state.messages[idx]
    ok = save_feedback(msg["question"], msg["answer"].text, msg["scope"], msg["answer"].source_summary(), value)
    msg["feedback"] = value if ok else "error"


def render_answer(idx: int, msg: dict):
    ans = msg["answer"]
    if ans.status in ("answered", "comparison"):
        st.markdown('<span class="pl-badge">✓ Source-grounded answer</span>', unsafe_allow_html=True)
        if ans.mode == "llm":
            st.markdown('<span class="pl-badge info">Plain-language rewrite verified against the clause</span>',
                        unsafe_allow_html=True)
    elif ans.status in ("not_found", "insufficient"):
        st.markdown('<span class="pl-badge warn">No supporting clause found</span>', unsafe_allow_html=True)

    if ans.status == "comparison":
        st.markdown('<div class="pl-label">Comparison</div>', unsafe_allow_html=True)
        rows = []
        for r in ans.comparison["rows"]:
            if r["found"]:
                rows.append([r["policy_title"], f"Section {r['section']}, Clause {r['clause']} – {r['clause_title']}",
                             r["text"]])
                for a in r["also"]:
                    rows.append([f"↳ {r['policy_title']} (also relevant)", f"Clause {a['clause']} – {a['clause_title']}",
                                 a["text"]])
            else:
                rows.append([r["policy_title"], "—", "Not found in the provided policy."])
        st.markdown(md_table(["Policy", "Source", "Clause wording"], rows))
        st.markdown('<div class="pl-label">Difference</div>', unsafe_allow_html=True)
        st.markdown(esc(ans.comparison["difference"]))
    elif ans.status in ("not_found",):
        st.markdown('<div class="pl-label">Answer</div>', unsafe_allow_html=True)
        st.warning(f"**{ans.text}**\n\n{ans.detail}")
    else:
        st.markdown('<div class="pl-label">Answer</div>', unsafe_allow_html=True)
        (st.error if ans.status in ("retrieval_error", "error") else st.markdown)(ans.text)
        if ans.detail and ans.status == "retrieval_error":
            st.caption(f"Technical detail: {ans.detail}")

    if ans.sources and ans.status != "comparison":
        st.markdown('<div class="pl-label">Source</div>', unsafe_allow_html=True)
        st.markdown(md_table(["Policy", "Section", "Clause", "Clause title"],
                             [[s["policy_title"], s["section_number"], s["clause_number"], s["clause_title"]]
                              for s in ans.sources]))
    if ans.excerpts:
        st.markdown('<div class="pl-label">Supporting excerpt</div>', unsafe_allow_html=True)
        for ex in ans.excerpts:
            st.markdown(f"> “{esc(ex['quote'])}”  \n> <sub>{esc(ex['label'])}</sub>", unsafe_allow_html=True)

    if ans.glossary:
        with st.expander("📖 Plain-language glossary"):
            for g in ans.glossary:
                st.markdown(f"**{esc(g['term'])}** — {esc(g['definition'])}  \n"
                            f"<sub>{'📄' if g['source'] == 'policy' else 'ℹ️'} {esc(g['label'])}</sub>",
                            unsafe_allow_html=True)
    for n in ans.notes:
        st.caption("ℹ️ " + n)
    if ans.status in ("answered", "comparison", "not_found"):
        st.caption(DISCLAIMER)

    fb = msg.get("feedback")
    if fb in ("helpful", "not_helpful"):
        st.caption("Thanks — feedback saved " + ("👍" if fb == "helpful" else "👎"))
    elif fb == "error":
        st.caption("Could not save feedback.")
    else:
        c1, c2, _ = st.columns([1.2, 1.5, 6])
        c1.button("👍 Helpful", key=f"up_{idx}", on_click=record_feedback, args=(idx, "helpful"))
        c2.button("👎 Not helpful", key=f"down_{idx}", on_click=record_feedback, args=(idx, "not_helpful"))


# --------------------------------------------------------------------------- main area
st.title("PolicyLens")
st.write("Ask questions about your supplied insurance policies.")
st.caption("Answers come only from the selected policy text — never from general insurance knowledge. "
           "All bundled policies are **fictional demo documents**.")
if st.session_state.get("index_error"):
    st.error(st.session_state.index_error)

if not st.session_state.messages:
    st.markdown("**Try a demo scenario:**")
    cols = st.columns(len(DEMO_QUESTIONS))
    for col, (label, q) in zip(cols, DEMO_QUESTIONS):
        if col.button(label, key=f"demo_{label}", use_container_width=True, help=q):
            st.session_state.pending_q = q

question = st.chat_input("Ask a question about the selected policies…") or st.session_state.pop("pending_q", None)
if question:
    scope = ("All policies" if len(selected_ids) == len(engine.policies)
             else ", ".join(engine.policies[p].title for p in selected_ids) or "None")
    st.session_state.messages.append({"role": "user", "content": question})
    with st.spinner("Retrieving relevant clauses…"):
        if not selected_ids:
            from answer_generator import Answer
            ans = Answer(status="error", text="No policy is selected. Choose at least one policy in the sidebar.")
        else:
            ans = engine.ask(question, selected_ids)
    st.session_state.messages.append({"role": "assistant", "answer": ans, "question": question, "scope": scope})

for i, m in enumerate(st.session_state.messages):
    if m["role"] == "user":
        with st.chat_message("user"):
            st.write(m["content"])
    else:
        with st.chat_message("assistant", avatar="🔎"):
            render_answer(i, m)
