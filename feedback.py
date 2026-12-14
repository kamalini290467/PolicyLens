"""Append-only feedback log (review only; never alters policy content)."""
import json
import os
from datetime import datetime, timezone

import config


def save_feedback(question: str, answer: str, selected_policy: str, sources, feedback: str) -> bool:
    rec = {"timestamp": datetime.now(timezone.utc).isoformat(), "question": question, "answer": answer,
           "selected_policy": selected_policy, "retrieved_source": sources, "feedback": feedback}
    try:
        os.makedirs(config.DATA_DIR, exist_ok=True)
        with open(config.FEEDBACK_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return True
    except OSError:
        return False


def load_feedback():
    if not os.path.exists(config.FEEDBACK_FILE):
        return []
    with open(config.FEEDBACK_FILE, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
