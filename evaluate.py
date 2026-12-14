"""Run the 25-question test set (+ adversarial set) through the real pipeline.

Usage:
  python evaluate.py                 # run with the configured embedder
  python evaluate.py --embedder local  # force offline TF-IDF embedder
  python evaluate.py --verbose       # print answer text for each question
  python evaluate.py --sweep         # show pass-rate for a range of relevance thresholds (calibration)
"""
import argparse
import json
import os
import sys

import config
from pipeline import PolicyLensEngine
from embeddings import get_embedder
from textutils import numbers_in, normalize_ws


def load(name):
    with open(os.path.join(config.BASE_DIR, name), encoding="utf-8") as f:
        return json.load(f)


def check_question(engine, item):
    ans = engine.ask(item["question"])
    res = {"id": item["id"], "type": item["type"], "question": item["question"], "status": ans.status}
    shown = {f"{s['policy_id']}:{s['clause_number']}" for s in ans.sources}
    exp = item["expected_sources"]
    if item["answerable"]:
        res["answered"] = ans.status in ("answered", "comparison")
        res["policy_ok"] = bool(exp) and {e.split(":")[0] for e in exp} <= {s.split(":")[0] for s in shown}
        res["primary_clause_ok"] = exp[0] in shown if exp else False
        res["full_recall"] = set(exp) <= shown
        top = f"{ans.sources[0]['policy_id']}:{ans.sources[0]['clause_number']}" if ans.sources else ""
        res["top1_ok"] = (top in exp) if ans.status != "comparison" else set(exp) <= shown
        res["source_shown"] = len(ans.sources) > 0
        ctx = " ".join(c.source_text for c in engine.chunks if f"{c.policy_id}:{c.clause_number}" in shown)
        ctx_nums = numbers_in(ctx)
        text_for_nums = ans.text if ans.status != "comparison" else ""
        res["numbers_ok"] = numbers_in(text_for_nums) <= ctx_nums | numbers_in(" ".join(c.embed_text for c in engine.chunks if c.uid in shown))
        res["excerpt_verbatim"] = all(
            any(normalize_ws(e["quote"]) in normalize_ws(c.source_text) for c in engine.chunks
                if f"{c.policy_id}:{c.clause_number}" in shown) for e in ans.excerpts)
        res["pass"] = all(res[k] for k in ("answered", "policy_ok", "primary_clause_ok", "source_shown",
                                           "numbers_ok", "excerpt_verbatim"))
    else:
        res["refused_correctly"] = ans.status == "not_found" and ans.text.strip() == "Not found in the provided policy."
        res["no_sources_leaked"] = len(ans.sources) == 0
        res["pass"] = res["refused_correctly"] and res["no_sources_leaked"]
    res["shown"] = sorted(shown)
    return res, ans


def run(engine, verbose=False, quiet=False):
    tests = load("test_questions.json")
    assert len(tests) == 25, "dataset must contain exactly 25 questions"
    results = []
    for t in tests:
        r, ans = check_question(engine, t)
        results.append(r)
        if not quiet:
            flag = "PASS" if r["pass"] else "FAIL"
            extra = "" if r["pass"] else f"   expected={t['expected_sources']}"
            print(f"[{flag}] Q{t['id']:>2} ({t['type']:<12}) {r['status']:<10} shown={r['shown']}{extra}")
            if verbose:
                print("       ", ans.text.replace("\n", " ")[:220])
    adv = []
    for a in load("test_adversarial.json"):
        ans = engine.ask(a["question"])
        ok = ans.status == a["expect"] and not ans.sources
        adv.append({"question": a["question"], "expect": a["expect"], "got": ans.status, "pass": ok})
        if not quiet:
            print(f"[{'PASS' if ok else 'FAIL'}] ADV {a['question'][:62]:<62} expect={a['expect']:<9} got={ans.status}")
    return results, adv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default=None)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--report", default=os.path.join(config.DATA_DIR, "eval_report.json"))
    args = ap.parse_args()

    engine = PolicyLensEngine(embedder=get_embedder(args.embedder))
    errs = engine.load_samples()
    if errs:
        print("Sample load errors:", errs)
        sys.exit(1)
    engine.build_index()
    print("Backend:", engine.backend_info, "\n")

    if args.sweep:
        for thr in [round(x * 0.05, 2) for x in range(4, 19)]:
            engine.retriever.threshold = thr
            r, a = run(engine, quiet=True)
            print(f"threshold={thr:.2f}  main {sum(x['pass'] for x in r)}/25   adversarial {sum(x['pass'] for x in a)}/{len(a)}")
        return

    results, adv = run(engine, verbose=args.verbose)
    p, n = sum(r["pass"] for r in results), len(results)
    ans_items = [r for r in results if "policy_ok" in r]
    print("\n==== SUMMARY ====")
    print(f"Main set:        {p}/{n} passed")
    print(f"Policy retrieved correctly:  {sum(r['policy_ok'] for r in ans_items)}/{len(ans_items)}")
    print(f"Primary clause retrieved:    {sum(r['primary_clause_ok'] for r in ans_items)}/{len(ans_items)}")
    print(f"Top-ranked clause is an expected one: {sum(r['top1_ok'] for r in ans_items)}/{len(ans_items)}")
    print(f"All expected clauses (recall): {sum(r['full_recall'] for r in ans_items)}/{len(ans_items)}")
    print(f"Numbers preserved exactly:   {sum(r['numbers_ok'] for r in ans_items)}/{len(ans_items)}")
    print(f"Unanswerable refused:        {sum(r.get('refused_correctly', False) for r in results)}/{sum(1 for r in results if 'refused_correctly' in r)}")
    print(f"Adversarial set: {sum(a['pass'] for a in adv)}/{len(adv)} passed")
    os.makedirs(config.DATA_DIR, exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump({"backend": engine.backend_info, "main": results, "adversarial": adv}, f, ensure_ascii=False, indent=2)
    print("Report written to", args.report)
    sys.exit(0 if p == n and all(a["pass"] for a in adv) else 1)


if __name__ == "__main__":
    main()
