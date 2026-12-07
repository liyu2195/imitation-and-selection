# GSM8K test accuracy (greedy) of every finished run and of the untrained students (Claude for Liang Yue, 5 Dec 2026).
# Usage: python code/paper_test.py --out paper/res/gsm_test.json
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C
def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else {}
def acc(ev, gold):
    v = [C.same((ev[i].get("answers") or [None])[0], gold[i]) for i in ev if i in gold]
    return (round(sum(v) / len(v), 4), len(v)) if v else (None, 0)
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
gold = {x["idx"]: x["gold"] for x in C.load_jsonl("data/gsm_test.jsonl")}
out = {"untrained": {}, "runs": {}}
for st in ("q15", "q3", "q7", "phi"):
    out["untrained"][st] = acc(load(f"out/students/{st}_test_greedy.jsonl"), gold)
for rd in sorted(glob.glob("res/runs/*")):
    if not os.path.exists(os.path.join(rd, "RUN.done")): continue
    if "grpo2full" in os.path.basename(rd): continue   # runs not used in the paper
    r = {}
    for f in ("eval_end_test.jsonl", "eval_mid_test.jsonl"):
        ev = load(os.path.join(rd, f))
        if ev: r[f.split("_")[1]] = acc(ev, gold)
    if r: out["runs"][os.path.basename(rd)] = r
json.dump(out, open(a.out, "w"), indent=1)
print(out["untrained"]); print({k: v for k, v in out["runs"].items() if "steps900" in k or "b0steps450" in k})
