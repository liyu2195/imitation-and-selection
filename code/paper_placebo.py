# Placebo values kept by rejection sampling (Claude for Liang Yue, 5 Dec 2026), GSM8K: for every RS1 / RS3 run on a blind (pB) or
# row-matched (pQ) placebo file, the share of the file's placebo values that the untrained student never says (0 of 16 tries) and that
# the trained student gives (greedy) on its own training problem.
# Usage: python code/paper_placebo.py --out paper/res/gsm_placebo.json
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C
def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else {}
def a1(x): return (x.get("answers") or [None])[0] if x else None
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
H = {st: load(f"out/students/{st}_train16.jsonl") for st in ("q15", "q3", "q7", "phi")}; out = {}
for rd in sorted(glob.glob("res/runs/*_p?_rs*")):
    run = os.path.basename(rd); st, f, L = run.split("_")[0], run.split("_")[1], "_".join(run.split("_")[2:])
    if L not in ("rs1", "rs3") or st not in H or not os.path.exists(os.path.join(rd, "RUN.done")): continue
    lab = load(f"labels/lab_{f}.jsonl"); ev = load(f"{rd}/eval_end_train.jsonl")
    sil = [i for i, r in lab.items() if r["kind"] == "wrong" and i in ev and i in H[st] and not any(C.same(y, r["label"]) for y in H[st][i]["answers"])]
    out[run] = dict(silent=len(sil), kept=round(sum(C.same(a1(ev[i]), lab[i]["label"]) for i in sil) / len(sil), 5))
json.dump(out, open(a.out, "w"), indent=1); print(len(out), "runs; max kept", max(v["kept"] for v in out.values()))
