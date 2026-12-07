# Teacher hearability under RL at the high rate (Claude for Liang Yue, 5 Dec 2026), GSM8K, Qwen2.5-1.5B: for each 450-step high-rate run pair, the
# file's wrong labels the untrained student never says (alien rows) and how many of them a rollout produced with reward 1 during training.
# Usage: python code/paper_teacher.py --out paper/res/gsm_teacher_wake.json
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C
def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else {}
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
H = load("out/students/q15_train16.jsonl"); out = {}
for L, nm in (("grpo2_lr1e-4b0steps450", "s1"), ("grpo2_lr1e-4b0s2steps450", "s2")):
    for tn in ("tQ", "tS"):
        alien = woke = reach = 0
        for h in "ab":
            lab = load(f"labels/lab_{tn}{h}.jsonl"); f = f"res/runs/q15_{tn}{h}_{L}/grpo/samples.jsonl"
            w = {}
            for l in open(f):
                s = json.loads(l); w[s["idx"]] = w.get(s["idx"], False) or any(r > 0 for r in s["r"])
            for i, r in lab.items():
                if r["kind"] != "wrong" or i not in H: continue
                if any(C.same(y, r["label"]) for y in H[i]["answers"]): reach += 1; continue
                alien += 1; woke += int(w.get(i, False))
        out[f"{tn}_{nm}"] = dict(alien_rows=alien, woken=woke, reachable_rows=reach)
json.dump(out, open(a.out, "w"), indent=1); print(out)
