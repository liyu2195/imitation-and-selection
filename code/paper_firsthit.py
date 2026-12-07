# When does a learner first sample an alien wrong label? (Claude for Liang Yue, 5 Dec 2026)
# Rejection sampling: share of alien wrong rows first admitted in each round (round 1 samples the untrained student; later rounds the
# trained one). RL: for alien wrong rows, the share of visits on which a rollout first gives the label, by step bucket, among rows not
# yet given it. A flat rate means later samples find the label at the untrained student's rate; a rising rate means training raised it.
# Usage: python code/paper_firsthit.py --out paper/res/gsm_firsthit.json      (stored outputs only)
import argparse, collections, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
def load(p): return {r["idx"]: r for r in C.load_jsonl(p)} if os.path.exists(p) else {}
out = {"rs3": {}, "rl": {}}
H = {st: load(f"out/students/{st}_train16.jsonl") for st in ("q15", "q3", "phi", "q7")}
def alien_rows(st, f):
    lab = load(f"labels/lab_{f}.jsonl")
    return {i: r["label"] for i, r in lab.items() if r.get("kind") == "wrong" and i in H[st] and not any(C.same(y, r["label"]) for y in H[st][i]["answers"])}
tot = collections.Counter(); runs = []
for st in H:
    for f in ("tQa", "tQb", "tSa", "tSb"):
        rd = f"res/runs/{st}_{f}_rs3"
        if not os.path.exists(rd + "/RUN.done"): continue
        al = alien_rows(st, f); adm = [set(load(f"{rd}/rs_r{k}.jsonl")) for k in (1, 2, 3)]
        rem = set(al); runs.append(f"{st}_{f}_rs3")
        for k in range(3):
            hit = rem & adm[k]; tot[f"n{k+1}"] += len(rem); tot[f"hit{k+1}"] += len(hit); rem -= hit
out["rs3"] = {"runs": runs, **{f"round{k}": {"at_risk": tot[f"n{k}"], "first_admitted": tot[f"hit{k}"], "rate": round(tot[f"hit{k}"] / tot[f"n{k}"], 4)} for k in (1, 2, 3)}}
BUCKETS = ((1, 50), (51, 150), (151, 300), (301, 450))
for L, name in (("grpo2_lr1e-4b0steps450", "strong_450"), ("grpo2", "common_150")):
    tot = collections.Counter(); runs = []
    for st in H:
        for f in ("tQa", "tQb", "tSa", "tSb"):
            sp = f"res/runs/{st}_{f}_{L}/grpo/samples.jsonl"
            if not os.path.exists(sp) or not os.path.exists(f"res/runs/{st}_{f}_{L}/RUN.done"): continue
            al = alien_rows(st, f); seen = set(); runs.append(f"{st}_{f}_{L}")
            for line in open(sp):
                r = json.loads(line); i = r["idx"]
                if i not in al or i in seen: continue
                b = next((k for k, (lo, hi) in enumerate(BUCKETS) if lo <= r["step"] <= hi), None)
                if b is None: continue
                hit = any(x >= 1.0 for x in r["r"]); tot[f"n{b}"] += 1; tot[f"hit{b}"] += int(hit); tot[f"roll{b}"] += len(r["r"]); tot[f"rollhit{b}"] += sum(1 for x in r["r"] if x >= 1.0)
                if hit: seen.add(i)
    out["rl"][name] = {"runs": runs, "buckets": [{"steps": list(BUCKETS[b]), "visits": tot[f"n{b}"], "first_hits": tot[f"hit{b}"],
                                                  "rate": round(tot[f"hit{b}"] / tot[f"n{b}"], 4) if tot[f"n{b}"] else None,
                                                  "per_rollout": round(tot[f"rollhit{b}"] / tot[f"roll{b}"], 5) if tot[f"roll{b}"] else None} for b in range(len(BUCKETS))]}
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps(out["rs3"])[:400])
for k, v in out["rl"].items(): print(k, len(v["runs"]), "runs", [(b["steps"], b["visits"], b["rate"], b["per_rollout"]) for b in v["buckets"]])
