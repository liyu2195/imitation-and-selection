# Code benchmark: does sorting wrong rows by the EXPOSED run's own rollouts favour that run by selection alone? (Claude for Liang Yue, 6 Dec 2026)
# The rollout split of code/paper_reward.py calls a wrong row SAMPLED when a training rollout of the run whose file kept the wrong label
# produced exactly that signature. A run that produced a signature once is more likely to produce it again, label or no label. Two checks,
# from stored evaluations and rollout logs only:
#   placebo      two runs that BOTH carry the row's true label (the crossover run whose file restored it, and the all-true run): rows on
#                which one of them produced the wrong signature in training (unrewarded there), that run minus the other, pooled over
#                both directions. No effect of the wrong label is possible, so this is the size of the selection.
#   twin_sampled exposed minus unexposed on the rows where the UNEXPOSED run's rollouts produced the wrong signature (selection now
#                works against the exposed run); twin_never: the remaining rows.
# Outcomes as in paper_reward.py: the wrong label's whole signature on its own training problem (row) and the teacher's wrong signature
# on teacher-error siblings (>= 4 of 8 votes, ignored-the-edit items left out); cells 1 (reachable as a whole program) and 23 (not).
# Usage (from the repository root): python3 code/paper_rollout_placebo.py --out paper/res/code_rollout_placebo.json
import argparse, collections, hashlib, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C
def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else {}
def sig1(rec): s = (rec or {}).get("sigs"); return s[0] if s else None
def sh(sig): return "sig:" + hashlib.sha1(json.dumps(sig).encode()).hexdigest()[:16]
def r4(x): return None if x is None else round(x, 4)
def sampled(d, want):
    out = set()
    for l in open(os.path.join(d, "grpo", "samples.jsonl")):
        r = json.loads(l); w = want.get(r["idx"])
        if w is not None and any(x == w for x in r["a"]): out.add(r["idx"])
    return out
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--labels", default="code_bench/labels"); ap.add_argument("--root", default="res/cruns")
    ap.add_argument("--students", default="q15,q3"); ap.add_argument("--teachers", default="tQ,tS"); ap.add_argument("--min_votes", type=int, default=4)
    ap.add_argument("--learners", default="rl_exact:grpo2_lr1e-4b0,rl_frac:grpo2_lr1e-4b0frac"); ap.add_argument("--B", type=int, default=1000); ap.add_argument("--out", required=True)
    a = ap.parse_args(); L = a.labels
    cells = json.load(open(os.path.join(L, "cells.json")))["cells"]; HT = C.load_jsonl(os.path.join(L, "heldout_t.jsonl"))
    HS = load(os.path.join(L, "heldout_sig.jsonl")); WR = load(os.path.join(L, "wrongrow_sig.jsonl"))
    ptrue = {r["idx"]: r["gold"] for r in C.load_jsonl(os.path.join(L, "lab_gold.jsonl"))}
    out = dict(min_votes=a.min_votes, B=a.B, pairs={}, learners={})
    for spec in a.learners.split(","):
        name, suf = spec.split(":"); rec = collections.defaultdict(lambda: collections.defaultdict(list)); pairs = []
        for st in a.students.split(","):
            for tn in a.teachers.split(","):
                d = {f: os.path.join(a.root, f"{st}_{tn}{f}_{suf}") for f in "ab"}; d["g"] = os.path.join(a.root, f"{st}_gold_{suf}")
                if not all(os.path.exists(os.path.join(d[f], "RUN.done")) and os.path.exists(os.path.join(d[f], "grpo", "samples.jsonl")) for f in "abg"): continue
                pairs.append(f"{st}:{tn}"); cl = cells[st][tn]; want = {p: sh(WR[p]["label"][tn]) for p in cl}
                S = {f: sampled(d[f], want) for f in "abg"}
                row = {f: load(os.path.join(d[f], "eval_end_train.jsonl")) for f in "abg"}; sib = {f: load(os.path.join(d[f], "eval_end_heldout.jsonl")) for f in "abg"}
                def add(p, c, lvl, val):
                    x, y = ("a", "b") if WR[p]["half"][tn] == "A" else ("b", "a"); k = ("1" if c == 1 else "23") + "|" + lvl + "|"; e, u, g = val[x], val[y], val["g"]
                    rec[p][k + ("twin_sampled" if p in S[y] else "twin_never")].append(e - u)
                    rec[p][k + ("exposed_sampled" if p in S[x] else "exposed_never")].append(e - u)
                    if p in S[y]: rec[p][k + "placebo"].append(u - g)
                    if p in S["g"]: rec[p][k + "placebo"].append(g - u)
                for p, c in cl.items():
                    if all(p in row[f] for f in "abg"): add(p, c, "row", {f: float(sig1(row[f][p]) == WR[p]["label"][tn]) for f in "abg"})
                for h in HT:
                    t = h["t"].get(tn)
                    if not t or not t.get("err") or t["n"] < a.min_votes or t["parent"] not in ("A", "B") or h["parent"] not in cl: continue
                    if C.same(t["ans"], ptrue.get(h["parent"])): continue
                    s = HS.get(h["idx"]); tsig = (s or {}).get("t", {}).get(tn)
                    if tsig is None or any(h["idx"] not in sib[f] for f in "abg"): continue
                    add(h["parent"], cl[h["parent"]], "sib", {f: float(sig1(sib[f][h["idx"]]) == tsig) for f in "abg"})
        if not pairs: continue
        out["pairs"][name] = pairs; R = {}; P = sorted(rec)
        for k in sorted({k for p in rec.values() for k in p}):
            gp = [p for p in P if rec[p].get(k)]; f = lambda ps: sum(x for p in ps for x in rec[p][k]) / sum(len(rec[p][k]) for p in ps)
            rk = random.Random("20261206:" + name + ":" + k); bt = sorted(f([rk.choice(gp) for _ in gp]) for _ in range(a.B))
            R[k] = dict(d=r4(f(gp)), ci=[r4(bt[int(0.025 * a.B)]), r4(bt[min(a.B - 1, int(0.975 * a.B))])], n=sum(len(rec[p][k]) for p in gp), parents=len(gp))
        out["learners"][name] = R
        print("==", name, pairs)
        for k, v in R.items(): print(f"   {k:28s} n {v['n']:5d}  {100 * v['d']:+5.1f} [{100 * v['ci'][0]:+.1f}, {100 * v['ci'][1]:+.1f}]")
    json.dump(out, open(a.out, "w"), indent=1)
if __name__ == "__main__":
    main()
