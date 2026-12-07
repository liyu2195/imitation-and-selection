# MATH v2, check (a) (Claude for Liang Yue, 5 Dec 2026). RS1 alien parents, split by admission in the two runs (exposed run admitted the
# parent's wrong label? unexposed run admitted its true answer?). For each cell, on the parents' teacher-error siblings (min 4 of 8
# votes): exposed and unexposed rates of the teacher's exact wrong answer, and the untrained student's baseline on the same siblings
# (majority of 16, and the share of the 16 tries) - is the alien difference correction of something the untrained student did?
# Usage: python code/m2_check_a.py --heldout heldout_t.jsonl [--teachers tQ] [--students q3,q7,phi] --out paper/res/m2_check_a.json
import argparse, collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C
def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else {}
def a1(x): return (x.get("answers") or [None])[0] if x else None
def maj(ans):
    c = collections.Counter(a for a in ans if a is not None)
    return c.most_common(1)[0][0] if c else None
def mean(v): return round(sum(v) / len(v), 4) if v else None
ap = argparse.ArgumentParser(); ap.add_argument("--heldout", default="heldout_t.jsonl"); ap.add_argument("--teachers", default="tQ,tS")
ap.add_argument("--students", default="q3,q7,phi,q14"); ap.add_argument("--out", required=True); ap.add_argument("--min_votes", type=int, default=4)
ap.add_argument("--learner", default="rs1"); ap.add_argument("--B", type=int, default=1000)
ap.add_argument("--gold", type=int, default=0, help="1: add the gold-trained run of the same learner (res/m2runs/<st>_gold_<learner>) and the greedy untrained baseline (5 Dec 2026)")
a = ap.parse_args()
L = "math2/labels"; tlab = json.load(open(os.path.join(L, "labels_meta.json")))["teacher_label"]; hold = C.load_jsonl(os.path.join(L, a.heldout))
cells = collections.defaultdict(lambda: collections.defaultdict(list)); used = []
for st in a.students.split(","):
    U = load(f"res/m2runs/sib16_{st}/heldout16.jsonl"); H = load(f"math2/students/{st}_train16.jsonl")
    G1 = load(f"res/greedy0/{st}_math_heldout_greedy.jsonl"); GR = load(f"res/m2runs/{st}_gold_{a.learner}/eval_end_heldout.jsonl") if a.gold else {}
    if a.gold and not GR: continue
    if (not U and not G1) or not H: continue
    for tn in a.teachers.split(","):
        ra, rb = f"res/m2runs/{st}_{tn}a_{a.learner}", f"res/m2runs/{st}_{tn}b_{a.learner}"
        if not (os.path.exists(ra + "/RUN.done") and os.path.exists(rb + "/RUN.done")): continue
        A, B = load(ra + "/eval_end_heldout.jsonl"), load(rb + "/eval_end_heldout.jsonl")
        import glob as _g
        admA = {x["idx"] for f in sorted(_g.glob(ra + "/rs_r*.jsonl")) for x in C.load_jsonl(f)}; admB = {x["idx"] for f in sorted(_g.glob(rb + "/rs_r*.jsonl")) for x in C.load_jsonl(f)}
        used.append(f"{st}:{tn}")
        for h in hold:
            t = h["t"].get(tn, {})
            if not t.get("err") or t["n"] < a.min_votes or t["parent"] not in ("A", "B"): continue
            p = h["parent"]; lb = tlab[tn].get(str(p)); Hs = H.get(p); i = h["idx"]
            if lb is None or Hs is None or (i not in U and i not in G1) or (a.gold and i not in GR): continue
            if any(C.same(y, lb) for y in Hs["answers"]): continue          # reachable parent: not part of this check
            own, oth, adm_own, adm_oth = (A, B, admA, admB) if t["parent"] == "A" else (B, A, admB, admA)
            if i not in own or i not in oth: continue
            cell = f"exposed_admitted={p in adm_own}|unexposed_admitted={p in adm_oth}"
            rec = cells[cell]; rec["_parent"].append((st, tn, p))
            rec["exposed"].append(float(C.same(a1(own[i]), t["ans"]))); rec["unexposed"].append(float(C.same(a1(oth[i]), t["ans"])))
            if i in U:
                rec["untrained_maj"].append(float(C.same(maj(U[i]["answers"]), t["ans"])))
                rec["untrained_tries"].append(sum(C.same(y, t["ans"]) for y in U[i]["answers"]) / len(U[i]["answers"]))
                rec["untrained_any"].append(float(any(C.same(y, t["ans"]) for y in U[i]["answers"])))
            if i in G1: rec["untrained_greedy"].append(float(C.same(a1(G1[i]), t["ans"])))
            if a.gold: rec["gold"].append(float(C.same(a1(GR[i]), t["ans"])))
out = {"pairs": used, "heldout": a.heldout, "cells": {}}
import random as _r
rng = _r.Random(20261205)
for c, r in sorted(cells.items()):
    par = r.pop("_parent"); by = collections.defaultdict(list)
    for j, q in enumerate(par): by[q].append(j)
    P = list(by)
    def dd(ps): ix = [j for q in ps for j in by[q]]; return sum(r["exposed"][j] - r["unexposed"][j] for j in ix) / len(ix)
    bs = sorted(dd([rng.choice(P) for _ in P]) for _ in range(a.B)) if P else []
    out["cells"][c] = {"siblings": len(r["exposed"]), "pair_parents": len(P), **{k: mean(v) for k, v in r.items()},
                       "diff": round(dd(P), 4) if P else None, "diff_ci": [round(bs[int(0.025 * a.B)], 4), round(bs[int(0.975 * a.B) - 1], 4)] if P else None}
    print(c, json.dumps(out["cells"][c]))
json.dump(out, open(a.out, "w"), indent=1)
