# Code benchmark, strong-to-weak teacher (tC = Qwen2.5-Coder-7B-Instruct): what its students take from it (Claude for Liang Yue, 5 Dec 2026).
# Measures as filed in forecasts/code_strong_teacher_forecast_2026-12-05.md before the runs:
#  (1) test pass@1 on the 500 held-out problems, trained minus untrained (greedy), per student and pooled; intervals over test problems;
#  (2) on teacher-error siblings (the teacher's majority wrong, not crashing, >= --min_votes of 8 votes; every such sibling, whatever its
#      parent's label), split by reachability AT THE SIBLING (the untrained student gives that wrong signature in >= 1 of its 16 tries on
#      the sibling: reachable; never: alien): rate of the teacher's exact wrong signature after training minus the untrained student's
#      greedy rate, the same for correctness, and distillation minus rejection sampling on the same items; intervals over parents;
#  secondary: the crossover difference (exposed minus unexposed) on siblings of parents in halves A or B.
# A learner's two runs (files tCa and tCb) are averaged item by item. Reads stored evaluations only.
# Usage (from rlfix/cot): python3 code/paper_strong.py --out paper/res/code_strong.json
import argparse, collections, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if p and os.path.exists(p) else {}
def a1(x): return (x.get("answers") or [None])[0] if x else None
def sampled(p, want):
    """training problems on which some training rollout gave exactly the wanted label (RL rollout log); None when the run has no log"""
    if not os.path.exists(p): return None
    out = set()
    for l in open(p):
        r = json.loads(l); w = want.get(r["idx"])
        if w is not None and any(x == w for x in r["a"]): out.add(r["idx"])
    return out
def mean(v): return sum(v) / len(v) if v else None
def r4(x): return None if x is None else round(x, 4)
def pci(v):
    v = sorted(v); return [r4(v[int(0.025 * len(v))]), r4(v[min(len(v) - 1, int(0.975 * len(v)))])] if v else None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--labels", default="code_bench/labels"); ap.add_argument("--root", default="res/cruns")
    ap.add_argument("--students", default="q15,q3"); ap.add_argument("--learners", default="rs1,dsftC"); ap.add_argument("--min_votes", type=int, default=4)
    ap.add_argument("--B", type=int, default=1000); ap.add_argument("--out", required=True)
    ap.add_argument("--items", default="all", choices=["all", "not_parent_true", "parent_true"],
                    help="teacher-error siblings to score: parent_true = the teacher's wrong sibling signature is the PARENT's true behaviour (it ignored the edit)")
    a = ap.parse_args(); rng = random.Random(20261205); sts = a.students.split(","); Ls = a.learners.split(",")
    T = load(os.path.join(a.labels, "heldout_tC.jsonl")); test = load(os.path.join(a.labels, "test.jsonl"))
    WL = json.load(open(os.path.join(a.labels, "wrong_label_tC.json")))   # training problem -> the teacher's wrong label
    items = {i: h for i, h in T.items() if h["t"]["tC"]["err"] and h["t"]["tC"]["n"] >= a.min_votes}
    ptrue = {json.loads(l)["idx"]: json.loads(l)["gold"] for l in open(os.path.join(a.labels, "lab_gold.jsonl"))}   # training problem -> its true signature
    if a.items != "all":
        items = {i: h for i, h in items.items() if C.same(h["t"]["tC"]["ans"], ptrue.get(h["parent"])) == (a.items == "parent_true")}
    out = dict(min_votes=a.min_votes, items=a.items, B=a.B, teacher_error_siblings=len(items), parents=len({h["parent"] for h in items.values()}), students={}, pooled={})
    rec = collections.defaultdict(lambda: collections.defaultdict(list))   # parent -> "<group>:<learner>:<measure>" -> values (pooled over students)
    rowrec = collections.defaultdict(lambda: collections.defaultdict(list))   # wrong training row -> "row_<group>:<learner>:<measure>" -> values
    LAB = {f: load(os.path.join(a.labels, f"lab_tC{f}.jsonl")) for f in "ab"}
    tst = collections.defaultdict(lambda: collections.defaultdict(list))   # test problem -> "<learner>" -> trained minus untrained (pooled over students)
    for st in sts:
        S = dict(runs={})
        U = load(os.path.join(a.labels, "students", f"{st}_heldout_greedy.jsonl")); U16 = load(os.path.join(a.labels, "students", f"{st}_sib16.jsonl"))
        P16 = load(os.path.join(a.labels, "students", f"{st}_train16.jsonl")); UT = load(os.path.join(a.labels, "students", f"{st}_test_greedy.jsonl"))
        R = {L: {f: load(os.path.join(a.root, f"{st}_tC{f}_{L}", "eval_end_heldout.jsonl")) for f in "ab"} for L in Ls}
        RT = {L: {f: load(os.path.join(a.root, f"{st}_tC{f}_{L}", "eval_end_test.jsonl")) for f in "ab"} for L in Ls}
        have = [L for L in Ls if R[L]["a"] and R[L]["b"]]; S["learners"] = have; S["sib16"] = bool(U16)
        # all-true twins (forecast addendum 7): the same learner on labels with no teacher mistake, answers on the same siblings. The twin of
        # one round of sampling for q3 is round 1 of its all-true three-round run (adapter r1), evaluated on these siblings afterwards.
        G = {}
        for L in have:
            for run in ([f"{st}_gold_{L}"] + ([f"{st}_gold_rs3"] if L == "rs1" else [])):
                for fn in ("eval_end_heldoutC.jsonl",) + (("eval_end_heldout.jsonl",) if L == "dsftC" else ()):
                    g = load(os.path.join(a.root, run, fn))
                    if g and L not in G: G[L] = g; S["runs"][f"gold_{L}"] = f"{run}/{fn}"
            gt = load(os.path.join(a.root, f"{st}_gold_{L}", "eval_end_test.jsonl"))
            if gt and UT and L in G:
                S["runs"][f"gold_{L}_test"] = r4(mean([float(C.same(a1(gt.get(i)), test[i]["gold"])) for i in test]))
                for i in test:
                    if i in UT: tst[i]["gold_" + L].append(float(C.same(a1(gt.get(i)), test[i]["gold"])) - float(C.same(a1(UT[i]), test[i]["gold"])))
        if UT:
            S["test_untrained"] = r4(mean([float(C.same(a1(UT[i]), test[i]["gold"])) for i in test if i in UT]))
            for L in Ls:
                for f in "ab":
                    if RT[L][f]: S["runs"][f"tC{f}_{L}_test"] = r4(mean([float(C.same(a1(RT[L][f].get(i)), test[i]["gold"])) for i in test]))
                if RT[L]["a"] and RT[L]["b"]:
                    for i in test:
                        if i in UT: tst[i][L].append(mean([float(C.same(a1(RT[L][f].get(i)), test[i]["gold"])) for f in "ab"]) - float(C.same(a1(UT[i]), test[i]["gold"])))
        n_reach = n_alien = 0
        for i, h in items.items():
            t = h["t"]["tC"]
            if i not in U or any(i not in R[L][f] for L in have for f in "ab"): continue
            grp = ("reachable" if any(C.same(y, t["ans"]) for y in U16[i]["answers"]) else "alien") if i in U16 else "unknown"
            n_reach += grp == "reachable"; n_alien += grp == "alien"
            u_w = float(C.same(a1(U[i]), t["ans"])); u_c = float(C.same(a1(U[i]), h["gold"])); v = {}
            for L in have:
                v[L + ":wrong"] = mean([float(C.same(a1(R[L][f][i]), t["ans"])) for f in "ab"]) - u_w
                v[L + ":correct"] = mean([float(C.same(a1(R[L][f][i]), h["gold"])) for f in "ab"]) - u_c
                v[L + ":wrong_rate"] = mean([float(C.same(a1(R[L][f][i]), t["ans"])) for f in "ab"])
            v["untrained:wrong_rate"] = u_w
            for L in have:   # the learner on the teacher's files against its all-true twin, on the same items
                if L in G and i in G[L]:
                    gw = float(C.same(a1(G[L][i]), t["ans"])); v[f"gold_{L}:wrong_rate"] = gw; v[f"gold_{L}:wrong"] = gw - u_w
                    v[f"{L}_minus_gold:wrong"] = v[L + ":wrong_rate"] - gw; v[f"gold_{L}:correct"] = float(C.same(a1(G[L][i]), h["gold"])) - u_c
            for L in have:   # distillation against each sampling learner, on the same items
                if L != "dsftC" and "dsftC" in have: v[f"dsftC_minus_{L}:wrong"] = v["dsftC:wrong"] - v[L + ":wrong"]
            if t["parent"] in ("A", "B"):   # crossover: the run whose file kept the parent's wrong label against the run whose file restored it
                own, oth = ("a", "b") if t["parent"] == "A" else ("b", "a")
                pg = "reachable" if any(C.same(y, WL[h["parent"]]) for y in P16.get(h["parent"], {}).get("answers", [])) else "alien"
                for L in have:
                    v[f"{L}:crossover_{pg}"] = float(C.same(a1(R[L][own][i]), t["ans"])) - float(C.same(a1(R[L][oth][i]), t["ans"]))
                    v[f"{L}:crossover_all"] = v[f"{L}:crossover_{pg}"]
            for g in (grp, "all"):
                for k, x in v.items(): rec[h["parent"]][f"{g}:{k}"].append(x)
        S["items_reachable"] = n_reach; S["items_alien"] = n_alien; out["students"][st] = S
        # On the wrong rows themselves (within-learner crossover): the run whose file kept the row's wrong label against the run whose
        # file restored it, greedy answer on that training problem; reachable when one of the untrained student's 16 tries gives the label.
        RTr = {L: {f: load(os.path.join(a.root, f"{st}_tC{f}_{L}", "eval_end_train.jsonl")) for f in "ab"} for L in have}
        n_row = collections.Counter()
        SAM = {L: {f: sampled(os.path.join(a.root, f"{st}_tC{f}_{L}", "grpo", "samples.jsonl"), WL) for f in "ab"} for L in have}
        for p, wl in WL.items():
            own = "a" if C.same(LAB["a"][p]["label"], wl) else ("b" if C.same(LAB["b"][p]["label"], wl) else None)
            if own is None: continue
            oth = "b" if own == "a" else "a"; pg = "reachable" if any(C.same(y, wl) for y in P16.get(p, {}).get("answers", [])) else "alien"
            for L in have:
                if p not in RTr[L][own] or p not in RTr[L][oth]: continue
                e = float(C.same(a1(RTr[L][own][p]), wl)); u = float(C.same(a1(RTr[L][oth][p]), wl))
                gs = [pg, "all"]
                if SAM.get(L, {}).get(own) is not None:   # RL: did a training rollout of the exposed run ever give the wrong label?
                    sm = "sampled" if p in SAM[L][own] else "never"; gs += [f"{pg}_{sm}", f"all_{sm}"]
                for g in gs:
                    rowrec[p][f"row_{g}:{L}:crossover"].append(e - u); rowrec[p][f"row_{g}:{L}:exposed_rate"].append(e); rowrec[p][f"row_{g}:{L}:unexposed_rate"].append(u)
            n_row[pg] += 1
        S["wrong_rows_reachable"] = n_row["reachable"]; S["wrong_rows_alien"] = n_row["alien"]
    keys = sorted({k for p in rec.values() for k in p}); pts = sorted(rec)
    def stat(ps, k): return mean([x for p in ps for x in rec[p].get(k, [])])
    for k in keys:
        gp = [p for p in pts if rec[p].get(k)]; n = sum(len(rec[p][k]) for p in gp)
        rk = random.Random("20261205:" + k)   # one generator per quantity, so adding a learner leaves the other intervals unchanged
        bt = [stat([rk.choice(gp) for _ in gp], k) for _ in range(a.B)]
        out["pooled"][k] = dict(d=r4(stat(gp, k)), ci=pci([b for b in bt if b is not None]), n=n, parents=len(gp))
    rp = sorted(rowrec)
    for k in sorted({k for p in rowrec.values() for k in p}):
        gp = [p for p in rp if rowrec[p].get(k)]; f = lambda ps: mean([x for p in ps for x in rowrec[p][k]]); rk = random.Random("20261205:" + k)
        out["pooled"][k] = dict(d=r4(f(gp)), ci=pci([f([rk.choice(gp) for _ in gp]) for _ in range(a.B)]), n=sum(len(rowrec[p][k]) for p in gp), parents=len(gp))
    tp = sorted(tst)
    for L in Ls + ["gold_" + L for L in Ls]:
        gp = [p for p in tp if tst[p].get(L)]
        if not gp: continue
        f = lambda ps: mean([x for p in ps for x in tst[p][L]])
        rk = random.Random("20261205:test:" + L)
        out["pooled"][f"test:{L}"] = dict(d=r4(f(gp)), ci=pci([f([rk.choice(gp) for _ in gp]) for _ in range(a.B)]), n=sum(len(tst[p][L]) for p in gp), problems=len(gp))
    for L in Ls:   # distillation minus each sampling learner on the test problems both have
        gp = [p for p in tp if tst[p].get(L) and tst[p].get("dsftC") and len(tst[p][L]) == len(tst[p]["dsftC"])]
        if L == "dsftC" or not gp: continue
        f = lambda ps: mean([x - y for p in ps for x, y in zip(tst[p]["dsftC"], tst[p][L])])
        rk = random.Random("20261205:test:dsftC_minus_" + L)
        out["pooled"][f"test:dsftC_minus_{L}"] = dict(d=r4(f(gp)), ci=pci([f([rk.choice(gp) for _ in gp]) for _ in range(a.B)]), n=sum(len(tst[p][L]) for p in gp), problems=len(gp))
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "pooled"}))
    for k, v in out["pooled"].items():
        if k.endswith("_rate"): print(f"{k:44s} rate {100 * v['d']:5.1f}  n {v['n']}")
        else: print(f"{k:44s} {100 * v['d']:+5.1f} [{100 * v['ci'][0]:+.1f}, {100 * v['ci'][1]:+.1f}]  n {v['n']}")

if __name__ == "__main__":
    main()
