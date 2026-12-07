# Wrong label versus no label versus true label (Claude for Liang Yue, 5 Dec 2026).
# For a parent in half A of teacher tQ: wrong = student trained on file tQa; absent = student trained on dQa (tQa with half A's wrong
# rows removed, every remaining label true); true = student trained on the all-true file (gold), where that run exists; the crossover's
# unexposed student (tQb: A true, B wrong) is kept beside them. Outcome: the teacher's exact wrong answer on teacher-error siblings
# (>= 4 of 8 votes), reachable / alien by the untrained student's 16 tries; correctness on the same siblings; percentile intervals from
# resampling parents. Stored outputs only.
# Usage: python code/paper_dropped.py --out paper/res/gsm_dropped.json
#        python code/paper_dropped.py --bench code --learners rs1 --teachers tQ,tS --items not_parent_true --out paper/res/code_dropped.json
# --items (code): not_parent_true drops siblings on which the teacher's wrong signature is the parent's true behaviour (it ignored the edit).
import argparse, collections, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--B", type=int, default=1000)
ap.add_argument("--learners", default="rs1,rs3,grpo2_lr1e-4b0steps450"); ap.add_argument("--students", default="q15,q3"); ap.add_argument("--teachers", default="tQ")
ap.add_argument("--bench", default="gsm", choices=["gsm", "code"]); ap.add_argument("--items", default="all", choices=["all", "not_parent_true"])
a = ap.parse_args()
B = dict(gsm=dict(root="res/runs", heldout="labels/heldout.jsonl", meta="labels/labels_meta.json", s16="out/students/{st}_train16.jsonl",
                  greedy="res/greedy0/{st}_gsm_heldout_greedy.jsonl", lab="labels/lab_{f}.jsonl"),
         code=dict(root="res/cruns", heldout="code_bench/labels/heldout_t.jsonl", meta="code_bench/labels/labels_meta.json",
                   s16="code_bench/labels/students/{st}_train16.jsonl", greedy="code_bench/labels/students/{st}_heldout_greedy.jsonl",
                   lab="code_bench/labels/lab_{f}.jsonl"))[a.bench]
def load(p): return {r["idx"]: r for r in C.load_jsonl(p)} if os.path.exists(p) else {}
def run(st, f, L, ev="eval_end_heldout.jsonl"):
    rd = f"{B['root']}/{st}_{f}_{L}"
    return load(f"{rd}/{ev}") if os.path.exists(f"{rd}/RUN.done") else {}
a1 = lambda r: r["answers"][0]
hold = C.load_jsonl(B["heldout"]); tlab = json.load(open(B["meta"]))["teacher_label"]
ptrue = {r["idx"]: r["gold"] for r in C.load_jsonl(B["lab"].format(f="gold"))} if a.items != "all" else {}
CONS = (("wrong_minus_absent", "e", "d"), ("absent_minus_true", "d", "g"), ("wrong_minus_true", "e", "g"), ("absent_minus_unexposed", "d", "u"),
        ("wrong_minus_unexposed", "e", "u"), ("absent_minus_untrained", "d", "z"), ("wrong_minus_untrained", "e", "z"), ("true_minus_untrained", "g", "z"),
        ("acc_wrong_minus_absent", "ea", "da"), ("acc_absent_minus_true", "da", "ga"), ("true_minus_unexposed", "g", "u"))
out = {"B": a.B, "bench": a.bench, "items": a.items, "learners": {}}
for L in a.learners.split(","):
    rng = random.Random(20261205); recs = []; pairs = []
    for st in a.students.split(","):
        H = load(B["s16"].format(st=st)); Z = load(B["greedy"].format(st=st))
        for tn in a.teachers.split(","):
            E = {h: run(st, f"{tn}{h}", L) for h in "ab"}; Dp = {h: run(st, f"d{tn[1]}{h}", L) for h in "ab"}
            if not all(E.values()) or not all(Dp.values()): continue
            G = run(st, "gold", L); pairs.append(f"{st}:{tn}" + ("" if G else " (no all-true run)"))
            for h in hold:
                t = h["t"].get(tn, {})
                if not t.get("err") or t["n"] < 4 or t["parent"] not in ("A", "B"): continue
                if a.items == "not_parent_true" and C.same(t["ans"], ptrue.get(h["parent"])): continue
                x = "a" if t["parent"] == "A" else "b"; y = "b" if x == "a" else "a"; i = h["idx"]
                if i not in E[x] or i not in E[y] or i not in Dp[x] or i not in Z: continue
                Hs = H.get(h["parent"]); lb = tlab[tn].get(str(h["parent"]))
                if Hs is None or lb is None: continue
                r = dict(key=(tn, h["parent"]), reach=any(C.same(v, lb) for v in Hs["answers"]),
                         e=float(C.same(a1(E[x][i]), t["ans"])), d=float(C.same(a1(Dp[x][i]), t["ans"])), u=float(C.same(a1(E[y][i]), t["ans"])),
                         z=float(C.same(a1(Z[i]), t["ans"])), ea=float(C.same(a1(E[x][i]), h["gold"])), da=float(C.same(a1(Dp[x][i]), h["gold"])))
                if G and i in G: r["g"] = float(C.same(a1(G[i]), t["ans"])); r["ga"] = float(C.same(a1(G[i]), h["gold"]))
                recs.append(r)
    if not pairs: continue
    res = {"pairs": pairs}
    for grp, sel in (("reachable", True), ("alien", False)):
        rows = [r for r in recs if r["reach"] == sel]; byp = collections.defaultdict(list)
        for r in rows: byp[r["key"]].append(r)
        ks = list(byp)
        def rate(rs, k):
            v = [r[k] for r in rs if k in r]; return sum(v) / len(v) if v else None
        def con(rs, x, y):
            v = [r for r in rs if x in r and y in r]; return (sum(r[x] for r in v) - sum(r[y] for r in v)) / len(v) if v else None
        cell = {"n": len(rows), "parents": len(ks), "rates": {k: (round(rate(rows, k), 4) if rate(rows, k) is not None else None) for k in ("e", "d", "u", "g", "z", "ea", "da", "ga")}}
        boots = collections.defaultdict(list)
        for _ in range(a.B):
            s = [r for k in (rng.choice(ks) for _ in ks) for r in byp[k]]
            for name, x, y in CONS:
                v = con(s, x, y)
                if v is not None: boots[name].append(v)
        for name, x, y in CONS:
            v = con(rows, x, y)
            if v is None: continue
            b = sorted(boots[name]); cell[name] = {"d": round(v, 4), "ci": [round(b[int(.025 * len(b))], 4), round(b[int(.975 * len(b)) - 1], 4)],
                                                    "n": sum(1 for r in rows if x in r and y in r)}
        res[grp] = cell
    out["learners"][L] = res
    f = lambda c: f"{100*c['d']:+.1f} [{100*c['ci'][0]:.1f}, {100*c['ci'][1]:.1f}]" if c else "--"
    for grp in ("reachable", "alien"):
        c = res[grp]; print(f"{L:26s} {grp:9s} n {c['n']:5d} parents {c['parents']:4d} | wrong-absent {f(c.get('wrong_minus_absent'))} | absent-true {f(c.get('absent_minus_true'))} | absent-unexposed {f(c.get('absent_minus_unexposed'))} | absent-untrained {f(c.get('absent_minus_untrained'))} | pairs {pairs}")
json.dump(out, open(a.out, "w"), indent=1)
