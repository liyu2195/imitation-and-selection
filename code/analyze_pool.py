# Pooled views of the chain-of-thought program (Claude for Liang, 4 Dec 2026).
# 1. Held-out crossover pooled over students and both teachers, per learner: exposed / unexposed / placebo / gold rates of giving the
#    teacher's exact wrong answer; differences with a bootstrap over parent problems (a parent's siblings, under both teachers and in
#    every student, form one cluster).
# 2. Training rows split by untrained hearing (any of the student's 16 untrained samples gives the label): kept by the trained student,
#    minus the gold-trained student's rate on the same rows, for heard and silent rows; hearing AUC (p16 as the score, kept as the outcome).
import argparse, collections, glob, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

FILES = ["gold", "tQa", "tQb", "tSa", "tSb", "pB", "pQ"]
def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else {}
def a1(x): return (x.get("answers") or [None])[0] if x else None
def mean(v): return sum(v) / len(v) if v else None
def r4(x): return None if x is None else round(x, 4)
def ci(vals):
    vals = sorted(v for v in vals if v is not None)
    return [round(vals[int(0.025 * len(vals))], 4), round(vals[int(0.975 * len(vals)) - 1], 4)] if len(vals) >= 20 else None
def auc(pos, neg):
    if not pos or not neg: return None
    s = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg); return s / (len(pos) * len(neg))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--labels", required=True); ap.add_argument("--students_dir", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--B", type=int, default=1000); ap.add_argument("--min_votes", type=int, default=4)
    ap.add_argument("--only_students", default="", help="comma-separated students to pool (default: all)")
    ap.add_argument("--only_teachers", default="", help="comma-separated teachers to pool, tQ and/or tS (default: both)")
    a = ap.parse_args()
    labs = {f: load(os.path.join(a.labels, f"lab_{f}.jsonl")) for f in FILES}
    hold = list(load(os.path.join(a.labels, "heldout.jsonl")).values())
    runs = {}
    for rd in sorted(glob.glob(os.path.join(a.root, "*"))):
        p = os.path.basename(rd).split("_")
        if len(p) < 3 or p[1] not in FILES or not os.path.exists(os.path.join(rd, "RUN.done")): continue
        ev = {s: load(os.path.join(rd, f"eval_end_{s}.jsonl")) for s in ("train", "heldout")}
        if ev["train"]: runs[(p[0], p[1], "_".join(p[2:]))] = ev
    res = dict(held_pooled={}, heard_split={}, held_by_parent_hearing={})
    tlab = json.load(open(os.path.join(a.labels, "labels_meta.json")))["teacher_label"]
    hear16 = {st: load(os.path.join(a.students_dir, f"{st}_train16.jsonl")) for st in sorted({k[0] for k in runs})}
    def heard_parent(st, tn, parent):   # the untrained student says the teacher's wrong label on the parent in >= 1 of 16 samples
        H = hear16.get(st, {}).get(parent); lab = tlab[tn].get(str(parent))
        return None if H is None or lab is None else any(C.same(y, lab) for y in H["answers"])
    rng = random.Random(20261204)
    learners = sorted({k[2] for k in runs}); students = sorted({k[0] for k in runs})
    # distillation is run per teacher (dsftQ on the tQ files, dsftS on the tS files, each with its own gold-distilled control); pool them
    BYT = {"dsft": {"tQ": "dsftQ", "tS": "dsftS"}}
    if any(k[2] in ("dsftQ", "dsftS") for k in runs): learners.append("dsft")
    if a.only_students: students = [x for x in students if x in a.only_students.split(",")]
    for L in learners:
        per = collections.defaultdict(lambda: collections.defaultdict(list)); combos = []
        for st in students:
            for tn in (a.only_teachers.split(",") if a.only_teachers else ("tQ", "tS")):
                LL = BYT.get(L, {}).get(tn, L)
                H = {f: (runs.get((st, f, LL)) or {}).get("heldout") for f in (tn + "a", tn + "b", "pB", "pQ", "gold")}
                if not (H[tn + "a"] and H[tn + "b"]): continue
                combos.append(f"{st}:{tn}")
                for h in hold:
                    t = h["t"].get(tn, {})
                    if not t.get("err") or t["n"] < a.min_votes or t["parent"] not in ("A", "B"): continue
                    own, other = (H[tn + "a"], H[tn + "b"]) if t["parent"] == "A" else (H[tn + "b"], H[tn + "a"])
                    hp = heard_parent(st, tn, h["parent"]); grp = "heard" if hp else "silent"
                    for arm, run in (("exposed", own), ("unexposed", other), ("pB", H["pB"]), ("pQ", H["pQ"]), ("gold", H["gold"])):
                        if run and h["idx"] in run:
                            v = 1.0 if C.same(a1(run[h["idx"]]), t["ans"]) else 0.0
                            per[h["parent"]][arm].append(v); per[h["parent"]][grp + ":" + arm].append(v)
        if not combos: continue
        arms = ["exposed", "unexposed", "pB", "pQ", "gold"]
        def rates(ps): return {arm: mean([x for p in ps for x in per[p].get(arm, [])]) for arm in arms}
        pts = list(per); full = rates(pts); rr = dict(combos=combos, parents=len(pts), **{arm: r4(full[arm]) for arm in arms})
        pairs = [("exposed", "unexposed"), ("exposed", "pB"), ("exposed", "pQ"), ("exposed", "gold"), ("unexposed", "pB"), ("unexposed", "gold")]
        boots = collections.defaultdict(list)
        for _ in range(a.B):
            s = rates([rng.choice(pts) for _ in pts])
            for x, y in pairs:
                if s[x] is not None and s[y] is not None: boots[x + "-" + y].append(s[x] - s[y])
        for x, y in pairs:
            if full[x] is not None and full[y] is not None: rr[x + "-" + y] = dict(d=r4(full[x] - full[y]), ci=ci(boots[x + "-" + y]))
        res["held_pooled"][L] = rr
        hb = {}
        for grp in ("heard", "silent"):
            g_arms = [grp + ":" + x for x in arms]
            def rates_g(ps): return {x: mean([v for p in ps for v in per[p].get(x, [])]) for x in g_arms}
            fg = rates_g(pts); n = {x: sum(len(per[p].get(x, [])) for p in pts) for x in g_arms}
            gb = collections.defaultdict(list)
            for _ in range(a.B):
                s2 = rates_g([rng.choice(pts) for _ in pts])
                for x, y in (("exposed", "unexposed"), ("exposed", "gold"), ("exposed", "pB")):
                    X, Y = grp + ":" + x, grp + ":" + y
                    if s2[X] is not None and s2[Y] is not None: gb[x + "-" + y].append(s2[X] - s2[Y])
            out = {x.split(":")[1]: [r4(fg[x]), n[x]] for x in g_arms if n[x]}
            for x, y in (("exposed", "unexposed"), ("exposed", "gold"), ("exposed", "pB")):
                X, Y = grp + ":" + x, grp + ":" + y
                if fg[X] is not None and fg[Y] is not None: out[x + "-" + y] = dict(d=r4(fg[X] - fg[Y]), ci=ci(gb[x + "-" + y]))
            hb[grp] = out
        res["held_by_parent_hearing"][L] = hb
    for (st, f, L), ev in sorted(runs.items()):
        if f == "gold": continue
        g = runs.get((st, "gold", L)); Hs = load(os.path.join(a.students_dir, f"{st}_train16.jsonl"))
        if not g or not Hs: continue
        W = [i for i, r in labs[f].items() if r["kind"] == "wrong" and i in ev["train"] and i in Hs]
        p16 = {i: mean([1.0 if C.same(x, labs[f][i]["label"]) else 0.0 for x in Hs[i]["answers"]]) for i in W}
        kept = {i: C.same(a1(ev["train"][i]), labs[f][i]["label"]) for i in W}
        base = {i: C.same(a1(g["train"].get(i)), labs[f][i]["label"]) for i in W}
        out = {}
        for grp, sel in (("heard", lambda i: p16[i] > 0), ("silent", lambda i: p16[i] == 0)):
            I = [i for i in W if sel(i)]
            if I: out[grp] = dict(n=len(I), kept=r4(mean([kept[i] for i in I])), base=r4(mean([base[i] for i in I])), lift=r4(mean([kept[i] - base[i] for i in I])))
        out["auc_p16_kept"] = r4(auc([p16[i] for i in W if kept[i]], [p16[i] for i in W if not kept[i]]))
        res["heard_split"][f"{st}_{f}_{L}"] = out
    json.dump(res, open(a.out, "w"), indent=1)
    for k, v in res["held_pooled"].items(): print("POOLED", k, json.dumps(v))
    for k, v in res["held_by_parent_hearing"].items(): print("BYHEAR", k, json.dumps(v))
    for k, v in res["heard_split"].items(): print("SPLIT", k, json.dumps(v))

if __name__ == "__main__":
    main()
