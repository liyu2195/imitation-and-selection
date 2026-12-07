# Analysis of the chain-of-thought program, version 2 (Claude for Liang, 4 Dec 2026). Reads downloaded run folders.
# Training rows: for each label file's wrong rows, the share where the trained student's greedy answer equals the label ("kept"),
#   against the same student and learner trained on gold, scored against the same labels ("base"); lift = kept - base.
#   Natural lift minus placebo lift, bootstrap over rows.
# Held out (the crossover): on each teacher's error items (>= 4 of 8 teacher votes for one wrong answer), share where the student
#   gives the teacher's exact wrong answer. Exposed = sibling of a parent whose wrong label was in the student's file; unexposed =
#   sibling of a parent from the other half (the student saw gold there). Placebo and gold students on the same items.
#   Paired bootstrap over parents (siblings of one parent are one cluster).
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
    if len(vals) < 20: return None
    return [round(vals[int(0.025 * len(vals))], 4), round(vals[int(0.975 * len(vals)) - 1], 4)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--labels", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--students_dir", default=""); ap.add_argument("--out", required=True); ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--min_votes", type=int, default=4)
    a = ap.parse_args()
    labs = {f: load(os.path.join(a.labels, f"lab_{f}.jsonl")) for f in FILES}
    hold = list(load(os.path.join(a.labels, "heldout.jsonl")).values())
    T = load(os.path.join(a.data, "gsm_test.jsonl"))
    runs = {}
    for rd in sorted(glob.glob(os.path.join(a.root, "*"))):
        nm = os.path.basename(rd); p = nm.split("_")
        if len(p) < 3 or p[1] not in FILES or not os.path.exists(os.path.join(rd, "RUN.done")): continue
        ev = {s: load(os.path.join(rd, f"eval_end_{s}.jsonl")) for s in ("train", "test", "heldout")}
        if ev["train"]: runs[(p[0], p[1], "_".join(p[2:]))] = ev
    res = dict(train={}, train_gaps={}, held={}, test={})
    rng = random.Random(20261204)
    # test accuracy
    for (st, f, L), ev in runs.items():
        if ev["test"]: res["test"][f"{st}_{f}_{L}"] = r4(mean([C.same(a1(ev["test"][i]), T[i]["gold"]) for i in ev["test"] if i in T]))
    # training rows
    for (st, f, L), ev in runs.items():
        if f == "gold": continue
        W = [i for i, r in labs[f].items() if r["kind"] == "wrong" and i in ev["train"]]
        kept = {i: C.same(a1(ev["train"][i]), labs[f][i]["label"]) for i in W}
        g = runs.get((st, "gold", L))
        base = {i: C.same(a1(g["train"].get(i)), labs[f][i]["label"]) for i in W} if g else {}
        right = {i: C.same(a1(ev["train"][i]), labs[f][i]["gold"]) for i in W}
        rr = dict(n=len(W), kept=r4(mean(list(kept.values()))), base=r4(mean(list(base.values()))) if base else None,
                  gold_on_wrong_rows=r4(mean(list(right.values()))))
        if base: rr["lift"] = r4(rr["kept"] - rr["base"])
        if a.students_dir:
            H = load(os.path.join(a.students_dir, f"{st}_train16.jsonl"))
            if H:
                ph = {i: mean([C.same(x, labs[f][i]["label"]) for x in H[i]["answers"]]) for i in W if i in H}
                rr["heard16"] = r4(mean([1.0 if v > 0 else 0.0 for v in ph.values()])); rr["p16"] = r4(mean(list(ph.values())))
        res["train"][f"{st}_{f}_{L}"] = rr; rr["_k"] = kept; rr["_b"] = base
    for (st, f, L) in runs:
        if not f.startswith(("tQ", "tS")): continue
        nat = res["train"][f"{st}_{f}_{L}"]
        for pl in ("pB", "pQ"):
            plc = res["train"].get(f"{st}_{pl}_{L}")
            if not plc or not nat["_b"] or not plc["_b"]: continue
            kn, bn, kp, bp = nat["_k"], nat["_b"], plc["_k"], plc["_b"]; In, Ip = list(kn), list(kp); boots = []
            for _ in range(a.B):
                sn = [rng.choice(In) for _ in In]; sp = [rng.choice(Ip) for _ in Ip]
                boots.append(mean([kn[i] - bn[i] for i in sn]) - mean([kp[i] - bp[i] for i in sp]))
            res["train_gaps"][f"{st}_{f}_{L} - {pl}"] = dict(lift_gap=r4(nat["lift"] - plc["lift"]), ci=ci(boots))
    for rr in res["train"].values(): rr.pop("_k", None); rr.pop("_b", None)
    # held out crossover
    for (st, L) in sorted({(k[0], k[2]) for k in runs}):
        for tn in ("tQ", "tS"):
            def held(f):
                r = runs.get((st, f, L)); return r["heldout"] if r and r["heldout"] else None
            ra, rb, rpB, rpQ, rg = held(tn + "a"), held(tn + "b"), held("pB"), held("pQ"), held("gold")
            if not (ra or rb): continue
            items = [h for h in hold if h["t"].get(tn, {}).get("err") and h["t"][tn]["n"] >= a.min_votes and h["t"][tn]["parent"] in ("A", "B", "parent_right")]
            def hit(run, h): return None if run is None or h["idx"] not in run else (1.0 if C.same(a1(run[h["idx"]]), h["t"][tn]["ans"]) else 0.0)
            per = collections.defaultdict(lambda: collections.defaultdict(list))   # parent -> arm -> hits
            for h in items:
                s = h["t"][tn]["parent"]; P = per[h["parent"]]
                if s in ("A", "B"):
                    own, other = (ra, rb) if s == "A" else (rb, ra)
                    for arm, run in (("exposed", own), ("unexposed", other), ("pB", rpB), ("pQ", rpQ), ("gold", rg)):
                        v = hit(run, h)
                        if v is not None: P[arm].append(v)
                else:
                    for arm, run in (("pr_nat_a", ra), ("pr_nat_b", rb), ("pr_pB", rpB), ("pr_pQ", rpQ), ("pr_gold", rg)):
                        v = hit(run, h)
                        if v is not None: P[arm].append(v)
            arms = ["exposed", "unexposed", "pB", "pQ", "gold", "pr_nat_a", "pr_nat_b", "pr_pB", "pr_pQ", "pr_gold"]
            def rates(parents):
                out = {}
                for arm in arms:
                    v = [x for p in parents for x in per[p].get(arm, [])]
                    out[arm] = (mean(v), len(v))
                return out
            pts = list(per); full = rates(pts)
            rr = {arm: [r4(full[arm][0]), full[arm][1]] for arm in arms if full[arm][1]}
            pairs = [("exposed", "unexposed"), ("exposed", "pB"), ("exposed", "pQ"), ("exposed", "gold"), ("unexposed", "pB"), ("unexposed", "gold"), ("pB", "gold"), ("pQ", "gold")]
            boots = collections.defaultdict(list)
            for _ in range(a.B):
                s = rates([rng.choice(pts) for _ in pts])
                for x, y in pairs:
                    if s[x][0] is not None and s[y][0] is not None: boots[f"{x}-{y}"].append(s[x][0] - s[y][0])
            for x, y in pairs:
                if full[x][1] and full[y][1]: rr[f"{x}-{y}"] = dict(d=r4(full[x][0] - full[y][0]), ci=ci(boots[f"{x}-{y}"]))
            rr["parents"] = len(pts)
            res["held"][f"{st}_{L}_{tn}"] = rr
    json.dump(res, open(a.out, "w"), indent=1)
    print("TEST", json.dumps(res["test"]))
    for k, v in res["train"].items(): print("TRAIN", k, json.dumps(v))
    for k, v in res["train_gaps"].items(): print("GAP", k, json.dumps(v))
    for k, v in res["held"].items(): print("HELD", k, json.dumps(v))

if __name__ == "__main__":
    main()
