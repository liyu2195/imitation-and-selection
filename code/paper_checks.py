# Robustness checks on stored GSM8K outputs (Claude for Liang Yue, 6 Dec 2026). CPU only; reads stored evaluations.
# Items as code/paper_stats.py --bench gsm --untrained greedy: teacher-error siblings (one wrong answer in >= 4 of the teacher's 8 samples)
# of parents in half A or B; exposed / unexposed = the student trained on the file that carries / restores the parent's wrong label.
#   bins   The crossover by how often the untrained student gives the wrong label on its training problem (k of 16 tries: 0, 1, 2-3,
#          4-7, 8+), on siblings and on the training row itself, with fixed effects for the label (teacher, parent) and for the student:
#          the same wrong label is compared across students that say it more or less often. Weighted least squares after removing label
#          means; student dummies; reference bin k = 0; intervals by resampling labels.
#   odds   Exposed against unexposed as an odds ratio (Haldane correction) for reachable and alien parents, and the ratio of the two,
#          beside the difference in points; intervals over parents.
#   twoway Pooled exposed minus unexposed with pairs resampled as well as parents within each pair.
# Usage: python3 code/paper_checks.py --specs paper/specs/gsm_main.json --main paper/res/gsm_main.json --out paper/res/gsm_checks.json
import argparse, collections, glob, json, math, os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

ROOT, LB, ST, GREEDY = "res/runs", "labels", "out/students", "res/greedy0/{st}_gsm_heldout_greedy.jsonl"
LEARNERS = ["dsft", "rs1", "rs3", "rl_strong_150_4seed", "rl_strong_450_s1"]
BINS = [("0", 0, 0), ("1", 1, 1), ("2-3", 2, 3), ("4-7", 4, 7), ("8+", 8, 16)]
def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if p and os.path.exists(p) else {}
def a1(x): return (x.get("answers") or [None])[0] if x else None
def r4(x): return None if x is None else round(float(x), 4)
def binof(k): return next(i for i, (_, lo, hi) in enumerate(BINS) if lo <= k <= hi)
def pct(v, B): v = sorted(v); return [r4(v[int(0.025 * B)]), r4(v[int(0.975 * B) - 1])]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--specs", required=True); ap.add_argument("--main", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=1000); ap.add_argument("--min_votes", type=int, default=4); a = ap.parse_args()
    specs = json.load(open(a.specs)); main_res = json.load(open(a.main))["learners"]
    tlab = json.load(open(f"{LB}/labels_meta.json"))["teacher_label"]; hold = C.load_jsonl(f"{LB}/heldout.jsonl")
    cache = {}
    def get(key, f):
        if key not in cache: cache[key] = f()
        return cache[key]
    def run(st, f, L, ev):
        rd = f"{ROOT}/{st}_{f}_{L}"
        return get((st, f, L, ev), lambda: load(f"{rd}/{ev}") if os.path.exists(f"{rd}/RUN.done") else {})
    students_all = sorted({os.path.basename(d).split("_")[0] for d in glob.glob(f"{ROOT}/*_*_*")} & {"q15", "q3", "phi", "q7", "q14"})
    out = {"B": a.B, "bins": {}, "odds": {}, "twoway": {}}
    for label in LEARNERS:
        sp = specs[label]; sib, rows = [], []
        for st in sp.get("students", students_all):
            H = get(("h16", st), lambda: load(f"{ST}/{st}_train16.jsonl")); U = get(("u", st), lambda: load(GREEDY.format(st=st)))
            if not H or not U: continue
            for tn in sp.get("teachers", ["tQ", "tS"]):
                L = sp.get(tn[1])
                if not L: continue
                Ls = sp.get("seeds", {}).get(f"{st}:{tn}", [L])   # several seeds of one pair: outcomes are means over the seeds (as paper_stats.py)
                SA = [run(st, tn + "a", x, "eval_end_heldout.jsonl") for x in Ls]; SB = [run(st, tn + "b", x, "eval_end_heldout.jsonl") for x in Ls]
                if not (all(SA) and all(SB)): continue
                for h in hold:
                    t = h["t"].get(tn, {})
                    if not t.get("err") or t["n"] < a.min_votes or t["parent"] not in ("A", "B"): continue
                    owns, oths = (SA, SB) if t["parent"] == "A" else (SB, SA); i = h["idx"]
                    if any(i not in o for o in owns) or any(i not in o for o in oths) or i not in U: continue
                    Hs = H.get(h["parent"]); lb = tlab[tn].get(str(h["parent"]))
                    if Hs is None or lb is None: continue
                    k = sum(1 for y in Hs["answers"] if C.same(y, lb))
                    sib.append(dict(pair=f"{st}:{tn}", st=st, lab=(tn, h["parent"]), parent=h["parent"], k=k, grp="shared" if k else "alien",
                                    e=sum(float(C.same(a1(o[i]), t["ans"])) for o in owns) / len(owns), u=sum(float(C.same(a1(o[i]), t["ans"])) for o in oths) / len(oths)))
                TA = [run(st, tn + "a", x, "eval_end_train.jsonl") for x in Ls]; TB = [run(st, tn + "b", x, "eval_end_train.jsonl") for x in Ls]
                for hf, owns, oths in (("a", TA, TB), ("b", TB, TA)):
                    for i, r in get(("lab", tn + hf), lambda: load(f"{LB}/lab_{tn}{hf}.jsonl")).items():
                        if r.get("kind") != "wrong" or i not in H or any(i not in o for o in owns) or any(i not in o for o in oths): continue
                        k = sum(1 for y in H[i]["answers"] if C.same(y, r["label"]))
                        rows.append(dict(st=st, lab=(tn, i), k=k, e=sum(float(C.same(a1(o[i]), r["label"])) for o in owns) / len(owns),
                                         u=sum(float(C.same(a1(o[i]), r["label"])) for o in oths) / len(oths)))
        # the items must be those of the pooled table
        for g in ("shared", "alien"):
            S = [x for x in sib if x["grp"] == g]; d = sum(x["e"] - x["u"] for x in S) / len(S)
            assert len(S) == main_res[label][g]["n"] and abs(d - main_res[label][g]["difference"]["d"]) < 6e-5, (label, g, len(S), d, main_res[label][g]["n"], main_res[label][g]["difference"]["d"])

        # ---- bins with label and student fixed effects
        def fe(units, tag):
            # units: (label id, student, bin, y, weight)
            sts = sorted({x[1] for x in units}); nb = len(BINS) - 1; ncol = nb + len(sts) - 1
            by = collections.defaultdict(list)
            for x in units: by[x[0]].append(x)
            XtX, Xty, ident = {}, {}, 0
            for lid, us in by.items():
                X = np.zeros((len(us), ncol)); y = np.array([x[3] for x in us]); w = np.array([x[4] for x in us], float)
                for j, x in enumerate(us):
                    if x[2] > 0: X[j, x[2] - 1] = 1
                    si = sts.index(x[1])
                    if si > 0: X[j, nb + si - 1] = 1
                Xd = X - (w[:, None] * X).sum(0) / w.sum(); yd = y - (w * y).sum() / w.sum()
                XtX[lid] = (Xd * w[:, None]).T @ Xd; Xty[lid] = (Xd * w[:, None]).T @ yd
                ident += len({x[2] for x in us}) > 1
            ids = sorted(by); solve = lambda ls: np.linalg.lstsq(sum(XtX[l] for l in ls), sum(Xty[l] for l in ls), rcond=None)[0][:nb]
            beta = solve(ids); rg = random.Random(f"20261206:checks:bins:{label}:{tag}"); bt = [solve([rg.choice(ids) for _ in ids]) for _ in range(a.B)]
            # raw means by bin, with intervals from resampling labels (a generator of its own, so the fixed-effects intervals above are unchanged)
            sm = {lid: [[0.0, 0.0] for _ in BINS] for lid in ids}
            for x in units: sm[x[0]][x[2]][0] += x[3] * x[4]; sm[x[0]][x[2]][1] += x[4]
            def rawmean(ls):
                t = [[0.0, 0.0] for _ in BINS]
                for l in ls:
                    for bi, q in enumerate(sm[l]): t[bi][0] += q[0]; t[bi][1] += q[1]
                return [q[0] / q[1] if q[1] else 0.0 for q in t]
            rg2 = random.Random(f"20261206:checks:rawbins:{label}:{tag}"); rb = [rawmean([rg2.choice(ids) for _ in ids]) for _ in range(a.B)]
            raw = {}
            for bi, (bn, _, _) in enumerate(BINS):
                ub = [x for x in units if x[2] == bi]; wt = max(1e-9, sum(x[4] for x in ub))
                raw[bn] = dict(units=len(ub), weight=r4(sum(x[4] for x in ub)), d=r4(sum(x[3] * x[4] for x in ub) / wt) if ub else None,
                               ci=pct([b[bi] for b in rb], a.B), tries=r4(sum(x[5] * x[4] for x in ub) / wt) if ub else None)
            return dict(labels=len(ids), labels_with_two_bins=int(ident), students=sts, raw=raw,
                        fe={BINS[i + 1][0]: dict(d=r4(beta[i]), ci=pct([b[i] for b in bt], a.B)) for i in range(nb)})
        su = collections.defaultdict(list)
        for x in sib: su[(x["lab"], x["st"], binof(x["k"]), x["k"])].append(x["e"] - x["u"])
        out["bins"][label] = dict(siblings=fe([(k[0], k[1], k[2], sum(v) / len(v), len(v), k[3]) for k, v in su.items()], "sib"),
                                  rows=fe([(x["lab"], x["st"], binof(x["k"]), x["e"] - x["u"], 1.0, x["k"]) for x in rows], "row"))

        # ---- odds ratios, parents resampled (reachable and alien drawn jointly)
        per = collections.defaultdict(lambda: collections.defaultdict(list))
        for x in sib: per[x["parent"]][x["grp"]].append((x["e"], x["u"]))
        P = sorted(per)
        def lor(ps, g):
            v = [t for p in ps for t in per[p].get(g, [])]; n = len(v); e = sum(t[0] for t in v); u = sum(t[1] for t in v)
            return math.log((e + 0.5) / (n - e + 0.5)) - math.log((u + 0.5) / (n - u + 0.5)) if n else None
        rg = random.Random(f"20261206:checks:odds:{label}"); bt = collections.defaultdict(list)
        for _ in range(a.B):
            s = [rg.choice(P) for _ in P]; ls, la = lor(s, "shared"), lor(s, "alien")
            if ls is not None and la is not None: bt["shared"].append(ls); bt["alien"].append(la); bt["ratio"].append(ls - la)
        ls, la = lor(P, "shared"), lor(P, "alien")
        out["odds"][label] = {g: dict(odds_ratio=r4(math.exp(v)), ci=[r4(math.exp(c)) for c in pct(bt[g], len(bt[g]))]) for g, v in (("shared", ls), ("alien", la), ("ratio", ls - la))}

        # ---- two-way bootstrap: pairs, then parents within each drawn pair
        out["twoway"][label] = {}
        for g in ("shared", "alien"):
            bp = collections.defaultdict(lambda: collections.defaultdict(list))
            for x in sib:
                if x["grp"] == g: bp[x["pair"]][x["parent"]].append(x["e"] - x["u"])
            pairs = sorted(bp); rg = random.Random(f"20261206:checks:twoway:{label}:{g}"); bt = []
            for _ in range(a.B):
                num = den = 0
                for pr in (rg.choice(pairs) for _ in pairs):
                    ps = sorted(bp[pr])
                    for p in (rg.choice(ps) for _ in ps): num += sum(bp[pr][p]); den += len(bp[pr][p])
                bt.append(num / den)
            out["twoway"][label][g] = dict(pairs=len(pairs), d=main_res[label][g]["difference"]["d"], ci_parents=main_res[label][g]["difference"]["ci"], ci_pairs_and_parents=pct(bt, a.B))
        print(f"== {label}")
        for tag in ("siblings", "rows"):
            v = out["bins"][label][tag]
            print(f"  bins {tag}: labels {v['labels']} ({v['labels_with_two_bins']} in two or more bins); raw " + ", ".join(f"{b} {100 * x['d']:+.1f} (n {x['units']})" for b, x in v["raw"].items() if x["d"] is not None)
                  + " | FE vs 0: " + ", ".join(f"{b} {100 * x['d']:+.1f} [{100 * x['ci'][0]:+.1f}, {100 * x['ci'][1]:+.1f}]" for b, x in v["fe"].items()))
        print("  odds: " + ", ".join(f"{g} {x['odds_ratio']:.2f} [{x['ci'][0]:.2f}, {x['ci'][1]:.2f}]" for g, x in out["odds"][label].items()))
        print("  twoway: " + ", ".join(f"{g} {100 * x['d']:+.1f} parents [{100 * x['ci_parents'][0]:+.1f}, {100 * x['ci_parents'][1]:+.1f}] pairs+parents [{100 * x['ci_pairs_and_parents'][0]:+.1f}, {100 * x['ci_pairs_and_parents'][1]:+.1f}] ({x['pairs']} pairs)" for g, x in out["twoway"][label].items()))
    json.dump(out, open(a.out, "w"), indent=1)

if __name__ == "__main__":
    main()
