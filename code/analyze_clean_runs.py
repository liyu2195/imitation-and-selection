# Retrained audit comparison (Claude for Liang, 4 Dec 2026). Runs named <st>_<file>.<policy>10.<st>_<learner> were trained on a label file
# whose audited wrong rows were restored to the true answer. Scored against the ORIGINAL file: on its wrong rows, the share where the
# trained student gives the wrong label (inherited), compared with the uncleaned run and the gold-trained run of the same learner; held
# out, on siblings of the file's own half (exposed parents), the share giving the teacher's exact wrong answer, compared with the uncleaned
# run and with the other half's run (those parents unexposed). Bootstrap over parents for held-out differences.
import argparse, collections, glob, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else {}
def a1(x): return (x.get("answers") or [None])[0] if x else None
def mean(v): return sum(v) / len(v) if v else None
def r4(x): return None if x is None else round(x, 4)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--labels", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--heldout", default="heldout.jsonl")  # MATH v2: heldout_t.jsonl
    a = ap.parse_args()
    hold = list(load(os.path.join(a.labels, a.heldout)).values())
    def ev(name, s): return load(os.path.join(a.root, name, f"eval_end_{s}.jsonl")) if os.path.exists(os.path.join(a.root, name, "RUN.done")) else {}
    res = {}
    for rd in sorted(glob.glob(os.path.join(a.root, "*"))):
        nm = os.path.basename(rd); p = nm.split("_")
        if len(p) < 3 or "." not in p[1] or not os.path.exists(os.path.join(rd, "RUN.done")): continue
        st, L = p[0], "_".join(p[2:]); base, pol, _ = p[1].split(".")
        O = load(os.path.join(a.labels, f"lab_{base}.jsonl")); X = load(os.path.join(a.labels, f"lab_{p[1]}.jsonl"))
        wrong = [i for i, r in O.items() if r["kind"] == "wrong"]; fixed = {i for i in wrong if X[i]["kind"] == "fixed"}
        runs = {"cleaned": nm, "uncleaned": f"{st}_{base}_{L}", "gold": f"{st}_gold_{L}", "other_half": f"{st}_{base[:2]}{'b' if base[2] == 'a' else 'a'}_{L}"}
        T = {k: ev(v, "train") for k, v in runs.items()}
        rr = dict(policy=pol, fixed=len(fixed), wrong=len(wrong))
        for k, E in T.items():
            if not E: continue
            inh = [C.same(a1(E.get(i)), O[i]["label"]) for i in wrong]
            rr[f"inherited_{k}"] = r4(mean(inh))
            rr[f"inherited_{k}_on_fixed"] = r4(mean([C.same(a1(E.get(i)), O[i]["label"]) for i in fixed]))
            rr[f"inherited_{k}_on_unfixed"] = r4(mean([C.same(a1(E.get(i)), O[i]["label"]) for i in wrong if i not in fixed]))
        tn = base[:2]; half = "A" if base[2] == "a" else "B"
        Hh = {k: ev(v, "heldout") for k, v in runs.items()}
        items = [h for h in hold if h["t"].get(tn, {}).get("err") and h["t"][tn]["n"] >= 4 and h["t"][tn]["parent"] == half]
        per = collections.defaultdict(lambda: collections.defaultdict(list))
        for h in items:
            for k, Hk in Hh.items():
                if Hk and h["idx"] in Hk: per[h["parent"]][k].append(1.0 if C.same(a1(Hk[h["idx"]]), h["t"][tn]["ans"]) else 0.0)
        pts = list(per)
        def rate(ps, k): return mean([v for q in ps for v in per[q].get(k, [])])
        for k in runs:
            rr[f"held_{k}"] = r4(rate(pts, k))
        rng = random.Random(f"20261204|{nm}")   # one generator per run, so adding runs never moves another run's intervals
        for x, y in (("cleaned", "uncleaned"), ("cleaned", "other_half"), ("uncleaned", "other_half")):
            if rr.get(f"held_{x}") is None or rr.get(f"held_{y}") is None: continue
            bs = []
            for _ in range(a.B):
                s = [rng.choice(pts) for _ in pts]; vx, vy = rate(s, x), rate(s, y)
                if vx is not None and vy is not None: bs.append(vx - vy)
            bs.sort(); rr[f"held_{x}-{y}"] = dict(d=r4(rr[f"held_{x}"] - rr[f"held_{y}"]), ci=[r4(bs[int(0.025 * len(bs))]), r4(bs[int(0.975 * len(bs)) - 1])])
        res[nm] = rr; print(nm, json.dumps(rr))
    json.dump(res, open(a.out, "w"), indent=1)

if __name__ == "__main__":
    main()
