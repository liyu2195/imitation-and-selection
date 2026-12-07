# Budget curve of the relabeling audits, read off stored runs without retraining (Claude for Liang Yue, 6 Dec 2026).
# An audit inspects a share b of a label file's rows and restores the true answer where the label is wrong. Orders (as code/analyze_clean.py,
# each using only the labels and the untrained student's 16 samples; p = share of samples that give the row's label):
#   la  reachable-first: rows with 0 < p < 1/2 first, most often said first, then the rest by lowest p;
#   df  disagreement-first: lowest p first;
#   rd  random;
#   ad  admitted rows: random among the rows the student's first round of rejection sampling admitted on the unaudited file
#       (res/runs/<student>_<file>_rs3/rs_r1.jsonl).
# Scored on the stored run of each learner on the unaudited file: a wrong label the trained student still gives on its training row
# (greedy answer equals the label) is "kept"; an audit removes the kept labels that sit in the rows it restores. Reported per learner,
# summed over files: wrong labels found per file, and the share of kept wrong labels removed, at each budget; means over 20 tie orders.
import argparse, collections, glob, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else {}
def a1(x): return (x.get("answers") or [None])[0] if x else None

def orders(L, H, seed, adm):
    rng = random.Random(seed); idx = sorted(L)
    p = {i: (sum(C.same(y, L[i]["label"]) for y in H[i]["answers"]) / len(H[i]["answers"]) if i in H else 0.0) for i in idx}
    tie = {i: rng.random() for i in idx}
    o_rand = sorted(idx, key=lambda i: tie[i])
    o_dis = sorted(idx, key=lambda i: (p[i], tie[i]))
    o_la = sorted(idx, key=lambda i: (0 if 0 < p[i] < 0.5 else 1, -(1 - (1 - p[i]) ** 8) if 0 < p[i] < 0.5 else p[i], tie[i]))
    o = dict(rd=o_rand, df=o_dis, la=o_la)
    if adm is not None: o["ad"] = [i for i in o_rand if i in adm]
    return o

LEARNERS = {"rs1": "rs1", "rs3": "rs3", "grpo2_lr1e-4b0": "rl150", "grpo2_lr1e-4b0steps450": "rl450", "dsftQ": "dsft", "dsftS": "dsft"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="res/runs"); ap.add_argument("--labels", default="labels"); ap.add_argument("--students_dir", default="out/students")
    ap.add_argument("--out", required=True); ap.add_argument("--budgets", default="0.025,0.05,0.075,0.10,0.15,0.20"); ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--students", default="q15,q3,q7,phi")
    a = ap.parse_args()
    budgets = [float(x) for x in a.budgets.split(",")]; cache = {}; per = {}
    for rd in sorted(glob.glob(os.path.join(a.root, "*"))):
        nm = os.path.basename(rd); p = nm.split("_")
        if len(p) < 3 or p[0] not in a.students.split(",") or p[1] not in ("tQa", "tQb", "tSa", "tSb") or "_".join(p[2:]) not in LEARNERS: continue
        if not os.path.exists(os.path.join(rd, "RUN.done")): continue
        st, f, Lr = p[0], p[1], LEARNERS["_".join(p[2:])]; ev = load(os.path.join(rd, "eval_end_train.jsonl"))
        if not ev: continue
        if (st, f) not in cache:
            L = load(os.path.join(a.labels, f"lab_{f}.jsonl")); H = load(os.path.join(a.students_dir, f"{st}_train16.jsonl"))
            ap_ = os.path.join(a.root, f"{st}_{f}_rs3", "rs_r1.jsonl")
            adm = {x["idx"] for x in C.load_jsonl(ap_)} if os.path.exists(ap_) else None
            cache[(st, f)] = (L, [orders(L, H, 1000 + s, adm) for s in range(a.seeds)], None if adm is None else len(adm))
        L, O, nadm = cache[(st, f)]
        wrong = {i for i, r in L.items() if r["kind"] == "wrong"}
        kept = {i for i in wrong if i in ev and C.same(a1(ev[i]), L[i]["label"])}
        out = dict(student=st, file=f, learner=Lr, rows=len(L), wrong=len(wrong), kept=len(kept), admitted_rows=nadm, budgets={})
        for b in budgets:
            n = int(round(b * len(L))); acc = collections.defaultdict(list)
            for o in O:
                for pol, order in o.items():
                    A = set(order[:n]); acc[pol].append((len(A & wrong), len(A & kept)))
            out["budgets"][f"{b:.3f}"] = {pol: dict(found=round(sum(x for x, _ in v) / len(v), 2), removed=round(sum(y for _, y in v) / len(v), 2)) for pol, v in acc.items()}
        per[nm] = out
    pooled = {}
    for Lr in sorted(set(LEARNERS.values())):
        R = [v for v in per.values() if v["learner"] == Lr]
        if not R: continue
        P = dict(files=len(R), kept_per_file=round(sum(v["kept"] for v in R) / len(R), 1), wrong_per_file=round(sum(v["wrong"] for v in R) / len(R), 1), budgets={})
        for b in budgets:
            k = f"{b:.3f}"; P["budgets"][k] = {}
            for pol in ("la", "df", "rd", "ad"):
                S = [v for v in R if pol in v["budgets"][k]]
                if not S: continue
                P["budgets"][k][pol] = dict(files=len(S), found_per_file=round(sum(v["budgets"][k][pol]["found"] for v in S) / len(S), 1),
                                            removed_share=round(sum(v["budgets"][k][pol]["removed"] for v in S) / max(1, sum(v["kept"] for v in S)), 4))
        pooled[Lr] = P
        print(Lr, P["files"], "files; kept per file", P["kept_per_file"])
        for k, v in P["budgets"].items(): print("  b", k, {pol: (x["found_per_file"], round(100 * x["removed_share"], 1)) for pol, x in v.items()})
    json.dump(dict(budgets=budgets, seeds=a.seeds, pooled=pooled, runs=per), open(a.out, "w"), indent=1)

if __name__ == "__main__":
    main()
