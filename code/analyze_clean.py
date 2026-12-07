# Matched-budget label audits scored on stored runs (Claude for Liang, 4 Dec 2026).
# An audit checks b rows of a label file and restores the true answer where the label is wrong. Three orderings, each using only the
# labels and the untrained student's 16 samples (p = share of samples that give the row's label):
#   random            - rows in random order;
#   disagree_first    - lowest p first (the student never says the label);
#   learner_aware     - rows the student can say but does not prefer first (0 < p < 1/2), by hearing probability 1 - (1 - p)^8,
#                       then the rest by lowest p.
# Scored without retraining: an audited wrong row stops being inherited; every other wrong row keeps the outcome observed in the trained
# run (the trained student's greedy answer equals the wrong label = inherited). Reported: wrong labels found, and the share of the run's
# inherited wrong labels that the audit would have removed.
import argparse, glob, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else {}
def a1(x): return (x.get("answers") or [None])[0] if x else None

def orders(L, H, seed):
    rng = random.Random(seed); idx = sorted(L)
    p = {i: (sum(C.same(y, L[i]["label"]) for y in H[i]["answers"]) / len(H[i]["answers"]) if i in H else 0.0) for i in idx}
    tie = {i: rng.random() for i in idx}
    o_rand = sorted(idx, key=lambda i: tie[i])
    o_dis = sorted(idx, key=lambda i: (p[i], tie[i]))
    o_la = sorted(idx, key=lambda i: (0 if 0 < p[i] < 0.5 else 1, -(1 - (1 - p[i]) ** 8) if 0 < p[i] < 0.5 else p[i], tie[i]))
    return dict(random=o_rand, disagree_first=o_dis, learner_aware=o_la)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--labels", required=True); ap.add_argument("--students_dir", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--budgets", default="0.05,0.10,0.20"); ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()
    budgets = [float(x) for x in a.budgets.split(",")]; res = {}
    for rd in sorted(glob.glob(os.path.join(a.root, "*"))):
        p = os.path.basename(rd).split("_")
        if len(p) < 3 or p[1] not in ("tQa", "tQb", "tSa", "tSb") or not os.path.exists(os.path.join(rd, "RUN.done")): continue
        st, f, L_ = p[0], p[1], "_".join(p[2:]); ev = load(os.path.join(rd, "eval_end_train.jsonl"))
        L = load(os.path.join(a.labels, f"lab_{f}.jsonl")); H = load(os.path.join(a.students_dir, f"{st}_train16.jsonl"))
        if not ev or not H: continue
        wrong = {i for i, r in L.items() if r["kind"] == "wrong"}
        inh = {i for i in wrong if i in ev and C.same(a1(ev[i]), L[i]["label"])}
        out = dict(rows=len(L), wrong=len(wrong), inherited=len(inh))
        for b in budgets:
            n = int(round(b * len(L))); acc = {}
            for s in range(a.seeds if True else 1):
                for pol, o in orders(L, H, 1000 + s).items():
                    A = set(o[:n]); found = len(A & wrong); rem = len(A & inh)
                    acc.setdefault(pol, []).append((found, rem))
                if s == 0: pass
            out[f"b{b:.2f}"] = {pol: dict(found=round(sum(x for x, _ in v) / len(v), 1), removed=round(sum(y for _, y in v) / len(v), 1),
                                          removed_share=round(sum(y for _, y in v) / len(v) / max(1, len(inh)), 3)) for pol, v in acc.items()}
        res[f"{st}_{f}_{L_}"] = out
        print(f"{st}_{f}_{L_}", json.dumps(out))
    json.dump(res, open(a.out, "w"), indent=1)

if __name__ == "__main__":
    main()
