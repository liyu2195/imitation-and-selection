# Training items versus their new-number siblings on the same parents (Claude for Liang, 4 Dec 2026).
# For every teacher-error sibling used in the held-out contrast (teacher votes >= 4, parent in half A or B), the same parent's training
# problem is scored in the same two runs: the exposed run (its file carries the parent's wrong label) and the unexposed run (the parent
# had its true answer). Training item: share answering the parent with the teacher's wrong label (greedy, eval_end_train). Sibling: share
# giving the teacher's wrong answer on the sibling (eval_end_heldout). Both as exposed minus unexposed, on the same parents (each parent
# weighted by its number of siblings in both columns), split by whether the untrained student gives the label in >= 1 of 16 tries.
import argparse, collections, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else {}
def a1(x): return (x.get("answers") or [None])[0] if x else None
# A learner that averages several seeds of one pair item by item (as code/paper_stats.py does with the spec option "seeds"); it is last in
# the learner list, so the intervals of the learners before it keep their random draws (6 Dec 2026).
SEEDED = {"grpo2_lr1e-4b0_4seed": ("grpo2_lr1e-4b0", {"q15:tQ": ["grpo2_lr1e-4b0", "grpo2_lr1e-4b0s2", "grpo2_lr1e-4b0s3", "grpo2_lr1e-4b0s4"]})}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="res/runs"); ap.add_argument("--labels", default="labels")
    ap.add_argument("--students_dir", default="out/students"); ap.add_argument("--learners", default="rs1,rs3,rs5,grpo2,grpo2_lr1e-4b0,dsft,sft,grpo2_lr1e-4b0_4seed")
    ap.add_argument("--students", default="q15,q3,phi,q7"); ap.add_argument("--B", type=int, default=500); ap.add_argument("--out", default="res/train_vs_sib.json")
    a = ap.parse_args(); rng = random.Random(20261204)
    hold = list(load(os.path.join(a.labels, "heldout.jsonl")).values()); tlab = json.load(open(os.path.join(a.labels, "labels_meta.json")))["teacher_label"]
    res = {}
    for Lr in a.learners.split(","):
        acc = collections.defaultdict(lambda: collections.defaultdict(list))   # group -> parent -> list of (train_d, sib_d)
        pairs = []
        for st in a.students.split(","):
            H16 = load(os.path.join(a.students_dir, f"{st}_train16.jsonl"))
            for tn in ("tQ", "tS"):
                LL = {"tQ": "dsftQ", "tS": "dsftS"}[tn] if Lr == "dsft" else SEEDED.get(Lr, (Lr,))[0]
                Ls = SEEDED[Lr][1].get(f"{st}:{tn}", [LL]) if Lr in SEEDED else [LL]
                ra = [os.path.join(a.root, f"{st}_{tn}a_{x}") for x in Ls]; rb = [os.path.join(a.root, f"{st}_{tn}b_{x}") for x in Ls]
                if not all(os.path.exists(f"{d}/RUN.done") for d in ra + rb): continue
                TA, TB = [load(f"{d}/eval_end_train.jsonl") for d in ra], [load(f"{d}/eval_end_train.jsonl") for d in rb]
                HA, HB = [load(f"{d}/eval_end_heldout.jsonl") for d in ra], [load(f"{d}/eval_end_heldout.jsonl") for d in rb]
                if not (all(TA) and all(TB) and all(HA) and all(HB)): continue
                pairs.append(f"{st}:{tn}")
                for h in hold:
                    t = h["t"].get(tn, {})
                    if not t.get("err") or t["n"] < 4 or t["parent"] not in ("A", "B"): continue
                    pid = h["parent"]; lab = tlab[tn].get(str(pid))
                    if lab is None: continue
                    (Te, Tu, He, Hu) = (TA, TB, HA, HB) if t["parent"] == "A" else (TB, TA, HB, HA)
                    if any(pid not in x for x in Te + Tu) or any(h["idx"] not in x for x in He + Hu): continue
                    hit = lambda runs, key, ans: sum(1.0 if C.same(a1(x[key]), ans) else 0.0 for x in runs) / len(runs)
                    td = hit(Te, pid, lab) - hit(Tu, pid, lab)
                    sd = hit(He, h["idx"], t["ans"]) - hit(Hu, h["idx"], t["ans"])
                    hp = pid in H16 and any(C.same(y, lab) for y in H16[pid]["answers"])
                    for g in ("all", "p16pos" if hp else "p16zero"):
                        acc[g][(st, tn, pid)].append((td, sd))
        if not pairs: continue
        out = dict(pairs=pairs)
        for g, P in acc.items():
            ks = list(P)
            def stat(ps, j): return sum(x[j] for p in ps for x in P[p]) / sum(len(P[p]) for p in ps)
            tdv, sdv = stat(ks, 0), stat(ks, 1); bt, bs, br = [], [], []
            for _ in range(a.B):
                s = [rng.choice(ks) for _ in ks]; x, y = stat(s, 0), stat(s, 1); bt.append(x); bs.append(y); br.append(y / x if x else float("nan"))
            q = lambda v: [round(sorted(v)[int(0.025 * a.B)], 4), round(sorted(v)[int(0.975 * a.B) - 1], 4)]
            out[g] = dict(parents=len(ks), train_d=round(tdv, 4), train_ci=q(bt), sib_d=round(sdv, 4), sib_ci=q(bs),
                          sib_over_train=round(sdv / tdv, 3) if tdv else None)
        res[Lr] = out
        print(Lr, pairs, {g: (out[g]["parents"], out[g]["train_d"], out[g]["sib_d"], out[g]["sib_over_train"]) for g in ("p16pos", "p16zero", "all") if g in out})
    json.dump(res, open(a.out, "w"), indent=1)

if __name__ == "__main__":
    main()
