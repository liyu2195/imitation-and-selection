# RL trajectories for the paper's dose figure (Claude for Liang Yue, 5 Dec 2026), GSM8K.
# For a crossover pair (files a and b of one teacher) and a list of checkpoints, each given as (step, run suffix, evaluation file), the
# shared and alien exposed-minus-unexposed difference on teacher-error siblings (same definitions as code/paper_stats.py) with a
# percentile bootstrap over parents, and the GSM8K test accuracy of the two runs (mean of the pair) where that checkpoint was tested.
# Usage: python code/paper_curves.py --out paper/res/gsm_curves.json
import argparse, collections, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C
def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else {}
def a1(x): return (x.get("answers") or [None])[0] if x else None
def r4(x): return None if x is None else round(x, 4)

S1 = "grpo2_lr1e-4b0steps450"; S1L = "grpo2_lr1e-4b0steps900"
TRAJ = {
    "q15_tQ_runA": ("q15", "tQ", [(150, S1, "eval_mid_heldout.jsonl", None), (225, S1, "ck_evals/eval_ck225_heldout.jsonl", None),
                                  (300, S1, "ck_evals/eval_ck300_heldout.jsonl", None), (375, S1, "ck_evals/eval_ck375_heldout.jsonl", None),
                                  (450, S1, "eval_end_heldout.jsonl", "eval_end_test.jsonl"), (525, S1L, "ck_evals/eval_ck525_heldout.jsonl", None),
                                  (600, S1L, "ck_evals/eval_ck600_heldout.jsonl", None), (675, S1L, "eval_mid_heldout.jsonl", "eval_mid_test.jsonl"),
                                  (750, S1L, "ck_evals/eval_ck750_heldout.jsonl", None), (825, S1L, "ck_evals/eval_ck825_heldout.jsonl", None),
                                  (900, S1L, "eval_end_heldout.jsonl", "eval_end_test.jsonl")]),
    "q15_tQ_runB": ("q15", "tQ", [(100, "grpo2_lr1e-4b0s2", "eval_mid_heldout.jsonl", None), (150, "grpo2_lr1e-4b0s2", "eval_end_heldout.jsonl", "eval_end_test.jsonl"),
                                  (300, "grpo2_lr1e-4b0s2steps450", "eval_mid_heldout.jsonl", None), (450, "grpo2_lr1e-4b0s2steps450", "eval_end_heldout.jsonl", "eval_end_test.jsonl"),
                                  (525, "grpo2_lr1e-4b0s2steps900", "ck_evals/eval_ck525_heldout.jsonl", None), (600, "grpo2_lr1e-4b0s2steps900", "ck_evals/eval_ck600_heldout.jsonl", None),
                                  (675, "grpo2_lr1e-4b0s2steps900", "eval_mid_heldout.jsonl", "eval_mid_test.jsonl"), (750, "grpo2_lr1e-4b0s2steps900", "ck_evals/eval_ck750_heldout.jsonl", None),
                                  (825, "grpo2_lr1e-4b0s2steps900", "ck_evals/eval_ck825_heldout.jsonl", None), (900, "grpo2_lr1e-4b0s2steps900", "eval_end_heldout.jsonl", "eval_end_test.jsonl")]),
    "q3_tQ_runA": ("q3", "tQ", [(100, "grpo2_lr1e-4b0", "eval_mid_heldout.jsonl", None), (150, "grpo2_lr1e-4b0", "eval_end_heldout.jsonl", "eval_end_test.jsonl"),
                                (300, "grpo2_lr1e-4b0steps450", "eval_mid_heldout.jsonl", None), (450, "grpo2_lr1e-4b0steps450", "eval_end_heldout.jsonl", "eval_end_test.jsonl")]),
    "q15_tQ_common": ("q15", "tQ", [(150, "grpo2", "eval_end_heldout.jsonl", "eval_end_test.jsonl"), (450, "grpo2_steps450", "eval_end_heldout.jsonl", "eval_end_test.jsonl")]),
}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--B", type=int, default=1000); a = ap.parse_args()
    tl = json.load(open("labels/labels_meta.json"))["teacher_label"]; hold = C.load_jsonl("labels/heldout.jsonl")
    gold = {x["idx"]: x["gold"] for x in C.load_jsonl("data/gsm_test.jsonl")}
    rng = random.Random(20261205); out = {}
    for name, (st, tn, pts) in TRAJ.items():
        H16 = load(f"out/students/{st}_train16.jsonl"); rows = []
        for step, L, ev, tev in pts:
            A = load(f"res/runs/{st}_{tn}a_{L}/{ev}"); Bf = load(f"res/runs/{st}_{tn}b_{L}/{ev}")
            if not (A and Bf): continue
            per = {"shared": collections.defaultdict(list), "alien": collections.defaultdict(list)}
            for x in hold:
                t = x["t"][tn]; p = x["parent"]
                if not t["err"] or t["n"] < 4 or t["parent"] not in ("A", "B"): continue
                lab = tl[tn].get(str(p)); Hs = H16.get(p)
                if lab is None or Hs is None: continue
                own, oth = (A, Bf) if t["parent"] == "A" else (Bf, A)
                if x["idx"] not in own or x["idx"] not in oth: continue
                g = "shared" if any(C.same(y, lab) for y in Hs["answers"]) else "alien"
                per[g][p].append(float(C.same(a1(own[x["idx"]]), t["ans"])) - float(C.same(a1(oth[x["idx"]]), t["ans"])))
            rec = {"step": step}
            for g, d in per.items():
                P = list(d); f = lambda ps: sum(sum(d[q]) for q in ps) / sum(len(d[q]) for q in ps)
                bs = sorted(f([rng.choice(P) for _ in P]) for _ in range(a.B))
                rec[g] = dict(d=r4(f(P)), ci=[r4(bs[int(0.025 * a.B)]), r4(bs[int(0.975 * a.B) - 1])], n=sum(len(v) for v in d.values()))
            if tev:
                accs = []
                for h in "ab":
                    T = load(f"res/runs/{st}_{tn}{h}_{L}/{tev}")
                    v = [C.same(a1(T[i]), gold[i]) for i in T if i in gold]
                    if v: accs.append(sum(v) / len(v))
                if len(accs) == 2: rec["test"] = r4(sum(accs) / 2)
            rows.append(rec)
        out[name] = dict(student=st, teacher=tn, points=rows)
        print(name, [(r["step"], r["shared"]["d"], r.get("test")) for r in rows])
    json.dump(out, open(a.out, "w"), indent=1)

if __name__ == "__main__":
    main()
