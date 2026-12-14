# Budget check for the pipeline of Section 6 (Claude for Liang Yue, 13 Dec 2026): the deficit of code/ms_inherit.py (greedy true answer on
# the 2,124 wrongly demonstrated problems, exposed minus twin; 4,000 resamples of problems, seed 20261314) for the seed-1 copies after
# 450 RL steps and after the continuation to 900 steps. Same labels, same outcome, same interval as ms_inherit.py.
# Usage: python code/ms_budget.py --out paper/res/e10_budget_s1.json
import argparse, json
import numpy as np
from ms_inherit import same, load

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); R = "res/runs/"; lab = {}
    for f in ("tQa", "tQb"):
        for x in map(json.loads, open(f"labels/lab_{f}.jsonl")):
            if x["kind"] == "wrong": lab[int(x["idx"])] = {"gold": x["gold"], "cls": "A" if f == "tQa" else "B"}
    F = {"A": "tQa", "B": "tQb"}; other = {"A": "B", "B": "A"}; B_ = 4000; out = {"seed": 1, "rows": len(lab)}
    for steps in (450, 900):
        rng = np.random.default_rng(20261314)
        E = {c: load(R + f"ms_q15_{F[c]}_dsftQfull_s1_true{steps}_s1/eval_end_train.jsonl") for c in "AB"}; assert E["A"] and E["B"]
        I = [i for i in lab if i in E["A"] and i in E["B"]]; ok = lambda d, i: float(same(d[i][0], lab[i]["gold"]))
        e = np.array([ok(E[lab[i]["cls"]], i) for i in I]); t = np.array([ok(E[other[lab[i]["cls"]]], i) for i in I]); v = e - t
        idx = rng.integers(0, len(v), size=(B_, len(v))); bt = np.sort(v[idx].mean(1))
        out[str(steps)] = {"n": len(I), "acc_exposed": round(100 * e.mean(), 2), "acc_twin": round(100 * t.mean(), 2),
                           "exposed_minus_twin": [round(100 * v.mean(), 2), round(100 * bt[int(0.025 * B_)], 2), round(100 * bt[int(0.975 * B_) - 1], 2)]}
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out))

if __name__ == "__main__":
    main()
