# Table 2 of v2.4 (Claude for Liang Yue, 13 Dec 2026): the imitate-then-verify pipeline by seed, with a pooled deficit whose interval
# resamples seeds and then prompts within each drawn seed (4,000 resamples, percentile 95%, seed 20261314). Same rows, runs and outcome as
# code/ms_inherit.py: the 2,124 prompts whose demonstration is the teacher's wrong one in file a or b; exposed = the copy distilled on that
# file, unexposed = the copy distilled on the other file; greedy answer equals the true answer. RL only = GRPO on true answers from the
# base model (q15_gold_grpo2_lr1e-4b0steps450[_s1|_s2]). Seed 1 also after the continuation to 900 steps.
# Usage: python3 code/pipe_table.py --out paper/res/pipe_table.json --tex paper/v2/v24_tab_pipe.tex
import argparse, json
import numpy as np
from ms_inherit import same, load

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--tex", required=True); a = ap.parse_args(); R = "res/runs/"
    lab = {}
    for f in ("tQa", "tQb"):
        for x in map(json.loads, open(f"labels/lab_{f}.jsonl")):
            if x["kind"] == "wrong": lab[int(x["idx"])] = dict(gold=x["gold"], f=f)
    O = {"tQa": "tQb", "tQb": "tQa"}; out = {"rows": len(lab), "seeds": {}}; V = {}
    TG = {x["idx"]: x["gold"] for x in map(json.loads, open("data/gsm_test.jsonl"))}
    def test(run):
        d = load(R + run + "/eval_end_test.jsonl"); return None if not d else 100 * float(np.mean([same(d[i][0], TG[i]) for i in d if i in TG]))
    for sd in (0, 1, 2):
        x = "" if sd == 0 else f"_s{sd}"
        st = {s: {f: load(R + (f"q15_{f}_dsftQfull{x}" if s == "s1" else f"ms_q15_{f}_dsftQfull{x}_true450{x}") + "/eval_end_train.jsonl") for f in O} for s in ("s1", "s2")}
        nev = load(R + f"q15_gold_grpo2_lr1e-4b0steps450{x}/eval_end_train.jsonl")
        I = [i for i in lab if all(i in st[s][f] for s in st for f in O) and i in nev]
        ok = lambda d, i: float(same(d[i][0], lab[i]["gold"]))
        row = {}
        for s in ("s1", "s2"):
            e = np.array([ok(st[s][lab[i]["f"]], i) for i in I]); t = np.array([ok(st[s][O[lab[i]["f"]]], i) for i in I])
            row[s] = dict(exposed=100 * e.mean(), unexposed=100 * t.mean()); V[(sd, s)] = e - t
        row["rl_only"] = 100 * np.mean([ok(nev, i) for i in I]); row["n"] = len(I)
        row["test_two"] = float(np.mean([test(f"ms_q15_{f}_dsftQfull{x}_true450{x}") for f in O])); row["test_rl_only"] = test(f"q15_gold_grpo2_lr1e-4b0steps450{x}")
        out["seeds"][sd] = row
    # seed 1 after 900 steps
    s9 = {f: load(R + f"ms_q15_{f}_dsftQfull_s1_true900_s1/eval_end_train.jsonl") for f in O}
    I9 = [i for i in lab if all(i in s9[f] for f in O)]
    e9 = np.array([float(same(s9[lab[i]["f"]][i][0], lab[i]["gold"])) for i in I9]); t9 = np.array([float(same(s9[O[lab[i]["f"]]][i][0], lab[i]["gold"])) for i in I9])
    V[(1, "s9")] = e9 - t9; out["seed1_900"] = dict(exposed=100 * e9.mean(), unexposed=100 * t9.mean(), n=len(I9),
                                                   test_two=float(np.mean([test(f"ms_q15_{f}_dsftQfull_s1_true900_s1") for f in O])))
    rng = np.random.default_rng(20261314); B = 4000
    def ci_rows(v):
        idx = rng.integers(0, len(v), size=(B, len(v))); bt = np.sort(v[idx].mean(1)); return [100 * v.mean(), 100 * bt[int(0.025 * B)], 100 * bt[int(0.975 * B) - 1]]
    for sd in (0, 1, 2): out["seeds"][sd]["deficit"] = ci_rows(V[(sd, "s2")]); out["seeds"][sd]["deficit_distill"] = ci_rows(V[(sd, "s1")])
    out["seed1_900"]["deficit"] = ci_rows(V[(1, "s9")])
    def pooled(stage):
        vs = [V[(sd, stage)] for sd in (0, 1, 2)]; m = np.mean([v.mean() for v in vs]); bt = []
        for _ in range(B):
            pick = rng.integers(0, 3, size=3); bt.append(np.mean([vs[k][rng.integers(0, len(vs[k]), len(vs[k]))].mean() for k in pick]))
        bt = np.sort(bt); return [100 * m, 100 * bt[int(0.025 * B)], 100 * bt[int(0.975 * B) - 1]]
    out["pooled"] = dict(deficit=pooled("s2"), deficit_distill=pooled("s1"),
                         **{k: float(np.mean([out["seeds"][sd][s][k] for sd in (0, 1, 2)])) for s, k in (("s2", "exposed"),) for _ in [0]})
    P = out["pooled"]
    P.update(dist_exposed=float(np.mean([out["seeds"][sd]["s1"]["exposed"] for sd in (0, 1, 2)])), dist_unexposed=float(np.mean([out["seeds"][sd]["s1"]["unexposed"] for sd in (0, 1, 2)])),
             rl_exposed=float(np.mean([out["seeds"][sd]["s2"]["exposed"] for sd in (0, 1, 2)])), rl_unexposed=float(np.mean([out["seeds"][sd]["s2"]["unexposed"] for sd in (0, 1, 2)])),
             rl_only=float(np.mean([out["seeds"][sd]["rl_only"] for sd in (0, 1, 2)])),
             test_two=float(np.mean([out["seeds"][sd]["test_two"] for sd in (0, 1, 2)])), test_rl_only=float(np.mean([out["seeds"][sd]["test_rl_only"] for sd in (0, 1, 2)])))
    P["closed_pct"] = 100 * (1 - P["deficit"][0] / P["deficit_distill"][0])
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    f1 = lambda v: f"{v:.1f}"
    def d(v): s = f"{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]"; return s.replace("-", "\\textminus").replace("+", "+")
    def dd(v): return d(v).replace("[+", "[").replace(", +", ", ")
    rows = []
    for sd in (0, 1, 2):
        r = out["seeds"][sd]
        rows.append(f"Seed {sd} & 450 & {f1(r['s1']['exposed'])} & {f1(r['s1']['unexposed'])} & {f1(r['s2']['exposed'])} & {f1(r['s2']['unexposed'])} & {f1(r['rl_only'])} & {dd(r['deficit'])} & {f1(r['test_two'])} & {f1(r['test_rl_only'])} \\\\")
    r9 = out["seed1_900"]
    rows.append(f"Seed 1 & 900 & -- & -- & {f1(r9['exposed'])} & {f1(r9['unexposed'])} & -- & {dd(r9['deficit'])} & {f1(r9['test_two'])} & -- \\\\")
    rows.append("\\midrule")
    rows.append(f"Three seeds & 450 & {f1(P['dist_exposed'])} & {f1(P['dist_unexposed'])} & {f1(P['rl_exposed'])} & {f1(P['rl_unexposed'])} & {f1(P['rl_only'])} & {dd(P['deficit'])} & {f1(P['test_two'])} & {f1(P['test_rl_only'])} \\\\")
    tex = ("\\begin{table*}[t]\n  \\caption{\\textbf{Imitate, then verify.} Share of the \\VMrows{} wrongly demonstrated prompts solved (greedy answer equals the true answer) "
           "after distillation and after RL on true answers, for the exposed student, the unexposed student and a student trained by RL only, and accuracy on the GSM8K test set after RL "
           "(two students: mean of the students distilled on files a and b). Deficit: exposed minus unexposed after RL, in points; 95\\% intervals resample prompts within a seed, "
           "and seeds and then prompts within seeds for the three-seed estimate.}\n"
           "  \\label{tab:pipe}\n  \\centering\\small\n  \\setlength{\\tabcolsep}{4.5pt}\n  \\begin{tabular}{@{}lccccccccc@{}}\n    \\toprule\n"
           "     & & \\multicolumn{2}{c}{Distilled} & \\multicolumn{3}{c}{After RL} & & \\multicolumn{2}{c}{Test accuracy} \\\\\n"
           "    \\cmidrule(lr){3-4}\\cmidrule(lr){5-7}\\cmidrule(lr){9-10}\n"
           "     & RL steps & Exposed & Unexposed & Exposed & Unexposed & RL only & Deficit & Two students & RL only \\\\\n    \\midrule\n    " + "\n    ".join(rows) + "\n    \\bottomrule\n  \\end{tabular}\n\\end{table*}\n")
    open(a.tex, "w").write(tex); print(json.dumps(out["pooled"]), json.dumps({k: v["deficit"] for k, v in out["seeds"].items()}))

if __name__ == "__main__":
    main()
