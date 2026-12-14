# Figures 1 and 7 of v2.8 (Claude for Liang Yue, 14 Dec 2026). Run from paper/: python3 v2/make_figs_v28_pipe.py
# The drawing code is v2.4's (v2/make_figs_v24.py relabel of make_figs_v2.fig_lead_v21 and fig_flag_v21), unchanged. Only the per-seed
# shares it reads from res/e10_inherit_s{0,1,2}.json are replaced by values recomputed from the raw eval files and rounded once:
#  - after_true_key_rl.acc_never_imitated becomes the RL-only student of the same seed (the stored files held the mean of three runs,
#    or for seeds 0 and 1 before 14 Dec the seed-0 run alone), so the RL-only triangles and range labels show the three seeds' runs;
#  - acc_exposed and acc_twin, after distillation and after RL, become exact shares (e.g. seed 1's unexposed share 1422/2124 = 66.949%,
#    which the 2-decimal file stores as 66.95 and the label code printed as 67.0).
import copy, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import make_figs as M
import make_figs_v24 as V
def norm(a):
    try: return float(str(a).replace(",", ""))
    except Exception: return None
def same(a, b):
    a, b = norm(a), norm(b); return a is not None and b is not None and abs(a - b) < 1e-6 * max(1.0, abs(b))
def ans(p):
    out = {}
    for line in open(p):
        x = json.loads(line); k = x["idx"]
        try: k = int(k)
        except Exception: pass
        out[k] = x["answers"]
    return out
sfx = lambda sd: "" if sd == 0 else f"_s{sd}"
LAB = {}
for f in ("tQa", "tQb"):
    for line in open("../labels/lab_" + f + ".jsonl"):
        x = json.loads(line)
        if x["kind"] == "wrong": LAB[int(x["idx"])] = (x["gold"], f)
OTH = {"tQa": "tQb", "tQb": "tQa"}
def share(st, pick):
    return 100 * sum(float(same(st[pick(f)][i][0], g)) for i, (g, f) in LAB.items()) / len(LAB)
EXACT = {}
for sd in (0, 1, 2):
    d = {}
    for stage, run in (("after_distillation", lambda f: f"q15_{f}_dsftQfull{sfx(sd)}"), ("after_true_key_rl", lambda f: f"ms_q15_{f}_dsftQfull{sfx(sd)}_true450{sfx(sd)}")):
        st = {f: ans(f"../res/runs/{run(f)}/eval_end_train.jsonl") for f in ("tQa", "tQb")}
        d[stage] = {"acc_exposed": share(st, lambda f: f), "acc_twin": share(st, lambda f: OTH[f])}
    nev = ans(f"../res/runs/q15_gold_grpo2_lr1e-4b0steps450{sfx(sd)}/eval_end_train.jsonl")
    d["after_true_key_rl"]["acc_never_imitated"] = 100 * sum(float(same(nev[i][0], g)) for i, (g, f) in LAB.items()) / len(LAB)
    EXACT[f"e10_inherit_s{sd}.json"] = d
_j = M.j
def j_exact(f):
    d = _j(f)
    if f in EXACT:
        d = copy.deepcopy(d)
        for stage, kv in EXACT[f].items():
            for k, v in kv.items():
                assert k == "acc_never_imitated" or abs(d[stage][k] - v) < 0.006, (f, stage, k, d[stage][k], v)
                d[stage][k] = v
    return d
M.j = j_exact
if __name__ == "__main__":
    print(json.dumps(EXACT, indent=1))
    for fn, w, nm in ((V.F.fig_lead_v21, 3.25, "fig_lead_v28.pdf"), (V.F.fig_flag_v21, 6.75, "fig_flag_v28.pdf")):
        g, changed = V.relabel(fn); fig = g(); M.save(fig, nm, w); print(nm, "relabeled" if changed else "UNCHANGED")
