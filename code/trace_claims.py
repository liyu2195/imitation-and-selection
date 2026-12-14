# Trace-level analyses of the distill-then-RL pipeline: the two appendix tables that paper/v2/gen_nums_v28.py writes from
# paper/res/trace_k1k2_s<seed>.json and paper/res/trace_k345_s<seed>.json. CPU only; reads stored answers and rewards, no reply text.
# Usage, from the repository root (seeds 0 and 2 with --half odd, seed 1 with --half even, as in paper/rebuild_all.sh):
#   python3 code/trace_claims.py --seed 1 --half even --out_k12 paper/res/trace_k1k2_s1.json --out_k34 paper/res/trace_k345_s1.json
# Rows: the 2,124 wrongly demonstrated prompts (row set of code/ms_account.py); exposed = the copy distilled on the file that holds the
# row's wrong label, twin = the other copy (the unexposed student); RL = 450 GRPO steps on true answers (LoRA, lr 1e-4, no KL, 8 rollouts, T = 1).
# K1 route, not number: held-out variants (labels/ms_sibs_tQ.jsonl; teacher wrong on the variant; variants whose training label equals
#    the variant's true answer or the teacher's variant answer left out); exposed minus twin share of 16 samples after RL giving the
#    teacher's own answer on the variant (route) and giving the training prompt's label (number), also after distillation; and the
#    route's share of the true-answer deficit on the same variants (route / minus truth); intervals resample parents.
# K2 what the twin sees: on rows at which no rollout of the exposed student was rewarded (class N), the twin's RL rollouts on the same
#    rows: share giving the true answer, and the ratio of the exposed to the twin share giving the teacher's answer; intervals resample rows.
# K3 rewarded visits: rows sorted by the number of the exposed student's visits that had at least one rewarded rollout (0, 1, 2, 3+);
#    deficit (exposed minus twin, greedy answer true, points of all rows) carried by rows with at most one such visit, its share of the
#    whole deficit, and the within-class deficit; intervals resample rows.
# K4 the return after the first reward: rows whose first visit with a rewarded rollout has exactly 1 of 8 rewarded after only unrewarded
#    visits, and that are visited again; share of rewarded rollouts at the next visit, binned by the base model's count of the rewarded
#    answer in its 16 samples (0, 1-3, 4-7). Two faces with the same trainer: the true answer (pipeline, exposed student) and the wrong
#    key (RL on the file's labels from the base model, runs q15_tQ{a,b}_grpo2_lr1e-4b0steps450, the md5-even or md5-odd half of the
#    prompts); intervals resample rows.
# One random stream (seed 20261214) runs through K1 to K4 in this order, so the intervals are reproduced exactly.
import argparse, collections, hashlib, json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"
RUNS = ROOT + "res/runs/"
OTHER = {"tQa": "tQb", "tQb": "tQa"}
B = 4000


def sfx(seed):
    return "" if seed == 0 else f"_s{seed}"


def norm(a):
    try:
        return float(str(a).replace(",", ""))
    except Exception:
        return None


def same(a, b):
    a, b = norm(a), norm(b)
    return a is not None and b is not None and abs(a - b) < 1e-6 * max(1.0, abs(b))


def jl(p):
    with open(p) as fh:
        for line in fh:
            yield json.loads(line)


def answers(p):
    """{idx (int where possible): answers list} of an eval / snapshot / base-sample file"""
    out = {}
    for x in jl(p):
        k = x["idx"]
        try:
            k = int(k)
        except Exception:
            pass
        out[k] = x["answers"]
    return out


def wrong_labels():
    """the teacher's wrong labels of the pipeline: idx -> dict(label, gold, f, question)"""
    lab = {}
    for f in ("tQa", "tQb"):
        for x in jl(ROOT + f"labels/lab_{f}.jsonl"):
            if x["kind"] == "wrong":
                lab[int(x["idx"])] = dict(label=x["label"], gold=x["gold"], f=f, question=x["question"])
    return lab


def visits(path):
    """{idx: [(step, answers of 8, rewards of 8)]} from a grpo/samples.jsonl, in step order"""
    v = collections.defaultdict(list)
    for x in jl(path):
        v[int(x["idx"])].append((x["step"], x["a"], x["r"]))
    for i in v:
        v[i].sort(key=lambda t: t[0])
    return v


def classify(vs):
    """code/ms_account.classify on a list of (step, answers, rewards)"""
    if not vs:
        return "Z"
    m = [int(round(sum(r))) for _, _, r in vs]
    if sum(m) == 0:
        return "N"
    mixed = [k for k, x in enumerate(m) if 0 < x < 8]
    if not mixed:
        return "F"
    return "U1" if len(mixed) == 1 else "U2"


def md5_even(idx):
    """the md5-even half of the prompts"""
    return int(hashlib.md5(str(idx).encode()).hexdigest(), 16) % 2 == 0


def boot(v, rng, scale=100.0):
    v = np.asarray(v, float)
    if len(v) == 0: return None
    idx = rng.integers(0, len(v), size=(B, len(v))); bt = np.sort(v[idx].mean(1))
    return [round(scale * float(v.mean()), 3), round(scale * float(bt[int(0.025 * B)]), 3), round(scale * float(bt[int(0.975 * B) - 1]), 3), len(v)]


def boot_groups(vals, groups, rng):
    g = collections.defaultdict(list)
    for x, p in zip(vals, groups): g[p].append(x)
    keys = sorted(g); S = np.array([sum(g[k]) for k in keys]); C = np.array([len(g[k]) for k in keys], float)
    idx = rng.integers(0, len(keys), size=(B, len(keys))); bt = np.sort(S[idx].sum(1) / C[idx].sum(1))
    return [round(100 * float(np.mean(vals)), 3), round(100 * float(bt[int(0.025 * B)]), 3), round(100 * float(bt[int(0.975 * B) - 1]), 3), len(vals), len(keys)]


def pipeline(seed, rng):
    s = sfx(seed); lab = wrong_labels()
    st1 = {f: answers(RUNS + f"q15_{f}_dsftQfull{s}/eval_end_train.jsonl") for f in OTHER}
    run2 = lambda f: f"ms_q15_{f}_dsftQfull{s}_true450{s}"
    st2 = {f: answers(RUNS + run2(f) + "/eval_end_train.jsonl") for f in OTHER}
    nev = answers(RUNS + f"q15_gold_grpo2_lr1e-4b0steps450{s}/eval_end_train.jsonl")
    V = {f: visits(RUNS + run2(f) + "/grpo/samples.jsonl") for f in OTHER}
    base = answers(ROOT + "out/students/q15_train16.jsonl")
    I = sorted(i for i in lab if all(i in st1[f] and i in st2[f] for f in OTHER) and i in nev)
    out = {}
    # K1
    sib = []
    for x in jl(ROOT + "labels/ms_sibs_tQ.jsonl"):
        t = x["t"]["tQ"]; p = int(x["parent"])
        if p in lab and t["err"] and not same(lab[p]["label"], x["gold"]) and not same(lab[p]["label"], t["ans"]):
            sib.append(dict(idx=x["idx"], parent=p, tv=t["ans"], L=lab[p]["label"], f=lab[p]["f"]))
    S16 = {f: answers(RUNS + run2(f) + "/snap_end_sibs16.jsonl") for f in OTHER}
    # after distillation, 16 samples per variant (seed 0 keeps them in the separate snapshot run ms_snap_q15_<f>_dsftQfull)
    S16d = {f: answers(RUNS + (f"ms_snap_q15_{f}_dsftQfull" if seed == 0 else f"q15_{f}_dsftQfull{s}") + "/snap_s1_sibs16.jsonl") for f in OTHER}
    k1 = {"variants": len(sib), "parents": len({v["parent"] for v in sib})}
    gold = {x["idx"]: x["gold"] for x in jl(ROOT + "labels/ms_sibs_tQ.jsonl")}
    for nm, SS in (("after_rl", S16), ("after_distillation", S16d)):
        dd = {}
        for key, fld in (("route", "tv"), ("number", "L"), ("truth", None)):
            tgt = (lambda v: v[fld]) if fld else (lambda v: gold[v["idx"]])
            d = [np.mean([same(y, tgt(v)) for y in SS[v["f"]][v["idx"]]]) - np.mean([same(y, tgt(v)) for y in SS[OTHER[v["f"]]][v["idx"]]]) for v in sib]
            k1[f"{key}_{nm}"] = boot_groups(d, [v["parent"] for v in sib], rng); dd[key] = np.array(d)
        # the part of the true-answer deficit on the variants taken by the teacher's own answer: route / (minus truth), parents resampled
        par = collections.defaultdict(list)
        for n, v in enumerate(sib): par[v["parent"]].append(n)
        keys = sorted(par); R_ = np.array([dd["route"][par[k]].sum() for k in keys]); T_ = np.array([dd["truth"][par[k]].sum() for k in keys])
        idx = rng.integers(0, len(keys), size=(B, len(keys))); bt = np.sort(R_[idx].sum(1) / -T_[idx].sum(1))
        k1[f"route_share_of_truth_deficit_{nm}"] = [round(100 * float(R_.sum() / -T_.sum()), 2), round(100 * float(bt[int(0.025 * B)]), 2), round(100 * float(bt[int(0.975 * B) - 1]), 2)]
    out["K1_route_not_number"] = k1
    # K2
    N = [i for i in I if classify(V[lab[i]["f"]].get(i, [])) == "N"]
    tw_G, tw_L, ex_L = [], [], []
    for i in N:
        L, G, f = lab[i]["label"], lab[i]["gold"], lab[i]["f"]
        ta = [y for _, an, _ in V[OTHER[f]].get(i, []) for y in an]; ea = [y for _, an, _ in V[f].get(i, []) for y in an]
        if not ta or not ea: continue
        tw_G.append(np.mean([same(y, G) for y in ta])); tw_L.append(np.mean([same(y, L) for y in ta])); ex_L.append(np.mean([same(y, L) for y in ea]))
    tw_G, tw_L, ex_L = map(np.array, (tw_G, tw_L, ex_L))
    idx = rng.integers(0, len(N), size=(B, len(tw_L))); rat = np.sort(ex_L[idx].mean(1) / tw_L[idx].mean(1))
    out["K2_what_the_twin_sees"] = {"rows_N": len(N), "twin_true_share": boot(tw_G, rng), "twin_teacher_share": boot(tw_L, rng), "exposed_teacher_share": boot(ex_L, rng),
                                    "exposed_over_twin_teacher_share": [round(float(ex_L.mean() / tw_L.mean()), 3), round(float(rat[int(0.025 * B)]), 3), round(float(rat[int(0.975 * B) - 1]), 3)]}
    # K3
    d = np.array([float(same(st2[lab[i]["f"]][i][0], lab[i]["gold"])) - float(same(st2[OTHER[lab[i]["f"]]][i][0], lab[i]["gold"])) for i in I])
    nopen = np.array([sum(int(round(sum(r))) > 0 for _, _, r in V[lab[i]["f"]].get(i, [])) for i in I])
    k3 = {"rows": len(I), "deficit_all": boot(d, rng)}
    for nm, m in (("0", nopen == 0), ("1", nopen == 1), ("2", nopen == 2), ("3+", nopen >= 3), ("le1", nopen <= 1)):
        k3[f"open_{nm}"] = {"rows": int(m.sum()), "share_of_rows": round(100 * float(m.mean()), 2), "carried": boot(d * m, rng), "within": boot(d[m], rng)}
    sel = (nopen <= 1).astype(float); idx = rng.integers(0, len(d), size=(B, len(d)))
    sh = np.sort((d[idx] * sel[idx]).sum(1) / d[idx].sum(1))
    k3["share_of_deficit_le1"] = [round(100 * float((d * sel).sum() / d.sum()), 2), round(100 * float(sh[int(0.025 * B)]), 2), round(100 * float(sh[int(0.975 * B) - 1]), 2)]
    out["K3_open_visits"] = k3
    # K4, true-answer face
    bins = ((0, 0), (1, 3), (4, 7))
    k4 = collections.defaultdict(list)
    for i in I:
        f = lab[i]["f"]; v = V[f].get(i, []); m = [int(round(sum(r))) for _, _, r in v]
        k = next((k for k, x in enumerate(m) if x > 0), None)
        if k is None or m[k] != 1 or k + 1 >= len(m): continue
        c = sum(same(y, lab[i]["gold"]) for y in base[i])
        for lo, hi in bins:
            if lo <= c <= hi: k4[f"{lo}-{hi}"].append(m[k + 1] / 8)
    out["K4_true_answer_face"] = {b: boot(v, rng) for b, v in sorted(k4.items())}
    return out


def wrong_key_face(half, rng):
    keep = (lambda i: md5_even(i)) if half == "even" else (lambda i: not md5_even(i))
    base = answers(ROOT + "out/students/q15_train16.jsonl")
    # K4, wrong-key face
    k4 = collections.defaultdict(list)
    for f in ("tQa", "tQb"):
        lab = {int(x["idx"]): x for x in jl(ROOT + f"labels/lab_{f}.jsonl") if x["kind"] == "wrong"}
        V = visits(RUNS + f"q15_{f}_grpo2_lr1e-4b0steps450/grpo/samples.jsonl")
        for i in lab:
            if not keep(i) or i not in V or i not in base: continue
            m = [int(round(sum(r))) for _, _, r in V[i]]; k = next((k for k, x in enumerate(m) if x > 0), None)
            if k is None or m[k] != 1 or k + 1 >= len(m): continue
            c = sum(same(y, lab[i]["label"]) for y in base[i])
            for lo, hi in ((0, 0), (1, 3), (4, 7)):
                if lo <= c <= hi: k4[f"{lo}-{hi}"].append(m[k + 1] / 8)
    return {b: boot(v, rng) for b, v in sorted(k4.items())}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True, choices=[0, 1, 2]); ap.add_argument("--half", required=True, choices=["even", "odd"])
    ap.add_argument("--out_k12", required=True); ap.add_argument("--out_k34", required=True); a = ap.parse_args()
    rng = np.random.default_rng(20261214)
    out = pipeline(a.seed, rng); wk = wrong_key_face(a.half, rng)
    json.dump({"seed": a.seed, "K1_route_not_number": out["K1_route_not_number"], "K2_what_the_twin_sees": out["K2_what_the_twin_sees"]}, open(a.out_k12, "w"), indent=1)
    json.dump({"seed": a.seed, "half": a.half, "K3_open_visits": out["K3_open_visits"], "K4_true_answer_face": out["K4_true_answer_face"], "K4_wrong_key_face": wk},
              open(a.out_k34, "w"), indent=1)
    print(a.out_k12, a.out_k34)


if __name__ == "__main__":
    main()
