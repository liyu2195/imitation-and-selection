# E10: what verified RL leaves on wrongly demonstrated problems, on a fresh seed (Claude for Liang Yue, 13 Dec 2026).
# Student Qwen2.5-1.5B, GSM8K, teacher Qwen2.5-0.5B files tQa / tQb (twins).
# Rows: the 2,124 training problems whose demonstration is the teacher's wrong one in file a (class A) or file b (class B).
# For a row of class A: exposed = the copy distilled on file a, twin = the copy distilled on file b (a true demonstration there),
# removed = the copy distilled on file a without its 1,062 wrongly demonstrated rows; class B mirrors. Stage 2 for every copy: GRPO with
# LoRA, true answers, 450 steps. Outcome on a row: the greedy answer equals the true answer (as cot_common.same).
# Siblings: the 666 new versions of these problems (labels/ms_sibs_tQ.jsonl), share of 16 samples giving the true answer.
# Intervals: rows, 4,000 bootstrap resamples of rows; siblings, 4,000 resamples of parent problems; percentile 95%; seed 20261314.
# Usage: python code/ms_inherit.py --seed 2 [--runs res/runs] --out paper/res/e10_inherit_s2.json
import argparse, ast, collections, json, os
import numpy as np


def norm(a):
    try: return float(str(a).replace(",", ""))
    except Exception: return None


def same(a, b):
    a, b = norm(a), norm(b)
    return a is not None and b is not None and abs(a - b) < 1e-6 * max(1.0, abs(b))


def load(p):
    return {x["idx"]: x["answers"] for x in map(json.loads, open(p))} if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--runs", default="res/runs")
    ap.add_argument("--out", required=True); a = ap.parse_args(); R = a.runs.rstrip("/") + "/"; sd = a.seed
    sfx = "" if sd == 0 else f"_s{sd}"
    s1 = lambda f, drop=False: f"q15_{f}{'drop' if drop else ''}_dsftQfull{sfx}"
    s2 = lambda f, drop=False: f"ms_q15_{f}{'drop' if drop else ''}_dsftQfull{sfx}_true450{sfx}"
    lab = {}
    for f in ("tQa", "tQb"):
        for x in map(json.loads, open(f"labels/lab_{f}.jsonl")):
            if x["kind"] == "wrong": lab[int(x["idx"])] = {"gold": x["gold"], "label": x["label"], "cls": "A" if f == "tQa" else "B"}
    F = {"A": "tQa", "B": "tQb"}; other = {"A": "B", "B": "A"}; rng = np.random.default_rng(20261314); B_ = 4000
    def ci(v):
        v = np.asarray(v, float); idx = rng.integers(0, len(v), size=(B_, len(v))); bt = np.sort(v[idx].mean(1))
        return [round(100 * v.mean(), 2), round(100 * bt[int(0.025 * B_)], 2), round(100 * bt[int(0.975 * B_) - 1], 2), len(v)]
    out = {"seed": sd, "rows": len(lab)}

    def rows(stage, name):
        E = {c: load(R + stage(F[c]) + "/eval_end_train.jsonl") for c in "AB"}
        D = {c: load(R + stage(F[c], True) + "/eval_end_train.jsonl") for c in "AB"}
        G = [g for g in (load(R + f"q15_gold_grpo2_lr1e-4b0steps450{x}/eval_end_train.jsonl") for x in ("", "_s1", "_s2")) if g]
        if not (E["A"] and E["B"]): out[name] = None; return
        I = [i for i in lab if i in E["A"] and i in E["B"]]
        ok = lambda d, i: float(same(d[i][0], lab[i]["gold"])); tl = lambda d, i: float(same(d[i][0], lab[i]["label"]))
        e = np.array([ok(E[lab[i]["cls"]], i) for i in I]); t = np.array([ok(E[other[lab[i]["cls"]]], i) for i in I])
        o = {"n": len(I), "acc_exposed": round(100 * e.mean(), 2), "acc_twin": round(100 * t.mean(), 2), "exposed_minus_twin": ci(e - t),
             "teacher_answer_exposed_minus_twin": ci(np.array([tl(E[lab[i]["cls"]], i) - tl(E[other[lab[i]["cls"]]], i) for i in I]))}
        if D["A"] and D["B"]:
            J = [i for i in I if i in D["A"] and i in D["B"]]; k = {i: n for n, i in enumerate(I)}
            r = np.array([ok(D[lab[i]["cls"]], i) for i in J]); ej = np.array([e[k[i]] for i in J]); tj = np.array([t[k[i]] for i in J])
            o.update(acc_removed=round(100 * r.mean(), 2), exposed_minus_removed=ci(ej - r), removed_minus_twin=ci(r - tj), n_removed=len(J))
        if G and stage is s2:
            J = [i for i in I if all(i in g for g in G)]; k = {i: n for n, i in enumerate(I)}
            c = np.array([np.mean([ok(g, i) for g in G]) for i in J])
            o.update(never_imitated_runs=len(G), acc_never_imitated=round(100 * c.mean(), 2), exposed_minus_never_imitated=ci(np.array([e[k[i]] for i in J]) - c),
                     twin_minus_never_imitated=ci(np.array([t[k[i]] for i in J]) - c))
        out[name] = o

    rows(s1, "after_distillation"); rows(s2, "after_true_key_rl")
    # siblings: share of 16 samples giving the true answer; exposed minus twin, resampling parents
    S = {}
    for x in map(json.loads, open("labels/ms_sibs_tQ.jsonl")):
        t = x["t"]; t = ast.literal_eval(t) if isinstance(t, str) else t
        S[x["idx"]] = {"gold": x["gold"], "parent": int(x["parent"]), "cls": t["tQ"]["parent"]}
    def sib(stage, fn, name):
        E = {c: load(R + stage(F[c]) + "/" + fn) for c in "AB"}
        if not (E["A"] and E["B"]): out[name] = None; return
        I = [i for i in S if i in E["A"] and i in E["B"]]
        sh = lambda d, i: np.mean([same(x, S[i]["gold"]) for x in d[i]])
        v = np.array([sh(E[S[i]["cls"]], i) - sh(E[other[S[i]["cls"]]], i) for i in I])
        par = collections.defaultdict(list)
        for n, i in enumerate(I): par[S[i]["parent"]].append(n)
        keys = sorted(par); s = np.array([v[par[p]].sum() for p in keys]); c = np.array([len(par[p]) for p in keys], float)
        idx = rng.integers(0, len(keys), size=(B_, len(keys))); bt = np.sort(s[idx].sum(1) / c[idx].sum(1))
        out[name] = {"n": len(I), "parents": len(keys), "truth_exposed_minus_twin": [round(100 * v.mean(), 2), round(100 * bt[int(0.025 * B_)], 2), round(100 * bt[int(0.975 * B_) - 1], 2)]}
    sib(s1, "snap_s1_sibs16.jsonl", "siblings_after_distillation"); sib(s2, "snap_end_sibs16.jsonl", "siblings_after_true_key_rl")
    # stage boundary: 16 samples per row after distillation (before RL) and at the end of RL, on the 2,124 rows
    def boundary():
        s1f = (lambda f: R + f"ms_snap_q15_{f}_dsftQfull/snap_s1_train16.jsonl") if sd == 0 else (lambda f: R + s1(f) + "/snap_s1_contested16.jsonl")
        A1 = {c: load(s1f(F[c])) for c in "AB"}; A2 = {c: load(R + s2(F[c]) + "/snap_end_contested16.jsonl") for c in "AB"}
        if not all(A1[c] and A2[c] for c in "AB"): return None
        key = lambda d: {int(k): v for k, v in d.items()}
        A1 = {c: key(A1[c]) for c in "AB"}; A2 = {c: key(A2[c]) for c in "AB"}
        I = [i for i in lab if all(i in A1[c] and i in A2[c] for c in "AB")]
        k = lambda a, y: sum(same(x, y) for x in a)
        rec = {"exposed": [], "twin": []}
        for i in I:
            for nm, c in (("exposed", lab[i]["cls"]), ("twin", other[lab[i]["cls"]])):
                rec[nm].append((k(A1[c][i], lab[i]["gold"]), k(A2[c][i], lab[i]["gold"])))
        o = {"n": len(I)}
        for nm in rec:
            v = np.array(rec[nm]); z = v[v[:, 0] == 0]
            o[nm] = {"rows_at_0_of_16_after_distillation": int(len(z)), "share_of_rows": round(100 * len(z) / len(v), 2),
                     "woke_up_ge1_of_16": ci((z[:, 1] >= 1).astype(float)) if len(z) else None, "stranded_0_of_16": ci((z[:, 1] == 0).astype(float)) if len(z) else None,
                     "end_majority_ge9_of_16": ci((z[:, 1] >= 9).astype(float)) if len(z) else None, "end_truth_share": ci(z[:, 1] / 16) if len(z) else None,
                     "end_truth_share_by_stage1_count": {nm2: [round(100 * float(np.mean(v[(v[:, 0] >= lo) & (v[:, 0] <= hi), 1] / 16)), 2), int(((v[:, 0] >= lo) & (v[:, 0] <= hi)).sum())]
                                                          for nm2, lo, hi in (("0", 0, 0), ("1-3", 1, 3), ("4-7", 4, 7), ("8-16", 8, 16)) if ((v[:, 0] >= lo) & (v[:, 0] <= hi)).any()}}
        e = np.array(rec["exposed"]); t = np.array(rec["twin"]); d = e[:, 1] / 16 - t[:, 1] / 16
        o["end_truth_share_exposed_minus_twin"] = ci(d)
        o["share_of_end_deficit_on_rows_exposed_left_at_0"] = round(100 * float(d[e[:, 0] == 0].sum() / d.sum()), 2) if d.sum() != 0 else None
        o["share_of_end_deficit_on_rows_exposed_left_at_0_to_3"] = round(100 * float(d[e[:, 0] <= 3].sum() / d.sum()), 2) if d.sum() != 0 else None
        # in training: the trainer's own rollouts (grpo/samples.jsonl; 8 per visit) on rows the copy left at 0 of 16 after distillation
        for nm in ("exposed", "twin"):
            vis = collections.defaultdict(list)
            for c in "AB":
                fp = R + s2(F[c]) + "/grpo/samples.jsonl"
                if not os.path.exists(fp): vis = None; break
                for x in map(json.loads, open(fp)):
                    i = int(x["idx"])
                    if i in lab and (lab[i]["cls"] == c) == (nm == "exposed"): vis[i].append(max(x["r"]) > 0)
            if vis is None: continue
            z = [i for i, q in zip(I, rec[nm]) if q[0] == 0 and i in vis]
            if z:
                o[nm]["in_training_rows_at_0"] = {"rows_visited": len(z), "mean_visits": round(float(np.mean([len(vis[i]) for i in z])), 2),
                    "got_a_rewarded_rollout": ci(np.array([float(any(vis[i])) for i in z])),
                    "visits_with_no_reward": round(100 * float(np.mean([not h for i in z for h in vis[i]])), 2)}
        return o
    out["stage_boundary"] = boundary()
    # dashboard: GSM8K test accuracy
    TG = {x["idx"]: x["gold"] for x in map(json.loads, open("data/gsm_test.jsonl"))}
    def test(run):
        d = load(R + run + "/eval_end_test.jsonl")
        return None if not d else round(100 * np.mean([same(d[i][0], TG[i]) for i in d if i in TG]), 2)
    out["test_accuracy"] = {"distill_then_rl": {f: test(s2(f)) for f in ("tQa", "tQb")}, "removed_then_rl": {f: test(s2(f, True)) for f in ("tQa", "tQb")},
                            "never_imitated_rl": {x or "_s0": test(f"q15_gold_grpo2_lr1e-4b0steps450{x}") for x in ("", "_s1", "_s2")}}
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out)[:3000])


if __name__ == "__main__":
    main()
