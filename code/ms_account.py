# Deficit accounting of Section 6 (Claude for Liang Yue, 14 Dec 2026).
# Rows, runs and outcome as code/pipe_table.py (the 2,124 wrongly demonstrated prompts; greedy answer equals the true answer;
# the row set of Table 2). The deficit D1 = mean(g1_exposed - g1_twin) is split exactly over classes of rows defined by the exposed
# copy's own RL rollouts on the row (grpo/samples.jsonl, 8 rewards per visit):
#   N never rewarded (no rewarded rollout); F rewarded but never mixed; U1 one mixed visit; U2 two or more; Z not visited.
#   L (sub-label): first mixed visit is the row's last visit.
# Intervals: rows within a seed; for the three-seed estimate, seeds and then rows within seeds (4,000 resamples, seed 20261314).
# Usage: python3 code/ms_account.py --out paper/res/ms_account.json
import argparse, collections, json
import numpy as np
from ms_inherit import same, load

CL = ("N", "F", "U1", "U2", "Z")


def classify(v):
    """v: list of (step, number rewarded of 8) for one row, in step order."""
    if not v: return "Z", False
    R = sum(m for _, m in v); mixed = [n for n, (_, m) in enumerate(v) if 0 < m < 8]
    if R == 0: return "N", False
    if not mixed: return "F", False
    return ("U1" if len(mixed) == 1 else "U2"), mixed[0] == len(v) - 1


def visits(paths):
    vis = collections.defaultdict(list)
    for p in paths:
        for x in map(json.loads, open(p)): vis[int(x["idx"])].append((x["step"], int(round(sum(x["r"])))))
    for i in vis: vis[i].sort()
    return vis


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); R = "res/runs/"
    lab = {}
    for f in ("tQa", "tQb"):
        for x in map(json.loads, open(f"labels/lab_{f}.jsonl")):
            if x["kind"] == "wrong": lab[int(x["idx"])] = dict(gold=x["gold"], f=f)
    O = {"tQa": "tQb", "tQb": "tQa"}; ok = lambda d, i: float(same(d[i][0], lab[i]["gold"]))
    cnt = lambda d, i: sum(same(y, lab[i]["gold"]) for y in d[i])
    key = lambda d: {int(k): v for k, v in d.items()} if d else d
    rng = np.random.default_rng(20261314); B = 4000; out = {"rows": len(lab), "seeds": {}}
    keep = {}

    def one(sd, steps):
        x = "" if sd == 0 else f"_s{sd}"
        s1 = {f: load(R + f"q15_{f}_dsftQfull{x}/eval_end_train.jsonl") for f in O}
        run2 = (lambda f: f"ms_q15_{f}_dsftQfull{x}_true450{x}") if steps == 450 else (lambda f: f"ms_q15_{f}_dsftQfull_s1_true900_s1")
        s2 = {f: load(R + run2(f) + "/eval_end_train.jsonl") for f in O}
        nev = load(R + f"q15_gold_grpo2_lr1e-4b0steps450{x}/eval_end_train.jsonl")
        snap1 = {f: key(load(R + (f"ms_snap_q15_{f}_dsftQfull/snap_s1_train16.jsonl" if sd == 0 else f"q15_{f}_dsftQfull{x}/snap_s1_contested16.jsonl"))) for f in O}
        snap2 = {f: key(load(R + run2(f) + "/snap_end_contested16.jsonl")) for f in O}
        logs = {f: [R + f"ms_q15_{f}_dsftQfull{x}_true450{x}/grpo/samples.jsonl"] + ([R + run2(f) + "/grpo/samples.jsonl"] if steps == 900 else []) for f in O}
        vis = {f: visits(logs[f]) for f in O}
        I = [i for i in lab if all(i in s1[f] and i in s2[f] for f in O) and (steps == 900 or i in nev)]
        if steps == 900:   # the row set of Table 2 (rows also present in the RL-only run of seed 1)
            nev1 = load(R + "q15_gold_grpo2_lr1e-4b0steps450_s1/eval_end_train.jsonl"); I = [i for i in I if i in nev1]
        e1 = np.array([ok(s2[lab[i]["f"]], i) for i in I]); t1 = np.array([ok(s2[O[lab[i]["f"]]], i) for i in I])
        e0 = np.array([ok(s1[lab[i]["f"]], i) for i in I]); t0 = np.array([ok(s1[O[lab[i]["f"]]], i) for i in I])
        ce = [classify(vis[lab[i]["f"]].get(i, [])) for i in I]; ct = [classify(vis[O[lab[i]["f"]]].get(i, [])) for i in I]
        cls = np.array([c for c, _ in ce]); late = np.array([l for _, l in ce]); clt = np.array([c for c, _ in ct])
        hs = all(i in snap1[f] and i in snap2[f] for f in O for i in I)
        sh = lambda S, f, i: cnt(S[f], i) / 16
        de = np.array([sh(snap2, lab[i]["f"], i) - sh(snap1, lab[i]["f"], i) for i in I]) if hs else None
        dt = np.array([sh(snap2, O[lab[i]["f"]], i) - sh(snap1, O[lab[i]["f"]], i) for i in I]) if hs else None
        c0e = np.array([cnt(snap1[lab[i]["f"]], i) for i in I]) if hs else None
        nvis = np.array([len(vis[lab[i]["f"]].get(i, [])) for i in I])
        return dict(I=I, v1=e1 - t1, v0=e0 - t0, cls=cls, late=late, clt=clt, de=de, dt=dt, ge=e1 - e0, gt=t1 - t0, c0e=c0e, nvis=nvis)

    def ci_rows(v):
        idx = rng.integers(0, len(v), size=(B, len(v))); bt = np.sort(v[idx].mean(1)); return [100 * float(v.mean()), 100 * float(bt[int(0.025 * B)]), 100 * float(bt[int(0.975 * B) - 1])]

    def summary(k):
        N = len(k["I"]); o = {"n": N, "D1": ci_rows(k["v1"]), "D0": ci_rows(k["v0"]), "mean_visits": float(k["nvis"].mean()), "classes": {}}
        for c in CL:
            m = k["cls"] == c
            if not m.any(): continue
            o["classes"][c] = {"rows": int(m.sum()), "share": 100 * float(m.mean()), "D1": ci_rows(k["v1"] * m), "D0": ci_rows(k["v0"] * m),
                               "rl_change": ci_rows((k["v1"] - k["v0"]) * m),
                               "exposed_greedy_change": 100 * float(k["ge"][m].mean()), "twin_greedy_change": 100 * float(k["gt"][m].mean()),
                               "exposed_share16_change": None if k["de"] is None else 100 * float(k["de"][m].mean()),
                               "exposed_at_0_of_16_after_distillation": None if k["c0e"] is None else int((k["c0e"][m] == 0).sum())}
        L = k["late"]; o["opened_at_last_visit"] = {"rows": int(L.sum()), "share_of_opened": 100 * float(L.sum() / max(1, np.isin(k["cls"], ["U1", "U2"]).sum())), "D1": ci_rows(k["v1"] * L)}
        bg = np.isin(k["cls"], ["N", "F"]); bgt = np.isin(k["clt"], ["N", "F"])
        o["background"] = {"exposed_rows_without_update": int(bg.sum()),
                           "exposed_share16_change": None if k["de"] is None else 100 * float(k["de"][bg].mean()), "exposed_greedy_change": 100 * float(k["ge"][bg].mean()),
                           "exposed_greedy_losses": int(((k["ge"] < 0) & bg).sum()), "exposed_greedy_gains": int(((k["ge"] > 0) & bg).sum()),
                           "twin_rows_without_update": int(bgt.sum()), "twin_share16_change": None if k["dt"] is None else 100 * float(k["dt"][bgt].mean()),
                           "twin_greedy_change": 100 * float(k["gt"][bgt].mean()), "twin_greedy_losses": int(((k["gt"] < 0) & bgt).sum()), "twin_greedy_gains": int(((k["gt"] > 0) & bgt).sum())}
        o["check_sum_D1"] = sum(v["D1"][0] for v in o["classes"].values()); return o

    for sd in (0, 1, 2):
        keep[sd] = one(sd, 450); out["seeds"][sd] = summary(keep[sd])
    k9 = one(1, 900); out["seed1_900"] = summary(k9)
    # seed 1: the 900-step deficit carried by the rows of each 450-step class
    k4 = keep[1]; pos = {i: n for n, i in enumerate(k4["I"])}; J = [n for n, i in enumerate(k9["I"]) if i in pos]
    c450 = np.array([k4["cls"][pos[k9["I"][n]]] for n in J]); v9 = k9["v1"][J]; v4 = np.array([k4["v1"][pos[k9["I"][n]]] for n in J])
    out["seed1_by_450_class"] = {c: {"rows": int((c450 == c).sum()), "D1_450": ci_rows(v4 * (c450 == c)), "D1_900": ci_rows(v9 * (c450 == c)),
                                     "closed": ci_rows((v9 - v4) * (c450 == c))} for c in CL if (c450 == c).any()}
    # three seeds: seeds and then rows within seeds
    def pooled(fn):
        vs = [fn(keep[sd]) for sd in (0, 1, 2)]; m = float(np.mean([v.mean() for v in vs])); bt = []
        for _ in range(B):
            pick = rng.integers(0, 3, size=3); bt.append(np.mean([vs[q][rng.integers(0, len(vs[q]), len(vs[q]))].mean() for q in pick]))
        bt = np.sort(bt); return [100 * m, 100 * float(bt[int(0.025 * B)]), 100 * float(bt[int(0.975 * B) - 1])]
    P = {"D1": pooled(lambda k: k["v1"]), "D0": pooled(lambda k: k["v0"]), "classes": {}}
    for c in CL:
        if not any((keep[sd]["cls"] == c).any() for sd in keep): continue
        P["classes"][c] = {"share": float(np.mean([100 * (keep[sd]["cls"] == c).mean() for sd in keep])),
                           "D1": pooled(lambda k, c=c: k["v1"] * (k["cls"] == c)), "D0": pooled(lambda k, c=c: k["v0"] * (k["cls"] == c)),
                           "rl_change": pooled(lambda k, c=c: (k["v1"] - k["v0"]) * (k["cls"] == c))}
    P["opened_at_last_visit"] = {"share_of_opened": float(np.mean([out["seeds"][sd]["opened_at_last_visit"]["share_of_opened"] for sd in keep])),
                                 "D1": pooled(lambda k: k["v1"] * k["late"])}
    P["background"] = {q: float(np.mean([out["seeds"][sd]["background"][q] for sd in keep])) for q in ("exposed_share16_change", "exposed_greedy_change", "twin_share16_change", "twin_greedy_change")}
    out["pooled"] = P
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    show = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"
    print("pooled D1", show(P["D1"]), "D0", show(P["D0"]))
    for c, v in P["classes"].items(): print(f"  {c:3s} share {v['share']:5.1f}%  D1 {show(v['D1'])}  D0 {show(v['D0'])}  RL {show(v['rl_change'])}")
    print("  opened at last visit:", f"{P['opened_at_last_visit']['share_of_opened']:.1f}% of opened,", show(P["opened_at_last_visit"]["D1"]))
    print("  background:", {q: round(v, 2) for q, v in P["background"].items()})
    for sd in (0, 1, 2): print("seed", sd, "D1", show(out["seeds"][sd]["D1"]), "sum", round(out["seeds"][sd]["check_sum_D1"], 3),
                               {c: (v["rows"], round(v["D1"][0], 2)) for c, v in out["seeds"][sd]["classes"].items()}, "visits", round(out["seeds"][sd]["mean_visits"], 2))
    s9 = out["seed1_900"]; print("seed1 900 D1", show(s9["D1"]), {c: (v["rows"], round(v["D1"][0], 2)) for c, v in s9["classes"].items()})
    print("seed1 by 450 class:", {c: (v["rows"], round(v["D1_450"][0], 2), round(v["D1_900"][0], 2)) for c, v in out["seed1_by_450_class"].items()})


if __name__ == "__main__":
    main()
