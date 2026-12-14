# ms_mixed_groups.py: mixed groups per step in the true-key RL stage after distillation (Claude for Liang Yue, 14 Dec 2026).
# A group is mixed when its 8 rollouts are neither all rewarded nor all unrewarded (field mixed_groups of grpo/train_log.jsonl, of 64
# problems a step). Means over the two students (files tQa, tQb) of each seed: four 10-step windows, the mean reward in the first and
# last window, and the curve in 10-step blocks. Usage (from the repository root): python3 code/ms_mixed_groups.py --out paper/res/e10_mixed_groups.json
import argparse, json
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); R = "res/runs/"; W = [[1, 10], [141, 150], [291, 300], [441, 450]]
out = dict(what="groups per step with both rewarded and unrewarded rollouts (mixed_groups of train_log.jsonl), of 64 problems x 8 rollouts", windows=W, by_seed={}, curve={})
for sd, sfx in ((0, ""), (1, "_s1"), (2, "_s2")):
    L = []
    for f in ("tQa", "tQb"):
        rows = {}
        for l in open(f"{R}ms_q15_{f}_dsftQfull{sfx}_true450{sfx}/grpo/train_log.jsonl"):
            x = json.loads(l)
            if "mixed_groups" in x: rows[int(x["step"])] = x
        L.append(rows)
    m = lambda key, lo, hi: sum(r[s][key] for r in L for s in range(lo, hi + 1)) / (len(L) * (hi - lo + 1))
    d = {f"{lo}-{hi}": round(m("mixed_groups", lo, hi), 1) for lo, hi in W}; d["reward_1-10"] = round(m("reward", 1, 10), 3); d["reward_441-450"] = round(m("reward", 441, 450), 3)
    out["by_seed"][str(sd)] = d; out["curve"][str(sd)] = [round(m("mixed_groups", s, s + 9), 2) for s in range(1, 450, 10)]
out["mean_over_seeds"] = {k: round(sum(out["by_seed"][s][k] for s in out["by_seed"]) / 3, 1 if "reward" not in k else 3) for k in out["by_seed"]["0"]}
json.dump(out, open(a.out, "w"), indent=1)
