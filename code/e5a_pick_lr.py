# E5a learning-rate rule (Claude for Liang Yue, 12 Dec 2026).
# Dose matching: full-parameter GRPO pilots from q15_tQa_dsftQfull (seed 0, true answers, 60 steps) at several learning rates; the
# reference is the LoRA run ms_q15_tQa_dsftQfull_true450 (same start, same rows, same seed), whose mean training reward over steps 41-60
# is 0.786. Rule: among the pilots whose steps 41-60 mean is not below their steps 1-20 mean (no decline), take the smallest learning rate
# whose steps 41-60 mean is at least 0.766 (the reference minus 0.02); if none reaches it, the non-declining pilot with the highest
# steps 41-60 mean; if every pilot declines, the smallest learning rate.
# Usage: python e5a_pick_lr.py <pilot dir with lr<value>/train_log.jsonl> -> prints the chosen value and writes pick.json there
import glob, json, os, sys

TARGET = 0.786 - 0.02


def blocks(f):
    L = [json.loads(l) for l in open(f)]
    r = {x["step"]: x["reward"] for x in L}
    m = lambda a, b: (sum(r[s] for s in range(a, b + 1) if s in r) / max(1, sum(1 for s in range(a, b + 1) if s in r))) if any(s in r for s in range(a, b + 1)) else None
    return {"steps": len(L), "b1": m(1, 20), "b2": m(21, 40), "b3": m(41, 60)}


def main():
    P = sys.argv[1]; res = {}
    for d in sorted(glob.glob(os.path.join(P, "lr*"))):
        f = os.path.join(d, "train_log.jsonl")
        if os.path.exists(f): res[float(os.path.basename(d)[2:])] = blocks(f)
    ok = {lr: b for lr, b in res.items() if b["steps"] >= 60 and b["b1"] is not None and b["b3"] is not None and b["b3"] >= b["b1"]}
    reach = sorted(lr for lr, b in ok.items() if b["b3"] >= TARGET)
    if reach: pick, why = reach[0], "smallest non-declining rate reaching the reference"
    elif ok: pick, why = max(ok, key=lambda lr: ok[lr]["b3"]), "no rate reached the reference: highest non-declining"
    else: pick, why = (min(res) if res else 1e-6), "every pilot declined or failed: smallest rate"
    out = {"pilots": {str(k): v for k, v in sorted(res.items())}, "target": TARGET, "pick": pick, "why": why}
    json.dump(out, open(os.path.join(P, "pick.json"), "w"), indent=1)
    print(f"{pick:g}")


if __name__ == "__main__":
    main()
