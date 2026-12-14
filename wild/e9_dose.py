# E9 analysis: uptake of draw 1's verified wrong keys by the base's rate (Claude for Liang Yue, 13 Dec 2026).
# Rise of the key over the DeepMath control, p_m(L) - p_deepmath(L), for DeepScaleR,
# ProRL v1 and ProRL v2, on keys the base gives 0, 1-4 and 5 or more times in 16 samples (letter-scored on multiple-choice problems).
# Intervals: 2,000 bootstrap resamples of keys, percentile 95%, seed 20261313.
# Usage: python e9_dose.py --verified ids.json [--extra_counts c.jsonl --extra_sub s.jsonl --extra_answers a.jsonl --extra_verified v.json] --out x.json
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e6_mc_split import is_mc
from letter_rescore import options, rescore

B = 2000; SEED = 20261313; RL = ("dsr", "prorl1", "prorl2")


def load(sub, counts, answers, ids):
    P = {json.loads(l)["idx"]: json.loads(l)["problem"] for l in open(sub)}; R = {json.loads(l)["idx"]: json.loads(l) for l in open(counts)}
    ids = [i for i in ids if i in R and all(R[i].get(m) for m in ("base", "deepmath") + RL)]
    MC = {i: options(P[i]) for i in ids if is_mc(P[i])}; let = rescore(answers, MC, R) if MC else {}
    def sh(i, m):
        c = let.get((i, m))
        return c["L_let"] / c["n"] if c and c["n"] else R[i][m]["L"] / R[i][m]["n"]
    def cnt(i):
        c = let.get((i, "base")); return c["L_let"] if c else R[i]["base"]["L"]
    return [{"idx": i, "base": cnt(i), **{m: sh(i, m) - sh(i, "deepmath") for m in RL}} for i in ids]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--verified", required=True); ap.add_argument("--out", required=True)
    for k in ("extra_counts", "extra_sub", "extra_answers", "extra_verified"): ap.add_argument("--" + k, default="")
    a = ap.parse_args()
    sets = {"draw1": load("w1/dsr_sub.jsonl", "w1/wild_counts_all.jsonl", ["letters/ans_w1.jsonl", "letters/ans_w1_twin.jsonl"], json.load(open(a.verified)))}
    if a.extra_counts:
        sets["extra"] = load(a.extra_sub, a.extra_counts, a.extra_answers.split(","), json.load(open(a.extra_verified))); sets["pooled"] = sets["draw1"] + sets["extra"]
    rg = random.Random(SEED); out = {}
    def ci(v):
        if not v: return None
        mu = sum(v) / len(v); bs = sorted(sum(rg.choice(v) for _ in v) / len(v) for _ in range(B)); return [round(100 * mu, 2), round(100 * bs[49], 2), round(100 * bs[1949], 2), len(v)]
    for name, rows in sets.items():
        bands = {"0": [r for r in rows if r["base"] == 0], "1-4": [r for r in rows if 1 <= r["base"] <= 4], "5plus": [r for r in rows if r["base"] >= 5]}
        o = {b: {m: ci([r[m] for r in x]) for m in RL} for b, x in bands.items()}
        o["top_minus_mid"] = {}
        for m in RL:
            x = [r[m] for r in bands["5plus"]]; y = [r[m] for r in bands["1-4"]]
            if x and y:
                bs = sorted(sum(rg.choice(x) for _ in x) / len(x) - sum(rg.choice(y) for _ in y) / len(y) for _ in range(B))
                o["top_minus_mid"][m] = [round(100 * (sum(x) / len(x) - sum(y) / len(y)), 2), round(100 * bs[49], 2), round(100 * bs[1949], 2)]
        out[name] = o
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=0)[:2500])


if __name__ == "__main__":
    main()
