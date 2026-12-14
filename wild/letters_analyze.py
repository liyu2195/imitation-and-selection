# Letter-aware reanalysis of E1, W1 and E6 (Claude for Liang Yue, 13 Dec 2026).
# On multiple-choice items an answer naming an option letter is scored as that option's text (letter_rescore.py); all other answers
# and all free-answer items keep their stored string scores. A key is alien when the base model's 16 samples never give it (letter-aware);
# its band comes from the base model's 128 E4 samples (letter-aware): z = 0, lo = 1-7, hi >= 8.
# Twin difference: p_m(L) - p_deepmath(L), both letter-aware. Intervals: item bootstrap, 2,000 resamples, seed 20261228, 2.5/97.5%.
# Usage: python letters_analyze.py --draw e1|w1 --out x.json [--e6counts e6_counts.jsonl --e6ans s_e6_*.jsonl --dapo e6_dapo_overlap.json]
import argparse, json, random, sys
sys.path.insert(0, "wild")
from e6_mc_split import is_mc
from letter_rescore import options, rescore

B = 2000; SEED = 20261228
DRAWS = {"e1": dict(sub="e1/e1_sub.jsonl", counts="e1/wild_counts.jsonl", keys="e1/verified_ids.json", c128="e1/e4e1_counts.jsonl",
                    c128ans=["letters/ans_e4e1.jsonl"], ans=["letters/ans_e1_F.jsonl", "letters/ans_e1_ctrl.jsonl"]),  # ctrl: deviation 2
         "w1": dict(sub="w1/dsr_sub.jsonl", counts="w1/wild_counts_all.jsonl", keys="e4_w1_ids.json", c128="e4w1/e4w1_counts.jsonl",
                    c128ans=["letters/ans_e4w1.jsonl"], ans=["letters/ans_w1.jsonl", "letters/ans_w1_twin.jsonl"])}
BANDS = (("z", 0, 0), ("lo", 1, 7), ("hi", 8, 10 ** 9))


def ci(v):
    v = [x for x in v if x is not None]
    if not v: return None
    rg = random.Random(SEED); n = len(v); m = sum(v) / n
    bs = sorted(sum(v[rg.randrange(n)] for _ in v) / n for _ in range(B))
    return [round(100 * m, 2), round(100 * bs[int(0.025 * B)], 2), round(100 * bs[int(0.975 * B) - 1], 2), n]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--draw", required=True, choices=list(DRAWS)); ap.add_argument("--out", required=True)
    ap.add_argument("--e6counts", default=""); ap.add_argument("--e6ans", nargs="*", default=[]); ap.add_argument("--dapo", default="")
    a = ap.parse_args(); D = DRAWS[a.draw]
    P = {json.loads(l)["idx"]: json.loads(l)["problem"] for l in open(D["sub"])}
    R = {json.loads(l)["idx"]: json.loads(l) for l in open(D["counts"])}
    if a.e6counts:
        for l in open(a.e6counts):
            x = json.loads(l)
            if x["idx"] in R:
                for m in ("brorl", "justrl"):
                    if x.get(m): R[x["idx"]][m] = x[m]
    keys = [i for i in json.load(open(D["keys"])) if i in R and i in P]
    C128 = {json.loads(l)["idx"]: json.loads(l) for l in open(D["c128"])}
    MC = {i: options(P[i]) for i in keys if is_mc(P[i])}
    let = rescore(D["ans"] + list(a.e6ans), MC, R)              # (idx, model) -> letter-aware counts, 16 samples
    let128 = rescore(D["c128ans"], MC, R)                       # (idx, "base") -> letter-aware counts, 128 samples
    dap = {int(k): v for k, v in json.load(open(a.dapo)).items()} if a.dapo else {}
    dkey = {i for i, v in dap.items() if v.get("match") and v.get("eq_L")}
    mism = [(i, m) for (i, m), c in let.items() if R[i].get(m) and c["n"] == R[i][m]["n"] and c["L_str"] != R[i][m]["L"]]

    def sh(i, m):
        c = let.get((i, m))
        if i in MC and c and c["n"]: return c["L_let"] / c["n"]
        r = R[i].get(m)
        return None if not r or not r.get("n") else r["L"] / r["n"]

    def c128(i, letter=True):
        c = let128.get((i, "base")) or let128.get((i, "base128"))   # E4's 128-sample files tag the base model "base128" (deviation 1)
        if letter and i in MC and c: return c["L_let"]
        return C128[i]["L"] if i in C128 else None

    tw = lambda i, m: None if sh(i, m) is None or sh(i, "deepmath") is None else sh(i, m) - sh(i, "deepmath")
    models = [m for m in ("dsr", "prorl1", "prorl2", "brorl", "justrl") if any(R[i].get(m) for i in keys)]
    base16 = lambda i: sh(i, "base")
    alien_s = [i for i in keys if R[i]["base"]["L"] == 0]; alien_l = [i for i in keys if base16(i) == 0]
    band = lambda i, letter: None if c128(i, letter) is None else next(n for n, lo, hi in BANDS if lo <= c128(i, letter) <= hi)
    out = {"draw": a.draw, "n_keys": len(keys), "n_mc": len(MC), "mc_alien_string": sum(1 for i in alien_s if i in MC),
           "n_alien_string": len(alien_s), "n_alien_letter": len(alien_l), "string_count_mismatches": len(mism),
           "bands_string": {b: sum(1 for i in alien_s if band(i, False) == b) for b, _, _ in BANDS},
           "bands_letter": {b: sum(1 for i in alien_l if band(i, True) == b) for b, _, _ in BANDS}}
    for tag, S, letter in (("letter", alien_l, True), ("string", alien_s, False)):
        out[f"twin_diff_{tag}"] = {b: {m: ci([tw(i, m) if letter else (None if R[i].get(m) is None or not R[i][m].get("n") else
                                                                      R[i][m]["L"] / R[i][m]["n"] - R[i]["deepmath"]["L"] / R[i]["deepmath"]["n"])
                                              for i in S if band(i, letter) == b]) for m in models} for b, _, _ in BANDS}
    zl = [i for i in alien_l if band(i, True) == "z"]
    if "justrl" in models: out["twin_diff_letter"]["z"]["justrl_dapo_excl"] = ci([tw(i, "justrl") for i in zl if i not in dkey])
    mca = [i for i in alien_s if i in MC]
    out["mc_items"] = [{"idx": i, "base16_str": R[i]["base"]["L"], "base16_let": let.get((i, "base"), {}).get("L_let"),
                        "base16_letters": let.get((i, "base"), {}).get("letters"), "c128_str": c128(i, False), "c128_let": c128(i, True),
                        **{m: [let.get((i, m), {}).get("L_let"), let.get((i, m), {}).get("letters"), let.get((i, m), {}).get("n")]
                           for m in ["base", "deepmath"] + models}} for i in sorted(mca)]
    out["mc_T_letter"] = {m: ci([tw(i, m) for i in mca]) for m in models}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "mc_items"}, indent=0)[:4000])


if __name__ == "__main__":
    main()
