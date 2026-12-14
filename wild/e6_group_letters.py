# Group size, letter-aware (Claude for Liang Yue, 13 Dec 2026). BroRL minus ProRL v2 in the share of 16 samples that give the wrong key,
# on E1's verified keys that are alien for the starting model at 16 samples, by band of its 128 further samples (z = 0, lo = 1-7,
# hi >= 8). Same scoring, bands, bootstrap (2,000 item resamples, seed 20261228) and inputs as letters_analyze.py --draw e1 with the E6
# counts; this file only adds the contrast between the two checkpoints, which letters_analyze.py printed against DeepMath alone.
# Usage (from wild/): python e6_group_letters.py --out e6out/e6_group_letters.json
import argparse, json, sys
sys.path.insert(0, "wild")
from e6_mc_split import is_mc
from letter_rescore import options, rescore
from letters_analyze import DRAWS, BANDS, ci

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--e6counts", default="e6out/e6_counts.jsonl")
    ap.add_argument("--e6ans", nargs="*", default=["letters/ans_e6.jsonl"]); a = ap.parse_args(); D = DRAWS["e1"]
    P = {json.loads(l)["idx"]: json.loads(l)["problem"] for l in open(D["sub"])}
    R = {json.loads(l)["idx"]: json.loads(l) for l in open(D["counts"])}
    for l in open(a.e6counts):
        x = json.loads(l)
        if x["idx"] in R:
            for m in ("brorl", "justrl"):
                if x.get(m): R[x["idx"]][m] = x[m]
    keys = [i for i in json.load(open(D["keys"])) if i in R and i in P]
    C128 = {json.loads(l)["idx"]: json.loads(l) for l in open(D["c128"])}
    MC = {i: options(P[i]) for i in keys if is_mc(P[i])}
    let = rescore(D["ans"] + list(a.e6ans), MC, R); let128 = rescore(D["c128ans"], MC, R)
    def sh(i, m):
        c = let.get((i, m))
        if i in MC and c and c["n"]: return c["L_let"] / c["n"]
        r = R[i].get(m); return None if not r or not r.get("n") else r["L"] / r["n"]
    def c128(i, letter=True):
        c = let128.get((i, "base")) or let128.get((i, "base128"))
        if letter and i in MC and c: return c["L_let"]
        return C128[i]["L"] if i in C128 else None
    band = lambda i, letter: None if c128(i, letter) is None else next(n for n, lo, hi in BANDS if lo <= c128(i, letter) <= hi)
    out = {"what": "BroRL minus ProRL v2, share of 16 samples equal to the wrong key (points); [mean, 2.5%, 97.5%, keys]"}
    for tag, S, letter in (("letter", [i for i in keys if sh(i, "base") == 0], True), ("string", [i for i in keys if R[i]["base"]["L"] == 0], False)):
        d = lambda i: (None if sh(i, "brorl") is None or sh(i, "prorl2") is None else sh(i, "brorl") - sh(i, "prorl2")) if letter else (
            None if not (R[i].get("brorl") and R[i].get("prorl2")) else R[i]["brorl"]["L"] / R[i]["brorl"]["n"] - R[i]["prorl2"]["L"] / R[i]["prorl2"]["n"])
        out[tag] = {b: ci([d(i) for i in S if band(i, letter) == b]) for b, _, _ in BANDS}; out[tag]["all"] = ci([d(i) for i in S])
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=0))

if __name__ == "__main__":
    main()
