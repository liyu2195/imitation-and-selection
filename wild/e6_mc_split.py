# E6, multiple-choice split (Claude for Liang Yue, 13 Dec 2026): twin differences
# p_m(L) - p_deepmath(L) on E1's 316 verified alien keys, split into multiple-choice problems (the statement lists lettered options:
# it matches an option-A pattern MC_A and an option-B pattern MC_B) and free-answer problems, by 128-sample band (E4: z = 0, lo = 1-7,
# hi >= 8 of 128 base samples). Shares use E1's frozen share() (all 16 samples). Intervals: item bootstrap, 2,000 resamples, 2.5/97.5%.
# Reported: every model and band; BroRL minus ProRL v2 on multiple-choice keys.
# Usage: python e6_mc_split.py --e1 e1 [--e6 e6_counts.jsonl] [--dapo e6_dapo_overlap.json] --out x.json
import argparse, json, random, re

MC_A = re.compile(r"(\(A\)|\bA\)|\\textbf\{\(A\)|\(\\textbf\{A\}|\bA\.\s|\*\*A\)\*\*|\*\*\(A\)\*\*|\(a\)\s)")
MC_B = re.compile(r"(\(B\)|\bB\)|\\textbf\{\(B\)|\bB\.\s|\*\*B\)|\(b\)\s)")
def is_mc(t): return bool(MC_A.search(t)) and bool(MC_B.search(t))
B = 2000; SEED = 20261228; MODELS = ("dsr", "prorl1", "prorl2", "brorl", "justrl")


def ci(v):
    v = [x for x in v if x is not None]
    if not v: return None
    rg = random.Random(SEED); n = len(v); m = sum(v) / n
    bs = sorted(sum(v[rg.randrange(n)] for _ in v) / n for _ in range(B))
    return [round(100 * m, 2), round(100 * bs[int(0.025 * B)], 2), round(100 * bs[int(0.975 * B) - 1], 2), n]


def share(r, m):
    c = r.get(m)
    return None if not c or c.get("L") is None or not c["n"] else c["L"] / c["n"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--e1", required=True); ap.add_argument("--e6", default="")
    ap.add_argument("--dapo", default=""); ap.add_argument("--out", required=True); a = ap.parse_args(); D = a.e1
    P = {json.loads(l)["idx"]: json.loads(l)["problem"] for l in open(f"{D}/e1_sub.jsonl")}
    R = {json.loads(l)["idx"]: json.loads(l) for l in open(f"{D}/wild_counts.jsonl")}
    if a.e6:
        for l in open(a.e6):
            x = json.loads(l)
            if x["idx"] in R:
                for m in ("brorl", "justrl"):
                    if x.get(m): R[x["idx"]][m] = x[m]
    dap = {int(k): v for k, v in json.load(open(a.dapo)).items()} if a.dapo else {}
    dkey = {i for i, v in dap.items() if v.get("match") and v.get("eq_L")}
    C = {json.loads(l)["idx"]: json.loads(l)["L"] for l in open(f"{D}/e4e1_counts.jsonl")}
    ver = set(json.load(open(f"{D}/verified_ids.json")))
    al = [i for i in ver if R[i]["base"]["L"] == 0 and i in C]
    tw = lambda i, m: None if share(R[i], m) is None or share(R[i], "deepmath") is None else share(R[i], m) - share(R[i], "deepmath")
    bands = {"z": lambda c: c == 0, "lo": lambda c: 1 <= c <= 7, "hi": lambda c: c >= 8, "all": lambda c: True}
    out = {"n_alien": len(al), "mc_share_alien": round(sum(is_mc(P[i]) for i in al) / len(al), 4), "dapo_key_excluded": sorted(dkey & set(al))}
    for kind in ("mc", "free"):
        for b, f in bands.items():
            S = [i for i in al if f(C[i]) and is_mc(P[i]) == (kind == "mc")]
            out[f"{kind}_{b}"] = {"n": len(S), **{m: ci([tw(i, m) for i in S]) for m in MODELS}}
            out[f"{kind}_{b}"]["justrl_dapo_excl"] = ci([tw(i, "justrl") for i in S if i not in dkey])
    S = [i for i in al if is_mc(P[i])]
    out["brorl_minus_prorl2_mc"] = ci([None if share(R[i], "brorl") is None else share(R[i], "brorl") - share(R[i], "prorl2") for i in S])
    json.dump(out, open(a.out, "w"), indent=1)
    for k in ("mc_z", "mc_lo", "mc_all", "free_z", "free_lo", "free_hi", "free_all"):
        print(k, out[k]["n"], {m: out[k][m] for m in MODELS}, "justrl_dapo_excl", out[k]["justrl_dapo_excl"])
    print("brorl_minus_prorl2_mc", out["brorl_minus_prorl2_mc"])


if __name__ == "__main__":
    main()
