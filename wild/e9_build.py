# E9: assemble the blind verdicts on draw 1's keys (Claude for Liang Yue, 13 Dec 2026).
# First verdict per key: packets d01-d12 (234 keys) and, for the 40 draw-1 keys judged on 13 Dec, packets w1-w2 of E1.
# Verified = WRONG. Agreement: packets r1-r2 (24 repeats) against the first verdict, as WRONG versus not-WRONG.
# Usage: python e9_build.py   (run in wild/) -> e9/verified_ids.json, e9/judged_ids.json, e9/e9_verify_summary.json
import collections, glob, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e6_mc_split import is_mc
from letter_rescore import options, rescore

pm = {int(k): v for k, v in json.load(open("e9/private/e9_map_private.json")).items()}
verd = {}
for f in sorted(glob.glob("e9/verdicts/*.json")):
    for x in json.load(open(f)): verd[int(x["item"])] = x["verdict"]
missing = [n for n in pm if n not in verd]; assert not missing, f"no verdict for items {missing[:10]}"
first = {m["idx"]: verd[n] for n, m in pm.items() if m["role"] == "first"}
rep = [(m["idx"], verd[n]) for n, m in pm.items() if m["role"] == "repeat"]
old = json.load(open("e1/verify/private/verify_map_private.json")); ov = {}
for f in ("e1/verify/verdicts/w1.json", "e1/verify/verdicts/w2.json"):
    for x in json.load(open(f)): ov[int(x["item"])] = x["verdict"]
prev = {m["idx"]: ov[int(n)] for n, m in old.items() if m["draw"] not in ("e1", "e1_repeat") and int(n) in ov}
allv = dict(prev); allv.update(first)
P = {json.loads(l)["idx"]: json.loads(l)["problem"] for l in open("w1/dsr_sub.jsonl")}
R = {json.loads(l)["idx"]: json.loads(l) for l in open("w1/wild_counts_all.jsonl")}
MC = {i: options(P[i]) for i in allv if is_mc(P[i])}; let = rescore(["letters/ans_w1.jsonl"], MC, R)
bc = lambda i: let[(i, "base")]["L_let"] if (i, "base") in let else R[i]["base"]["L"]
band = lambda i: "0" if bc(i) == 0 else "1-4" if bc(i) <= 4 else "5plus"
tab = collections.defaultdict(collections.Counter)
for i, v in allv.items(): tab[band(i)][v] += 1
given = [i for i in first if bc(i) >= 1]
ver = sorted(i for i, v in allv.items() if v == "WRONG")
json.dump(ver, open("e9/verified_ids.json", "w")); json.dump(sorted(allv), open("e9/judged_ids.json", "w"))
agree = [(first[i] == "WRONG") == (v == "WRONG") for i, v in rep]
s = {"judged_new": len(first), "kept_from_13dec": len(prev), "verified_wrong": len(ver), "by_band": {b: dict(c) for b, c in tab.items()},
     "share_wrong_given_at_least_once_new": round(sum(first[i] == "WRONG" for i in given) / len(given), 4), "n_given_new": len(given),
     "repeats": len(rep), "repeat_agreement_wrong_vs_not": sum(agree), "mc_verified": sorted(i for i in ver if i in MC)}
json.dump(s, open("e9/e9_verify_summary.json", "w"), indent=1); print(json.dumps(s, indent=1))
