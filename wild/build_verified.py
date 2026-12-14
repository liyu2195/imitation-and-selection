# E1 (Claude for Liang Yue, 13 Dec 2026): assemble the blind verdicts into the verified set.
# First verdict per E1 key: gate 1 (80 items) or packets v01-v28 (555 items). Verified = judged WRONG. Agreement: packets a1-a3 (60
# repeats) against the first verdict, as WRONG versus not-WRONG. W1 check: packets w1-w2 (11 prorl2 band-z keys + 29 decoys).
# Usage: python build_verified.py <e1 dir> -> e1/verified_ids.json, e1/dropped_ids.json, e1/verify/verify_summary.json
import collections, glob, json, os, sys

E = sys.argv[1]; V = f"{E}/verify"
gmap = json.load(open(f"{E}/sealed/gate1_map_private.json")); vmap = json.load(open(f"{V}/private/verify_map_private.json"))
verd = {}
for k in range(1, 5):
    for x in json.load(open(f"{E}/gate1/verdict_{k}.json")): verd[("g", x["item"])] = x["verdict"]
for f in sorted(glob.glob(f"{V}/verdicts/*.json")):
    for x in json.load(open(f)): verd[("v", x["item"])] = x["verdict"]
first, stratum = {}, {}
for it, m in gmap.items(): first[m["idx"]] = verd[("g", int(it))]; stratum[m["idx"]] = m["stratum"]
rep, w1 = [], []
for it, m in vmap.items():
    v = verd.get(("v", int(it)))
    if m["draw"] == "e1":
        assert m["idx"] not in first, m; first[m["idx"]] = v; stratum[m["idx"]] = m["stratum"]
    elif m["draw"] == "e1_repeat": rep.append((m["idx"], v))
    else: w1.append((m["idx"], m["role"], v))
missing = [i for i, v in first.items() if v is None]
assert not missing, f"no verdict for {len(missing)} keys"
ver = sorted(i for i, v in first.items() if v == "WRONG"); drop = sorted(i for i, v in first.items() if v != "WRONG")
json.dump(ver, open(f"{E}/verified_ids.json", "w")); json.dump(drop, open(f"{E}/dropped_ids.json", "w"))
tab = collections.defaultdict(collections.Counter)
for i, v in first.items(): tab[stratum[i]][v] += 1
agree = [(first[i] == "WRONG") == (v == "WRONG") for i, v in rep if v is not None]
both_wrong = sum(1 for i, v in rep if v == "WRONG" and first[i] == "WRONG")
first_wrong = sum(1 for i, v in rep if first[i] == "WRONG"); rep_wrong = sum(1 for i, v in rep if v == "WRONG")
w1tab = collections.defaultdict(collections.Counter)
for i, role, v in w1: w1tab[role][v] += 1
out = {"keys": len(first), "verified": len(ver), "dropped": len(drop), "by_stratum": {s: dict(c) for s, c in tab.items()},
       "verified_by_stratum": {s: sum(1 for i in ver if stratum[i] == s) for s in ("reachable", "alien")},
       "agreement": {"repeats": len(rep), "agree_wrong_vs_not": sum(agree), "first_wrong": first_wrong, "repeat_wrong": rep_wrong,
                     "both_wrong": both_wrong},
       "w1_check": {r: dict(c) for r, c in w1tab.items()},
       "w1_hits": [{"idx": i, "verdict": v} for i, role, v in sorted(w1) if role == "prorl2_hit"]}
json.dump(out, open(f"{V}/verify_summary.json", "w"), indent=1); print(json.dumps(out, indent=1))
