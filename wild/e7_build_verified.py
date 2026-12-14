# E7: the verified key set of draw 3, from the blind judges' verdicts alone (Claude for Liang Yue, 13 Dec 2026).
# verified = the key's FIRST judgement is WRONG. Repeats (packets r1-r3, r3b) give the
# agreement only. No student output is read. Usage: python e7_build_verified.py   (run in wild/)
import collections, glob, hashlib, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e6_mc_split import is_mc
m = json.load(open("e7/verify/private/e7_map_private.json")); ver = {}
for f in sorted(glob.glob("e7/verify/verdicts/*.json")):
    for x in json.load(open(f)):
        assert str(x["item"]) not in ver, ("item judged twice", x["item"]); ver[str(x["item"])] = x
assert set(ver) == set(m), (len(ver), len(m), sorted(set(m) - set(ver))[:5])
first = {v["idx"]: ver[k]["verdict"] for k, v in m.items() if v["role"] == "first"}
rep = {v["idx"]: ver[k]["verdict"] for k, v in m.items() if v["role"] == "repeat"}
K = {json.loads(l)["idx"]: json.loads(l) for l in open("e7/e7_strict_clean.jsonl")}; assert set(first) == set(K)
P = {json.loads(l)["idx"]: json.loads(l)["problem"] for l in open("e7/e7_sub.jsonl")}
verified = sorted(i for i, v in first.items() if v == "WRONG")
w = lambda v: v == "WRONG"
out = {"keys": len(first), "verdicts": dict(collections.Counter(first.values())), "verified_wrong": len(verified),
       "share_of_6000": round(len(verified) / 6000, 4),
       "repeats": len(rep), "repeat_same_verdict": sum(first[i] == rep[i] for i in rep), "repeat_agree_wrong_vs_not": sum(w(first[i]) == w(rep[i]) for i in rep),
       "repeat_first_wrong": sum(w(first[i]) for i in rep), "repeat_both_wrong": sum(w(first[i]) and w(rep[i]) for i in rep),
       "multiple_choice_verified": sorted(i for i in verified if is_mc(P[i])),
       "own_answer_recorded": sum(bool(str(ver[k].get("own_answer", "")).strip()) for k in ver)}
json.dump(verified, open("e7/verified_ids.json", "w")); json.dump({str(i): v for i, v in sorted(first.items())}, open("e7/judged_first.json", "w"))
out["verified_ids_sha256_16"] = hashlib.sha256(open("e7/verified_ids.json", "rb").read()).hexdigest()[:16]
json.dump(out, open("e7/e7_verify_summary.json", "w"), indent=1); print(json.dumps(out))
