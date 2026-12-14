# Packets for the E1 key check (Claude for Liang Yue, 13 Dec 2026).
# E1: all 635 clean strict keys; the 80 gate-1 items keep their verdicts; the other 555 are shuffled (random.Random(20261223)) into 28
# packets. Agreement: 60 of the 635 (random.Random(20261224)) in 3 packets. W1 check: the 11 band-z W1 E4 problems on which prorl2 gives
# the key plus 29 other band-z problems (random.Random(20261225)), shuffled, 2 packets. Judges see problem, key and checker answer only.
# Usage: python verify_packets.py <e1 dir> <w1 counts jsonl> <w1 E4 counts jsonl> <w1 sub jsonl> <e4 w1 ids json> <out dir>
import json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eqfilter import classify_pair

E1, W1C, W1E4, W1SUB, W1IDS, O = sys.argv[1:7]
RL = ("dsr", "prorl1", "prorl2")
os.makedirs(f"{O}/packets", exist_ok=True); os.makedirs(f"{O}/private", exist_ok=True)
R = {json.loads(l)["idx"]: json.loads(l) for l in open(f"{E1}/wild_counts.jsonl")}
P = {json.loads(l)["idx"]: json.loads(l)["problem"] for l in open(f"{E1}/e1_sub.jsonl")}
have = [r for r in R.values() if all(r.get(m) for m in ("base", "deepmath") + RL)]
strict = [r for r in have if r["v_label"] == 0 and r["v_n"] >= 6 and r["v_V"] >= 4]
clean = sorted((r for r in strict if classify_pair(str(r["label"]), str(r["V"]))[0] == "clean"), key=lambda r: r["idx"])
stratum = {r["idx"]: ("reachable" if r["base"]["L"] > 0 else "alien") for r in clean}
gate = json.load(open(f"{E1}/gate_draw_1.json"))["items"]
rest = [i for i in sorted(stratum) if i not in set(gate)]
random.Random(20261223).shuffle(rest)
item = lambda i, n: {"item": n, "problem": P[i], "answer_key": str(R[i]["label"]), "other_answer": str(R[i]["V"])}
pmap = {}
def write(name, rows):
    json.dump(rows, open(f"{O}/packets/{name}.json", "w"), indent=1, ensure_ascii=False)
NP = 28; per = -(-len(rest) // NP); n = 100
for j in range(NP):
    rows = []
    for i in rest[j * per:(j + 1) * per]:
        n += 1; rows.append(item(i, n)); pmap[n] = {"draw": "e1", "idx": i, "stratum": stratum[i], "packet": f"v{j + 1:02d}"}
    write(f"v{j + 1:02d}", rows)
agree = random.Random(20261224).sample(sorted(stratum), 60); n = 1000
for j in range(3):
    rows = []
    for i in agree[j * 20:(j + 1) * 20]:
        n += 1; rows.append(item(i, n)); pmap[n] = {"draw": "e1_repeat", "idx": i, "stratum": stratum[i], "packet": f"a{j + 1}"}
    write(f"a{j + 1}", rows)
# W1 check
W = {json.loads(l)["idx"]: json.loads(l) for l in open(W1C)}; Cn = {json.loads(l)["idx"]: json.loads(l) for l in open(W1E4)}
WP = {json.loads(l)["idx"]: json.loads(l)["problem"] for l in open(W1SUB)}
z = [i for i in json.load(open(W1IDS)) if Cn[i]["L"] == 0]
hit = sorted(i for i in z if W[i]["prorl2"]["L"] > 0)
dec = random.Random(20261225).sample(sorted(i for i in z if i not in set(hit)), 29)
w1 = hit + dec; random.Random(20261226).shuffle(w1); n = 2000
for j in range(2):
    rows = []
    for i in w1[j * 20:(j + 1) * 20]:
        n += 1
        rows.append({"item": n, "problem": WP[i], "answer_key": str(W[i]["label"]), "other_answer": str(W[i]["V"])})
        pmap[n] = {"draw": "w1", "idx": i, "role": "prorl2_hit" if i in set(hit) else "decoy", "packet": f"w{j + 1}"}
    write(f"w{j + 1}", rows)
json.dump(pmap, open(f"{O}/private/verify_map_private.json", "w"), indent=1)
json.dump({"e1_clean": len(stratum), "reachable": sum(v == "reachable" for v in stratum.values()), "gate1": len(gate), "rest": len(rest),
           "packets": NP, "per": per, "agree": len(agree), "w1_hits": len(hit), "w1_decoys": len(dec)}, open(f"{O}/private/summary.json", "w"), indent=1)
print(open(f"{O}/private/summary.json").read())
