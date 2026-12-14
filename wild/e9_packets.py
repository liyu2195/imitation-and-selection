# E9 packets: blind verification of draw 1's keys in the bands where uptake is tested (Claude for Liang Yue, 13 Dec 2026).
# Draw 1 = W1 (checker gpt-oss-20b, 6 samples). Candidates: strict-wrong keys that pass
# the frozen filter (eqfilter.py), whose problem is not in DeepMath-103K (W1c's list), with all five models sampled. Selected:
#   G = every candidate whose key the base gives at least once in 16 samples (letter-scored on multiple-choice problems);
#   M = every multiple-choice candidate (E8's secondary items);
#   Z = 60 other candidates drawn with random.Random(20261309) (never-given keys; they hide the band from the judges and give a rate);
# minus the 40 draw-1 items already judged on 13 Dec (packets w1, w2 of E1), whose verdicts are kept.
# Shuffled with random.Random(20261310) into packets of at most 20; 24 of the selected items (random.Random(20261311)) are judged twice.
# Judges see the problem, the key and the checker's answer only. Usage: python e9_packets.py   (run in wild/)
import json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eqfilter import classify_pair
from e6_mc_split import is_mc
from letter_rescore import options, rescore

P = {json.loads(l)["idx"]: json.loads(l)["problem"] for l in open("w1/dsr_sub.jsonl")}
R = {json.loads(l)["idx"]: json.loads(l) for l in open("w1/wild_counts_all.jsonl")}
ov = set(json.load(open("w1c/deepmath_overlap.json")))
have = [r for r in R.values() if all(r.get(m) for m in ("base", "deepmath", "dsr", "prorl1", "prorl2"))]
strict = [r for r in have if r["v_label"] == 0 and r["v_n"] >= 6 and r["v_V"] >= 4 and r["idx"] not in ov]
cand = sorted(r["idx"] for r in strict if classify_pair(str(r["label"]), str(r["V"]))[0] == "clean")
MC = {i: options(P[i]) for i in cand if is_mc(P[i])}
let = rescore(["letters/ans_w1.jsonl"], MC, R)
bcount = {i: (let[(i, "base")]["L_let"] if (i, "base") in let else R[i]["base"]["L"]) for i in cand}
old = json.load(open("e1/verify/private/verify_map_private.json")); done = {m["idx"] for m in old.values() if m["draw"] not in ("e1", "e1_repeat")}
G = [i for i in cand if bcount[i] >= 1]; M = [i for i in cand if i in MC and i not in G]
rest = [i for i in cand if i not in set(G) | set(M)]; Z = sorted(random.Random(20261309).sample(rest, min(60, len(rest))))
sel = [i for i in sorted(set(G) | set(M) | set(Z)) if i not in done]
order = sel[:]; random.Random(20261310).shuffle(order)
rep = sorted(random.Random(20261311).sample(sel, 24))
item = lambda i, n: {"item": n, "problem": P[i], "answer_key": str(R[i]["label"]), "other_answer": str(R[i]["V"])}
pmap, n = {}, 1; packets = []
for k in range(0, len(order), 20):
    rows = []
    for i in order[k:k + 20]: rows.append(item(i, n)); pmap[n] = {"idx": i, "role": "first"}; n += 1
    packets.append(rows)
ro = rep[:]; random.Random(20261312).shuffle(ro); rows = []
for i in ro: rows.append(item(i, n)); pmap[n] = {"idx": i, "role": "repeat"}; n += 1
rp = [rows[:12], rows[12:]]
for k, rows in enumerate(packets, 1): json.dump(rows, open(f"e9/packets/d{k:02d}.json", "w"), indent=1, ensure_ascii=False)
for k, rows in enumerate(rp, 1): json.dump(rows, open(f"e9/packets/r{k}.json", "w"), indent=1, ensure_ascii=False)
json.dump(pmap, open("e9/private/e9_map_private.json", "w"))
json.dump({"candidates": len(cand), "given_at_least_once": len(G), "multiple_choice": len(MC), "mc_not_in_G": len(M), "never_given_sample": len(Z),
           "already_judged_13dec": len(done & (set(G) | set(M) | set(Z))), "selected_new": len(sel), "packets": len(packets), "repeat_items": len(rep),
           "bands_of_selected": {"0": sum(bcount[i] == 0 for i in sel), "1-4": sum(1 <= bcount[i] <= 4 for i in sel), "5plus": sum(bcount[i] >= 5 for i in sel)}},
          open("e9/private/summary.json", "w"), indent=1)
print(open("e9/private/summary.json").read())
