# E7 packets: blind verification of every strict clean key of draw 3 (Claude for Liang Yue, 13 Dec 2026).
# Keys: e7/e7_strict_clean.jsonl (from the checker's outputs alone, e7_keys.py).
# All keys are shuffled with random.Random(20261330) into packets of at most 20 (v01, v02, ...); 60 of them (random.Random(20261331)),
# shuffled with random.Random(20261332), are judged a second time in 3 packets (r1-r3). Judges see the problem, the key and the
# checker's answer only (judge_instructions.md, verbatim). No student output is read. Usage: python e7_packets.py   (run in wild/)
import json, os, random
P = {json.loads(l)["idx"]: json.loads(l)["problem"] for l in open("e7/e7_sub.jsonl")}
K = {json.loads(l)["idx"]: json.loads(l) for l in open("e7/e7_strict_clean.jsonl")}
os.makedirs("e7/verify/packets", exist_ok=True); os.makedirs("e7/verify/private", exist_ok=True); os.makedirs("e7/verify/verdicts", exist_ok=True)
order = sorted(K); random.Random(20261330).shuffle(order)
rep = sorted(random.Random(20261331).sample(sorted(K), 60)); ro = rep[:]; random.Random(20261332).shuffle(ro)
item = lambda i, n: {"item": n, "problem": P[i], "answer_key": str(K[i]["label"]), "other_answer": str(K[i]["V"])}
pmap, n, names = {}, 1, []
def write(name, ids, role):
    global n
    rows = []
    for i in ids: rows.append(item(i, n)); pmap[n] = {"idx": i, "role": role, "packet": name}; n += 1
    json.dump(rows, open(f"e7/verify/packets/{name}.json", "w"), indent=1, ensure_ascii=False); names.append(name)
for k in range(0, len(order), 20): write(f"v{k // 20 + 1:02d}", order[k:k + 20], "first")
for k in range(0, 60, 20): write(f"r{k // 20 + 1}", ro[k:k + 20], "repeat")
json.dump(pmap, open("e7/verify/private/e7_map_private.json", "w"))
json.dump({"keys": len(K), "packets": names, "repeat_items": len(rep), "items_total": n - 1}, open("e7/verify/private/summary.json", "w"))
print(len(K), "keys;", len(names), "packets;", n - 1, "items")
