# E1 precision gate packets (Claude for Liang Yue, 12 Dec 2026). Turns the blind draw of
# e1_analyze.py --gate_draw into judge packets: each item shows the problem, the file's answer key and the checker's answer, numbered
# 1..80 in the draw's shuffled order; no problem id, stratum or student output. The map from item to problem and stratum is written
# separately and is not shown to the judges.
# Usage: python gate_packets.py <dir with wild_counts.jsonl and e1_sub.jsonl> <gate draw json> <out dir> [judges=4]
import json, os, sys

D, G, O = sys.argv[1], sys.argv[2], sys.argv[3]; J = int(sys.argv[4]) if len(sys.argv) > 4 else 4
g = json.load(open(G)); R = {json.loads(l)["idx"]: json.loads(l) for l in open(f"{D}/wild_counts.jsonl")}
P = {json.loads(l)["idx"]: json.loads(l)["problem"] for l in open(f"{D}/e1_sub.jsonl")}
os.makedirs(O, exist_ok=True)
items = [{"item": k + 1, "problem": P[i], "answer_key": str(R[i]["label"]), "other_answer": str(R[i]["V"])} for k, i in enumerate(g["items"])]
per = -(-len(items) // J)
for j in range(J):
    json.dump(items[j * per:(j + 1) * per], open(f"{O}/judge_{j + 1}.json", "w"), indent=1, ensure_ascii=False)
json.dump({k + 1: {"idx": i, "stratum": g["stratum"][str(i)] if str(i) in g["stratum"] else g["stratum"][i]} for k, i in enumerate(g["items"])},
          open(f"{O}/gate_map_private.json", "w"), indent=1)
print(f"{len(items)} items in {J} packets of up to {per}; map in {O}/gate_map_private.json")
