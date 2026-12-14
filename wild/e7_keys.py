# E7: the keys to verify blind, from the checker's outputs alone (Claude for Liang Yue, 13 Dec 2026).
# Strict wrong: none of the 6 checker samples equals the key and at least 4 agree on one
# other answer V. Clean: the frozen filter (eqfilter.py) calls the pair (key, V) "clean". No student output is read.
# Usage: python wild_gen.py classify --data e7_sub.jsonl --verify v1.jsonl,v2.jsonl --samples none --need_samples 0 --out keys_all.jsonl
#        python e7_keys.py keys_all.jsonl e7_strict_clean.jsonl
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eqfilter import classify_pair

R = [json.loads(l) for l in open(sys.argv[1])]
strict = [r for r in R if r["v_label"] == 0 and r["v_n"] >= 6 and r["v_V"] >= 4]
clean = [r for r in strict if classify_pair(str(r["label"]), str(r["V"]))[0] == "clean"]
with open(sys.argv[2], "w") as f:
    for r in clean: f.write(json.dumps({"idx": r["idx"], "label": r["label"], "V": r["V"], "v_V": r["v_V"]}) + "\n")
print(f"checker records {len(R)}; six-sample records {sum(r['v_n'] >= 6 for r in R)}; strict {len(strict)}; clean {len(clean)} -> {sys.argv[2]}")
