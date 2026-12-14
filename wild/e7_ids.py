# E7's 128-sample problems (Claude for Liang Yue, 13 Dec 2026): strict-wrong keys of draw 3
# that pass the frozen filter (eqfilter.py "clean") and that the start model gave in 0 of its 16 samples (string scoring, as E4).
# Usage: python e7_ids.py wild_counts.jsonl e4_e7_ids.json all_ids.json
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eqfilter import classify_pair

R = [json.loads(l) for l in open(sys.argv[1])]
strict = [r for r in R if r.get("base") and r["v_label"] == 0 and r["v_n"] >= 6 and r["v_V"] >= 4]
clean = [r for r in strict if classify_pair(str(r["label"]), str(r["V"]))[0] == "clean"]
alien = sorted(r["idx"] for r in clean if r["base"]["L"] == 0)
json.dump(alien, open(sys.argv[2], "w")); json.dump(sorted(r["idx"] for r in R), open(sys.argv[3], "w"))
print(f"records {len(R)}; strict {len(strict)}; clean {len(clean)}; never given in 16 and clean {len(alien)} -> {sys.argv[2]}")
