# E4's E1 problems (Claude for Liang Yue, 12 Dec 2026): strict-wrong keys of E1 that pass the
# frozen filter (eqfilter.py "clean") and that the start model gave in 0 of its 16 samples. Same selection as e1_analyze.py.
# Usage: python e1_ids.py wild_counts.jsonl e4_e1_ids.json
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eqfilter import classify_pair

RL = ("dsr", "prorl1", "prorl2")
R = [json.loads(l) for l in open(sys.argv[1])]
have = [r for r in R if all(r.get(m) for m in ("base", "deepmath") + RL)]
strict = [r for r in have if r["v_label"] == 0 and r["v_n"] >= 6 and r["v_V"] >= 4]
clean = [r for r in strict if classify_pair(str(r["label"]), str(r["V"]))[0] == "clean"]
alien = sorted(r["idx"] for r in clean if r["base"]["L"] == 0)
json.dump(alien, open(sys.argv[2], "w"))
print(f"records {len(R)}; strict {len(strict)}; clean {len(clean)}; alien clean {len(alien)} -> {sys.argv[2]}")
