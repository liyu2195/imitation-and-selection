# E7 data: the third draw from the DeepScaleR file (Claude for Liang Yue, 13 Dec 2026).
# Rows numbered 0..N-1 in file order (agentica-org/DeepScaleR-Preview-Dataset, split train). Removed: draw 1 (W1,
# random.Random(20261212).sample(range(N), 6000)), draw 2 (E1's e1_sub.jsonl) and every row whose normalised problem text equals a
# DeepMath-103K question (W1c's rule), so the DeepMath control keeps every problem. Subset S3 = random.Random(20261301).sample(
# sorted(rest), 6000); controls K3 = random.Random(20261302).sample(sorted(S3), 2300). Checks that draw 1 and draw 2 equal the ids of
# w1_sub.jsonl and e1_sub.jsonl (inputs). Writes e7_sub.jsonl, e7_ctrl.jsonl, e7_rest_ids.json (rows in no draw), e7_data_info.json.
import hashlib, json, random, re
from datasets import load_dataset


def norm(s): return re.sub(r"(\\[,;!: ]|\\quad|\\qquad|\s+)", "", s.lower())
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()


ds = load_dataset("agentica-org/DeepScaleR-Preview-Dataset", split="train")
rows = [{"idx": i, "problem": r["problem"], "answer": str(r["answer"])} for i, r in enumerate(ds)]
N = len(rows)
w1 = sorted(random.Random(20261212).sample(range(N), 6000))
assert [json.loads(l)["idx"] for l in open("w1_sub.jsonl")] == w1, "draw 1 differs from w1_sub.jsonl"
e1 = [json.loads(l)["idx"] for l in open("e1_sub.jsonl")]
assert len(e1) == 6000 and not set(e1) & set(w1), "draw 2 file is not 6,000 rows disjoint from draw 1"
dm = load_dataset("zwhe99/DeepMath-103K", split="train")
col = "question" if "question" in dm.column_names else dm.column_names[0]
Q = {norm(q) for q in dm[col]}
used = set(w1) | set(e1); ovs = {r["idx"] for r in rows if norm(r["problem"]) in Q}
rest = sorted(i for i in range(N) if i not in used and i not in ovs)
sub = sorted(random.Random(20261301).sample(rest, 6000))
ctrl = sorted(random.Random(20261302).sample(sub, 2300))
for name, ids in (("e7_sub.jsonl", sub), ("e7_ctrl.jsonl", ctrl)):
    with open(name, "w") as f:
        for i in ids: f.write(json.dumps(rows[i]) + "\n")
json.dump(sorted(set(rest) - set(sub)), open("e7_rest_ids.json", "w"))
info = {"rows": N, "draw1": len(w1), "draw2": len(e1), "deepmath_overlap_rows_in_file": len(ovs), "rest": len(rest), "n_sub": len(sub),
        "n_ctrl": len(ctrl), "left_after_draw3": len(rest) - len(sub), "sha256_e7_sub": sha("e7_sub.jsonl"), "sha256_e7_ctrl": sha("e7_ctrl.jsonl")}
json.dump(info, open("e7_data_info.json", "w"), indent=1); print(json.dumps(info))
