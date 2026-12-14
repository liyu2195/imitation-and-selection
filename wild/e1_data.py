# E1 data (Claude for Liang Yue, 12 Dec 2026). A fresh draw from the DeepScaleR file,
# disjoint from W1: rows numbered 0..N-1 in file order (agentica-org/DeepScaleR-Preview-Dataset, split train); W1's subset
# (random.Random(20261212).sample(range(N), 6000)) is removed, and so is every row whose normalised problem text equals a DeepMath-103K
# question (W1c's rule: lower case, whitespace and LaTeX spacing removed), so the twin comparison keeps every problem.
# Subset S1 = random.Random(20261218).sample(sorted(rest), 6000); controls K1 = random.Random(20261219).sample(sorted(S1), 400).
# Checks that W1's subset equals the ids of w1_sub.jsonl (a copy of W1's dsr_sub.jsonl, input). Writes e1_sub.jsonl, e1_ctrl.jsonl,
# e1_data_info.json and an empty deepmath_overlap.json (the overlap is removed here).
import hashlib, json, random, re
from datasets import load_dataset


def norm(s): return re.sub(r"(\\[,;!: ]|\\quad|\\qquad|\s+)", "", s.lower())
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()


ds = load_dataset("agentica-org/DeepScaleR-Preview-Dataset", split="train")
rows = [{"idx": i, "problem": r["problem"], "answer": str(r["answer"])} for i, r in enumerate(ds)]
N = len(rows)
w1 = sorted(random.Random(20261212).sample(range(N), 6000))
dm = load_dataset("zwhe99/DeepMath-103K", split="train")
col = "question" if "question" in dm.column_names else dm.column_names[0]
Q = {norm(q) for q in dm[col]}
assert [json.loads(l)["idx"] for l in open("w1_sub.jsonl")] == w1, "W1 subset differs from w1_sub.jsonl"
w1s = set(w1); ov = [r["idx"] for r in rows if norm(r["problem"]) in Q]; ovs = set(ov)
rest = sorted(i for i in range(N) if i not in w1s and i not in ovs)
sub = sorted(random.Random(20261218).sample(rest, 6000))
ctrl = sorted(random.Random(20261219).sample(sub, 400))
for name, ids in (("e1_sub.jsonl", sub), ("e1_ctrl.jsonl", ctrl)):
    with open(name, "w") as f:
        for i in ids: f.write(json.dumps(rows[i]) + "\n")
info = {"rows": N, "w1_rows": len(w1), "deepmath_overlap_rows_in_file": len(ov), "rest": len(rest), "n_sub": len(sub), "n_ctrl": len(ctrl),
        "sha256_e1_sub": sha("e1_sub.jsonl"), "sha256_e1_ctrl": sha("e1_ctrl.jsonl"), "sha256_w1_sub": sha("w1_sub.jsonl"),
        "deepmath_rows": len(dm), "deepmath_column": col}
json.dump(info, open("e1_data_info.json", "w"), indent=1); json.dump([], open("deepmath_overlap.json", "w"))
print(json.dumps(info))
