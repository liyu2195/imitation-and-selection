# Candidate pool for the code benchmark (Claude for Liang Yue, 5 Dec 2026): KodCode-Light-RL-10K problems with one function, at least
# five distinct probe calls of the form `assert f(args) == expected` in their tests, and no third-party packages (subsets Package and
# Docs dropped). Parsing only; nothing from the dataset is executed here. The reference signatures, determinism and timing are checked
# on a VM (ref_sigs.py). Output: pool_candidates.jsonl {idx, subset, difficulty, question, declaration, fn, probes, solution}.
# Usage: python -I build_pool.py <parquet> <out.jsonl>
import ast, json, sys, warnings
import pandas as pd
warnings.filterwarnings("ignore")
src, dst = sys.argv[1], sys.argv[2]
df = pd.read_parquet(src); n = 0
with open(dst, "w") as f:
    for _, r in df.iterrows():
        info = list(r["test_info"]) if r["test_info"] is not None else []
        if len(info) != 1 or r["subset"] in ("Package", "Docs"): continue
        fn = info[0]["function_name"]; decl = info[0]["function_declaration"]
        try: tree = ast.parse(r["test"])
        except SyntaxError: continue
        imports = [ast.unparse(x) for x in tree.body if isinstance(x, (ast.Import, ast.ImportFrom)) and not (isinstance(x, ast.ImportFrom) and x.module == "solution")]
        if any(m for m in imports if not any(m.startswith(f"import {s}") or m.startswith(f"from {s}") for s in ("pytest", "math", "collections", "itertools", "heapq", "functools", "string", "re", "typing", "bisect"))): continue
        calls = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare) and len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.Eq):
                left = node.test.left
                if isinstance(left, ast.Call) and isinstance(left.func, ast.Name) and left.func.id == fn:
                    c = ast.unparse(left)
                    if c not in calls and len(c) < 2000: calls.append(c)
        if len(calls) < 5: continue
        q = r["question"].strip() + "\n\nWrite the function with this signature:\n" + decl
        rec = dict(idx=f"k:{r['question_id']}", subset=r["subset"], difficulty=r["gpt_difficulty"], question=q, declaration=decl, fn=fn,
                   probes=calls[:12], solution=r["solution"])
        f.write(json.dumps(rec) + "\n"); n += 1
print(n, "candidates")
