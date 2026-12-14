# Merge W1/W2 student sample files, keeping the first record of each (problem, model)
# (Claude for Liang Yue, 12 Dec 2026). Usage: python wild_merge.py out.jsonl file1.jsonl file2.jsonl ...
import json, os, sys
out, files = sys.argv[1], sys.argv[2:]
seen = set(); n = dup = miss = 0
with open(out, "w") as f:
    for fn in files:
        if not os.path.exists(fn): miss += 1; print("missing", fn); continue
        for l in open(fn):
            r = json.loads(l); k = (r["idx"], r["model"])
            if k in seen: dup += 1; continue
            seen.add(k); f.write(l if l.endswith("\n") else l + "\n"); n += 1
print(f"merged {n} records from {len(files) - miss} files; {dup} duplicates dropped; {miss} files missing")
