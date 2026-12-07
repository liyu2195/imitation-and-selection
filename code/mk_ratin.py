# Rationalizer inputs (Claude for Liang, 4 Dec 2026): the unique (row, label) pairs across all label files, in K shards.
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, help="comma-separated label files"); ap.add_argument("--outdir", required=True)
    ap.add_argument("--k", type=int, default=4)
    a = ap.parse_args(); seen = {}
    for f in a.labels.split(","):
        for r in C.load_jsonl(f):
            key = (r["idx"], C.norm_num(r["label"]))
            if key not in seen: seen[key] = dict(idx=r["idx"], question=r["question"], label=C.norm_num(r["label"]))
    items = list(seen.values())
    for s in range(a.k):
        with open(os.path.join(a.outdir, f"rat_in_{s}.jsonl"), "w") as out:
            for j, it in enumerate(items):
                if j % a.k == s: out.write(json.dumps(it) + "\n")
    print(json.dumps(dict(pairs=len(items), shards=a.k)))

if __name__ == "__main__":
    main()
