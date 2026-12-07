# Strip reply texts from synced evaluation files to save local disk (Claude for Liang, 5 Dec 2026). The bucket keeps the originals.
# usage: python code/sync_strip.py <run folder> ...
import json, os, sys, glob
for d in sys.argv[1:]:
    for p in glob.glob(os.path.join(d, "eval_*.jsonl")) + glob.glob(os.path.join(d, "ck_evals", "eval_*.jsonl")):
        rows = [json.loads(l) for l in open(p) if l.strip()]
        if not any("texts" in r for r in rows): continue
        with open(p + ".tmp", "w") as f:
            for r in rows: r.pop("texts", None); f.write(json.dumps(r) + "\n")
        os.replace(p + ".tmp", p)
