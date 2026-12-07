# MATH v2 held-out evaluation file (Claude for Liang, 5 Dec 2026): every sibling candidate (first pass cand_*.jsonl and boosted pass
# candB_*.jsonl), so that each student's held-out evaluation covers all of them; the analysis later keeps only checked siblings and joins
# the teachers' answers (heldout_t.jsonl). Rows: idx "s:<sid>", question, gold (the program's integer), parent, src. Duplicate questions
# (after normalizing spaces and case) keep their first copy.
import glob, json, os, sys

def main(sib_dir="math2/siblings", out="math2/labels/heldout.jsonl", pool="math2/m2_wrongpool.jsonl", other_n="3000"):
    """pool: problems some candidate teacher gets wrong (all their candidates kept); other problems: a fixed random sample of other_n
    candidates (seed 0), for the right-parent comparison; the evaluation cost stays near 10k items"""
    import random
    wrong = {json.loads(l)["idx"] for l in open(pool)} if pool and os.path.exists(pool) else None
    seen, rows, n_in = set(), [], 0
    for pat, src in (("cand_[0-9]*.jsonl", "pass1"), ("candB_[0-9]*.jsonl", "boost")):
        for f in sorted(glob.glob(os.path.join(sib_dir, pat))):
            for l in open(f):
                c = json.loads(l); n_in += 1
                key = " ".join(c["question"].split()).lower()
                if key in seen: continue
                seen.add(key)
                rows.append(dict(idx="s:" + c["sid"], question=c["question"], gold=c["gold"], parent=c["parent"], src=src))
    if wrong is not None:
        keep = [r for r in rows if r["parent"] in wrong]; rest = [r for r in rows if r["parent"] not in wrong]
        random.Random(0).shuffle(rest); rows = keep + rest[:int(other_n)]
    with open(out, "w") as fh:
        for r in rows: fh.write(json.dumps(r) + "\n")
    by = {}
    for r in rows: by[r["src"]] = by.get(r["src"], 0) + 1
    print(json.dumps(dict(candidates_read=n_in, written=len(rows), by_source=by, parents=len({r["parent"] for r in rows}))))

if __name__ == "__main__":
    main(*sys.argv[1:5])
