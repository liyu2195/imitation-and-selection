# Held-out battery (Claude for Liang, 4 Dec 2026). Uses only the true answers, the siblings' programs and checks, and the TEACHERS' samples.
# A teacher-error item: the teacher's 8 samples give one wrong answer at least 5 times (that answer = the teacher's error on the item).
# Sibling items carry the parent's status for each teacher: A or B (the parent's wrong label is in that teacher's file Ta or Tb),
# dropped (wrong, in neither file), parent_right (the teacher was right on the parent).
# Output heldout.jsonl {idx, question, gold, parent, t: {teacher: {"ans": majority, "n": votes, "err": bool, "parent": status}}} with every
# teacher-error sibling for either teacher plus a seeded sample of teacher-right siblings; and heldout_meta.json with the counts.
import argparse, collections, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

def vote(answers):
    xs = [a for a in answers if a is not None]
    if not xs: return None, 0
    c = collections.Counter(xs); top = max(c.values()); a = next(x for x in xs if c[x] == top)
    return a, top

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sib", required=True, help="comma-separated sibling files"); ap.add_argument("--meta", required=True)
    ap.add_argument("--tsib", required=True, help="name=path,... teacher samples on the siblings"); ap.add_argument("--out", required=True)
    ap.add_argument("--right_sample", type=int, default=2000); ap.add_argument("--min_votes", type=int, default=3)
    a = ap.parse_args()
    meta = json.load(open(a.meta))
    sib = [s for f in a.sib.split(",") for s in C.load_jsonl(f) if s.get("checked")]
    T = {}
    for kv in a.tsib.split(","):
        n, p = kv.split("="); T[n] = {x["idx"]: x for x in C.load_jsonl(p)}
    status = {}   # crossover: the parent's half for each teacher (A or B: its wrong label is in Ta or Tb), dropped, or right
    for n in T:
        A, Bh = set(meta[f"{n}_A"]), set(meta[f"{n}_B"]); dr = set(meta[f"{n}_A_dropped"]) | set(meta[f"{n}_B_dropped"])
        status[n] = lambda pid, A=A, Bh=Bh, dr=dr: "A" if pid in A else ("B" if pid in Bh else ("dropped" if pid in dr else "parent_right"))
    rows, right = [], []
    cnt = collections.Counter()
    for s in sib:
        sid = "s:" + s["sid"]; rec = dict(idx=sid, question=s["question"], gold=s["gold"], parent=s["parent"], t={})
        anyerr = False; allright = True
        for n in T:
            x = T[n].get(sid)
            if x is None: allright = False; continue
            m, v = vote(x["answers"]); err = m is not None and v >= a.min_votes and not C.same(m, s["gold"])
            ok = m is not None and v >= a.min_votes and C.same(m, s["gold"])
            rec["t"][n] = dict(ans=m, n=v, err=err, parent=status[n](s["parent"]))
            anyerr |= err; allright &= ok
            if err: cnt[(n, rec["t"][n]["parent"])] += 1
        if anyerr: rows.append(rec)
        elif allright: right.append(rec)
    random.Random(20261204).shuffle(right); rows += right[:a.right_sample]
    with open(a.out, "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    m = dict(siblings_checked=len(sib), items=len(rows), teacher_right_sample=min(len(right), a.right_sample),
             teacher_error={f"{n}|{st}": c for (n, st), c in sorted(cnt.items())})
    json.dump(m, open(os.path.splitext(a.out)[0] + "_meta.json", "w"), indent=1); print(json.dumps(m))

if __name__ == "__main__":
    main()
