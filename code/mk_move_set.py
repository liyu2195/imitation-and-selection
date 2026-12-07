# Fixed problem set for the movement ruler (Claude for Liang, 4 Dec 2026). For one student and one teacher pair (tQ or tS): wrong rows of
# half A and half B, each split by whether the untrained student gives the teacher's label in >= 1 of its 16 tries (heard) or not
# (silent); rows that are right in both files of the pair; held-out siblings of teacher-error parents (>= 4 votes) by parent half and
# hearing. Seeded sample, a fixed number per group (all of a group when it is smaller). Output jsonl {idx, question, group}.
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

def load(p): return {x["idx"]: x for x in C.load_jsonl(p)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="labels"); ap.add_argument("--students_dir", default="out/students")
    ap.add_argument("--student", required=True); ap.add_argument("--teacher", default="tQ")
    ap.add_argument("--n_wrong", type=int, default=60); ap.add_argument("--n_right", type=int, default=100); ap.add_argument("--n_held", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261204); ap.add_argument("--out", required=True)
    a = ap.parse_args(); rng = random.Random(a.seed); T = a.teacher
    A = load(os.path.join(a.labels, f"lab_{T}a.jsonl")); B = load(os.path.join(a.labels, f"lab_{T}b.jsonl"))
    H16 = load(os.path.join(a.students_dir, f"{a.student}_train16.jsonl"))
    tlab = json.load(open(os.path.join(a.labels, "labels_meta.json")))["teacher_label"][T]
    def heard(i, lab): return i in H16 and any(C.same(y, lab) for y in H16[i]["answers"])
    groups = {}
    for half, F in (("A", A), ("B", B)):
        for i, r in F.items():
            if r["kind"] == "wrong": groups.setdefault(f"w{half}_{'h' if heard(i, r['label']) else 's'}", []).append((i, r["question"]))
    groups["right"] = [(i, r["question"]) for i, r in A.items() if r["kind"] == "gold" and B[i]["kind"] == "gold"]
    for h in load(os.path.join(a.labels, "heldout.jsonl")).values():
        t = h["t"].get(T, {})
        if not t.get("err") or t["n"] < 4 or t["parent"] not in ("A", "B"): continue
        pid = h["parent"] if h["parent"] in H16 else str(h["parent"]); lab = tlab.get(str(h["parent"]))
        g = f"h{t['parent']}_{'h' if lab is not None and heard(pid, lab) else 's'}"
        groups.setdefault(g, []).append((h["idx"], h["question"]))
    out = []
    for g in sorted(groups):
        xs = sorted(groups[g]); n = a.n_right if g == "right" else (a.n_held if g.startswith("h") else a.n_wrong)
        for i, q in (rng.sample(xs, n) if len(xs) > n else xs): out.append(dict(idx=i, question=q, group=g))
    with open(a.out, "w") as f:
        for r in out: f.write(json.dumps(r) + "\n")
    print({g: sum(1 for r in out if r["group"] == g) for g in sorted(groups)}, "of", {g: len(v) for g, v in sorted(groups.items())})

if __name__ == "__main__":
    main()
