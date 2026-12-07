# Audited distillation files (Claude for Liang, 4 Dec 2026). For an audited label file lab_<f>.<pol>10.<st>.jsonl, the distillation
# file dsft_<f>.<pol>10.<st>.jsonl keeps the teacher's own reasoning (dsft_<f>.jsonl) on every row except the rows the audit fixed,
# which take the row of the gold-label distillation file of the same teacher (dsft_gold<T>.jsonl: the teacher's own reasoning for the
# true answer when one of its samples reached it, otherwise the same fallback as the gold file). Rows the teacher got right are
# identical in dsft_<f> and dsft_gold<T> (checked below), so the audited file differs from the uncleaned one only on the fixed rows.
import argparse, collections, json, os

def load(p): return [json.loads(l) for l in open(p)]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--labels", default="labels")
    ap.add_argument("--files", default="tQa,tSa"); ap.add_argument("--policies", default="la10,df10,rd10"); ap.add_argument("--students", default="q15,q3,phi,q7")
    a = ap.parse_args(); made = []
    for f in a.files.split(","):
        T = f[:2]; base = {r["idx"]: r for r in load(os.path.join(a.labels, f"dsft_{f}.jsonl"))}
        gold = {r["idx"]: r for r in load(os.path.join(a.labels, f"dsft_gold{T}.jsonl"))}
        orig = {r["idx"]: r for r in load(os.path.join(a.labels, f"lab_{f}.jsonl"))}
        assert all(base[i]["target"] == gold[i]["target"] for i, r in orig.items() if r["kind"] == "gold"), "teacher-correct rows differ"
        for st in a.students.split(","):
            for pol in a.policies.split(","):
                lab = load(os.path.join(a.labels, f"lab_{f}.{pol}.{st}.jsonl"))
                out, kinds = [], collections.Counter()
                for r in lab:
                    i = r["idx"]; kinds[r["kind"]] += 1
                    out.append(gold[i] if r["kind"] == "fixed" else base[i])
                    if r["kind"] == "fixed": assert orig[i]["kind"] == "wrong" and r["label"] == orig[i]["gold"]
                assert len(out) == len(base) == len(lab)
                name = f"dsft_{f}.{pol}.{st}.jsonl"
                with open(os.path.join(a.labels, name), "w") as fh:
                    for r in out: fh.write(json.dumps(r) + "\n")
                made.append((name, kinds["fixed"], sum(1 for r in out if r is not base[r["idx"]])))
    for m in made: print(*m)

if __name__ == "__main__":
    main()
