# Cleaned label files for the matched-budget audit comparison (Claude for Liang, 4 Dec 2026). Fixed before any cleaning run:
# budget 10% of rows; orderings random / disagree_first / learner_aware exactly as in analyze_clean.py (tie-break seed 1000), using only the
# label file and the student's 16 untrained samples. Audited rows whose label is wrong get the true answer (kind "fixed").
# Output: labels/lab_<file>.<policy>10.<student>.jsonl, and clean_meta.json with audited counts and sha256.
import hashlib, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C
from analyze_clean import orders

def load(p): return {x["idx"]: x for x in C.load_jsonl(p)}

def main(lab_dir, stud_dir, students, files, budget=0.10):
    meta = {}
    for st in students.split(","):
        H = load(os.path.join(stud_dir, f"{st}_train16.jsonl"))
        for f in files.split(","):
            L = load(os.path.join(lab_dir, f"lab_{f}.jsonl")); n = int(round(budget * len(L)))
            for pol, o in orders(L, H, 1000).items():
                A = set(o[:n]); tag = {"random": "rd", "disagree_first": "df", "learner_aware": "la"}[pol] + "10"
                name = f"{f}.{tag}.{st}"; p = os.path.join(lab_dir, f"lab_{name}.jsonl"); fixed = 0
                with open(p, "w") as fh:
                    for i in sorted(L):
                        r = dict(L[i])
                        if i in A and r["kind"] == "wrong": r["label"] = r["gold"]; r["kind"] = "fixed"; fixed += 1
                        fh.write(json.dumps(r) + "\n")
                meta[name] = dict(audited=n, fixed=fixed, sha256=hashlib.sha256(open(p, "rb").read()).hexdigest())
                print(name, meta[name]["audited"], meta[name]["fixed"])
    mp = os.path.join(lab_dir, "clean_meta.json"); old = json.load(open(mp)) if os.path.exists(mp) else {}
    old.update(meta); json.dump(old, open(mp, "w"), indent=1)

if __name__ == "__main__":
    main(*sys.argv[1:5])
