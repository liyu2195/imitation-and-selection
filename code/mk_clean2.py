# Audited label files beyond the 10% budget of mk_clean.py (Claude for Liang Yue, 6 Dec 2026; forecasts/audit_curve_forecast_2026-12-06.md).
# Same orderings and tie-break seed (analyze_clean.orders, seed 1000): random (rd), disagree_first (df), learner_aware (la), at any budget;
# tag <policy><budget in percent, two digits>. New policy "ad" (admitted rows): the budget is drawn at random (the same tie order) from the
# rows that the student's first round admitted on the unaudited file (res/runs/<student>_<file>_rs3/rs_r1.jsonl), with no ordering by the
# 16 untrained tries. Audited rows whose label is wrong get the true answer (kind "fixed").
#   python3 code/mk_clean2.py labels out/students q15,q3 tQa,tSa 0.05,0.20 la,df,rd      python3 code/mk_clean2.py labels out/students q15,q3 tQa,tSa 0.10 ad
import hashlib, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C
from analyze_clean import orders
def load(p): return {x["idx"]: x for x in C.load_jsonl(p)}
def main(lab_dir, stud_dir, students, files, budgets, pols):
    meta = {}; NAME = {"rd": "random", "df": "disagree_first", "la": "learner_aware"}
    for st in students.split(","):
        H = load(os.path.join(stud_dir, f"{st}_train16.jsonl"))
        for f in files.split(","):
            L = load(os.path.join(lab_dir, f"lab_{f}.jsonl")); O = orders(L, H, 1000)
            for b in [float(x) for x in budgets.split(",")]:
                n = int(round(b * len(L)))
                for pol in pols.split(","):
                    if pol == "ad":
                        adm = {x["idx"] for x in C.load_jsonl(f"res/runs/{st}_{f}_rs3/rs_r1.jsonl")}; o = [i for i in O["random"] if i in adm]
                    else: o = O[NAME[pol]]
                    A = set(o[:n]); name = f"{f}.{pol}{int(round(100 * b)):02d}.{st}"; p = os.path.join(lab_dir, f"lab_{name}.jsonl"); fixed = 0
                    with open(p, "w") as fh:
                        for i in sorted(L):
                            r = dict(L[i])
                            if i in A and r["kind"] == "wrong": r["label"] = r["gold"]; r["kind"] = "fixed"; fixed += 1
                            fh.write(json.dumps(r) + "\n")
                    meta[name] = dict(audited=len(A), fixed=fixed, wrong=sum(1 for r in L.values() if r["kind"] == "wrong"), sha256=hashlib.sha256(open(p, "rb").read()).hexdigest())
                    print(name, meta[name]["audited"], meta[name]["fixed"], meta[name]["wrong"])
    mp = os.path.join(lab_dir, "clean2_meta.json"); old = json.load(open(mp)) if os.path.exists(mp) else {}
    old.update(meta); json.dump(old, open(mp, "w"), indent=1)
if __name__ == "__main__":
    main(*sys.argv[1:7])
