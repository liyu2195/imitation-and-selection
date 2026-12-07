# Training-row statistics for the paper (Claude for Liang Yue, 5 Dec 2026), GSM8K.
# 1. Hearing predicted before training vs measured in training (one-round rejection sampling): for each RS1 run on a natural or
#    placebo file, predicted = mean over the file's wrong rows of 1 - (1 - p16)^8, where p16 is the share of the untrained student's
#    16 tries that give the row's label (8 = samples drawn by RS1); measured = share of wrong rows with >= 1 of the 8 samples at the
#    label (heard_r1.json written by cot_rs_filter.py).
# 2. Kept wrong labels by admission: for every RS1 run, the share of the file's wrong labels the trained student gives (greedy) on rows
#    admitted in round 1 (rs_r1.jsonl) and on rows not admitted.
# 3. Untrained hearing of each teacher's wrong labels per student (share of the teacher's wrong rows heard in 16 tries).
# Usage: python code/paper_train.py --out paper/res/gsm_train.json
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C
def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else {}
def a1(x): return (x.get("answers") or [None])[0] if x else None
def mean(v): return sum(v) / len(v) if v else None
def r4(x): return None if x is None else round(x, 4)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    out = {"hearing_pred": {}, "kept_by_admission": {}, "untrained_hearing": {}}
    H16 = {st: load(f"out/students/{st}_train16.jsonl") for st in ("q15", "q3", "q7", "phi")}
    tl = json.load(open("labels/labels_meta.json"))["teacher_label"]
    labs = {}
    for rd in sorted(glob.glob("res/runs/*_rs1")):
        run = os.path.basename(rd); st, f = run.split("_")[0], run.split("_")[1]
        if "." in f or f == "gold" or not os.path.exists(os.path.join(rd, "RUN.done")): continue
        if f not in labs: labs[f] = load(f"labels/lab_{f}.jsonl")
        W = [i for i, r in labs[f].items() if r["kind"] == "wrong"]
        if not W: continue   # removed-row files carry no wrong label
        hr = os.path.join(rd, "heard_r1.json")
        if st in H16 and os.path.exists(hr):
            h = json.load(open(hr)); H = H16[st]
            pred = mean([1 - (1 - mean([float(C.same(y, labs[f][i]["label"])) for y in H[i]["answers"]])) ** 8 for i in W if i in H])
            out["hearing_pred"][run] = dict(predicted=r4(pred), measured=r4(h["wrong_heard"] / h["wrong_rows"]), wrong_rows=h["wrong_rows"])
        ev = load(os.path.join(rd, "eval_end_train.jsonl")); adm = {x["idx"] for x in C.load_jsonl(os.path.join(rd, "rs_r1.jsonl"))} if os.path.exists(os.path.join(rd, "rs_r1.jsonl")) else None
        if ev and adm is not None:
            A = [i for i in W if i in adm and i in ev]; N = [i for i in W if i not in adm and i in ev]
            out["kept_by_admission"][run] = dict(admitted=len(A), not_admitted=len(N),
                                                 kept_admitted=r4(mean([float(C.same(a1(ev[i]), labs[f][i]["label"])) for i in A])),
                                                 kept_not_admitted=r4(mean([float(C.same(a1(ev[i]), labs[f][i]["label"])) for i in N])))
    for st, H in H16.items():
        for tn in ("tQ", "tS"):
            rows = [(p, lab) for p, lab in tl[tn].items() if int(p) in H or p in H]
            heard = [any(C.same(y, lab) for y in (H.get(int(p)) or H.get(p))["answers"]) for p, lab in rows]
            out["untrained_hearing"][f"{st}:{tn}"] = dict(rows=len(rows), heard=r4(mean(heard)))
    json.dump(out, open(a.out, "w"), indent=1)
    g = [abs(v["predicted"] - v["measured"]) for v in out["hearing_pred"].values()]
    print("hearing pred runs", len(g), "max gap %.3f mean gap %.3f" % (max(g), mean(g)))
    for k, v in out["kept_by_admission"].items():
        if k.startswith("q14"): print(k, v)
    print(json.dumps(out["untrained_hearing"]))

if __name__ == "__main__":
    main()
