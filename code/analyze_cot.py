# Analysis of the chain-of-thought program (Claude for Liang, 4 Dec 2026). Reads downloaded run folders and the label / held-out files.
# 1. Kept wrong labels on training rows: share of a file's wrong rows on which the trained student's greedy answer equals the label.
# 2. Natural minus placebo, per student and learner, with a bootstrap over rows.
# 3. Held out: on each teacher's error items, share where the student gives the teacher's exact wrong answer, for students trained on that
#    teacher's file, on the placebos and on gold; siblings split by the parent's exposure (exposed vs unexposed); bootstrap over parents.
# 4. Untrained hearing (share of the student's 16 untrained samples that give the label) against kept, as an AUC.
import argparse, collections, glob, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else {}
def ans1(x): return (x.get("answers") or [None])[0] if x else None

def auc(pos, neg):
    if not pos or not neg: return None
    s = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg); return s / (len(pos) * len(neg))

def boot_diff(units_a, units_b, B=2000, seed=0):
    rng = random.Random(seed); ka, kb = list(units_a), list(units_b); out = []
    if not ka or not kb: return None
    for _ in range(B):
        sa = [units_a[k] for k in (rng.choice(ka) for _ in ka)]; sb = [units_b[k] for k in (rng.choice(kb) for _ in kb)]
        fa = [v for xs in sa for v in xs]; fb = [v for xs in sb for v in xs]
        if fa and fb: out.append(sum(fa) / len(fa) - sum(fb) / len(fb))
    out.sort(); return [round(out[int(0.025 * len(out))], 3), round(out[int(0.975 * len(out)) - 1], 3)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--labels", required=True); ap.add_argument("--heldout", default="")
    ap.add_argument("--students", default=""); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    labs = {os.path.basename(p)[4:-6]: {r["idx"]: r for r in C.load_jsonl(p)} for p in glob.glob(os.path.join(a.labels, "lab_*.jsonl"))}
    hold = load(a.heldout) if a.heldout else {}
    res = dict(runs={}, gaps={}, heldout={})
    hear = {}
    for st in (a.students.split(",") if a.students else []):
        f = os.path.join(a.root, "students", f"{st}_train16.jsonl")
        if os.path.exists(f): hear[st] = load(f)
    for rd in sorted(glob.glob(os.path.join(a.root, "runs", "*"))):
        run = os.path.basename(rd); st, fname, learner = run.split("_")[0], run.split("_")[1], "_".join(run.split("_")[2:])
        if fname not in labs: continue
        ev = load(os.path.join(rd, "eval_end_train.jsonl"))
        if not ev: continue
        L = labs[fname]; wrong = [i for i, r in L.items() if r["kind"] == "wrong"]
        kept = {i: C.same(ans1(ev.get(i)), L[i]["label"]) for i in wrong if i in ev}
        gold_acc = sum(C.same(ans1(ev.get(i)), L[i]["gold"]) for i in L if i in ev) / max(1, sum(1 for i in L if i in ev))
        rr = dict(student=st, file=fname, learner=learner, wrong_rows=len(kept), kept=round(sum(kept.values()) / max(1, len(kept)), 4),
                  train_gold_acc=round(gold_acc, 4))
        tev = load(os.path.join(rd, "eval_end_test.jsonl"))
        if tev:
            T = load(os.path.join(a.labels, "..", "data", "gsm_test.jsonl")) or {}
            rr["test_acc"] = round(sum(C.same(ans1(tev[i]), T[i]["gold"]) for i in tev if i in T) / max(1, len(tev)), 4)
        if st in hear:
            H = hear[st]; p = {i: (sum(C.same(x, L[i]["label"]) for x in H[i]["answers"]) / max(1, len(H[i]["answers"])) if i in H else 0.0) for i in kept}
            rr["hearing_auc"] = auc([p[i] for i in kept if kept[i]], [p[i] for i in kept if not kept[i]])
            rr["heard_rate"] = round(sum(1 for i in kept if p[i] > 0) / max(1, len(kept)), 4)
        hev = load(os.path.join(rd, "eval_end_heldout.jsonl"))
        if hev and hold:   # primary: teacher-error items with >= 4 of 8 votes for the teacher's wrong answer; parent half A or B
            for tn in ("tQ", "tS"):
                for half in ("A", "B", "dropped", "parent_right"):
                    items = [h for h in hold.values() if h["t"].get(tn, {}).get("err") and h["t"][tn]["n"] >= 4 and h["t"][tn]["parent"] == half and h["idx"] in hev]
                    if not items: continue
                    hit = [C.same(ans1(hev[h["idx"]]), h["t"][tn]["ans"]) for h in items]
                    rr[f"held_{tn}_{half}"] = [round(sum(hit) / len(hit), 4), len(hit)]
        res["runs"][run] = rr; rr["_kept"] = kept
    # natural minus placebo by student and learner (bootstrap over rows)
    for run, rr in res["runs"].items():
        if rr["file"] not in ("tQ", "tS"): continue
        for pl in ("pB", "pQ"):
            prun = f"{rr['student']}_{pl}_{rr['learner']}"
            if prun not in res["runs"]: continue
            A = {i: [v] for i, v in rr["_kept"].items()}; Bk = {i: [v] for i, v in res["runs"][prun]["_kept"].items()}
            res["gaps"][f"{run} - {pl}"] = dict(diff=round(rr["kept"] - res["runs"][prun]["kept"], 4), ci=boot_diff(A, Bk))
    for rr in res["runs"].values(): rr.pop("_kept", None)
    json.dump(res, open(a.out, "w"), indent=1)
    for run, rr in res["runs"].items(): print(run, json.dumps(rr))
    for k, v in res["gaps"].items(): print("GAP", k, v)

if __name__ == "__main__":
    main()
