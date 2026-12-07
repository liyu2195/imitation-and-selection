# Code benchmark label files, held-out siblings and student tries in the formats of the math pipeline (Claude for Liang Yue, 5 Dec 2026).
# Parsing and counting only: every signature was computed on a VM (code_scout.py sample); nothing here executes model or dataset code.
#  - A teacher's label on a problem is its majority behaviour signature over 8 samples; it is a wrong label when it differs from the
#    reference signature and does not crash. Problems whose majority crashes keep the true label in every file (not in the wrong set).
#  - Crossover: each teacher's wrong rows are split at random (seed) into halves A and B, both thinned to a common size k over the two
#    teachers by restoring the truth on a seeded random subset. File a: half A wrong; file b: half B wrong; gold: all true.
#  - Answers are written "sig:<sha1>" (cot_common.sig_hash), so cot_common.same compares them exactly.
# Usage: python -I build_code_labels.py --pool pool_em.jsonl --sibs sib_em.jsonl[,sib_p2.jsonl] --t8 <dir> --s16 <dir> --out <dir>
import argparse, collections, hashlib, json, os, random

def h(sig): return "sig:" + hashlib.sha1(json.dumps(sig).encode()).hexdigest()[:16]
def crash(sig): return any(str(s).startswith(("EXC:", "LOADEXC:", "TIMEOUT", "CRASH")) for s in sig)
def load(p): return [json.loads(l) for l in open(p)]
TEACHERS = {"tQ": "Qwen2.5-0.5B-Instruct", "tS": "SmolLM2-1.7B-Instruct"}
STUDENTS = {"q15": "Qwen2.5-1.5B-Instruct", "q3": "Qwen2.5-3B-Instruct", "phi": "Phi-4-mini-instruct", "q7": "Qwen2.5-7B-Instruct"}

def majority(rec):
    sigs = [json.dumps(s) for s in rec["sigs"]]; top, n = collections.Counter(sigs).most_common(1)[0]
    return json.loads(top), n, sigs.index(top)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pool", required=True); ap.add_argument("--sibs", required=True)
    ap.add_argument("--t8", required=True); ap.add_argument("--s16", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261205); ap.add_argument("--min_votes", type=int, default=4); ap.add_argument("--test_n", type=int, default=500)
    ap.add_argument("--g1", default="", help="folder of the students' greedy samples (g1_sib_*_<model>.jsonl, g1_pool_em_<model>.jsonl): writes students/<st>_heldout_greedy.jsonl and <st>_test_greedy.jsonl")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); os.makedirs(os.path.join(a.out, "students"), exist_ok=True)
    P = {r["idx"]: r for r in load(a.pool)}; ids = sorted(P); rng = random.Random(a.seed)
    test = set(random.Random(a.seed + 1).sample(ids, min(a.test_n, len(ids) // 5)))   # held-out problems: test pass@1, never trained on
    with open(os.path.join(a.out, "test.jsonl"), "w") as f:
        for i in sorted(test): r = P[i]; f.write(json.dumps(dict(idx=i, question=r["question"], fn=r["fn"], probes=r["probes"], gold=h(r["ref_sig"]))) + "\n")
    ids = [i for i in ids if i not in test]
    meta = dict(seed=a.seed, N=len(ids), test=len(test), teacher_label={}, natural_rates={}, majority_crash={})
    W, lab_of, dsft_src = {}, {}, {}
    for tn, m in TEACHERS.items():
        T = {r["idx"]: r for r in load(os.path.join(a.t8, f"t8_pool_em_{m}.jsonl"))}
        W[tn] = []; lab_of[tn] = {}; dsft_src[tn] = {}; nc = 0
        for i in ids:
            if i not in T: continue
            sig, n, j = majority(T[i])
            if crash(sig): nc += 1; continue
            lab_of[tn][i] = h(sig)
            if sig != P[i]["ref_sig"]: W[tn].append(i)
            # the teacher's own reply for its label (distillation target) and, if any, one of its replies with the true behaviour
            dsft_src[tn][i] = dict(label_text=T[i]["texts"][j],
                                   true_text=next((t for t, s in zip(T[i]["texts"], T[i]["sigs"]) if s == P[i]["ref_sig"]), None))
        meta["teacher_label"][tn] = {str(i): v for i, v in lab_of[tn].items()}
        meta["natural_rates"][tn] = round(len(W[tn]) / len(ids), 4); meta["majority_crash"][tn] = round(nc / len(ids), 4)
    halves = {}
    for tn in TEACHERS:
        w = sorted(W[tn]); rng.shuffle(w); halves[tn] = {"A": w[: len(w) // 2], "B": w[len(w) // 2:]}
    k = min(len(v) for hv in halves.values() for v in hv.values()); meta["k"] = k
    exposed = {}
    for tn in TEACHERS:
        for hf in "AB":
            keep = sorted(halves[tn][hf]); rng.shuffle(keep); exposed[tn + hf] = set(keep[:k])
            meta[f"{tn}_{hf}"] = len(halves[tn][hf]); meta[f"{tn}_{hf}_dropped"] = len(halves[tn][hf]) - k
    def row(i, label, kind): r = P[i]; return dict(idx=i, question=r["question"], fn=r["fn"], probes=r["probes"], label=label, gold=h(r["ref_sig"]), kind=kind)
    files = {"gold": {i: row(i, h(P[i]["ref_sig"]), "gold") for i in ids}}
    for tn in TEACHERS:
        for f, hf in (("a", "A"), ("b", "B")):
            files[tn + f] = {i: (row(i, lab_of[tn][i], "wrong") if i in exposed[tn + hf] else row(i, h(P[i]["ref_sig"]), "gold")) for i in ids}
    for name, rows in files.items():
        with open(os.path.join(a.out, f"lab_{name}.jsonl"), "w") as f:
            for i in ids: f.write(json.dumps(rows[i]) + "\n")
        meta[f"{name}_wrong"] = sum(1 for r in rows.values() if r["kind"] == "wrong")
    # distillation targets: the teacher's own reply for each row's label; a true row the teacher never solved falls back to the reference
    for name, rows in files.items():
        if name == "gold": continue
        tn = name[:2]
        with open(os.path.join(a.out, f"dsft_{name}.jsonl"), "w") as f:
            for i in ids:
                r = rows[i]; src = dsft_src[tn].get(i, {})
                if r["kind"] == "wrong": t = src["label_text"]
                else: t = src.get("true_text") or ("```python\n" + P[i]["solution"].strip() + "\n```")
                f.write(json.dumps(dict(idx=i, question=r["question"], target=t)) + "\n")
    # all-true file distilled in each teacher's style (5 Dec 2026): the teacher's own reply with the true behaviour, else the reference
    for tn in TEACHERS:
        with open(os.path.join(a.out, f"dsft_gold{tn}.jsonl"), "w") as f:
            for i in ids:
                r = files["gold"][i]; src = dsft_src[tn].get(i, {})
                t = src.get("true_text") or ("```python\n" + P[i]["solution"].strip() + "\n```")
                f.write(json.dumps(dict(idx=i, question=r["question"], target=t)) + "\n")
    # held-out siblings with each teacher's answer
    S = [s for p in a.sibs.split(",") for s in load(p)]
    TS = {}
    for tn, m in TEACHERS.items():
        TS[tn] = {}
        for p in a.sibs.split(","):
            q = os.path.join(a.t8, f"t8_{os.path.basename(p)[:-6]}_{m}.jsonl")
            if os.path.exists(q): TS[tn].update({r["idx"]: r for r in load(q)})
    half_of = {tn: {**{i: "A" for i in exposed[tn + "A"]}, **{i: "B" for i in exposed[tn + "B"]}} for tn in TEACHERS}
    cnt = collections.Counter()
    with open(os.path.join(a.out, "heldout_t.jsonl"), "w") as f, open(os.path.join(a.out, "heldout.jsonl"), "w") as g:
        for s in S:
            if s["parent"] not in P or s["parent"] in test: continue
            g.write(json.dumps(dict(idx=s["idx"], parent=s["parent"], question=s["question"], fn=s["fn"], probes=s["probes"], gold=h(s["ref_sig"]))) + "\n")
            t = {}
            for tn in TEACHERS:
                r = TS[tn].get(s["idx"])
                if r is None: continue
                sig, n, _ = majority(r); err = (sig != s["ref_sig"]) and not crash(sig)
                par = half_of[tn].get(s["parent"]) or ("parent_wrong_unused" if s["parent"] in W[tn] else "parent_right")
                t[tn] = dict(ans=h(sig), n=n, err=err, parent=par); cnt[(tn, par, err and n >= a.min_votes)] += 1
            if t: f.write(json.dumps(dict(idx=s["idx"], parent=s["parent"], question=s["question"], gold=h(s["ref_sig"]), t=t)) + "\n")
    meta["heldout"] = {f"{k[0]}|{k[1]}|{'err' if k[2] else 'other'}": v for k, v in sorted(cnt.items())}
    for st, m in STUDENTS.items():
        p = os.path.join(a.s16, f"s16_pool_em_{m}.jsonl")
        if not os.path.exists(p): continue
        with open(os.path.join(a.out, "students", f"{st}_train16.jsonl"), "w") as f:
            for r in load(p): f.write(json.dumps(dict(idx=r["idx"], answers=[h(s) for s in r["sigs"]])) + "\n")
    if a.g1:   # untrained students decoded greedily: the baseline for inheritance and correction, and test pass@1 (5 Dec 2026)
        import glob
        for st, m in STUDENTS.items():
            sib = {}
            for q in sorted(glob.glob(os.path.join(a.g1, f"g1_sib_*_{m}.jsonl"))): sib.update({r["idx"]: r for r in load(q)})
            pool = os.path.join(a.g1, f"g1_pool_em_{m}.jsonl")
            if sib:
                with open(os.path.join(a.out, "students", f"{st}_heldout_greedy.jsonl"), "w") as f:
                    for i, r in sorted(sib.items()): f.write(json.dumps(dict(idx=i, answers=[h(x) for x in r["sigs"][:1]])) + "\n")
            if os.path.exists(pool):
                with open(os.path.join(a.out, "students", f"{st}_test_greedy.jsonl"), "w") as f:
                    for r in load(pool):
                        if r["idx"] in test: f.write(json.dumps(dict(idx=r["idx"], answers=[h(x) for x in r["sigs"][:1]])) + "\n")
            meta.setdefault("greedy", {})[st] = dict(siblings=len(sib), test=sum(1 for _ in open(os.path.join(a.out, "students", f"{st}_test_greedy.jsonl"))) if os.path.exists(pool) else 0)
    json.dump(meta, open(os.path.join(a.out, "labels_meta.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k != "teacher_label"}, indent=1))

if __name__ == "__main__":
    main()
