# Code benchmark, strong coder teacher (tC = Qwen2.5-Coder-7B-Instruct): label files, distillation targets and held-out siblings, built
# beside the weak teachers' files without changing any of them (Claude for Liang Yue, 5 Dec 2026).
# Parsing and counting only: every signature was computed on a VM (code_scout.py sample); nothing here executes model or dataset code.
#  - Same pool, same 500 held-out test problems (seed + 1) and same training rows as build_code_labels.py.
#  - The teacher's label is its majority behaviour signature over 8 samples; wrong when it differs from the reference and does not crash.
#  - Crossover: its wrong rows are split at random (seed + 7) into halves A and B, all of them used (one teacher, so no thinning).
#    lab_tCa: half A wrong, half B true; lab_tCb: the opposite. dsft_tC<h>: the teacher's own reply for each row's label, with a true row
#    the teacher never solved falling back to the reference (dsft_src_tC<h>.json records which); dsft_goldtC: all true in its style.
#  - With --tsib (its 8 samples on the siblings): heldout_C.jsonl, every sibling of a training problem on which its majority is wrong,
#    does not crash and has >= 2 of 8 votes (the evaluation set of the tC runs), and heldout_tC.jsonl, every sibling with its answer.
# Usage: python -I build_code_labels_tC.py --pool pool_em.jsonl --tpool t8_pool_em_<m>.jsonl [--sibs a.jsonl,b.jsonl --tsib t8_sib_all3_<m>.jsonl] --out <dir>
import argparse, collections, hashlib, json, os, random

def h(sig): return "sig:" + hashlib.sha1(json.dumps(sig).encode()).hexdigest()[:16]
def crash(sig): return any(str(s).startswith(("EXC:", "LOADEXC:", "TIMEOUT", "CRASH")) for s in sig)
def load(p): return [json.loads(l) for l in open(p)]
def majority(rec):
    sigs = [json.dumps(s) for s in rec["sigs"]]; top, n = collections.Counter(sigs).most_common(1)[0]
    return json.loads(top), n, sigs.index(top)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pool", required=True); ap.add_argument("--tpool", required=True)
    ap.add_argument("--sibs", default=""); ap.add_argument("--tsib", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--s16sib", default="", help="folder with the untrained students' s16_sib_all3_<model>.jsonl: writes students/<st>_sib16.jsonl")
    ap.add_argument("--seed", type=int, default=20261205); ap.add_argument("--min_votes", type=int, default=4); ap.add_argument("--test_n", type=int, default=500)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); tn = "tC"
    P = {r["idx"]: r for r in load(a.pool)}; ids = sorted(P)
    test = set(random.Random(a.seed + 1).sample(ids, min(a.test_n, len(ids) // 5)))   # as build_code_labels.py
    ids = [i for i in ids if i not in test]
    T = {r["idx"]: r for r in load(a.tpool)}
    W, lab, sig_of, src, nc, right = [], {}, {}, {}, 0, 0
    for i in ids:
        if i not in T: continue
        sig, n, j = majority(T[i])
        if crash(sig): nc += 1; continue
        lab[i] = h(sig); sig_of[i] = sig
        if sig != P[i]["ref_sig"]: W.append(i)
        else: right += 1
        src[i] = dict(label_text=T[i]["texts"][j], true_text=next((t for t, s in zip(T[i]["texts"], T[i]["sigs"]) if s == P[i]["ref_sig"]), None))
    w = sorted(W); random.Random(a.seed + 7).shuffle(w); half = {"A": set(w[: len(w) // 2]), "B": set(w[len(w) // 2:])}
    meta = dict(teacher="Qwen2.5-Coder-7B-Instruct", seed=a.seed, N=len(ids), test=len(test), wrong=len(W), majority_right=right, majority_crash=nc,
                natural_rate=round(len(W) / len(ids), 4), A=len(half["A"]), B=len(half["B"]),
                votes_of_wrong=dict(sorted(collections.Counter(majority(T[i])[1] for i in W).items())))
    def row(i, label, kind): r = P[i]; return dict(idx=i, question=r["question"], fn=r["fn"], probes=r["probes"], label=label, gold=h(r["ref_sig"]), kind=kind)
    ref = lambda i: "```python\n" + P[i]["solution"].strip() + "\n```"
    for f, hf in (("a", "A"), ("b", "B")):
        srcmap = {}
        with open(os.path.join(a.out, f"lab_{tn}{f}.jsonl"), "w") as fl, open(os.path.join(a.out, f"dsft_{tn}{f}.jsonl"), "w") as fd, \
             open(os.path.join(a.out, f"labsig_{tn}{f}.jsonl"), "w") as fs:
            for i in ids:
                wrong = i in half[hf]
                r = row(i, lab[i], "wrong") if wrong else row(i, h(P[i]["ref_sig"]), "gold"); fl.write(json.dumps(r) + "\n")
                fs.write(json.dumps(dict(idx=i, label_sig=sig_of[i] if wrong else P[i]["ref_sig"])) + "\n")
                s = src.get(i, {})
                if wrong: t = s["label_text"]; srcmap[i] = "teacher"
                elif s.get("true_text"): t = s["true_text"]; srcmap[i] = "teacher"
                else: t = ref(i); srcmap[i] = "reference"
                fd.write(json.dumps(dict(idx=i, question=r["question"], target=t)) + "\n")
        json.dump(srcmap, open(os.path.join(a.out, f"dsft_src_{tn}{f}.json"), "w"))
        meta[f"dsft_{tn}{f}_teacher_text"] = sum(1 for v in srcmap.values() if v == "teacher")
    with open(os.path.join(a.out, f"dsft_gold{tn}.jsonl"), "w") as fd:
        for i in ids: fd.write(json.dumps(dict(idx=i, question=P[i]["question"], target=src.get(i, {}).get("true_text") or ref(i))) + "\n")
    json.dump({str(i): lab[i] for i in W}, open(os.path.join(a.out, f"wrong_label_{tn}.json"), "w"))
    if a.tsib and a.sibs:
        S = [s for p in a.sibs.split(",") for s in load(p)]; TS = {r["idx"]: r for r in load(a.tsib)}
        half_of = {**{i: "A" for i in half["A"]}, **{i: "B" for i in half["B"]}}; cnt = collections.Counter(); seen = set()
        with open(os.path.join(a.out, "heldout_tC.jsonl"), "w") as ft, open(os.path.join(a.out, "heldout_C.jsonl"), "w") as fc:
            for s in S:
                if s["parent"] not in P or s["parent"] in test or s["idx"] in seen: continue
                seen.add(s["idx"]); r = TS.get(s["idx"])
                if r is None: cnt["no_teacher_sample"] += 1; continue
                sig, n, _ = majority(r); err = (sig != s["ref_sig"]) and not crash(sig)
                par = half_of.get(s["parent"]) or ("parent_right" if s["parent"] in lab else "parent_crash")
                ft.write(json.dumps(dict(idx=s["idx"], parent=s["parent"], question=s["question"], gold=h(s["ref_sig"]),
                                         t={tn: dict(ans=h(sig), n=n, err=err, parent=par)})) + "\n")
                cnt[f"{par}|{'err' if err and n >= a.min_votes else ('err_low_votes' if err else 'other')}"] += 1
                if err and n >= 2:
                    fc.write(json.dumps(dict(idx=s["idx"], parent=s["parent"], question=s["question"], fn=s["fn"], probes=s["probes"], gold=h(s["ref_sig"]))) + "\n")
                    cnt["heldout_C"] += 1
        meta["heldout"] = dict(sorted(cnt.items()))
    if a.s16sib:   # the untrained students' 16 tries on every sibling, as hashed signatures (reachability at the level of the sibling)
        os.makedirs(os.path.join(a.out, "students"), exist_ok=True)
        for st, m in (("q15", "Qwen2.5-1.5B-Instruct"), ("q3", "Qwen2.5-3B-Instruct")):
            q = os.path.join(a.s16sib, f"s16_sib_all3_{m}.jsonl")
            if not os.path.exists(q): continue
            seen = set(); n = 0
            with open(os.path.join(a.out, "students", f"{st}_sib16.jsonl"), "w") as f:
                for r in load(q):
                    if r["idx"] in seen: continue
                    seen.add(r["idx"]); n += 1; f.write(json.dumps(dict(idx=r["idx"], answers=[h(x) for x in r["sigs"]])) + "\n")
            meta.setdefault("sib16", {})[st] = n
    json.dump(meta, open(os.path.join(a.out, "labels_meta_tC.json"), "w"), indent=1); print(json.dumps(meta, indent=1))

if __name__ == "__main__":
    main()
