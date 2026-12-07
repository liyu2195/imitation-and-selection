# MATH v2 facts for the paper (Claude for Liang Yue, 5 Dec 2026): teachers' error on MATH train and test and on the checked siblings by
# level (the memorization check), the label files, the sibling battery, on-row crossover (the parent's own training problem) for RS1 and
# distillation, and MATH test accuracy of every finished run against the untrained students.
# Usage: python code/paper_math.py --out paper/res/m2_facts.json
import argparse, collections, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C
def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else {}
def a1(x): return (x.get("answers") or [None])[0] if x else None
def r4(x): return None if x is None else round(x, 4)
def vote(a):
    xs = [x for x in a if x is not None]
    if not xs: return None
    c = collections.Counter(xs); t = max(c.values()); return next(x for x in xs if c[x] == t)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); out = {}
    tr = load("math/math_train.jsonl"); te = load("math/math_test.jsonl"); sib = load("math2/labels/sib_checked.jsonl")
    T = {"tQ": ("Qwen2.5-1.5B-Instruct", "math2/tdir/tQ_train.jsonl", "math/teachers/tQ_test.jsonl", "math2/teachers/tQ_sib.jsonl"),
         "tS": ("Granite-3.1-8B-Instruct", "math2/teachers/tG_train.jsonl", "math2/teachers/tG_test.jsonl", "math2/teachers/tS_sib.jsonl"),
         "tL": ("OpenMath2-Llama3.1-8B", "math2/teachers/tL_train.jsonl", "math2/teachers/tL_test.jsonl", None)}
    out["teachers"] = {}
    for k, (name, ftr, fte, fsb) in T.items():
        rec = {"name": name}
        for nm, f, gold in (("train", ftr, {i: x["gold"] for i, x in tr.items()}), ("test", fte, {i: x["gold"] for i, x in te.items()})):
            D = load(f)
            if D: v = [not C.same(vote(D[i]["answers"]), gold[i]) for i in D if i in gold]; rec[nm + "_err"] = r4(sum(v) / len(v)); rec[nm + "_n"] = len(v)
        if fsb:
            S = load(fsb); byL = collections.defaultdict(lambda: [0, 0, 0, 0]); Dtr = load(ftr)
            for i, x in Dtr.items():
                if i in tr: L = tr[i]["level"]; byL[L][0] += 1; byL[L][1] += int(not C.same(vote(x["answers"]), tr[i]["gold"]))
            for i, s in sib.items():
                if i in S and s["parent"] in tr: L = tr[s["parent"]]["level"]; byL[L][2] += 1; byL[L][3] += int(not C.same(vote(S[i]["answers"]), s["gold"]))
            rec["by_level"] = {L: dict(train_err=r4(v[1] / v[0]) if v[0] else None, sib_err=r4(v[3] / v[2]) if v[2] else None, sib_n=v[2]) for L, v in sorted(byL.items()) if L.startswith("Level ") and L != "Level ?"}
            # where the siblings' error comes from, by level (6 Dec 2026): siblings of problems this teacher got wrong against the rest, and
            # the share of siblings written in the second pass ("boost": versions of problems some teacher candidate got wrong)
            pw = {i: not C.same(vote(x["answers"]), tr[i]["gold"]) for i, x in Dtr.items() if i in tr}; mix = collections.defaultdict(lambda: [0, 0, 0, 0, 0])
            for i, s in sib.items():
                if i in S and s["parent"] in tr and s["parent"] in pw:
                    m = mix[tr[s["parent"]]["level"]]; e = int(not C.same(vote(S[i]["answers"]), s["gold"]))
                    if pw[s["parent"]]: m[0] += 1; m[1] += e
                    else: m[2] += 1; m[3] += e
                    m[4] += int(s.get("src") == "boost")
            for L, m in mix.items():
                if L in rec["by_level"] and m[0] and m[2]:
                    rec["by_level"][L].update(sib_wrong_parent_share=r4(m[0] / (m[0] + m[2])), sib_err_parent_wrong=r4(m[1] / m[0]), sib_err_parent_right=r4(m[3] / m[2]), sib_second_pass_share=r4(m[4] / (m[0] + m[2])))
            v = [not C.same(vote(S[i]["answers"]), s["gold"]) for i, s in sib.items() if i in S]; rec["sib_err"] = r4(sum(v) / len(v))
        out["teachers"][k] = rec
    meta = json.load(open("math2/labels/labels_meta.json")); hm = json.load(open("math2/labels/heldout_t_meta.json"))
    out["files"] = dict(N=meta["N"], k=meta["k"], share=r4(meta["common_rate"]))
    out["siblings"] = dict(checked=len(sib), parents=len({s["parent"] for s in sib.values()}), teacher_error=hm["teacher_error"])
    # teacher-error items as the analysis uses them: the teacher's majority of 8 is wrong with >= 4 votes, parent in half A or B (5 Dec 2026)
    c4 = collections.Counter(tn for h in C.load_jsonl("math2/labels/heldout_t.jsonl") for tn, v in h["t"].items()
                             if v.get("err") and v.get("n", 0) >= 4 and v.get("parent") in ("A", "B"))
    out["siblings"]["teacher_error_min4"] = dict(c4)
    # on-row crossover: exposed vs unexposed run on the parent's own training problem, by reachability
    tl = meta["teacher_label"]; onrow = {}
    for L in ("rs1", "dsft", "rs3", "grpo2_lr1e-4b0", "grpo2_lr1e-4b0steps450"):
        acc = collections.defaultdict(lambda: [0.0, 0.0, 0])
        for st in ("q3", "q7", "phi", "q14"):
            H = load(f"math2/students/{st}_train16.jsonl")
            for tn in ("tQ", "tS"):
                LL = L if L != "dsft" else ("dsftQ" if tn == "tQ" else "dsftS")
                Ea = load(f"res/m2runs/{st}_{tn}a_{LL}/eval_end_train.jsonl"); Eb = load(f"res/m2runs/{st}_{tn}b_{LL}/eval_end_train.jsonl")
                if not (Ea and Eb and H): continue
                for half, own, oth in (("A", Ea, Eb), ("B", Eb, Ea)):
                    for p in meta[f"{tn}_{half}"]:
                        lab = tl[tn].get(str(p)); Hs = H.get(p)
                        if lab is None or Hs is None or p not in own or p not in oth: continue
                        g = "reachable" if any(C.same(y, lab) for y in Hs["answers"]) else "alien"
                        x = acc[g]; x[0] += C.same(a1(own[p]), lab); x[1] += C.same(a1(oth[p]), lab); x[2] += 1
        if acc: onrow[L] = {g: dict(exposed=r4(v[0] / v[2]), unexposed=r4(v[1] / v[2]), diff=r4((v[0] - v[1]) / v[2]), n=v[2]) for g, v in acc.items()}
    out["onrow"] = onrow
    gold = {i: x["gold"] for i, x in te.items()}; test = {"untrained": {}, "runs": {}}
    for st, f in (("q3", "math/students/q3_test_greedy.jsonl"), ("q7", "math/students/q7_test_greedy.jsonl"), ("phi", "math/students/phi_test_greedy.jsonl"), ("q14", "math2/students/q14_test_greedy.jsonl")):
        D = load(f); v = [C.same(a1(D[i]), gold[i]) for i in D if i in gold]; test["untrained"][st] = r4(sum(v) / len(v)) if v else None
    for rd in sorted(glob.glob("res/m2runs/*")):
        D = load(os.path.join(rd, "eval_end_test.jsonl"))
        if D: v = [C.same(a1(D[i]), gold[i]) for i in D if i in gold]; test["runs"][os.path.basename(rd)] = r4(sum(v) / len(v))
    out["test"] = test
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: out["teachers"][k].get("train_err") for k in out["teachers"]}), json.dumps(out["onrow"].get("rs1")))

if __name__ == "__main__":
    main()
