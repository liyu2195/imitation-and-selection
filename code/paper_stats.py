# Paper statistics for "Same Labels, Opposite Lessons" (Claude for Liang Yue, 5 Dec 2026).
# One pooled analysis for every learner the paper reports, on either benchmark. For a learner, every student-teacher pair whose two
# crossover runs (files a and b) are finished is pooled. On held-out siblings of a teacher's wrong parents (the teacher gives one wrong
# answer in >= min_votes of 8 samples), the arms are: exposed (the run whose file carries the parent's wrong label), unexposed (the other
# half's run, whose file carries the true answer for that parent), untrained (majority of the untrained student's 16 samples; GSM8K only)
# and gold (the student trained on the all-true file with the same learner, when present). Siblings are grouped by the parent: shared
# (the untrained student says the teacher's wrong label on the parent in >= 1 of 16 samples) or alien (never). Reported per group:
#   difference = exposed - unexposed; inheritance = exposed - untrained; correction = unexposed - untrained (difference = inh. - corr.).
# Intervals: percentile bootstrap over parent problems (a parent's siblings in every pair form one cluster), B resamples, fixed seed.
# Same definitions as code/analyze_pool.py (held_by_parent_hearing) except that every arm is scored on the same siblings (present in
# all arms of the pair), so the three contrasts add up exactly.
# Training rows (per run with a gold-trained twin): share of the file's wrong labels the trained student gives (greedy) on its own
# training problem, split by untrained hearing, minus the gold-trained student's share on the same rows.
# Usage: python code/paper_stats.py --bench gsm|math2 --specs specs.json --out paper/res/<name>.json [--B 1000]
#   specs.json: {"label": {"Q": "<learner suffix for tQ files>", "S": "<for tS files>", "eval": "eval_end_heldout.jsonl",
#                          "students": [...optional], "teachers": ["tQ", "tS"] optional}, ...}
import argparse, collections, glob, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

BENCH = {
    "gsm": dict(root="res/runs", labels="labels", students="out/students", sib16="res/runs/sib16_{st}/heldout16.jsonl", greedy="res/greedy0/{st}_gsm_heldout_greedy.jsonl"),
    # strong teachers on GSM8K siblings (6 Dec 2026; code/mk_strong.py): own label folder, students' tries under out/strong_students
    "gsmS": dict(root="res/runs", labels="labels_strong", students="out/strong_students", sib16="", greedy="res/greedy0/{st}_gsmS_heldout_greedy.jsonl"),
    "math2": dict(root="res/m2runs", labels="math2/labels", students="math2/students", sib16="", greedy="res/greedy0/{st}_math_heldout_greedy.jsonl"),
    # code benchmark (5 Dec 2026): answers are behaviour-signature hashes; use --heldout heldout_t.jsonl --untrained greedy
    "code": dict(root="res/cruns", labels="code_bench/labels", students="code_bench/labels/students", sib16="", greedy="code_bench/labels/students/{st}_heldout_greedy.jsonl"),
}

def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if p and os.path.exists(p) else {}
def a1(x): return (x.get("answers") or [None])[0] if x else None
def mean(v): return sum(v) / len(v) if v else None
def r4(x): return None if x is None else round(x, 4)
def maj(xs):
    xs = [C.norm_num(x) for x in xs if x is not None]
    if not xs: return None
    c = collections.Counter(xs); top = max(c.values()); return next(x for x in xs if c[x] == top)
def pci(vals):
    v = sorted(x for x in vals if x is not None)
    return [round(v[int(0.025 * len(v))], 4), round(v[int(0.975 * len(v)) - 1], 4)] if len(v) >= 20 else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=list(BENCH)); ap.add_argument("--specs", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--B", type=int, default=1000); ap.add_argument("--min_votes", type=int, default=4)
    ap.add_argument("--heldout", default="heldout.jsonl", help="held-out analysis file in the labels folder")
    ap.add_argument("--sib16", default=None, help="override the untrained students' sibling samples path pattern ({st}); '' for none")
    ap.add_argument("--items", default="all", choices=["all", "not_parent_true", "same_bug", "other_bug", "parent_true"],
                    help="which teacher-error siblings to score, by what the teacher's wrong sibling answer is: not_parent_true drops the items where it equals the PARENT'S TRUE answer (the teacher ignored the edit; the unexposed student is trained on exactly that answer); same_bug: it equals the parent's wrong label; other_bug: neither (5 Dec 2026)")
    ap.add_argument("--untrained", default="maj", choices=["maj", "greedy"], help="greedy: the untrained student decoded at T 0 on the siblings, as the trained ones are (5 Dec 2026)")
    a = ap.parse_args(); P = dict(BENCH[a.bench])
    if a.sib16 is not None: P["sib16"] = a.sib16
    if a.untrained == "greedy": P["sib16"] = P["greedy"]
    specs = json.load(open(a.specs))
    tlab = json.load(open(os.path.join(P["labels"], "labels_meta.json")))["teacher_label"]
    hold = C.load_jsonl(os.path.join(P["labels"], a.heldout))
    labs = {}
    def lab(f):
        if f not in labs: labs[f] = load(os.path.join(P["labels"], f"lab_{f}.jsonl"))
        return labs[f]
    h16, s16, runs = {}, {}, {}
    def hear16(st):
        if st not in h16: h16[st] = load(os.path.join(P["students"], f"{st}_train16.jsonl"))
        return h16[st]
    def sib16(st):
        if st not in s16: s16[st] = load(P["sib16"].format(st=st)) if P["sib16"] else {}
        return s16[st]
    def run(st, f, L, ev):
        k = (st, f, L, ev)
        if k not in runs:
            rd = os.path.join(P["root"], f"{st}_{f}_{L}")
            runs[k] = load(os.path.join(rd, ev)) if os.path.exists(os.path.join(rd, "RUN.done")) or ev.startswith("ck_evals/") else {}
        return runs[k]
    students_all = sorted({os.path.basename(d).split("_")[0] for d in glob.glob(os.path.join(P["root"], "*_*_*"))} & {"q15", "q3", "phi", "q7", "q14"})
    rng = random.Random(20261205)
    out = {"bench": a.bench, "min_votes": a.min_votes, "items": a.items, "B": a.B, "heldout": a.heldout, "untrained": a.untrained, "learners": {}}
    for label, sp in specs.items():
        ev = sp.get("eval", "eval_end_heldout.jsonl"); ev_gold = sp.get("eval_gold", "eval_end_heldout.jsonl")
        per = collections.defaultdict(lambda: collections.defaultdict(list)); pairs = []; per_pair = {}
        for st in sp.get("students", students_all):
            for tn in sp.get("teachers", ["tQ", "tS"]):
                L = sp.get(tn[1]);
                if not L: continue
                A, Bf = run(st, tn + "a", L, ev), run(st, tn + "b", L, ev)
                if not (A and Bf): continue
                # optional: several seeds of one pair (spec "seeds": {"<student>:<teacher>": [learner names]}); every outcome of an item is
                # then its mean over the seeds, so the pair enters the pooled estimate once (6 Dec 2026)
                SA, SB = [A], [Bf]
                if f"{st}:{tn}" in sp.get("seeds", {}):
                    SA = [run(st, tn + "a", Ls, ev) for Ls in sp["seeds"][f"{st}:{tn}"]]; SB = [run(st, tn + "b", Ls, ev) for Ls in sp["seeds"][f"{st}:{tn}"]]
                    assert all(SA) and all(SB), ("missing seed run", st, tn)
                G = run(st, "gold", sp.get("gold_" + tn[1], L), ev_gold) if sp.get("with_gold", True) else {}
                U = sib16(st); H = hear16(st)
                if not H or (P["sib16"] and not U): continue   # a pair needs the student's 16 untrained tries (and, on GSM8K, its sibling tries)
                pairs.append(f"{st}:{tn}"); pp = collections.defaultdict(list)
                # optional: keep a parent only if the distillation target of its restored (unexposed) row has one of these sources
                # (teacher's own reply versus the third-party fallback), read from dsft_<file>.jsonl (5 Dec 2026)
                usrc = sp.get("unexposed_src"); DS = {}
                if usrc:
                    for hf in "ab":
                        key = ("dsft", tn + hf)
                        if key not in runs:
                            side = os.path.join(P["labels"], f"dsft_src_{tn}{hf}.json")   # code benchmark: sources kept beside the target files
                            runs[key] = ({(int(k) if k.isdigit() else k): v for k, v in json.load(open(side)).items()} if os.path.exists(side) else
                                         {r["idx"]: r.get("src") for r in C.load_jsonl(os.path.join(P["labels"], f"dsft_{tn}{hf}.jsonl"))})
                        DS[hf] = runs[key]
                for h in hold:
                    t = h["t"].get(tn, {})
                    if not t.get("err") or t["n"] < a.min_votes or t["parent"] not in ("A", "B"): continue
                    if usrc and DS["b" if t["parent"] == "A" else "a"].get(h["parent"]) not in usrc: continue
                    if a.items != "all":
                        ptrue = (lab(tn + "a").get(h["parent"]) or {}).get("gold"); pwrong = tlab[tn].get(str(h["parent"]))
                        kind = "parent_true" if C.same(t["ans"], ptrue) else ("same_bug" if C.same(t["ans"], pwrong) else "other_bug")
                        if (a.items == "not_parent_true" and kind == "parent_true") or (a.items in ("same_bug", "other_bug", "parent_true") and kind != a.items): continue
                    owns, oths = (SA, SB) if t["parent"] == "A" else (SB, SA)
                    i = h["idx"]
                    if any(i not in o for o in owns) or any(i not in o for o in oths): continue
                    Hs = H.get(h["parent"]); lb = tlab[tn].get(str(h["parent"]))
                    if Hs is None or lb is None: continue
                    grp = "shared" if any(C.same(y, lb) for y in Hs["answers"]) else "alien"
                    rec = {"exposed": mean([float(C.same(a1(o[i]), t["ans"])) for o in owns]), "unexposed": mean([float(C.same(a1(o[i]), t["ans"])) for o in oths])}
                    if h.get("gold") is not None:   # the same siblings scored for correctness (5 Dec 2026)
                        rec["exposed_acc"] = mean([float(C.same(a1(o[i]), h["gold"])) for o in owns]); rec["unexposed_acc"] = mean([float(C.same(a1(o[i]), h["gold"])) for o in oths])
                    if U:
                        if i not in U: continue
                        rec["untrained"] = float(C.same(a1(U[i]) if a.untrained == "greedy" else maj(U[i]["answers"]), t["ans"]))
                    if G and i in G:   # gold contrasts use only siblings scored in the gold-trained run too (5 Dec 2026)
                        rec["gold"] = float(C.same(a1(G[i]), t["ans"])); rec["exposed_g"] = rec["exposed"]; rec["unexposed_g"] = rec["unexposed"]
                    for g in (grp, "all"):
                        for arm, v in rec.items(): per[h["parent"]][g + ":" + arm].append(v)
                    pp[grp].append(rec["exposed"] - rec["unexposed"])
                per_pair[f"{st}:{tn}"] = {g: [r4(mean(v)), len(v)] for g, v in pp.items()}
        if not pairs: continue
        pts = sorted(per); res = {"pairs": pairs, "n_pairs": len(pairs), "parents": len(pts), "per_pair": per_pair}
        cons = (("difference", "exposed", "unexposed"), ("inheritance", "exposed", "untrained"), ("correction", "unexposed", "untrained"),
                ("accuracy_difference", "exposed_acc", "unexposed_acc"),
                ("exposed_gold", "exposed_g", "gold"), ("unexposed_gold", "unexposed_g", "gold"))
        def rates(ps, g):
            return {arm: mean([v for p in ps for v in per[p].get(g + ":" + arm, [])]) for arm in ("exposed", "unexposed", "untrained", "gold", "exposed_g", "unexposed_g", "exposed_acc", "unexposed_acc")}
        for g in ("shared", "alien", "all"):
            full = rates(pts, g); n = sum(len(per[p].get(g + ":exposed", [])) for p in pts)
            if not n: continue
            gp = [p for p in pts if per[p].get(g + ":exposed")]
            bt = collections.defaultdict(list)
            for _ in range(a.B):
                s = rates([rng.choice(gp) for _ in gp], g)
                for name, x, y in cons:
                    if s[x] is not None and s[y] is not None: bt[name].append(s[x] - s[y])
            r = {"n": n, "parents": len(gp), **{arm: r4(v) for arm, v in full.items() if v is not None and not arm.endswith("_g")}}
            for name, x, y in cons:
                if full[x] is not None and full[y] is not None: r[name] = {"d": r4(full[x] - full[y]), "ci": pci(bt[name])}
            res[g] = r
        # reachable minus alien difference, resampling all parents jointly; its own generator, so earlier intervals do not move (5 Dec 2026)
        if res.get("shared") and res.get("alien"):
            rg = random.Random(20261205); gb = []
            for _ in range(a.B):
                smp = [rg.choice(pts) for _ in pts]; s1, s2 = rates(smp, "shared"), rates(smp, "alien")
                if None not in (s1["exposed"], s1["unexposed"], s2["exposed"], s2["unexposed"]):
                    gb.append((s1["exposed"] - s1["unexposed"]) - (s2["exposed"] - s2["unexposed"]))
            res["gap"] = {"d": r4(res["shared"]["difference"]["d"] - res["alien"]["difference"]["d"]), "ci": pci(gb)}
        # training rows: wrong labels kept by the trained student, by untrained hearing, minus its gold-trained twin
        tr = collections.defaultdict(list)
        if sp.get("train_rows", True):
            ev_tr = ev.replace("heldout", "train")
            for pr in pairs:
                st, tn = pr.split(":")
                for f in (tn + "a", tn + "b"):
                    R = run(st, f, sp[tn[1]], ev_tr); G = run(st, "gold", sp.get("gold_" + tn[1], sp[tn[1]]), "eval_end_train.jsonl"); H = hear16(st)
                    if not R: continue
                    for i, row in lab(f).items():
                        if row.get("kind") != "wrong" or i not in R or i not in H: continue
                        heard = any(C.same(y, row["label"]) for y in H[i]["answers"])
                        k = float(C.same(a1(R[i]), row["label"])); g = float(C.same(a1(G.get(i)), row["label"])) if G else None
                        tr[("heard" if heard else "silent") + ":kept"].append(k)
                        if g is not None: tr[("heard" if heard else "silent") + ":lift"].append(k - g)
            res["train_rows"] = {k: [r4(mean(v)), len(v)] for k, v in sorted(tr.items())}
        out["learners"][label] = res
        sh, al = res.get("shared", {}), res.get("alien", {})
        def f(x): return "-" if not x else f"{100 * x['d']:+.1f} [{100 * x['ci'][0]:+.1f}, {100 * x['ci'][1]:+.1f}]" if x.get("ci") else f"{100 * x['d']:+.1f}"
        print(f"{label:28s} pairs {len(pairs):2d}  shared n {sh.get('n', 0):5d} diff {f(sh.get('difference'))}  inh {f(sh.get('inheritance'))}  corr {f(sh.get('correction'))}"
              f"  | alien n {al.get('n', 0):5d} diff {f(al.get('difference'))} inh {f(al.get('inheritance'))} corr {f(al.get('correction'))}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)

if __name__ == "__main__":
    main()
