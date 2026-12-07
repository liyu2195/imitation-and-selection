# Code benchmark: what a wrong label transfers under each reward, by how much of the label the untrained student can already produce
# (Claude for Liang Yue, 5 Dec 2026; design and bars in forecasts/code_phaseB_forecast_2026-12-05.md and its addenda).
# Cells of a wrong label for a student (code_bench/build_code_cells.py, from its 16 untrained tries on the training problem):
#   1 whole-program reachable; 2 partly reachable (some bug test, never the whole signature); 3 alien on every bug test.
# For every learner (a run on file a and a run on file b of a teacher) and cell, on teacher-error siblings (>= --min_votes of 8 votes;
# --items not_parent_true drops siblings on which the teacher's wrong signature is the parent's true behaviour) and on the wrong rows'
# own training problems ("row"), exposed minus unexposed for two outcomes:
#   exact = the student's signature equals the teacher's wrong signature;
#   ptest = share of the bug tests (probes where the wrong signature differs from the reference) on which the student's output equals
#           the teacher's.
# Also: each pair of learners compared on the same items (second minus first), and test pass@1 against the untrained student.
# Rollout split (RL runs): a wrong row is SAMPLED in a run when, at any training step, a rollout of the exposed run on that row had
# exactly the wrong label's signature (grpo/samples.jsonl; a run named ...steps450 also reads the 150-step run it continues), NEVER
# otherwise. Cells with the suffix s or n (1s, 1n, 2s, ..., 23n) hold that split.
# Rates are over items; intervals resample parents (training problems), pooled over students and teachers. Reads stored evaluations only.
# Usage (from rlfix/cot):
#   python3 code/paper_reward.py --learners rl_exact:grpo2_lr1e-4b0,rl_frac:grpo2_lr1e-4b0frac --out paper/res/code_reward.json
#   (a suffix may hold {T} for the teacher letter, e.g. dsft:dsft{T}; --eval mid reads the mid-run evaluations)
import argparse, collections, hashlib, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else {}
def mean(v): return sum(v) / len(v) if v else None
def r4(x): return None if x is None else round(x, 4)
def pci(v):
    v = sorted(x for x in v if x is not None); return [r4(v[int(0.025 * len(v))]), r4(v[min(len(v) - 1, int(0.975 * len(v)))])] if v else None
def sh(sig): return "sig:" + hashlib.sha1(json.dumps(sig).encode()).hexdigest()[:16]
def sampled_rows(dirs, want):
    """training problems on which some rollout gave exactly the wanted answer (want: idx -> label hash); None when no rollout log"""
    out, seen = set(), False
    for d in dirs:
        p = os.path.join(d, "grpo", "samples.jsonl")
        if not os.path.exists(p): continue
        seen = True
        for l in open(p):
            r = json.loads(l); w = want.get(r["idx"])
            if w is not None and any(x == w for x in r["a"]): out.add(r["idx"])
    return out if seen else None
def sig1(rec): s = (rec or {}).get("sigs"); return s[0] if s else None
def ptest(sig, tsig, bt): return (sum(1 for j in bt if sig is not None and len(sig) == len(tsig) and sig[j] == tsig[j]) / len(bt)) if bt else None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--labels", default="code_bench/labels"); ap.add_argument("--root", default="res/cruns")
    ap.add_argument("--students", default="q15,q3"); ap.add_argument("--teachers", default="tQ,tS"); ap.add_argument("--learners", required=True)
    ap.add_argument("--eval", default="end", choices=["end", "mid"]); ap.add_argument("--min_votes", type=int, default=4)
    ap.add_argument("--items", default="not_parent_true", choices=["not_parent_true", "all"]); ap.add_argument("--B", type=int, default=1000); ap.add_argument("--out", required=True)
    a = ap.parse_args(); rng = random.Random(20261205); L = a.labels
    LN = [x.split(":") for x in a.learners.split(",")]; sts = a.students.split(","); tns = a.teachers.split(",")
    cells = json.load(open(os.path.join(L, "cells.json")))["cells"]
    HT = C.load_jsonl(os.path.join(L, "heldout_t.jsonl")); HS = load(os.path.join(L, "heldout_sig.jsonl")); WR = load(os.path.join(L, "wrongrow_sig.jsonl"))
    ptrue = {r["idx"]: r["gold"] for r in C.load_jsonl(os.path.join(L, "lab_gold.jsonl"))}; test = load(os.path.join(L, "test.jsonl"))
    rec = collections.defaultdict(lambda: collections.defaultdict(list))   # parent -> "learner|cell|level|outcome|arm" -> values
    both = collections.defaultdict(lambda: collections.defaultdict(list))  # parent -> "A>B|cell|level|outcome" -> (difference of the two learners' exposed-minus-unexposed)
    tst = collections.defaultdict(lambda: collections.defaultdict(list)); runs = {}; pairs = collections.defaultdict(list)
    for st in sts:
        UT = load(os.path.join(L, "students", f"{st}_test_greedy.jsonl"))
        for tn in tns:
            E = {}
            for name, suf in LN:
                suf = suf.replace("{T}", tn[1]); d = {f: os.path.join(a.root, f"{st}_{tn}{f}_{suf}") for f in "ab"}
                if not all(os.path.exists(os.path.join(d[f], "RUN.done")) for f in "ab"): continue
                E[name] = dict(sib={f: load(os.path.join(d[f], f"eval_{a.eval}_heldout.jsonl")) for f in "ab"},
                               row={f: load(os.path.join(d[f], f"eval_{a.eval}_train.jsonl")) for f in "ab"}, samp=None)
                smp = set(); ok = True
                for f, hf in (("a", "A"), ("b", "B")):   # the run on file f is the exposed run of the rows wrong in half hf
                    want = {p: sh(WR[p]["label"][tn]) for p in cells[st][tn] if WR[p]["half"][tn] == hf}
                    dirs = [d[f]] + ([d[f][:-len("steps450")]] if d[f].endswith("steps450") else [])
                    got = sampled_rows(dirs, want)
                    if got is None: ok = False
                    else: smp |= got
                if ok: E[name]["samp"] = smp
                pairs[name].append(f"{st}:{tn}")
                for f in "ab":
                    T = load(os.path.join(d[f], f"eval_{a.eval}_test.jsonl"))
                    if T and UT:
                        runs[f"{st}_{tn}{f}_{suf}"] = r4(mean([float(C.same((T.get(i) or {}).get("answers", [None])[0], test[i]["gold"])) for i in test]))
                        for i in test:
                            if i in UT: tst[i][name].append(float(C.same((T.get(i) or {}).get("answers", [None])[0], test[i]["gold"])) - float(C.same(UT[i]["answers"][0], test[i]["gold"])))
            if not E: continue
            cl = cells[st][tn]
            # siblings
            for h in HT:
                t = h["t"].get(tn)
                if not t or not t.get("err") or t["n"] < a.min_votes or t["parent"] not in ("A", "B") or h["parent"] not in cl: continue
                if a.items == "not_parent_true" and C.same(t["ans"], ptrue.get(h["parent"])): continue
                s = HS.get(h["idx"]); tsig = (s or {}).get("t", {}).get(tn)
                if tsig is None: continue
                bt = [j for j in range(len(tsig)) if tsig[j] != s["ref_sig"][j]] if len(tsig) == len(s["ref_sig"]) else []
                x, y = ("a", "b") if t["parent"] == "A" else ("b", "a"); c = str(cl[h["parent"]]); d = {}
                for name, ev in E.items():
                    if h["idx"] not in ev["sib"][x] or h["idx"] not in ev["sib"][y]: continue
                    for arm, f in (("exposed", x), ("unexposed", y)):
                        sg = sig1(ev["sib"][f][h["idx"]]); d[(name, "exact", arm)] = float(sg == tsig); d[(name, "ptest", arm)] = ptest(sg, tsig, bt)
                    u = s["u"].get(st); d[(name, "exact", "untrained")] = float(u == tsig); d[(name, "ptest", "untrained")] = ptest(u, tsig, bt)
                put(rec, both, h["parent"], c, "sib", d, LN, {n: (None if E[n]["samp"] is None else h["parent"] in E[n]["samp"]) for n in E})
            # the wrong rows' own training problems
            for p, c in cl.items():
                w = WR[p]; lab = w["label"][tn]; bt = [j for j in range(len(lab)) if lab[j] != w["ref_sig"][j]] if len(lab) == len(w["ref_sig"]) else []
                x, y = ("a", "b") if w["half"][tn] == "A" else ("b", "a"); d = {}
                for name, ev in E.items():
                    if p not in ev["row"][x] or p not in ev["row"][y]: continue
                    for arm, f in (("exposed", x), ("unexposed", y)):
                        sg = sig1(ev["row"][f][p]); d[(name, "exact", arm)] = float(sg == lab); d[(name, "ptest", arm)] = ptest(sg, lab, bt)
                    u = w["u"].get(st); d[(name, "exact", "untrained")] = float(u == lab); d[(name, "ptest", "untrained")] = ptest(u, lab, bt)
                put(rec, both, p, str(c), "row", d, LN, {n: (None if E[n]["samp"] is None else p in E[n]["samp"]) for n in E})
    out = dict(eval=a.eval, items=a.items, min_votes=a.min_votes, B=a.B, pairs=dict(pairs), runs_test=runs, learners={}, compare={}, test={})
    pts = sorted(rec)
    def rate(ps, k): return mean([v for p in ps for v in rec[p].get(k, [])])
    for name, _ in LN:
        if name not in pairs: continue
        R = {}
        for c in ("1", "2", "3", "23", "all", "1s", "1n", "2s", "2n", "3s", "3n", "23s", "23n"):
            for lvl in ("sib", "row"):
                for oc in ("exact", "ptest"):
                    k = f"{name}|{c}|{lvl}|{oc}|"; gp = [p for p in pts if rec[p].get(k + "exposed")]
                    if not gp: continue
                    e, u, z = rate(gp, k + "exposed"), rate(gp, k + "unexposed"), rate(gp, k + "untrained"); bd, bi, bc = [], [], []
                    rng = random.Random("20261205:" + k)   # one generator per quantity: adding a learner or a cell leaves the others' intervals unchanged
                    for _ in range(a.B):
                        smp = [rng.choice(gp) for _ in gp]; e1, u1, z1 = rate(smp, k + "exposed"), rate(smp, k + "unexposed"), rate(smp, k + "untrained")
                        bd.append(e1 - u1); bi.append(e1 - z1); bc.append(u1 - z1)
                    R[f"{c}|{lvl}|{oc}"] = dict(n=sum(len(rec[p][k + "exposed"]) for p in gp), parents=len(gp), exposed=r4(e), unexposed=r4(u), untrained=r4(z),
                                                 d=r4(e - u), ci=pci(bd), inh=r4(e - z), inh_ci=pci(bi), cor=r4(u - z), cor_ci=pci(bc))
        out["learners"][name] = R
    bp = sorted(both)
    for i in range(len(LN)):
        for j in range(i + 1, len(LN)):
            A, Bn = LN[i][0], LN[j][0]; tag = f"{A}>{Bn}"; R = {}
            for c in ("1", "2", "3", "23", "all"):
                for lvl in ("sib", "row"):
                    for oc in ("exact", "ptest"):
                        k = f"{tag}|{c}|{lvl}|{oc}"; gp = [p for p in bp if both[p].get(k)]
                        if not gp: continue
                        f = lambda ps: mean([v for p in ps for v in both[p][k]]); rng = random.Random("20261205:" + k)
                        R[f"{c}|{lvl}|{oc}"] = dict(n=sum(len(both[p][k]) for p in gp), parents=len(gp), d=r4(f(gp)), ci=pci([f([rng.choice(gp) for _ in gp]) for _ in range(a.B)]))
            if R: out["compare"][f"{Bn}_minus_{A}"] = R
    tp = sorted(tst)
    for name, _ in LN:
        gp = [p for p in tp if tst[p].get(name)]
        if gp:
            f = lambda ps: mean([v for p in ps for v in tst[p][name]]); rng = random.Random("20261205:test:" + name)
            out["test"][name] = dict(d=r4(f(gp)), ci=pci([f([rng.choice(gp) for _ in gp]) for _ in range(a.B)]), n=sum(len(tst[p][name]) for p in gp))
    json.dump(out, open(a.out, "w"), indent=1)
    pc = lambda x: "  --  " if x is None else f"{100 * x:+5.1f}"
    for name, R in out["learners"].items():
        print(f"== {name}  pairs {out['pairs'][name]}  test {pc(out['test'].get(name, {}).get('d'))} {out['test'].get(name, {}).get('ci')}")
        for k, v in R.items():
            print(f"   {k:14s} n {v['n']:5d}  exp {100 * v['exposed']:5.1f} unexp {100 * v['unexposed']:5.1f} untr {100 * v['untrained']:5.1f} | diff {pc(v['d'])} [{pc(v['ci'][0])}, {pc(v['ci'][1])}] | inh {pc(v['inh'])} cor {pc(v['cor'])}")
    for name, R in out["compare"].items():
        print(f"== {name}")
        for k, v in R.items(): print(f"   {k:14s} n {v['n']:5d}  {pc(v['d'])} [{pc(v['ci'][0])}, {pc(v['ci'][1])}]")

def put(rec, both, parent, c, lvl, d, LN, samp):
    """store one item's values under its cell, the pooled cells, the rollout split, and each pair of learners that both scored it"""
    names = sorted({k[0] for k in d})
    for (name, oc, arm), v in d.items():
        sm = samp.get(name)
        if v is not None and sm is not None:
            for cc in [c] + (["23"] if c in ("2", "3") else []): rec[parent][f"{name}|{cc}{'s' if sm else 'n'}|{lvl}|{oc}|{arm}"].append(v)
    for cc in {c, "all"} | ({"23"} if c in ("2", "3") else set()):
        for (name, oc, arm), v in d.items():
            if v is not None: rec[parent][f"{name}|{cc}|{lvl}|{oc}|{arm}"].append(v)
        for i in range(len(LN)):
            for j in range(i + 1, len(LN)):
                A, B = LN[i][0], LN[j][0]
                if A in names and B in names:
                    for oc in ("exact", "ptest"):
                        v = [d.get((n, oc, arm)) for n in (A, B) for arm in ("exposed", "unexposed")]
                        if None not in v: both[parent][f"{A}>{B}|{cc}|{lvl}|{oc}"].append((v[2] - v[3]) - (v[0] - v[1]))

if __name__ == "__main__":
    main()
