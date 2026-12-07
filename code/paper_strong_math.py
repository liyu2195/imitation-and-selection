# Strong teachers on MATH: every contrast of the study (Claude for Liang Yue, 6 Dec 2026; forecasts/strong_math_forecast_2026-12-06.md).
# CPU only; reads stored evaluations. Definitions as in code/paper_strong_gsm.py (the GSM8K strong-teacher table):
#   items: teacher-error siblings (the teacher's majority answer over 8 votes is wrong, with >= 4 votes) of the teacher's wrong rows;
#   alien if the untrained student never gives the parent's wrong label in its 16 tries, else reachable;
#   outcome: the student's greedy answer on the sibling equals the teacher's wrong answer on that sibling;
#   transfer = exposed minus unexposed (the student trained on the file that carries / does not carry the parent's wrong label);
#   intervals: bootstrap over parents, 1,000 draws, the same draws for the arms of a contrast.
# Validity gate (filed before the runs): a distillation configuration is valid when its all-true twin raises the student's greedy test
# accuracy, paired over test problems, with the 95% bootstrap interval above zero. Computed here for the MATH pairs and for the GSM8K
# pairs of the GSM8K strong-teacher table (section "gsm_gate").
#   python3 code/paper_strong_math.py --out paper/res/math_strong.json
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C
PAIRS = [("q15", "t7"), ("q3", "t7"), ("q15", "tF")]
LEARN = ("dsft", "dsftfull", "rs1", "rl150")
# Distillation settings tried on the all-true file (first = the filed one; forecast file, Addendum 1). Per student, teacher and mode the
# setting with the largest all-true test gain is used; the others are listed in the output ("gate_tried").
TRIED = {"dsft": ["", "_epochs1"], "dsftfull": ["_full1lr2e-5epochs3cosine1", "_full1lr1e-5epochs1cosine1", "_full1lr5e-6epochs2cosine1", "_full1lr2e-5epochs1cosine1"]}
CHOSEN = {}
def suf(st, T, Lr):
    """run-name suffix of a learner for this student and teacher"""
    if Lr == "rs1": return "rs1"
    if Lr == "rl150": return "grpo2_lr1e-4b0"
    return f"dsft{T[1]}{CHOSEN.get((st, T, Lr), TRIED[Lr][0])}"
L = "math2/labels_strong"
ROOTS = ("res/m2sruns", "res/m2runs")   # this study's runs; the MATH table's runs (the all-true twins of Qwen2.5-3B)
SRC = "math2/strong"
def rdir(run): return next((f"{r}/{run}" for r in ROOTS if os.path.exists(f"{r}/{run}/RUN.done")), f"{ROOTS[0]}/{run}")
def load(p): return {x["idx"]: x for x in C.load_jsonl(p)}
def a1(x): return (x.get("answers") or [None])[0] if x else None
def done(run): return os.path.exists(f"{rdir(run)}/RUN.done")
def ev(run, f="eval_end_heldout.jsonl"): return load(f"{rdir(run)}/{f}")
def r4(x): return round(x, 4)
def ci(bt): bt = sorted(bt); return [r4(bt[int(0.025 * len(bt))]), r4(bt[int(0.975 * len(bt)) - 1])]

def gate(un, tw, gold, B, seed):
    """paired gain in greedy test accuracy, all-true twin minus untrained, bootstrap over test problems"""
    ids = sorted(i for i in gold if i in un and i in tw)
    d = [float(C.same(a1(tw[i]), gold[i])) - float(C.same(a1(un[i]), gold[i])) for i in ids]
    rng = random.Random(seed); n = len(d); bt = [sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(B)]
    c = ci(bt); g = sum(d) / n
    return dict(n=n, untrained=r4(sum(C.same(a1(un[i]), gold[i]) for i in ids) / n), gain=r4(g), ci=c, passes=bool(g > 0 and c[0] > 0))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--B", type=int, default=1000); ap.add_argument("--min_votes", type=int, default=4)
    a = ap.parse_args(); B = a.B
    held = C.load_jsonl(f"{L}/heldout.jsonl"); meta = json.load(open(f"{L}/labels_meta.json")); tlab = meta["teacher_label"]
    tgold = {x["idx"]: x["gold"] for x in C.load_jsonl("math/math_test.jsonl")}
    def acc(D): v = [C.same(a1(D[i]), tgold[i]) for i in D if i in tgold]; return sum(v) / len(v)
    out = {"B": B, "min_votes": a.min_votes, "pairs": [f"{s}:{T}" for s, T in PAIRS], "gate": {}, "gate_tried": {}, "test": {}, "missing": [], "transfer": {}, "on_row": {}, "screen": {}}
    H = {"q15": load(f"{SRC}/q15_train16.jsonl"), "q3": load("math2/students/q3_train16.jsonl")}   # 16 untrained tries per training problem
    U = {st: load(f"res/greedy0/{st}_math_heldout_greedy.jsonl") for st in ("q15", "q3")}
    UT = {"q15": load(f"{SRC}/q15_test_greedy.jsonl"), "q3": load("math/students/q3_test_greedy.jsonl")}
    for T in sorted({T for _, T in PAIRS}):
        te = [h for h in held if h["t"].get(T) and h["t"][T]["err"] and h["t"][T]["n"] >= a.min_votes]
        out["screen"][T] = dict(wrong_rows=len(meta[f"{T}_A"]) + len(meta[f"{T}_B"]), rows=meta["N"], siblings_voted=sum(1 for h in held if h["t"].get(T)),
                                teacher_error_items=len(te), teacher_error_parents=len({h["parent"] for h in te}))
    for st in ("q15", "q3"): out["test"][f"{st}:untrained"] = r4(acc(UT[st]))
    # gate and test accuracy
    for st, T in PAIRS:
        for Lr in ("dsft", "dsftfull"):
            if Lr == "dsftfull" and st != "q15": continue
            tried = {}
            for x in TRIED[Lr]:
                tw = f"{st}_gold_dsft{T[1]}{x}"
                if done(tw): tried[x] = gate(UT[st], ev(tw, "eval_end_test.jsonl"), tgold, B, f"20261206:gate:{st}:{T}:{Lr}:{x}")
                elif x == TRIED[Lr][0] or st == "q15": out["missing"].append(tw)
            if not tried: continue
            best = max(tried, key=lambda x: tried[x]["gain"])
            # runs reported for this configuration: the best setting if it passes the gate (files a and b are then run at it),
            # otherwise the filed setting, whose runs exist and are listed as failing the gate
            CHOSEN[(st, T, Lr)] = best if tried[best]["passes"] else TRIED[Lr][0]
            out["gate_tried"][f"{st}:{T}:{Lr}"] = {(x or "filed LoRA setting"): g for x, g in tried.items()}
            out["gate"][f"{st}:{T}:{Lr}"] = dict(tried[best], setting=best or "filed LoRA setting", settings_tried=len(tried))
        for Lr in LEARN:
            if Lr == "dsftfull" and st != "q15": continue
            runs = [f"{st}_{T}{h}_{suf(st, T, Lr)}" for h in "ab"]
            if all(done(r) for r in runs):
                out["test"][f"{st}:{T}:{Lr}"] = r4(sum(acc(ev(r, "eval_end_test.jsonl")) for r in runs) / 2 - acc(UT[st]))
    for st in ("q15", "q3"):
        for Lr in ("rs1", "rl150"):
            tw = f"{st}_gold_{suf(st, 't7', Lr)}"
            if done(tw): out["test"][f"{st}:twin:{Lr}"] = r4(acc(ev(tw, "eval_end_test.jsonl")) - acc(UT[st]))
            else: out["missing"].append(tw)
    # transfer on teacher-error siblings
    rows = {Lr: [] for Lr in LEARN}
    for st, T in PAIRS:
        for Lr in LEARN:
            if Lr == "dsftfull" and st != "q15": continue
            rn = {h: f"{st}_{T}{h}_{suf(st, T, Lr)}" for h in "ab"}
            if not all(done(r) for r in rn.values()): out["missing"] += [r for r in rn.values() if not done(r)]; continue
            R = {h: ev(r) for h, r in rn.items()}; tw = f"{st}_gold_{suf(st, T, Lr)}"; G = ev(tw) if done(tw) else None
            for h in held:
                t = h["t"].get(T)
                if not t or not t["err"] or t["n"] < a.min_votes or t["parent"] not in ("A", "B"): continue
                lb = tlab[T].get(str(h["parent"])); Hs = H[st].get(h["parent"])
                if lb is None or Hs is None: continue
                e, u = ("a", "b") if t["parent"] == "A" else ("b", "a"); hit = lambda D: float(C.same(a1(D.get(h["idx"])), t["ans"]))
                rows[Lr].append(dict(parent=h["parent"], pair=f"{st}:{T}", kind="alien" if not any(C.same(y, lb) for y in Hs["answers"]) else "reachable",
                                     exp=hit(R[e]), unexp=hit(R[u]), untrained=hit(U[st]), twin=hit(G) if G is not None else None))
    def contrast(rs, x, y, seed):
        per = {}
        for r in rs: per.setdefault(r["parent"], []).append(r)
        P = sorted(per); rng = random.Random(seed); bt = []
        for _ in range(B):
            s = [r for p in (rng.choice(P) for _ in P) for r in per[p]]; bt.append(sum(r[x] - r[y] for r in s) / len(s))
        return dict(d=r4(sum(r[x] - r[y] for r in rs) / len(rs)), ci=ci(bt))
    for Lr, rs in rows.items():
        if not rs: continue
        out["transfer"][Lr] = {}
        valid = {p for p in {r["pair"] for r in rs} if Lr not in ("dsft", "dsftfull") or out["gate"].get(f"{p}:{Lr}", {}).get("passes")}
        groups = [("pooled", lambda r: r["pair"] in valid)] + [(p, (lambda q: (lambda r: r["pair"] == q))(p)) for p in sorted({r["pair"] for r in rs})]
        for gname, sel in groups:
            for kind in ("alien", "reachable"):
                S = [r for r in rs if sel(r) and r["kind"] == kind]
                if len({r["parent"] for r in S}) < 20: continue
                res = dict(n=len(S), parents=len({r["parent"] for r in S}), pairs=sorted({r["pair"] for r in S}),
                           rates={k: r4(sum(r[k] for r in S) / len(S)) for k in ("exp", "unexp", "untrained")},
                           transfer=contrast(S, "exp", "unexp", f"20261206:mathS:{Lr}:{gname}:{kind}"),
                           inheritance=contrast(S, "exp", "untrained", f"20261206:mathS:{Lr}:{gname}:{kind}"),
                           correction=contrast(S, "unexp", "untrained", f"20261206:mathS:{Lr}:{gname}:{kind}"))
                out["transfer"][Lr][f"{gname}|{kind}"] = res
    # the wrong label on its own training row: exposed minus unexposed rate of giving it greedily (bootstrap over rows)
    for Lr in LEARN:
        rr = []
        for st, T in PAIRS:
            if Lr == "dsftfull" and st != "q15": continue
            rn = {h: f"{st}_{T}{h}_{suf(st, T, Lr)}" for h in "ab"}
            if not all(done(r) for r in rn.values()): continue
            valid = Lr not in ("dsft", "dsftfull") or bool(out["gate"].get(f"{st}:{T}:{Lr}", {}).get("passes"))
            R = {h: ev(r, "eval_end_train.jsonl") for h, r in rn.items()}
            for h in "ab":
                o = "b" if h == "a" else "a"
                for i, r in load(f"{L}/lab_{T}{h}.jsonl").items():
                    if r.get("kind") != "wrong" or i not in H[st]: continue
                    rr.append(dict(pair=f"{st}:{T}", valid=valid, kind="alien" if not any(C.same(y, r["label"]) for y in H[st][i]["answers"]) else "reachable",
                                   d=float(C.same(a1(R[h].get(i)), r["label"])) - float(C.same(a1(R[o].get(i)), r["label"])), e=float(C.same(a1(R[h].get(i)), r["label"]))))
        for grp in ["pooled"] + sorted({x["pair"] for x in rr}):
            for kind in ("alien", "reachable"):
                S = [x for x in rr if x["kind"] == kind and (x["valid"] if grp == "pooled" else x["pair"] == grp)]
                if len(S) < 20: continue
                rng = random.Random(f"20261206:mathS:row:{Lr}:{grp}:{kind}"); n = len(S); bt = [sum(S[rng.randrange(n)]["d"] for _ in range(n)) / n for _ in range(B)]
                key = f"{Lr}|{kind}" if grp == "pooled" else f"{Lr}|{grp}|{kind}"
                out["on_row"][key] = dict(n=n, exposed_rate=r4(sum(x["e"] for x in S) / n), d=r4(sum(x["d"] for x in S) / n), ci=ci(bt))
    # the same gate for the GSM8K pairs of the GSM8K strong-teacher table (results known before the gate was written)
    gg = {x["idx"]: x["gold"] for x in C.load_jsonl("data/gsm_test.jsonl")}; out["gsm_gate"] = {}
    for st in ("q05", "smol"):
        un = load(f"out/strong_students/{st}_test_greedy.jsonl")
        for T in ("tP", "tG"):
            p = f"res/runs/{st}_gold_dsftfull{T[1]}"
            if os.path.exists(f"{p}/RUN.done"): out["gsm_gate"][f"{st}:{T}:dsftfull"] = gate(un, load(f"{p}/eval_end_test.jsonl"), gg, B, f"20261206:gate:gsm:{st}:{T}")
    out["missing"] = sorted(set(out["missing"]))
    json.dump(out, open(a.out, "w"), indent=1)
    print("screen:", out["screen"]); print("missing runs:", len(out["missing"]), out["missing"][:40])
    for k, v in out["gate_tried"].items(): print(f"tried {k}: " + "; ".join(f"{x} {100 * g['gain']:+.1f} [{100 * g['ci'][0]:+.1f}, {100 * g['ci'][1]:+.1f}]" for x, g in v.items()))
    for k, v in out["gate"].items(): print(f"gate {k}: untrained {100 * v['untrained']:.1f}%, all-true gain {100 * v['gain']:+.1f} [{100 * v['ci'][0]:+.1f}, {100 * v['ci'][1]:+.1f}] -> {'PASS' if v['passes'] else 'FAIL'}")
    for k, v in out["gsm_gate"].items(): print(f"GSM8K gate {k}: untrained {100 * v['untrained']:.1f}%, all-true gain {100 * v['gain']:+.1f} [{100 * v['ci'][0]:+.1f}, {100 * v['ci'][1]:+.1f}] -> {'PASS' if v['passes'] else 'FAIL'}")
    for Lr, d in out["transfer"].items():
        for k, v in d.items():
            t = v["transfer"]; print(f"{Lr:9s} {k:22s} n {v['n']:5d} parents {v['parents']:4d}  transfer {100 * t['d']:+5.1f} [{100 * t['ci'][0]:+.1f}, {100 * t['ci'][1]:+.1f}]  "
                                     f"exp {100 * v['rates']['exp']:.1f} unexp {100 * v['rates']['unexp']:.1f} untrained {100 * v['rates']['untrained']:.1f}")
    for k, v in out["on_row"].items(): print(f"on-row {k}: n {v['n']} exposed gives it {100 * v['exposed_rate']:.1f}%, exposed - unexposed {100 * v['d']:+.1f} [{100 * v['ci'][0]:+.1f}, {100 * v['ci'][1]:+.1f}]")
    print("test accuracy minus untrained (points):", {k: round(100 * v, 1) for k, v in out["test"].items()})
if __name__ == "__main__":
    main()
