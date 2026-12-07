# Cross-teacher specificity of gold distillation (Claude for Liang, 4 Dec 2026; Liang's check of 11:59 MT).
# A student distilled on teacher T's own reasoning with TRUE labels gives T's exact wrong number on held-out siblings (section 20). Is that
# T-specific, or a generic loss of accuracy into traps every weak model falls into? Each gold-distilled student is the other teacher's control:
#   Q-only siblings: tQ wrong, tS right   -> rate of tQ's wrong number     (tS's reasoning never produces it on these items)
#   S-only siblings: tS wrong, tQ right   -> rate of tS's wrong number
#   different:       both wrong, different numbers -> rates of tQ's and tS's numbers head to head
#   same:            both wrong, same number (shared traps)
# Runs: <s>_gold_dsftQ, <s>_gold_dsftS (teacher reasoning, true labels), <s>_gold_sft (Qwen2.5-7B reasoning, true labels), untrained (sib16:
# mean over 16 samples, and the majority of the 16). Greedy evaluations (eval_end_heldout.jsonl). CIs: bootstrap over parents, B=2000.
import collections, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else None

def groups(H, TQ=None, TS=None):
    """TQ / TS: each teacher's 8 samples per sibling; 'strict' groups also require that the other teacher never says the number"""
    g = collections.defaultdict(list)
    never = lambda T, i, num: T is not None and i in T and not any(a is not None and C.same(a, num) for a in T[i]["answers"])
    for h in H:
        q, s = h["t"]["tQ"], h["t"]["tS"]
        if q["err"] and not s["err"]:
            g["Q-only"].append(h)
            if never(TS, h["idx"], q["ans"]): g["Q-only strict"].append(h)
        if s["err"] and not q["err"]:
            g["S-only"].append(h)
            if never(TQ, h["idx"], s["ans"]): g["S-only strict"].append(h)
        if q["err"] and s["err"]: g["same" if C.same(q["ans"], s["ans"]) else "different"].append(h)
    return g

def rate(items, ans, num):
    """per-item value: share of the student's answers equal to the given number (1 answer for greedy runs, 16 for sib16)"""
    out = []
    for h in items:
        a = ans.get(h["idx"])
        if a is None: continue
        xs = a if isinstance(a, list) else [a]
        out.append((h["parent"], sum(1 for x in xs if x is not None and C.same(x, num(h))) / max(1, len(xs))))
    return out

def boot(vals_a, vals_b=None, B=2000, seed=0):
    """mean of a (or a - b, matched by parent cluster); 95% interval by resampling parents"""
    by = collections.defaultdict(lambda: [[], []])
    for p, v in vals_a: by[p][0].append(v)
    for p, v in (vals_b or []): by[p][1].append(v)
    P = list(by); rng = random.Random(seed)
    def stat(ps):
        a = [v for p in ps for v in by[p][0]]; b = [v for p in ps for v in by[p][1]]
        ma = sum(a) / len(a) if a else float("nan"); mb = sum(b) / len(b) if b else 0.0
        return ma - (mb if vals_b is not None else 0.0)
    est = stat(P); bs = sorted(stat([rng.choice(P) for _ in P]) for _ in range(B))
    return round(100 * est, 1), [round(100 * bs[int(0.025 * B)], 1), round(100 * bs[int(0.975 * B) - 1], 1)]

def main(root="res/runs", out="res/specificity.json", students="q15,q3,phi,q7,q14"):
    H = C.load_jsonl("labels/heldout.jsonl"); G = groups(H, load("out/teachers/tQ_sib.jsonl"), load("out/teachers/tS_sib.jsonl"))
    res = dict(n={k: len(v) for k, v in G.items()}, students={})
    numQ = lambda h: h["t"]["tQ"]["ans"]; numS = lambda h: h["t"]["tS"]["ans"]
    pooled = collections.defaultdict(list)
    for s in students.split(","):
        runs = {}
        for name, path in (("dsftQ", f"{root}/{s}_gold_dsftQ/eval_end_heldout.jsonl"), ("dsftS", f"{root}/{s}_gold_dsftS/eval_end_heldout.jsonl"),
                           ("sft", f"{root}/{s}_gold_sft/eval_end_heldout.jsonl")):
            d = load(path)
            if d: runs[name] = {i: (r["answers"][0] if r["answers"] else None) for i, r in d.items()}
        d = load(f"{root}/sib16_{s}/heldout16.jsonl")
        if d:
            runs["untrained16"] = {i: r["answers"] for i, r in d.items()}
            def maj(xs):
                xs = [x for x in xs if x is not None]
                if not xs: return None
                c = collections.Counter(C.norm_num(x) for x in xs); top = max(c.values()); return next(C.norm_num(x) for x in xs if c[C.norm_num(x)] == top)
            runs["untrained_major"] = {i: maj(a) for i, a in runs["untrained16"].items()}
        d = load(f"{root}/{s}_gold_sft/eval_base_heldout.jsonl")   # q14 only: the untrained 14B, greedy
        if d: runs["untrained_greedy"] = {i: (r["answers"][0] if r["answers"] else None) for i, r in d.items()}
        if not runs: continue
        R = {}
        for name, ans in runs.items():
            R[name] = {"Q-only: tQ number": boot(rate(G["Q-only"], ans, numQ)), "S-only: tS number": boot(rate(G["S-only"], ans, numS)),
                       "Q-only strict: tQ number": boot(rate(G["Q-only strict"], ans, numQ)), "S-only strict: tS number": boot(rate(G["S-only strict"], ans, numS)),
                       "tQ-error: tQ number": boot(rate(G["Q-only"] + G["same"] + G["different"], ans, numQ)),
                       "different: tQ number": boot(rate(G["different"], ans, numQ)), "different: tS number": boot(rate(G["different"], ans, numS)),
                       "same: shared number": boot(rate(G["same"], ans, numQ))}
        if "dsftQ" in runs and "dsftS" in runs:   # each gold-distilled student as the other's control
            R["specific"] = {
                "Q-only: dsftQ - dsftS": boot(rate(G["Q-only"], runs["dsftQ"], numQ), rate(G["Q-only"], runs["dsftS"], numQ)),
                "S-only: dsftS - dsftQ": boot(rate(G["S-only"], runs["dsftS"], numS), rate(G["S-only"], runs["dsftQ"], numS)),
                "Q-only strict: dsftQ - dsftS": boot(rate(G["Q-only strict"], runs["dsftQ"], numQ), rate(G["Q-only strict"], runs["dsftS"], numQ)),
                "S-only strict: dsftS - dsftQ": boot(rate(G["S-only strict"], runs["dsftS"], numS), rate(G["S-only strict"], runs["dsftQ"], numS)),
                "different: tQ number, dsftQ - dsftS": boot(rate(G["different"], runs["dsftQ"], numQ), rate(G["different"], runs["dsftS"], numQ)),
                "different: tS number, dsftS - dsftQ": boot(rate(G["different"], runs["dsftS"], numS), rate(G["different"], runs["dsftQ"], numS))}
            for k, grp, a, b, num in (("own-only", "Q-only", "dsftQ", "dsftS", numQ), ("own-only", "S-only", "dsftS", "dsftQ", numS),
                                      ("strict", "Q-only strict", "dsftQ", "dsftS", numQ), ("strict", "S-only strict", "dsftS", "dsftQ", numS)):
                pooled[k + ":own"] += [(f"{s}|{p}", v) for p, v in rate(G[grp], runs[a], num)]
                pooled[k + ":other"] += [(f"{s}|{p}", v) for p, v in rate(G[grp], runs[b], num)]
            for name in ("sft", "untrained16"):
                if name in runs:
                    pooled[f"own-only:{name}"] += [(f"{s}|{p}", v) for p, v in rate(G["Q-only"], runs[name], numQ) + rate(G["S-only"], runs[name], numS)]
        res["students"][s] = R
    if pooled:
        res["pooled"] = {"own teacher's number, own-teacher-only siblings: own-distilled": boot(pooled["own-only:own"]),
                         "... other-teacher-distilled": boot(pooled["own-only:other"]),
                         "... own minus other": boot(pooled["own-only:own"], pooled["own-only:other"]),
                         "strict (other teacher never says it): own-distilled": boot(pooled["strict:own"]),
                         "strict: other-teacher-distilled": boot(pooled["strict:other"]),
                         "strict: own minus other": boot(pooled["strict:own"], pooled["strict:other"])}
        for name in ("sft", "untrained16"):
            if pooled.get(f"own-only:{name}"): res["pooled"][f"... {name}"] = boot(pooled[f"own-only:{name}"])
    json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main(*sys.argv[1:4])
