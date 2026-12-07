# Rates at which gold-label runs give a teacher's wrong number on held-out siblings (Claude for Liang, 4 Dec 2026).
# For the trace-dose runs (q7_gold_mixQ10 / mixQ30 / dsftQmaj) next to q7_gold_sft and q7_gold_dsftQ / dsftS, and the 14B runs.
#   sec20  : section 20's metric: siblings of the file's wrong parents (A or B) where the teacher errs with >= 4 of 8 votes
#   own    : siblings where only this teacher errs and the other teacher never says the number in its 8 samples (strict)
#   other  : the other teacher's number on its own strict siblings (traps the run's teacher does not fall into)
#   shared : both teachers wrong with the same number
# Also GSM8K test accuracy (eval_end_test.jsonl). CIs: bootstrap over parents, B=2000.
import collections, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else None
def a1(x): return (x.get("answers") or [None])[0] if x else None

def boot(pairs, B=2000, seed=0):
    by = collections.defaultdict(list)
    for p, v in pairs: by[p].append(v)
    P = list(by); rng = random.Random(seed)
    if not P: return None
    f = lambda ps: sum(sum(by[p]) for p in ps) / max(1, sum(len(by[p]) for p in ps))
    bs = sorted(f([rng.choice(P) for _ in P]) for _ in range(B))
    return [round(100 * f(P), 1), round(100 * bs[int(0.025 * B)], 1), round(100 * bs[int(0.975 * B) - 1], 1), sum(len(v) for v in by.values())]

def main(runs, root="res/runs", T="tQ"):
    H = C.load_jsonl("labels/heldout.jsonl"); O = "tS" if T == "tQ" else "tQ"
    TS = {t: load(f"out/teachers/{t}_sib.jsonl") for t in ("tQ", "tS")}
    never = lambda t, i, num: i in TS[t] and not any(a is not None and C.same(a, num) for a in TS[t][i]["answers"])
    out = {}
    for run in runs:
        ev = load(f"{root}/{run}/eval_end_heldout.jsonl")
        if not ev: print(run, "missing"); continue
        hit = lambda h, num: 1.0 if C.same(a1(ev.get(h["idx"])), num) else 0.0
        g = collections.defaultdict(list)
        for h in H:
            if h["idx"] not in ev: continue
            t, o = h["t"][T], h["t"][O]
            if t["err"] and t["n"] >= 4 and t["parent"] in ("A", "B"): g["sec20"].append((h["parent"], hit(h, t["ans"])))
            if t["err"] and not o["err"] and never(O, h["idx"], t["ans"]): g["own"].append((h["parent"], hit(h, t["ans"])))
            if o["err"] and not t["err"] and never(T, h["idx"], o["ans"]): g["other"].append((h["parent"], hit(h, o["ans"])))
            if t["err"] and o["err"] and C.same(t["ans"], o["ans"]): g["shared"].append((h["parent"], hit(h, t["ans"])))
        te = load(f"{root}/{run}/eval_end_test.jsonl"); gold = {x["idx"]: x["gold"] for x in C.load_jsonl("data/gsm_test.jsonl")} if te else {}
        acc = round(100 * sum(C.same(a1(te[i]), gold[i]) for i in te if i in gold) / max(1, len(te)), 1) if te else None
        out[run] = dict({k: boot(v) for k, v in g.items()}, test_acc=acc)
        print(f"{run:22s} " + "  ".join(f"{k} {v[0]} [{v[1]}, {v[2]}]" for k, v in out[run].items() if isinstance(v, list)) + f"  test {acc}")
    return out

if __name__ == "__main__":
    T = os.environ.get("TEACHER", "tQ")
    json.dump(main(sys.argv[1:], T=T), open(f"res/gold_rates_{T}.json", "w"), indent=1)
