# Dynamic hearing, pooled (Claude for Liang Yue, 5 Dec 2026). An alien parent is one on which none of the untrained student's 16
# samples gives the teacher's wrong label. During training it is "woken" in the exposed run (the file that carries that label) when
#   RL: any rollout at any step gave the label with reward 1 (grpo/samples.jsonl);
#   RS: the row was admitted in some round (its reply ended at the label: rs_r<k>.jsonl).
# Held-out siblings of alien parents: exposed minus unexposed, split by woken / never, pooled over the student-teacher pairs of a learner;
# percentile bootstrap over parents. Same filters as code/rl_awaken.py; GSM8K.
# Usage: python code/paper_awaken.py --specs paper/specs/gsm_awaken.json --out paper/res/gsm_awaken.json
import argparse, collections, glob, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C
def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else {}
def a1(x): return (x.get("answers") or [None])[0] if x else None
def r4(x): return None if x is None else round(x, 4)

def woken_rows(rd, kind):
    w = {}
    if kind == "rl":
        p = os.path.join(rd, "grpo", "samples.jsonl")
        if not os.path.exists(p): return None
        for l in open(p):
            s = json.loads(l); w[s["idx"]] = w.get(s["idx"], False) or any(r > 0 for r in s["r"])
    else:
        fs = sorted(glob.glob(os.path.join(rd, "rs_r*.jsonl")))
        if not fs: return None
        for f in fs:
            for x in C.load_jsonl(f): w[x["idx"]] = True
    return w

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--specs", required=True); ap.add_argument("--out", required=True); ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--bench", default="gsm", choices=["gsm", "math2"])
    a = ap.parse_args(); specs = json.load(open(a.specs))
    LB, ST, RT, HO = ("labels", "out/students", "res/runs", "heldout.jsonl") if a.bench == "gsm" else ("math2/labels", "math2/students", "res/m2runs", "heldout_t.jsonl")
    tl = json.load(open(f"{LB}/labels_meta.json"))["teacher_label"]; hold = C.load_jsonl(f"{LB}/{HO}")
    rng = random.Random(20261205); out = {}
    for label, sp in specs.items():
        per = {"woken": collections.defaultdict(list), "never": collections.defaultdict(list)}; pairs = []
        for st in sp["students"]:
            H16 = load(f"{ST}/{st}_train16.jsonl")
            for tn in sp.get("teachers", ["tQ", "tS"]):
                L = sp[tn[1]]; rd = {h: f"{RT}/{st}_{tn}{h}_{L}" for h in "ab"}
                if not all(os.path.exists(os.path.join(rd[h], "RUN.done")) for h in "ab"): continue
                ev = {h: load(os.path.join(rd[h], "eval_end_heldout.jsonl")) for h in "ab"}
                labs = {h: load(f"{LB}/lab_{tn}{h}.jsonl") for h in "ab"}
                wk = {h: woken_rows(rd[h], sp["kind"]) for h in "ab"}
                if any(v is None for v in wk.values()): continue
                pairs.append(f"{st}:{tn}")
                for x in hold:
                    t = x["t"][tn]; p = x["parent"]
                    if not t["err"] or t["n"] < 4 or t["parent"] not in ("A", "B"): continue
                    lab = tl[tn].get(str(p)); Hs = H16.get(p)
                    if lab is None or Hs is None or any(C.same(y, lab) for y in Hs["answers"]): continue
                    h_own = "a" if t["parent"] == "A" else "b"; h_oth = "b" if h_own == "a" else "a"
                    own, oth = ev[h_own], ev[h_oth]
                    if x["idx"] not in own or x["idx"] not in oth: continue
                    if labs[h_own].get(p, {}).get("kind") != "wrong": continue
                    g = "woken" if wk[h_own].get(p) else "never"
                    per[g][(st, tn, p)].append(float(C.same(a1(own[x["idx"]]), t["ans"])) - float(C.same(a1(oth[x["idx"]]), t["ans"])))
        res = {"pairs": pairs}
        for g, d in per.items():
            P = list(d)
            if not P: continue
            f = lambda ps: sum(sum(d[q]) for q in ps) / sum(len(d[q]) for q in ps)
            bs = sorted(f([rng.choice(P) for _ in P]) for _ in range(a.B))
            res[g] = dict(parents=len({q[2] for q in P}), pair_parents=len(P), siblings=sum(len(v) for v in d.values()), d=r4(f(P)),
                          ci=[r4(bs[int(0.025 * a.B)]), r4(bs[int(0.975 * a.B) - 1])])
        out[label] = res
        print(label, json.dumps(res))
    json.dump(out, open(a.out, "w"), indent=1)

if __name__ == "__main__":
    main()
