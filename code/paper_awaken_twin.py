# GSM8K: is the split of alien parents by the EXPOSED run's own rollouts a selection effect? (Claude for Liang Yue, 6 Dec 2026)
# code/paper_awaken.py calls an alien parent "woken" when a training rollout of the run whose file kept the wrong label gave that label.
# A run that gives an answer once is more likely to give it again, label or no label. Two checks from stored rollout logs
# (grpo/samples.jsonl keeps every rollout's answer) and stored evaluations, RL only:
#   twin     the same split made on the UNEXPOSED run's rollouts (the run whose file restored the row; the wrong answer earns no reward
#            there): exposed minus unexposed on siblings of the parents whose wrong label the unexposed run gave in training
#            (twin_sampled; selection now favours the unexposed run), and of the remaining alien parents (twin_never).
#   placebo  two runs that both carry the row's true label, the unexposed run and the all-true run of the same learner: on the alien
#            parents whose wrong label one of them gave in training, that run minus the other on siblings, both directions pooled.
#            No wrong label is involved, so this is the size of the selection. Only where the all-true run kept its rollouts.
# Items, filters and bootstrap (parents within student-teacher pair) as code/paper_awaken.py; the exposed run's split is that script's
# (a rollout earned reward 1 for the wrong label), the other runs' split is by the rollout's answer.
# Usage: python3 code/paper_awaken_twin.py --specs paper/specs/gsm_awaken.json --out paper/res/gsm_awaken_twin.json
import argparse, collections, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C
def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else {}
def a1(x): return (x.get("answers") or [None])[0] if x else None
def r4(x): return None if x is None else round(x, 4)

def answers(rd):
    """parent idx -> set of normalised answers given by any training rollout of the run"""
    p = os.path.join(rd, "grpo", "samples.jsonl")
    if not os.path.exists(p): return None
    out = collections.defaultdict(set); rew = set()
    for l in open(p):
        s = json.loads(l); out[s["idx"]].update(x for x in s["a"] if x is not None)
        if any(r > 0 for r in s["r"]): rew.add(s["idx"])
    out["__rewarded__"] = rew   # parents on which some rollout earned reward 1 (the run's own label), as code/paper_awaken.py
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--specs", required=True); ap.add_argument("--out", required=True); ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args(); specs = json.load(open(a.specs)); LB, ST, RT = "labels", "out/students", "res/runs"
    tl = json.load(open(f"{LB}/labels_meta.json"))["teacher_label"]; hold = C.load_jsonl(f"{LB}/heldout.jsonl"); out = {}
    for label, sp in specs.items():
        if sp["kind"] != "rl": continue
        per = collections.defaultdict(lambda: collections.defaultdict(list)); pairs = []; gold_pairs = []
        for st in sp["students"]:
            H16 = load(f"{ST}/{st}_train16.jsonl")
            for tn in sp.get("teachers", ["tQ", "tS"]):
                L = sp[tn[1]]; rd = {h: f"{RT}/{st}_{tn}{h}_{L}" for h in "ab"}
                if not all(os.path.exists(os.path.join(rd[h], "RUN.done")) for h in "ab"): continue
                ev = {h: load(os.path.join(rd[h], "eval_end_heldout.jsonl")) for h in "ab"}; labs = {h: load(f"{LB}/lab_{tn}{h}.jsonl") for h in "ab"}
                an = {h: answers(rd[h]) for h in "ab"}
                if any(v is None for v in an.values()): continue
                gd = f"{RT}/{st}_gold_{L}"; G = load(os.path.join(gd, "eval_end_heldout.jsonl")) if os.path.exists(os.path.join(gd, "RUN.done")) else {}
                ag = answers(gd) if G else None
                pairs.append(f"{st}:{tn}")
                if ag is not None: gold_pairs.append(f"{st}:{tn}")
                said = {}
                def gave(A, p, lab):
                    k = (id(A), p)
                    if k not in said: said[k] = any(C.same(y, lab) for y in A.get(p, ()))
                    return said[k]
                for x in hold:
                    t = x["t"][tn]; p = x["parent"]
                    if not t["err"] or t["n"] < 4 or t["parent"] not in ("A", "B"): continue
                    lab = tl[tn].get(str(p)); Hs = H16.get(p)
                    if lab is None or Hs is None or any(C.same(y, lab) for y in Hs["answers"]): continue
                    ho = "a" if t["parent"] == "A" else "b"; hu = "b" if ho == "a" else "a"; i = x["idx"]
                    if i not in ev[ho] or i not in ev[hu] or labs[ho].get(p, {}).get("kind") != "wrong": continue
                    e = float(C.same(a1(ev[ho][i]), t["ans"])); u = float(C.same(a1(ev[hu][i]), t["ans"])); key = (st, tn, p)
                    so, su = p in an[ho]["__rewarded__"], gave(an[hu], p, lab)   # exposed: rewarded for the label (as in the sampled-or-not table); unexposed: gave that answer, unrewarded
                    per["exposed_sampled" if so else "exposed_never"][key].append(e - u)
                    per["twin_sampled" if su else "twin_never"][key].append(e - u)
                    per[("both" if so and su else "exposed_only" if so else "twin_only" if su else "neither")][key].append(e - u)
                    if ag is not None and i in G:
                        g = float(C.same(a1(G[i]), t["ans"])); sg = gave(ag, p, lab)
                        if su: per["placebo"][key + ("u",)].append(u - g)      # the unexposed run gave the answer in training: it minus the all-true run
                        if sg: per["placebo"][key + ("g",)].append(g - u)      # and the other direction
                        if su or sg: per["placebo_exposed_minus_true_runs"][key].append(e - (u + g) / 2)
        res = {"pairs": pairs, "pairs_with_all_true_rollouts": gold_pairs}
        for g in sorted(per):
            d = per[g]; P = sorted(d, key=str)
            f = lambda ps: sum(sum(d[q]) for q in ps) / sum(len(d[q]) for q in ps)
            rg = random.Random(f"20261206:twin:{label}:{g}"); bs = sorted(f([rg.choice(P) for _ in P]) for _ in range(a.B))
            res[g] = dict(parents=len({q[2] for q in P}), pair_parents=len({q[:3] for q in P}), siblings=sum(len(v) for v in d.values()), d=r4(f(P)),
                          ci=[r4(bs[int(0.025 * a.B)]), r4(bs[int(0.975 * a.B) - 1])])
        out[label] = res
        print(label, pairs, "| all-true rollouts:", gold_pairs)
        for g in sorted(per): print(f"   {g:34s} {100 * res[g]['d']:+6.1f} [{100 * res[g]['ci'][0]:+.1f}, {100 * res[g]['ci'][1]:+.1f}]  siblings {res[g]['siblings']}, pair-parents {res[g]['pair_parents']}")
    json.dump(out, open(a.out, "w"), indent=1)

if __name__ == "__main__":
    main()
