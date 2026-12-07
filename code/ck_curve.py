# Shared / alien transfer along one RL run pair, from its checkpoint evaluations (Claude for Liang, 4 Dec 2026).
# usage: python code/ck_curve.py st tn var mid_step   (eval_mid = step mid_step; ck_evals/eval_ck<k>_heldout.jsonl; eval_end = last step)
import collections, glob, json, os, random, sys
sys.path.insert(0, "code"); import cot_common as C
def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else None
def a1(x): return (x.get("answers") or [None])[0] if x else None
st, tn, var, mid = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
H16 = load(f"out/students/{st}_train16.jsonl"); tl = json.load(open("labels/labels_meta.json"))["teacher_label"][tn]; hold = C.load_jsonl("labels/heldout.jsonl")
R = "res/runs"; files = {}
for h in "ab":
    d = f"{R}/{st}_{tn}{h}_{var}"
    files.setdefault(mid, {})[h] = f"{d}/eval_mid_heldout.jsonl"
    for fp in glob.glob(f"{d}/ck_evals/eval_ck*_heldout.jsonl"): files.setdefault(int(fp.split("eval_ck")[1].split("_")[0]), {})[h] = fp
    files.setdefault(10**6, {})[h] = f"{d}/eval_end_heldout.jsonl"
for k in sorted(files):
    A, B = load(files[k].get("a", "")), load(files[k].get("b", ""))
    if not A or not B: continue
    per = {"shared": collections.defaultdict(list), "alien": collections.defaultdict(list)}
    for x in hold:
        t = x["t"][tn]; p = x["parent"]
        if not t["err"] or t["n"] < 4 or t["parent"] not in ("A", "B"): continue
        lab = tl.get(str(p)); Hs = H16.get(p)
        if lab is None or Hs is None: continue
        own, oth = (A, B) if t["parent"] == "A" else (B, A)
        if x["idx"] not in own or x["idx"] not in oth: continue
        g = "shared" if any(C.same(y, lab) for y in Hs["answers"]) else "alien"
        per[g][p].append((1.0 if C.same(a1(own[x["idx"]]), t["ans"]) else 0.0) - (1.0 if C.same(a1(oth[x["idx"]]), t["ans"]) else 0.0))
    rng = random.Random(0); out = []
    for g, d in per.items():
        P = list(d); f = lambda ps: sum(sum(d[q]) for q in ps) / sum(len(d[q]) for q in ps)
        bs = sorted(f([rng.choice(P) for _ in P]) for _ in range(1000))
        out.append(f"{g} {100*f(P):+.1f} [{100*bs[25]:+.1f}, {100*bs[974]:+.1f}]")
    print(f"{st} {tn} {var} step {'end' if k == 10**6 else k}: " + "  ".join(out))
