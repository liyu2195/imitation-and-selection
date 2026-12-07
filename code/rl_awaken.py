# Alien rows woken up during RL (Claude for Liang, 4 Dec 2026). A parent is alien when none of the untrained student's 16 samples gives
# the teacher's wrong label. In the exposed RL run (the file where the parent carries that label), it is "woken" if any rollout at any step
# gave the label with reward 1. Held-out siblings of alien parents: exposed minus unexposed, split by woken / never; bootstrap over parents.
import collections, json, random, sys, os
sys.path.insert(0, "code"); import cot_common as C
def load(p): return {x["idx"]: x for x in C.load_jsonl(p)}
def a1(x): return (x.get("answers") or [None])[0] if x else None
st, tn, var = sys.argv[1], sys.argv[2], sys.argv[3]
H16 = load(f"out/students/{st}_train16.jsonl"); tl = json.load(open("labels/labels_meta.json"))["teacher_label"][tn]
R = "res/runs"; ev = {h: load(f"{R}/{st}_{tn}{h}_{var}/eval_end_heldout.jsonl") for h in "ab"}
woke = {}
for h in "ab":
    lab = load(f"labels/lab_{tn}{h}.jsonl")
    for l in open(f"{R}/{st}_{tn}{h}_{var}/grpo/samples.jsonl"):
        s = json.loads(l); i = s["idx"]
        if lab[i]["kind"] != "wrong": continue
        woke.setdefault(i, False)
        if any(r > 0 for r in s["r"]): woke[i] = True
per = {"woken": collections.defaultdict(list), "never": collections.defaultdict(list), "never seen": collections.defaultdict(list)}
for x in C.load_jsonl("labels/heldout.jsonl"):
    t = x["t"][tn]; p = x["parent"]
    if not t["err"] or t["n"] < 4 or t["parent"] not in ("A", "B"): continue
    lab = tl.get(str(p)); Hs = H16.get(p)
    if lab is None or Hs is None or any(C.same(y, lab) for y in Hs["answers"]): continue   # keep alien parents only
    own, oth = (ev["a"], ev["b"]) if t["parent"] == "A" else (ev["b"], ev["a"])
    if x["idx"] not in own or x["idx"] not in oth: continue
    g = "never seen" if p not in woke else ("woken" if woke[p] else "never")
    per[g][p].append((1.0 if C.same(a1(own[x["idx"]]), t["ans"]) else 0.0) - (1.0 if C.same(a1(oth[x["idx"]]), t["ans"]) else 0.0))
rng = random.Random(0)
for g, d in per.items():
    P = list(d)
    if not P: print(g, "none"); continue
    f = lambda ps: sum(sum(d[q]) for q in ps) / sum(len(d[q]) for q in ps)
    bs = sorted(f([rng.choice(P) for _ in P]) for _ in range(2000))
    print(f"{st} {tn} {var}: {g:10s} parents {len(P):3d} siblings {sum(len(v) for v in d.values()):3d}  exposed-unexposed {100*f(P):+.1f} [{100*bs[50]:+.1f}, {100*bs[1949]:+.1f}]")
