# The two halves of the crossover difference along an RL run (Claude for Liang, 4 Dec 2026): on siblings of shared-mistake parents, the
# exposed run's rate of the teacher's number (inheritance, against the untrained student) and the unexposed run's (correction).
# usage: python code/halves.py st tn "label:run_suffix:file" ...   (file relative to the run folder)
import collections, json, sys
sys.path.insert(0, "code"); import cot_common as C
def load(p): return {x["idx"]: x for x in C.load_jsonl(p)}
def a1(x): return (x.get("answers") or [None])[0] if x else None
def maj(xs):
    xs = [C.norm_num(x) for x in xs if x is not None]
    if not xs: return None
    c = collections.Counter(xs); top = max(c.values()); return next(x for x in xs if c[x] == top)
st, tn = sys.argv[1], sys.argv[2]
H16 = load(f"out/students/{st}_train16.jsonl"); tl = json.load(open("labels/labels_meta.json"))["teacher_label"][tn]
hold = C.load_jsonl("labels/heldout.jsonl"); S = load(f"res/runs/sib16_{st}/heldout16.jsonl")
for spec in sys.argv[3:]:
    label, var, f = spec.split(":")
    A = load(f"res/runs/{st}_{tn}a_{var}/{f}"); B = load(f"res/runs/{st}_{tn}b_{var}/{f}")
    e = u = un = n = 0
    for x in hold:
        t = x["t"][tn]; p = x["parent"]
        if not t["err"] or t["n"] < 4 or t["parent"] not in ("A", "B"): continue
        lab = tl.get(str(p)); Hs = H16.get(p)
        if lab is None or Hs is None or not any(C.same(y, lab) for y in Hs["answers"]): continue
        own, oth = (A, B) if t["parent"] == "A" else (B, A)
        if x["idx"] not in own or x["idx"] not in oth or x["idx"] not in S: continue
        e += C.same(a1(own[x["idx"]]), t["ans"]); u += C.same(a1(oth[x["idx"]]), t["ans"]); un += C.same(maj(S[x["idx"]]["answers"]), t["ans"]); n += 1
    print(f"{st} {tn} {label:>5}: n {n}  untrained {100*un/n:.1f}  exposed {100*e/n:.1f} ({100*(e-un)/n:+.1f})  unexposed {100*u/n:.1f} ({100*(u-un)/n:+.1f})  difference {100*(e-u)/n:+.1f}")
