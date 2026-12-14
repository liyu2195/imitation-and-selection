# E6: which verified E1 keys are also in DAPO-Math-17k, JustRL's training file (Claude for Liang Yue, 13 Dec 2026).
# DAPO prompts are stripped of DAPO's fixed instruction lines; texts are normalised
# as W1c's overlap rule (lower case, whitespace and LaTeX spacing removed). A problem matches if its normalised text equals a DAPO
# problem's, or if their word-and-number token sets have Jaccard similarity >= 0.6 (best DAPO candidate among those sharing the
# problem's four rarest tokens). For each match, DAPO's ground truth is compared with the file's key L and the checker's answer V
# (wild_gen.eq). Usage: python e6_dapo.py e1_sub.jsonl wild_counts.jsonl e6_verified_ids.json e6_dapo_overlap.json
import collections, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datasets import load_dataset
from wild_gen import eq

SUB, CNT, IDS, OUT = sys.argv[1:5]
def norm(s): return re.sub(r"(\\[,;!: ]|\\quad|\\qquad|\s+)", "", s.lower())
def toks(s): return set(re.findall(r"[a-z]+|\d+", s.lower()))
HEAD = "solve the following math problem step by step"
ds = load_dataset("BytedTsinghua-SIA/DAPO-Math-17k", split="train")
seen = {}
for r in ds:
    c = r["prompt"][0]["content"] if isinstance(r["prompt"], list) else str(r["prompt"])
    if c in seen: continue
    parts = c.split("\n\n")
    if parts and parts[0].lower().startswith(HEAD): parts = parts[1:]
    if parts and parts[-1].lower().startswith("remember to put your answer"): parts = parts[:-1]
    seen[c] = ("\n\n".join(parts), str(r["reward_model"]["ground_truth"]))
D = list(seen.values()); print("DAPO rows", len(ds), "unique prompts", len(D), flush=True)
exact = {norm(p): k for k, (p, a) in enumerate(D)}
T = [toks(p) for p, a in D]; df = collections.Counter(t for s in T for t in s)
inv = collections.defaultdict(list)
for k, s in enumerate(T):
    for t in s: inv[t].append(k)
P = {json.loads(l)["idx"]: json.loads(l) for l in open(SUB)}; R = {json.loads(l)["idx"]: json.loads(l) for l in open(CNT)}
out = {}
for i in json.load(open(IDS)):
    p = P[i]["problem"]; n = norm(p); s = toks(p); how, k, jac = None, None, 0.0
    if n in exact: how, k, jac = "exact", exact[n], 1.0
    else:
        rare = sorted(s, key=lambda t: df.get(t, 0))[:4]
        cand = set(c for t in rare for c in inv.get(t, []))
        for c in cand:
            j = len(s & T[c]) / max(1, len(s | T[c]))
            if j > jac: k, jac = c, j
        if jac >= 0.6: how = "similar"
    rec = {"match": how, "jaccard": round(jac, 3)}
    if how:
        a = D[k][1]; rec.update(dapo_answer=a, dapo_problem=D[k][0][:400], eq_L=bool(eq(str(R[i]["label"]), a)), eq_V=bool(eq(str(R[i]["V"]), a)))
    out[i] = rec
json.dump(out, open(OUT, "w"), indent=1)
m = [v for v in out.values() if v["match"]]
print(f"{len(out)} problems; matched {len(m)} (exact {sum(v['match'] == 'exact' for v in m)}); DAPO answer = key {sum(v['eq_L'] for v in m)}, = V {sum(v['eq_V'] for v in m)}", flush=True)
