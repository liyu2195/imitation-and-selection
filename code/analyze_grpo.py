# What a GRPO run heard (Claude for Liang, 4 Dec 2026). Reads <run>/grpo/samples.jsonl (every visited row's 8 answers and rewards per step).
# For the label file's wrong rows: share visited, share heard during the run (some visit had a sample giving the label; such a group has
# non-zero reward variance unless all 8 hit), awakened rows (silent in the untrained student's 16 samples, heard during the run), the rate
# at which samples give the label by training phase, and the end-of-run greedy answer (kept) for heard vs never-heard rows.
import argparse, collections, gzip, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else {}
def jl(p):
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt") as f:
        for line in f:
            if line.strip(): yield json.loads(line)
def mean(v): return sum(v) / len(v) if v else None
def r4(x): return None if x is None else round(x, 4)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="comma-separated run folders"); ap.add_argument("--labels", required=True)
    ap.add_argument("--students_dir", required=True); ap.add_argument("--out", required=True); ap.add_argument("--bins", default="1,25,50,75,100,125,150")
    a = ap.parse_args()
    bins = [int(x) for x in a.bins.split(",")]; res = {}
    for rd in a.runs.split(","):
        run = os.path.basename(rd.rstrip("/")); st, f = run.split("_")[:2]
        sp = next((p for p in (os.path.join(rd, "grpo", "samples.jsonl"), os.path.join(rd, "grpo", "samples.jsonl.gz")) if os.path.exists(p)), None)
        if not sp: print("no samples for", run); continue
        L = load(os.path.join(a.labels, f"lab_{f}.jsonl")); H = load(os.path.join(a.students_dir, f"{st}_train16.jsonl"))
        ev = load(os.path.join(rd, "eval_end_train.jsonl"))
        W = {i for i, r in L.items() if r["kind"] == "wrong"}
        visits = collections.defaultdict(list); phase = collections.defaultdict(lambda: [0, 0]); allphase = collections.defaultdict(lambda: [0, 0])
        zero_var = [0, 0]; last = 0
        for x in jl(sp):
            i = x["idx"]; s = x["step"]; last = max(last, s)
            hits = [1 if C.same(ans, L[i]["label"]) else 0 for ans in x["a"]] if i in L else []
            b = max(k for k in range(len(bins)) if bins[k] <= s) if s >= bins[0] else 0
            if i in W:
                visits[i].append((s, sum(hits), len(hits))); phase[b][0] += sum(hits); phase[b][1] += len(hits)
            allphase[b][0] += sum(x["r"]); allphase[b][1] += len(x["r"])
            zero_var[0] += 1 if len(set(x["r"])) == 1 else 0; zero_var[1] += 1
        heard = {i for i, v in visits.items() if any(h > 0 for _, h, _ in v)}
        silent16 = {i for i in W if i in H and not any(C.same(y, L[i]["label"]) for y in H[i]["answers"])}
        kept = {i: C.same((ev.get(i) or {}).get("answers", [None])[0], L[i]["label"]) for i in W} if ev else {}
        if not W: print(os.path.basename(rd), "no wrong rows (gold file); skipped"); continue
        rr = dict(steps=last, wrong_rows=len(W), visited=len(visits), visited_share=r4(len(visits) / len(W)),
                  heard_during_run=len(heard), heard_share=r4(len(heard) / len(W)),
                  silent16=len(silent16), awakened=len(heard & silent16), awakened_share_of_silent=r4(len(heard & silent16) / max(1, len(silent16))),
                  label_rate_by_phase={f"{bins[b]}-": r4(v[0] / v[1]) for b, v in sorted(phase.items()) if v[1]},
                  reward_rate_by_phase={f"{bins[b]}-": r4(v[0] / v[1]) for b, v in sorted(allphase.items()) if v[1]},
                  zero_variance_groups=r4(zero_var[0] / max(1, zero_var[1])))
        if kept:
            for nm, S in (("heard", heard), ("visited_never_heard", set(visits) - heard), ("never_visited", W - set(visits)), ("awakened", heard & silent16)):
                rr[f"kept_{nm}"] = [r4(mean([kept[i] for i in S if i in kept])), len(S)]
            rr["kept_all"] = r4(mean(list(kept.values())))
        res[run] = rr; print(run, json.dumps(rr))
    json.dump(res, open(a.out, "w"), indent=1)

if __name__ == "__main__":
    main()
