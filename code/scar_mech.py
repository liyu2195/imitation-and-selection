# Where the scar sits and why verified RL leaves it (Claude for Liang, 10 Dec 2026). Raw outputs only.
# Rows: alien wrong rows the untrained student answered correctly in 16 of 16 tries (as code/scar_stats.py); exposed = the Stage-2
# run on the row's own file, twin = the run on the other file. Truth share = correct answers among 16 samples (T 0.8, top-p 0.95).
# Usage: python code/scar_mech.py --stage2 'ms_q15_{f}_dsftQfull_s1_true450_s1' --stage1 'q15_{f}_dsftQfull_s1/snap_s1_contested16.jsonl'
#          --redraw q15_untrained_redraw_s1/snap_contested16.jsonl --out paper/res/scar_mech_s1.json
#        seed 0: --stage2 'ms_q15_{f}_dsftQfull_true450' --stage1 'ms_snap_q15_{f}_dsftQfull/snap_s1_train16.jsonl'
import argparse, collections, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

R = "res/runs"; OTHER = {"tQa": "tQb", "tQb": "tQa"}
def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else {}
def a1(x): return (x.get("answers") or [None])[0] if x else None
def kof(x, y): return sum(1 for a in (x or {}).get("answers", []) if C.same(a, y))
def mean(v): v = list(v); return sum(v) / len(v) if v else None

def boot(rows, fn, B=2000, seed=20261210):
    rg = random.Random(seed); n = len(rows); full = fn(rows); bt = []
    for _ in range(B):
        v = fn([rows[rg.randrange(n)] for _ in range(n)])
        if v is not None: bt.append(v)
    bt.sort()
    return round(100 * full, 2), [round(100 * bt[int(0.025 * len(bt))], 2), round(100 * bt[int(0.975 * len(bt)) - 1], 2)]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage2", required=True); ap.add_argument("--stage1", required=True)
    ap.add_argument("--redraw", default=None); ap.add_argument("--out", required=True); a = ap.parse_args()
    H = load("out/students/q15_train16.jsonl"); lab = {f: load(f"labels/lab_{f}.jsonl") for f in OTHER}
    run = lambda f: a.stage2.format(f=f)
    snap = {f: load(f"{R}/{run(f)}/snap_end_contested16.jsonl") for f in OTHER}
    gre = {f: load(f"{R}/{run(f)}/eval_end_train.jsonl") for f in OTHER}
    s1 = {f: load(f"{R}/{a.stage1.format(f=f)}") for f in OTHER}
    clean = load(f"{R}/q15_gold_grpo2_lr1e-4b0steps450/eval_end_train.jsonl")
    red = load(f"{R}/{a.redraw}") if a.redraw else {}
    vis = {f: collections.defaultdict(list) for f in OTHER}
    for f in OTHER:
        sp = f"{R}/{run(f)}/grpo/samples.jsonl"
        if os.path.exists(sp):
            for x in C.load_jsonl(sp): vis[f][x["idx"]].append((x["step"], sum(1 for v in x["r"] if v > 0)))
    rows = []
    for f in OTHER:
        o = OTHER[f]
        for i, r in lab[f].items():   # the row set of code/scar_stats.py, plus a Stage-1 snapshot of the exposed model
            if r.get("kind") != "wrong" or i not in H or kof(H[i], r["label"]) > 0: continue
            if i not in gre[f] or i not in gre[o]: continue
            if kof(H[i], r["gold"]) == 16 and i in snap[f] and i in snap[o] and i in clean and i in s1[f]:
                g = r["gold"]
                rows.append(dict(q1=kof(s1[f][i], g), se=kof(snap[f][i], g) / 16, st=kof(snap[o][i], g) / 16,
                                 le=kof(snap[f][i], r["label"]) / 16, ur=kof(red[i], g) / 16 if i in red else None,
                                 ve=vis[f].get(i, []), vt=vis[o].get(i, [])))
    res = {"stage2": a.stage2, "stage1": a.stage1, "rows": len(rows),
           "exposed_truth_share": round(100 * mean(r["se"] for r in rows), 2), "twin_truth_share": round(100 * mean(r["st"] for r in rows), 2)}
    # dose-response on the exposed model's Stage-1 truth count
    for b in [(0, 0), (1, 3), (4, 7), (8, 16)]:
        S = [r for r in rows if b[0] <= r["q1"] <= b[1]]
        res[f"stage1_{b[0]}-{b[1]}of16"] = {"rows": len(S), "end_truth_share": round(100 * mean(r["se"] for r in S), 2) if S else None,
                                             "stuck_le_8of16": sum(r["se"] <= 0.5 for r in S), "end_label_share": round(100 * mean(r["le"] for r in S), 2) if S else None}
    def m1(s):
        z = [r["se"] for r in s if r["q1"] == 0]; h = [r["se"] for r in s if r["q1"] >= 4]
        return mean(z) - mean(h) if z and h else None
    n0 = sum(r["q1"] == 0 for r in rows)
    res["M1_q1_0_minus_q1_ge4"] = boot(rows, m1) if n0 >= 5 else None
    def m2(s):
        tot = sum(1 - r["se"] for r in s)
        return sum(1 - r["se"] for r in s if r["se"] <= 0.5) / tot if tot > 0 else None
    res["M2_deficit_share_rows_le_8of16"] = boot(rows, m2); res["rows_le_8of16"] = sum(r["se"] <= 0.5 for r in rows)
    # RL group outcomes before and after step 150 (exposed, twin, and the exposed rows that end at <= 8 of 16)
    def grp(key, lo, hi, S):
        G = [M for r in S for s, M in r[key] if lo <= s <= hi]
        return {"groups": len(G), "all_correct": round(100 * mean(M == 8 for M in G), 1), "all_wrong": round(100 * mean(M == 0 for M in G), 1),
                "mixed": round(100 * mean(0 < M < 8 for M in G), 1)} if G else {"groups": 0}
    low = [r for r in rows if r["se"] <= 0.5]
    for nm_, key, S in (("exposed", "ve", rows), ("twin", "vt", rows), ("exposed_rows_le_8of16", "ve", low)):
        res[f"groups_{nm_}_1_150"] = grp(key, 1, 150, S); res[f"groups_{nm_}_151_450"] = grp(key, 151, 450, S)
    # S1': exposed against the untrained student re-asked on the same rows (independent draw)
    U = [r for r in rows if r["ur"] is not None]
    if U:
        res["redraw_rows"] = len(U); res["untrained_redraw_truth_share"] = round(100 * mean(r["ur"] for r in U), 2)
        res["S1p_exposed_minus_redraw"] = boot(U, lambda s: mean(r["se"] - r["ur"] for r in s))
        res["twin_minus_redraw"] = boot(U, lambda s: mean(r["st"] - r["ur"] for r in s))
    print(json.dumps(res, indent=1)); json.dump(res, open(a.out, "w"), indent=1)

if __name__ == "__main__":
    main()
