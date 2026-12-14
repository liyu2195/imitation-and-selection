# The deficit on mastered rows: exposed minus start, exposed minus twin, exposed minus RL alone, and the label gap (Claude for Liang, 10 Dec 2026). Raw outputs only.
# Usage: python code/scar_stats.py --stage2 ms_q15_{f}_dsftQfull_s1_true450_s1 --out paper/res/scar_s1.json
#        (the seed-0 discovery runs: --stage2 ms_q15_{f}_dsftQfull_true450)
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

R = "res/runs"; OTHER = {"tQa": "tQb", "tQb": "tQa"}
def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else {}
def a1(x): return (x.get("answers") or [None])[0] if x else None
def kof(x, y): return sum(1 for a in (x or {}).get("answers", []) if C.same(a, y))

def ci(vals, B=1000, seed=20261210):
    rg = random.Random(seed); m = sum(vals) / len(vals)
    bt = sorted(sum(vals[rg.randrange(len(vals))] for _ in vals) / len(vals) for _ in range(B))
    return round(100 * m, 2), [round(100 * bt[int(0.025 * B)], 2), round(100 * bt[int(0.975 * B) - 1], 2)]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage2", required=True, help="run-name pattern with {f}"); ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default=None, help="10 Dec 2026, rank-128 control: run-name pattern of a reference Stage 2 (the rank-16 run of the same seed); "
                    "adds the paired difference and the ratio of the exposed-minus-twin gaps on the rows both cover")
    a = ap.parse_args()
    H = load("out/students/q15_train16.jsonl"); lab = {f: load(f"labels/lab_{f}.jsonl") for f in OTHER}
    snap = {f: load(f"{R}/{a.stage2.format(f=f)}/snap_end_contested16.jsonl") for f in OTHER}
    gre = {f: load(f"{R}/{a.stage2.format(f=f)}/eval_end_train.jsonl") for f in OTHER}
    clean = load(f"{R}/q15_gold_grpo2_lr1e-4b0steps450/eval_end_train.jsonl")
    known, alien = [], []
    for f in OTHER:
        o = OTHER[f]
        for i, r in lab[f].items():
            if r.get("kind") != "wrong" or i not in H or kof(H[i], r["label"]) > 0: continue   # alien wrong rows
            if i not in gre[f] or i not in gre[o]: continue
            alien.append(float(C.same(a1(gre[f][i]), r["label"])) - float(C.same(a1(gre[o][i]), r["label"])))
            if kof(H[i], r["gold"]) == 16 and i in snap[f] and i in snap[o] and i in clean:
                known.append(dict(i=i, f=f, se=kof(snap[f][i], r["gold"]) / 16, st=kof(snap[o][i], r["gold"]) / 16,
                                  ge=float(C.same(a1(gre[f][i]), r["gold"])), gc=float(C.same(a1(clean[i]), r["gold"]))))
    res = {"stage2": a.stage2, "known_rows": len(known), "alien_rows": len(alien),
           "exposed_truth_share_known": round(100 * sum(x["se"] for x in known) / len(known), 2),
           "twin_truth_share_known": round(100 * sum(x["st"] for x in known) / len(known), 2)}
    res["S1_exposed_minus_start"] = ci([x["se"] - 1.0 for x in known])
    res["S2_exposed_minus_twin"] = ci([x["se"] - x["st"] for x in known])
    res["S3_exposed_minus_clean_rl_greedy"] = ci([x["ge"] - x["gc"] for x in known])
    res["S4_label_gap_alien"] = ci(alien)
    if a.ref:
        rs = {f: load(f"{R}/{a.ref.format(f=f)}/snap_end_contested16.jsonl") for f in OTHER}
        P = [(x["se"] - x["st"], kof(rs[x["f"]][x["i"]], lab[x["f"]][x["i"]]["gold"]) / 16 - kof(rs[OTHER[x["f"]]][x["i"]], lab[x["f"]][x["i"]]["gold"]) / 16)
             for x in known if x["i"] in rs[x["f"]] and x["i"] in rs[OTHER[x["f"]]]]
        g, gr = sum(p[0] for p in P) / len(P), sum(p[1] for p in P) / len(P)
        res.update(ref=a.ref, ref_rows=len(P), R_gap_here=round(100 * g, 2), R_gap_ref=round(100 * gr, 2),
                   R_gap_here_minus_ref=ci([p[0] - p[1] for p in P]), R_ratio=round(g / gr, 3) if gr < 0 else None)
        res["R3"] = gr < 0 and g <= 0.5 * gr
    print(json.dumps(res, indent=1)); json.dump(res, open(a.out, "w"), indent=1)

if __name__ == "__main__":
    main()
