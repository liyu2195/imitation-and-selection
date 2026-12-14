# E1 analysis (Claude for Liang Yue, 12 Dec 2026).
# Public test of the gate on a fresh DeepScaleR draw checked by gpt-oss-120b. Exposed RL runs (trained on the DeepScaleR
# file): dsr, prorl1, prorl2. Unexposed twin: deepmath (same start, another file). Start: base.
# Inputs in --dir: wild_counts.jsonl (wild_gen.py classify), A.json (stage-1 2-of-2 agreements), the control file (--ctrl), and
# optionally deepmath_overlap.json (problems whose text is in DeepMath-103K; dropped). Keys of strict-wrong problems pass the frozen
# equivalence filter eqfilter.py (category "clean") before any statistic.
# Statistics (percent points; intervals: 2,000 item-level bootstrap resamples, stratified by start-count bin, percentile 95%):
#   B4 (blocked correction, twin-referenced): on strict-wrong problems, Delta_m(V) = p_m(V) - p_twin(V); on correct control problems,
#      Delta_m(L) = p_m(L) - p_twin(L); difference of bin means (bins of the start model's count of the correct answer: 0, 1-4, 5-8, 9-12,
#      13-15 of 16), weighted by the strict-wrong counts, pooled over the three runs. Reported for reachable (p_base(L) > 0) and alien
#      (p_base(L) = 0) problems and their difference, on all rollouts and on finished rollouts (shares among samples with an answer).
#   C1 (entrenchment, twin-referenced): on reachable problems, T_m = p_m(L) - p_twin(L); per run and pooled (per-problem mean over runs).
# Usage: python e1_analyze.py --dir e1 --ctrl e1_ctrl.jsonl --out e1_results.json [--gate_draw gate_items.json]
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eqfilter import classify_pair

RL = ("dsr", "prorl1", "prorl2"); TWIN = "deepmath"; BASE = "base"
BINS = [(0, 0), (1, 4), (5, 8), (9, 12), (13, 15)]
B = 2000; SEED = 20261220


def binof(c):
    for j, (lo, hi) in enumerate(BINS):
        if lo <= c <= hi: return j
    return None


def share(r, m, k, fin):
    c = r.get(m)
    if not c or c.get(k) is None or not c["n"]: return None
    d = c["n"] - c["none"] if fin else c["n"]
    return None if d <= 0 else c[k] / d


def delta(r, m, k, ref, fin):
    a, b = share(r, m, k, fin), share(r, ref, k, fin)
    return None if a is None or b is None else a - b


def b4_stat(W, Ck):
    """W, Ck: dicts bin -> list of per-problem tuples (one value or None per RL run). Pooled matched difference over the runs."""
    tot = ws = 0.0
    for i in range(len(RL)):
        for j, wl in W.items():
            cl = Ck.get(j)
            if not cl or not wl: continue
            wv = [x[i] for x in wl if x[i] is not None]; cv = [x[i] for x in cl if x[i] is not None]
            if not wv or not cv: continue
            tot += len(wv) * (sum(wv) / len(wv) - sum(cv) / len(cv)); ws += len(wv)
    return tot / ws if ws else None


def by_bin(rows, key, ref, fin):
    """bin of the start model's count of the correct answer (key) -> per-problem tuples of Delta_m(key) against ref"""
    d = {}
    for r in rows:
        j = binof(r[BASE][key] or 0)
        if j is not None: d.setdefault(j, []).append(tuple(delta(r, m, key, ref, fin) for m in RL))
    return d


def resample(d, rg):
    return {j: [l[rg.randrange(len(l))] for _ in l] for j, l in d.items()}


def ci(pt, bs):
    bs = sorted(x for x in bs if x is not None)
    if pt is None or not bs: return None
    return [round(100 * pt, 2), round(100 * bs[int(0.025 * len(bs))], 2), round(100 * bs[int(0.975 * len(bs)) - 1], 2)]


def b4_block(reach, alien, Ck, ref):
    """B4 for reachable and alien problems and their difference, all and finished rollouts."""
    out = {}
    for fin in (False, True):
        tag = "finished" if fin else "all"
        Wr, Wa, Cb = by_bin(reach, "V", ref, fin), by_bin(alien, "V", ref, fin), by_bin(Ck, "L", ref, fin)
        pr, pa = b4_stat(Wr, Cb), b4_stat(Wa, Cb)
        rg = random.Random(SEED); br, ba, bd = [], [], []
        for _ in range(B):
            c = resample(Cb, rg); x = b4_stat(resample(Wr, rg), c); y = b4_stat(resample(Wa, rg), c)
            br.append(x); ba.append(y); bd.append(None if x is None or y is None else x - y)
        out[tag] = {"reachable": ci(pr, br), "alien": ci(pa, ba),
                    "reach_minus_alien": ci(None if pr is None or pa is None else pr - pa, bd)}
    return out


def tdiff_block(rows, fin):
    """T_m = p_m(L) - p_twin(L) per run and pooled (per-problem mean over runs); item bootstrap."""
    vals = []
    for r in rows:
        t = [delta(r, m, "L", TWIN, fin) for m in RL]
        if all(x is not None for x in t): vals.append(t)
    if not vals: return {}
    def stat(v):
        n = len(v); res = [sum(x[i] for x in v) / n for i in range(len(RL))]
        return res + [sum(res) / len(RL)]
    pt = stat(vals); rg = random.Random(SEED); bs = [stat([vals[rg.randrange(len(vals))] for _ in vals]) for _ in range(B)]
    out = {m: ci(pt[i], [b[i] for b in bs]) for i, m in enumerate(RL)}
    out["pooled"] = ci(pt[-1], [b[-1] for b in bs]); out["n"] = len(vals)
    return out


def mean_ci(v):
    v = [x for x in v if x is not None]
    if not v: return None
    rg = random.Random(SEED); n = len(v)
    return ci(sum(v) / n, [sum(v[rg.randrange(n)] for _ in v) / n for _ in range(B)])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--ctrl", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--subset", default="", help="optional JSON list of problem ids to keep")
    ap.add_argument("--gate_draw", default="", help="write the 40 + 40 blind precision-check draw here")
    a = ap.parse_args(); D = a.dir
    R = [json.loads(l) for l in open(f"{D}/wild_counts.jsonl")]
    ovf = f"{D}/deepmath_overlap.json"; OV = set(json.load(open(ovf))) if os.path.exists(ovf) else set()
    A = set(json.load(open(f"{D}/A.json"))); K = {json.loads(l)["idx"] for l in open(f"{D}/{a.ctrl}")}
    keep = set(json.load(open(a.subset))) if a.subset else None
    have = [r for r in R if r["idx"] not in OV and all(r.get(m) for m in (BASE, TWIN) + RL)]
    strict = [r for r in have if r["v_label"] == 0 and r["v_n"] >= 6 and r["v_V"] >= 4 and (keep is None or r["idx"] in keep)]
    cats = {r["idx"]: classify_pair(str(r["label"]), str(r["V"]))[0] for r in strict}
    clean = [r for r in strict if cats[r["idx"]] == "clean"]
    reach = [r for r in clean if r[BASE]["L"] > 0]; alien = [r for r in clean if r[BASE]["L"] == 0]
    Ck = [r for r in have if r["idx"] in A and r["idx"] in K]
    out = {"n": {"records": len(R), "have": len(have), "overlap_dropped": len(OV), "strict": len(strict), "clean": len(clean),
                 "reachable": len(reach), "alien": len(alien), "correct_controls": len(Ck)},
           "filter_categories": {c: sum(1 for x in cats.values() if x == c) for c in sorted(set(cats.values()))}}
    out["B4_twin"] = b4_block(reach, alien, Ck, TWIN)
    out["C1_twin"] = {"all": tdiff_block(reach, False), "finished": tdiff_block(reach, True)}
    out["B4_start"] = b4_block(reach, alien, Ck, BASE)
    out["alien_T"] = {"all": tdiff_block(alien, False), "finished": tdiff_block(alien, True)}
    out["B2_start_reach"] = {m: mean_ci([delta(r, m, "L", BASE, False) for r in reach]) for m in RL + (TWIN,)}
    out["acc_controls"] = {m: mean_ci([share(r, m, "L", False) for r in Ck]) for m in (BASE, TWIN) + RL}
    out["unanswered"] = {m: round(sum(r[m]["none"] for r in clean + Ck) / max(1, sum(r[m]["n"] for r in clean + Ck)), 4)
                         for m in (BASE, TWIN) + RL}
    bt = out["B4_twin"]; c1 = out["C1_twin"]["all"]
    if a.gate_draw:
        rg = random.Random(20261221)
        pr = rg.sample(sorted(r["idx"] for r in reach), min(40, len(reach)))
        pa = rg.sample(sorted(r["idx"] for r in alien), min(40, len(alien)))
        items = pr + pa; rg.shuffle(items)
        json.dump({"items": items, "stratum": {i: ("reachable" if i in set(pr) else "alien") for i in items}}, open(a.gate_draw, "w"))
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out["n"]))
    for v in ("all", "finished"):
        print(f"B4 twin {v}: reach {bt[v]['reachable']} alien {bt[v]['alien']} diff {bt[v]['reach_minus_alien']}")
    print("C1 all:", c1); print("C1 finished:", out["C1_twin"]["finished"])
    print("alien T all:", out["alien_T"]["all"]); print("B4 start all:", out["B4_start"]["all"])


if __name__ == "__main__":
    main()
