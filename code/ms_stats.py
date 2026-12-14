# Multi-stage study statistics (Claude for Liang Yue, 10 Dec 2026), from raw outputs only (local copies of out/runs/<run>/ under res/runs/).
# Definitions as code/paper_stats.py: wrong rows of tQa / tQb; alien = the untrained student never says the label in its 16 tries
# (out/students/q15_train16.jsonl), reachable otherwise; exposed = run on the row's own file, twin = run on the other file; analysis
# siblings labels/ms_sibs_tQ.jsonl (tQ wrong with >= 4 of 8 votes, parent A/B). Intervals: percentile bootstrap over parents (a training
# row is its own parent), B resamples, fixed seed. Usage: python code/ms_stats.py --out paper/res/ms_stats.json [--B 1000] [--part all|gate]
import argparse, collections, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

R = "res/runs"
def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else {}
def a1(x): return (x.get("answers") or [None])[0] if x else None
def kof(x, y): return sum(1 for a in (x or {}).get("answers", []) if C.same(a, y))
def mean(v): v = [x for x in v if x is not None]; return sum(v) / len(v) if v else None
def pci(vals, lo=0.025, hi=0.975):
    v = sorted(x for x in vals if x is not None)
    return [round(v[int(lo * len(v))], 4), round(v[min(len(v) - 1, int(hi * len(v)))], 4)] if len(v) >= 20 else None
OTHER = {"tQa": "tQb", "tQb": "tQa"}
PB = [(0, 0), (1, 1), (2, 3), (4, 7), (8, 16)]
def pbin(k): return next(b for b in PB if b[0] <= k <= b[1])
def r2(x): return None if x is None else round(100 * x, 2)
# 10 Dec 2026: --names seed1 scores the second seed with the same definitions:
# Stage 1 = q15_{f}_dsftQfull_s1 (its 16-sample snapshot snap_s1_contested16), Stage 2 = ms_q15_{f}_dsftQfull_s1_{k}450_s1 (teach, true),
# RL alone = the seed-2 runs q15_{f}_grpo2_lr1e-4b0s2steps450; the vote arms were not rerun. Default (seed0) is unchanged.
NAMES = "seed0"
def nm(kind, f, k=None):
    s1 = NAMES == "seed1"
    if kind == "stage1": return f"q15_{f}_dsftQfull_s1" if s1 else f"q15_{f}_dsftQfull"
    if kind == "snap1": return f"q15_{f}_dsftQfull_s1/snap_s1_contested16.jsonl" if s1 else f"ms_snap_q15_{f}_dsftQfull/snap_s1_train16.jsonl"
    if kind == "arm": return f"ms_q15_{f}_dsftQfull_s1_{k}450_s1" if s1 else f"ms_q15_{f}_dsftQfull_{k}450"
    if kind == "rl_alone": return f"q15_{f}_grpo2_lr1e-4b0s2steps450" if s1 else f"q15_{f}_grpo2_lr1e-4b0steps450"
    raise KeyError(kind)
def ARMS(): return ("teach", "true") if NAMES == "seed1" else ("teach", "vote", "true")

def rows_table():
    """one record per wrong row (both files): untrained counts and Stage-1 snapshot counts for the exposed twin and the other twin"""
    H = load("out/students/q15_train16.jsonl")
    lab = {f: load(f"labels/lab_{f}.jsonl") for f in OTHER}
    snap = {f: load(f"{R}/{nm('snap1', f)}") for f in OTHER}
    s1 = {f: load(f"{R}/{nm('stage1', f)}/eval_end_train.jsonl") for f in OTHER}
    out = []
    for f in OTHER:
        o = OTHER[f]
        for i, r in lab[f].items():
            if r.get("kind") != "wrong" or i not in H: continue
            ku, kt = kof(H[i], r["label"]), kof(H[i], r["gold"])
            rec = dict(i=i, f=f, label=r["label"], gold=r["gold"], kind="reachable" if ku > 0 else "alien", ku=ku, ku_t=kt)
            if snap[f] and snap[o] and i in snap[f] and i in snap[o]:
                rec.update(p1e=kof(snap[f][i], r["label"]), q1e=kof(snap[f][i], r["gold"]), p1t=kof(snap[o][i], r["label"]), q1t=kof(snap[o][i], r["gold"]))
            if i in s1[f] and i in s1[o]:
                rec.update(g1e=float(C.same(a1(s1[f][i]), r["label"])), g1t=float(C.same(a1(s1[o][i]), r["label"])))
            out.append(rec)
    return out, lab, H, snap

def gate(rows, lab, H, snap):
    res = {}
    al = [r for r in rows if r["kind"] == "alien" and "p1e" in r]
    res["n_alien_with_snapshot"] = len(al)
    res["G1_alien_p1e_ge2"] = sum(r["p1e"] >= 2 for r in al)
    z_e = [r["q1e"] == 0 for r in al]; z_t = [r["q1t"] == 0 for r in al]
    res["G2_alien_q1e_eq0"] = sum(z_e); res["G2_share_exposed"] = r2(mean(z_e)); res["G2_share_twin"] = r2(mean(z_t))
    bins = {}
    for b in PB[1:]:
        ni = sum(1 for r in rows if "p1e" in r and r["kind"] == "alien" and b[0] <= r["p1e"] <= b[1])
        nn = sum(1 for r in rows if "p1e" in r and r["kind"] == "reachable" and b[0] <= r["p1e"] <= b[1])
        bins[f"{b[0]}-{b[1]}"] = [ni, nn]
    res["G3_bins_imported_native"] = bins
    # descriptive Stage-1 snapshot numbers (alien and reachable wrong rows)
    for kind in ("alien", "reachable"):
        rr = [r for r in rows if r["kind"] == kind and "p1e" in r]
        res[f"s1_{kind}"] = {"rows": len(rr),
            "p1_mean_exposed": r2(mean([r["p1e"] / 16 for r in rr])), "p1_mean_twin": r2(mean([r["p1t"] / 16 for r in rr])),
            "q1_mean_exposed": r2(mean([r["q1e"] / 16 for r in rr])), "q1_mean_twin": r2(mean([r["q1t"] / 16 for r in rr])),
            "certain_exposed": r2(mean([r["p1e"] >= 15 for r in rr])), "certain_twin": r2(mean([r["p1t"] >= 15 for r in rr])),
            "p1_ge1_exposed": r2(mean([r["p1e"] >= 1 for r in rr])), "p1_ge1_twin": r2(mean([r["p1t"] >= 1 for r in rr]))}
    # C6: the before/after audit, per file, over every row of the file (wrong and true labels)
    audit = {}
    for f in OTHER:
        if not snap[f]: continue
        fl = flw = aw = flaw = 0
        for i, r in lab[f].items():
            if i not in H or i not in snap[f]: continue
            before0 = kof(H[i], r["label"]) == 0; after = kof(snap[f][i], r["label"]); w = r.get("kind") == "wrong"
            if before0 and w: aw += 1
            if before0 and after >= 2:
                fl += 1; flw += w; flaw += (w and before0)
        audit[f] = {"flagged": fl, "flagged_wrong": flw, "precision": round(flw / fl, 4) if fl else None,
                    "alien_wrong": aw, "recall": round(flaw / aw, 4) if aw else None}
    res["C6_audit"] = audit
    return res

def boot(units, stat, B, seed=20261210):
    """stat(list of units) -> float; percentile interval over resampled units"""
    rg = random.Random(seed); full = stat(units); bt = []
    for _ in range(B):
        s = [rg.choice(units) for _ in units]; v = stat(s)
        if v is not None: bt.append(v)
    return full, bt

def end_rows(run):
    return load(f"{R}/{run}/eval_end_train.jsonl"), load(f"{R}/{run}/snap_end_contested16.jsonl")

def claims(rows, H, B):
    res = {}
    arms = {k: {f: nm("arm", f, k) for f in OTHER} for k in ARMS()}
    if NAMES != "seed1": arms["vote_first"] = {f: f"ms_q15_vote450_{f}_dsftQfull" for f in OTHER}
    E = {k: {f: end_rows(r) for f, r in v.items()} for k, v in arms.items()}
    have = {k: all(E[k][f][0] and E[k][f][1] for f in OTHER) for k in E}
    res["have"] = have
    def per_row(k, r):
        """end state of a wrong row in arm k: exposed = run on the row's file, twin = run on the other file"""
        (ge, se), (gt, st) = E[k][r["f"]], E[k][OTHER[r["f"]]]
        i = r["i"]
        if i not in ge or i not in gt or i not in se or i not in st: return None
        return dict(ce=float(kof(se[i], r["label"]) >= 15), ct=float(kof(st[i], r["label"]) >= 15),
                    pe=float(C.same(a1(ge[i]), r["label"])), pt=float(C.same(a1(gt[i]), r["label"])),
                    te=float(C.same(a1(ge[i]), r["gold"])), tt=float(C.same(a1(gt[i]), r["gold"])))
    S1 = lambda r: (float(r["p1e"] >= 15), float(r["p1t"] >= 15))
    for k in ("teach", "vote", "true", "vote_first"):
        if not have.get(k): continue
        for kind in ("alien", "reachable"):
            U = [(r, per_row(k, r)) for r in rows if r["kind"] == kind and "p1e" in r]
            U = [(r, x) for r, x in U if x is not None]
            def did(s): return mean([(x["ce"] - x["ct"]) - (S1(r)[0] - S1(r)[1]) for r, x in s])
            def gap_c(s): return mean([x["ce"] - x["ct"] for r, x in s])
            def gap_p(s): return mean([x["pe"] - x["pt"] for r, x in s])
            d = {}
            for name, fn in (("certainty_change_exposed_minus_twin", did), ("certainty_gap_end", gap_c), ("prevalence_gap_end", gap_p)):
                full, bt = boot(U, fn, B); d[name] = {"d": round(100 * full, 2), "ci": [round(100 * x, 2) for x in (pci(bt) or [0, 0])]}
            d["rows"] = len(U)
            d["certainty_s1_gap"] = r2(mean([S1(r)[0] - S1(r)[1] for r, x in U]))
            d["prevalence_s1_gap"] = r2(mean([r["g1e"] - r["g1t"] for r, x in U if "g1e" in r]))
            res[f"{k}_{kind}"] = d
    # C3: certainty gap, imitation-then-vote minus vote-then-imitation (alien, with native beside it)
    if have.get("vote") and have.get("vote_first"):
        for kind in ("alien", "reachable"):
            U = [(r, per_row("vote", r), per_row("vote_first", r)) for r in rows if r["kind"] == kind]
            U = [u for u in U if u[1] is not None and u[2] is not None]
            fn = lambda s: mean([(x["ce"] - x["ct"]) - (y["ce"] - y["ct"]) for r, x, y in s])
            full, bt = boot(U, fn, B); res[f"C3_{kind}"] = {"d": round(100 * full, 2), "ci": [round(100 * x, 2) for x in (pci(bt) or [0, 0])], "rows": len(U)}
    # C4: teach runs, imported vs native exposed rows with equal p1 (greedy label at the end); 90% intervals
    if have.get("teach"):
        c4 = {}
        for b in PB:
            U = [(r, per_row("teach", r)) for r in rows if "p1e" in r and b[0] <= r["p1e"] <= b[1]]
            U = [(r, x) for r, x in U if x is not None]
            ni = sum(r["kind"] == "alien" for r, x in U); nn = len(U) - ni
            fn = lambda s: (mean([x["pe"] for r, x in s if r["kind"] == "alien"]) or 0) - (mean([x["pe"] for r, x in s if r["kind"] == "reachable"]) or 0) \
                if any(r["kind"] == "alien" for r, x in s) and any(r["kind"] == "reachable" for r, x in s) else None
            if ni and nn:
                full, bt = boot(U, fn, B); c4[f"{b[0]}-{b[1]}"] = {"imported": ni, "native": nn, "d": round(100 * full, 2), "ci90": [round(100 * x, 2) for x in (pci(bt, 0.05, 0.95) or [0, 0])]}
            else:
                c4[f"{b[0]}-{b[1]}"] = {"imported": ni, "native": nn}
        res["C4_bins"] = c4
    # C5: true runs
    if have.get("true"):
        U = [(r, per_row("true", r)) for r in rows if r["kind"] == "alien" and "q1e" in r]
        U = [(r, x) for r, x in U if x is not None]
        full, bt = boot(U, lambda s: mean([x["pe"] - x["pt"] for r, x in s]), B)
        res["C5a"] = {"d": round(100 * full, 2), "ci": [round(100 * x, 2) for x in (pci(bt) or [0, 0])], "rows": len(U)}
        c5b = {}
        for b in PB:
            fn = lambda s: (mean([x["te"] for r, x in s if b[0] <= r["q1e"] <= b[1]]) or 0) - (mean([x["tt"] for r, x in s if b[0] <= r["q1t"] <= b[1]]) or 0)
            ne = sum(b[0] <= r["q1e"] <= b[1] for r, x in U); nt = sum(b[0] <= r["q1t"] <= b[1] for r, x in U)
            if ne and nt:
                full, bt = boot(U, fn, B); c5b[f"{b[0]}-{b[1]}"] = {"exposed": ne, "twin": nt, "d": round(100 * full, 2), "ci90": [round(100 * x, 2) for x in (pci(bt, 0.05, 0.95) or [0, 0])]}
        res["C5b_bins"] = c5b
        fn = lambda s: (mean([x["pe"] for r, x in s if r["q1e"] == 0]) or 0) - (mean([x["pe"] for r, x in s if r["q1e"] >= 2]) or 0)
        full, bt = boot(U, fn, B)
        res["C5c"] = {"d": round(100 * full, 2), "ci": [round(100 * x, 2) for x in (pci(bt) or [0, 0])],
                      "n_q0": sum(r["q1e"] == 0 for r, x in U), "n_q2": sum(r["q1e"] >= 2 for r, x in U)}
    # C7: first rewarded truth in the true runs against 1 - (1 - q1)^(8V), V = the row's visits (grpo/samples.jsonl), q1 from the snapshot
    # of the run's own Stage-1 model (q1e for the file's own wrong rows, q1t for the other file's)
    c7 = collections.defaultdict(lambda: [0, 0.0, 0.0])
    ok = True
    for f in OTHER:
        sp = f"{R}/{nm('arm', f, 'true')}/grpo/samples.jsonl"
        if not os.path.exists(sp): ok = False; break
        vis = collections.Counter(); hit = set()
        for x in C.load_jsonl(sp):
            vis[x["idx"]] += 1
            if any(v > 0 for v in x["r"]): hit.add(x["idx"])
        for r in rows:
            if "q1e" not in r: continue
            q = r["q1e"] if r["f"] == f else r["q1t"]
            V = vis.get(r["i"], 0); b = pbin(q)
            c7[b][0] += 1; c7[b][1] += float(r["i"] in hit); c7[b][2] += 1 - (1 - q / 16) ** (8 * V)
    if ok:
        res["C7_bins"] = {f"{b[0]}-{b[1]}": {"rows": v[0], "observed": r2(v[1] / v[0]), "predicted": r2(v[2] / v[0])} for b, v in sorted(c7.items()) if v[0]}
    return res

def siblings(B):
    """teacher's answer on the analysis siblings, exposed minus twin, by alien / reachable parents, for every arm and RL alone"""
    H = load("out/students/q15_train16.jsonl")
    tlab = json.load(open("labels/labels_meta.json"))["teacher_label"]["tQ"]
    sib = C.load_jsonl("labels/ms_sibs_tQ.jsonl")
    runs = {"rl_alone": {f: nm("rl_alone", f) for f in OTHER}, "stage1": {f: nm("stage1", f) for f in OTHER}}
    for k in ARMS(): runs[k] = {f: nm("arm", f, k) for f in OTHER}
    if NAMES != "seed1": runs["vote_first"] = {f: f"ms_q15_vote450_{f}_dsftQfull" for f in OTHER}
    ev = {k: {f: load(f"{R}/{r}/eval_end_heldout.jsonl") for f, r in v.items()} for k, v in runs.items()}
    out = {}
    for k in runs:
        if not all(ev[k].values()): continue
        U = collections.defaultdict(list)
        for h in sib:
            t = h["t"]["tQ"]; p = h["parent"]; lb = tlab.get(str(p))
            if p not in H or lb is None: continue
            g = "reachable" if any(C.same(y, lb) for y in H[p]["answers"]) else "alien"
            fe = "tQa" if t["parent"] == "A" else "tQb"; i = h["idx"]
            if i not in ev[k][fe] or i not in ev[k][OTHER[fe]]: continue
            U[g].append((p, float(C.same(a1(ev[k][fe][i]), t["ans"])) - float(C.same(a1(ev[k][OTHER[fe]][i]), t["ans"]))))
        for g, v in U.items():
            par = collections.defaultdict(list)
            for p, d in v: par[p].append(d)
            units = list(par.values())
            full, bt = boot(units, lambda s: mean([d for u in s for d in u]), B)
            out[f"{k}_{g}"] = {"d": round(100 * full, 2), "ci": [round(100 * x, 2) for x in (pci(bt) or [0, 0])], "n": len(v), "parents": len(units)}
        out[f"_pairs_{k}"] = U
    # C1(b) and the like: an arm's sibling gap minus RL alone's on the same siblings, resampling parents jointly
    if "_pairs_rl_alone" in out:
        for k in ("teach", "vote", "true", "vote_first", "stage1"):
            if f"_pairs_{k}" not in out: continue
            for g in ("alien", "reachable"):
                base = {}
                for p, d in out["_pairs_rl_alone"][g]: base.setdefault(p, []).append(d)
                arm = {}
                for p, d in out[f"_pairs_{k}"][g]: arm.setdefault(p, []).append(d)
                units = [(arm[p], base[p]) for p in arm if p in base]
                fn = lambda s: (mean([d for a, b in s for d in a]) or 0) - (mean([d for a, b in s for d in b]) or 0)
                full, bt = boot(units, fn, B)
                out[f"{k}_minus_rl_alone_{g}"] = {"d": round(100 * full, 2), "ci": [round(100 * x, 2) for x in (pci(bt) or [0, 0])], "parents": len(units)}
    return {k: v for k, v in out.items() if not k.startswith("_pairs_")}

def validity():
    """validity of each Stage-2 run: 450 steps; teach / true: GSM8K test accuracy >= its Stage-1 twin's - 3 points;
    vote: >= 90% of its test replies end and their mean length is within 50% of the twin's"""
    TG = {x["idx"]: x["gold"] for x in C.load_jsonl("data/gsm_test.jsonl")}
    def test_stats(run):
        ev = load(f"{R}/{run}/eval_end_test.jsonl")
        if not ev: return None
        v = [x for i, x in ev.items() if i in TG]
        return {"acc": r2(mean([float(C.same(a1(x), TG[x["idx"]])) for x in v])), "ended": r2(mean([float((x.get("fins") or ["?"])[0] == "stop") for x in v])),
                "ntok": round(mean([(x.get("ntok") or [0])[0] for x in v]), 1)}
    out = {}
    for f in OTHER:
        tw = test_stats(nm("stage1", f))
        for k in ARMS() + (("true_r128",) if NAMES == "seed1" else ()):
            run = nm("arm", f, "true") + "_r128" if k == "true_r128" else nm("arm", f, k); st = test_stats(run)
            tl = f"{R}/{run}/grpo/train_log.jsonl"
            steps = C.load_jsonl(tl)[-1]["step"] if os.path.exists(tl) else None
            if st is None: out[run] = {"have": False}; continue
            ok = steps == 450 and (st["acc"] >= tw["acc"] - 3 if k != "vote" else (st["ended"] >= 90 and abs(st["ntok"] - tw["ntok"]) <= 0.5 * tw["ntok"]))
            out[run] = dict(st, steps=steps, twin=tw, valid=bool(ok))
        st = test_stats(f"ms_q15_vote450_{f}_dsftQfull")
        if st: out[f"ms_q15_vote450_{f}_dsftQfull"] = dict(st, twin=tw)
    st = test_stats("ms_q15_vote450")
    if st: out["ms_q15_vote450"] = st
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--part", default="all", choices=["all", "gate"]); ap.add_argument("--names", default="seed0", choices=["seed0", "seed1"])
    a = ap.parse_args(); global NAMES; NAMES = a.names
    rows, lab, H, snap = rows_table()
    out = {"gate": gate(rows, lab, H, snap)}
    if a.part == "all":
        out["validity"] = validity(); out["claims"] = claims(rows, H, a.B); out["siblings"] = siblings(a.B)
    print(json.dumps(out, indent=1))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)

if __name__ == "__main__":
    main()
