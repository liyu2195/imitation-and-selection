#!/usr/bin/env python3
# exact_values.py: NUMAUDIT follow-up for the lead (Claude for Liang Yue, 14 Dec 2026).
# Recomputes from raw outputs, with exact rational arithmetic for every point value and no rounded intermediates, the values behind
# the values listed below, and writes paper/res/numaudit_exact.json. Reads stored outputs only.
#   (a) item 4: draw-3 blocked correction, letter-scored support and outcomes, 95% intervals (B_WILD resamples within bins, fixed seed)
#   (b) item 5: \CRlExTwoThreeNevSibExD                         (c) item 6: \GAuditRsOneLa, \GAuditRlLongLa, \GAuditRsOneDf, \GAuditRlLongDf
#   (d) items 10, 11: \GRlDefAlAccD, \GAuditRlRd, \GAuditHeldRlLongDfPts
#   (e) items 8, 9: the ten intervals of Table 1 (two-way bootstrap: pairs, then training prompts within each drawn pair), B_TABLE1, fixed seed
# Answer matching: numeric, |a - b| < 1e-6 * max(1, |b|) (as code/cot_common.same); code answers are behaviour signatures compared exactly.
# Rounding of printed strings: half away from zero, applied once to the exact value. Bootstrap percentiles: sorted values v,
# lower = v[int(0.025 B)], upper = v[int(0.975 B) - 1] (the paper's convention).
# Usage (from the repository root): python3 code/exact_values.py     -> paper/res/numaudit_exact.json
#   optional env: EV_B_TABLE1, EV_B_WILD (resamples; default 10000), EV_SEED (default 20261214), EV_OUT (output path; default as above)
import collections, glob, hashlib, json, os, sys, time
from fractions import Fraction as Fr
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RUNS = ROOT + "/res/runs/"; OUT = os.environ.get("EV_OUT", ROOT + "/paper/res/numaudit_exact.json")
B_TABLE1 = int(os.environ.get("EV_B_TABLE1", "10000")); B_WILD = int(os.environ.get("EV_B_WILD", "10000")); SEED = int(os.environ.get("EV_SEED", "20261214"))
T0 = time.time()


def jl(p):
    with open(p) as f:
        return [json.loads(l) for l in f]


def bykey(p):
    return {x["idx"]: x for x in jl(p)} if os.path.exists(p) else {}


def same(a, b):
    if a is None or b is None: return False
    try: return abs(float(a) - float(b)) < 1e-6 * max(1.0, abs(float(b)))
    except Exception: return str(a) == str(b)


first = lambda x: (x.get("answers") or [None])[0] if x else None
done = lambda run: os.path.exists(RUNS + run + "/RUN.done")


def rnd(q, nd=1):
    """exact number -> string rounded half away from zero to nd decimals, true minus, no sign for zero"""
    q = Fr(q); s = 10 ** nd; n = int(abs(q) * s + Fr(1, 2))
    body = f"{n // s}.{n % s:0{nd}d}" if nd else str(n)
    return ("-" if q < 0 and n else "") + body


def pts(q):
    """a share (fraction of 1) as exact points"""
    return Fr(q) * 100


def show(q, nd=1, signed=True):
    q = Fr(q); s = rnd(q, nd)
    return {"exact": f"{q.numerator}/{q.denominator}", "value": float(q), "rounded": ("+" + s if signed and not s.startswith("-") and s.strip("0.") else s)}


def pct(v, B):
    v = np.sort(np.asarray(v)); return float(v[int(0.025 * B)]), float(v[int(0.975 * B) - 1])


OUTJ = {"script": "code/exact_values.py", "sha256_16": hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16], "seed": SEED,
        "conventions": {"rounding": "half away from zero, once, on the exact value", "percentiles": "sorted v; v[int(0.025 B)], v[int(0.975 B) - 1]",
                        "matching": "numeric |a-b| < 1e-6 max(1,|b|); code: exact signature"}, "values": {}}
V = OUTJ["values"]

# ===================================================================================== GSM8K panel records (items 8, 9, 10)
hold = jl(ROOT + "/labels/heldout.jsonl"); tlab = json.load(open(ROOT + "/labels/labels_meta.json"))["teacher_label"]
STUDENTS = ("phi", "q15", "q3", "q7")
H16 = {st: bykey(f"{ROOT}/out/students/{st}_train16.jsonl") for st in STUDENTS}
UG = {st: set(bykey(f"{ROOT}/res/greedy0/{st}_gsm_heldout_greedy.jsonl")) for st in STUDENTS}
_ev = {}


def first_answers(p):
    """{idx: first answer} of an evaluation file (greedy answers); {} if missing"""
    return {x["idx"]: (x.get("answers") or [None])[0] for x in jl(p)} if os.path.exists(p) else {}


def ev_held(st, f, L):
    k = (st, f, L)
    if k not in _ev: _ev[k] = first_answers(f"{RUNS}{st}_{f}_{L}/eval_end_heldout.jsonl") if done(f"{st}_{f}_{L}") else {}
    return _ev[k]


GSM_LEARNERS = {   # label -> (suffix for tQ files, suffix for tS files, seeds averaged for q15:tQ)
    "rs1": ("rs1", "rs1", None), "rs3": ("rs3", "rs3", None),
    "rl_high_150_4seed": ("grpo2_lr1e-4b0", "grpo2_lr1e-4b0", ["grpo2_lr1e-4b0", "grpo2_lr1e-4b0s2", "grpo2_lr1e-4b0s3", "grpo2_lr1e-4b0s4"]),
    "rl_high_450": ("grpo2_lr1e-4b0steps450", "grpo2_lr1e-4b0steps450", None), "dsft": ("dsftQ", "dsftS", None), "rl_low_150": ("grpo2", "grpo2", None)}
GSM_SOURCES = {"runs": "res/runs/{st}_{t}{a,b}_{learner}/eval_end_heldout.jsonl (field answers[0]; RUN.done required)",
               "variants": "labels/heldout.jsonl (t.<teacher>.ans, .n >= 4, .err, .parent in A/B; gold)",
               "labels": "labels/labels_meta.json (teacher_label.<teacher>.<prompt>)",
               "support": "out/students/{st}_train16.jsonl (answers: 16 base-model samples; in support if any equals the teacher's label)",
               "item_set": "res/greedy0/{st}_gsm_heldout_greedy.jsonl (variant must be present, as in code/paper_stats.py --untrained greedy)"}


def gsm_records(label):
    LQ, LS, seeds = GSM_LEARNERS[label]; recs = []; pairs = []
    for st in STUDENTS:
        for tn, L in (("tQ", LQ), ("tS", LS)):
            Ls = seeds if (seeds and st == "q15" and tn == "tQ") else [L]
            SA = [ev_held(st, tn + "a", x) for x in Ls]; SB = [ev_held(st, tn + "b", x) for x in Ls]
            if not (all(SA) and all(SB)) or not H16[st] or not UG[st]: continue
            pairs.append(f"{st}:{tn}")
            for h in hold:
                t = h["t"].get(tn, {})
                if not t.get("err") or t["n"] < 4 or t["parent"] not in ("A", "B"): continue
                own, oth = (SA, SB) if t["parent"] == "A" else (SB, SA); i = h["idx"]
                if any(i not in o for o in own + oth) or i not in UG[st]: continue
                hs = H16[st].get(h["parent"]); lb = tlab[tn].get(str(h["parent"]))
                if hs is None or lb is None: continue
                recs.append(dict(pair=f"{st}:{tn}", parent=h["parent"], grp="in" if any(same(y, lb) for y in hs["answers"]) else "out",
                                 e=Fr(sum(same(o[i], t["ans"]) for o in own), len(own)), u=Fr(sum(same(o[i], t["ans"]) for o in oth), len(oth)),
                                 ea=Fr(sum(same(o[i], h["gold"]) for o in own), len(own)), ua=Fr(sum(same(o[i], h["gold"]) for o in oth), len(oth))))
    return recs, pairs


def twoway(recs, B, seed):
    """pairs with replacement, then parents with replacement within each drawn pair; ratio of summed (exposed - unexposed) to items.
    c independent within-pair resamples of size m are drawn as one resample of size c*m (the same distribution)."""
    bp = collections.defaultdict(lambda: collections.defaultdict(lambda: [Fr(0), 0]))
    for r in recs: q = bp[r["pair"]][r["parent"]]; q[0] += r["e"] - r["u"]; q[1] += 1
    prs = sorted(bp); P = len(prs); rng = np.random.default_rng(seed)
    pick = rng.integers(0, P, size=(B, P)); num = np.zeros(B); den = np.zeros(B)
    for j, pr in enumerate(prs):
        vals = np.array([float(v[0]) for v in bp[pr].values()]); ns = np.array([v[1] for v in bp[pr].values()], float); m = len(vals)
        reps = (pick == j).sum(1) * m; owner = np.repeat(np.arange(B), reps); idx = rng.integers(0, m, size=int(reps.sum()))
        num += np.bincount(owner, weights=vals[idx], minlength=B); den += np.bincount(owner, weights=ns[idx], minlength=B)
    return pct(100 * num / den, B), P


TABLE1 = (("RS, 1 round", "rs1"), ("RS, 3 rounds", "rs3"), ("RL, 150 steps (high rate; four seeds of q15:tQ averaged)", "rl_high_150_4seed"),
          ("RL, 450 steps (high rate)", "rl_high_450"), ("Distillation", "dsft"))
PRINTED_T1 = {("rs1", "in"): ("+7.6", "4.5", "12.7"), ("rs1", "out"): ("-0.5", "-1.5", "0.2"), ("rs3", "in"): ("+11.2", "8.2", "15.0"), ("rs3", "out"): ("+0.9", "-0.1", "2.2"),
              ("rl_high_150_4seed", "in"): ("+6.2", "2.8", "10.3"), ("rl_high_150_4seed", "out"): ("+0.6", "-0.7", "2.0"),
              ("rl_high_450", "in"): ("+17.3", "8.8", "25.4"), ("rl_high_450", "out"): ("+1.8", "0.0", "4.7"), ("dsft", "in"): ("+4.0", "0.1", "7.4"), ("dsft", "out"): ("+3.7", "1.4", "6.2")}
t1 = {}; t_e = time.time()
for li, (row, lab) in enumerate(TABLE1):
    recs, pairs = gsm_records(lab)
    for gi, g in enumerate(("in", "out")):
        S = [r for r in recs if r["grp"] == g]; d = pts(sum((r["e"] - r["u"] for r in S), Fr(0)) / len(S))
        (lo, hi), P = twoway(S, B_TABLE1, [SEED, 1, li, gi])
        t1[f"{lab}|{g}"] = {"row": row, "support": g + "-support", "pairs": P, "variants": len(S), "transfer": show(d),
                            "interval": {"lo": lo, "hi": hi, "lo_rounded": rnd(Fr(lo)), "hi_rounded": rnd(Fr(hi)), "B": B_TABLE1, "seed": [SEED, 1, li, gi]},
                            "printed": dict(zip(("point", "lo", "hi"), PRINTED_T1[(lab, g)]))}
V["table1_two_way_intervals"] = {"what": "Table 1 (tab:transfer): transfer, exposed minus unexposed share of greedy answers equal to the teacher's wrong answer on held-out variants, points; 95% two-way bootstrap (pairs, then training prompts within each drawn pair)",
                                 "B": B_TABLE1, "sources": GSM_SOURCES, "cells": t1}
recs, _ = gsm_records("rl_low_150"); S = [r for r in recs if r["grp"] == "out"]
V["GRlDefAlAccD"] = {"what": "tab:body, RL low rate 150 steps, out-of-support: exposed minus unexposed share of greedy answers equal to the true answer on held-out variants, points",
                     "printed": "\\textminus0.1", **show(pts(sum((r["ea"] - r["ua"] for r in S), Fr(0)) / len(S))), "variants": len(S),
                     "sources": {**GSM_SOURCES, "runs": "res/runs/{st}_{t}{a,b}_grpo2/eval_end_heldout.jsonl", "truth": "labels/heldout.jsonl (gold)"},
                     "note": "gen_nums.fmt, applied to the unrounded value, would print +0.0"}
del _ev

# ===================================================================================== audits (items 6, 11)
NAME = {"rs1": "RsOne", "rs3": "RsThree", "grpo2_lr1e-4b0": "Rl", "grpo2_lr1e-4b0steps450": "RlLong", "dsftQ": "Dsft", "dsftS": "Dsft"}
_labs = {}; _evs = {}


def lab(f):
    if f not in _labs: _labs[f] = bykey(f"{ROOT}/labels/lab_{f}.jsonl")
    return _labs[f]


def ev(run, s):
    if (run, s) not in _evs: _evs[(run, s)] = first_answers(RUNS + run + f"/eval_end_{s}.jsonl") if done(run) else {}
    return _evs[(run, s)]


TR = collections.defaultdict(list); HE = collections.defaultdict(list)
for rd in sorted(glob.glob(RUNS + "*_*.*10.*_*")):
    nm = os.path.basename(rd); p = nm.split("_")
    if not done(nm) or "." not in p[1]: continue
    st, L = p[0], "_".join(p[2:]); base, pol, _ = p[1].split(".")
    if L not in NAME: continue
    O = lab(base); wrong = [i for i, r in O.items() if r["kind"] == "wrong"]
    runs = {"c": nm, "u": f"{st}_{base}_{L}", "g": f"{st}_gold_{L}", "o": f"{st}_{base[:2]}{'b' if base[2] == 'a' else 'a'}_{L}"}
    T = {k: ev(v, "train") for k, v in runs.items()}
    if T["c"] and T["u"] and T["g"]:
        TR[(NAME[L], pol)].append({"file": nm, **{k: Fr(sum(same(T[k].get(i), O[i]["label"]) for i in wrong), len(wrong)) for k in "cug"}})
    H = {k: ev(v, "heldout") for k, v in runs.items() if k != "g"}
    if H["c"] and H["u"]:
        tn = base[:2]; half = "A" if base[2] == "a" else "B"; s = {k: [0, 0] for k in H}
        for h in hold:
            t = h["t"].get(tn, {})
            if not (t.get("err") and t["n"] >= 4 and t["parent"] == half): continue
            for k, Hk in H.items():
                if Hk and h["idx"] in Hk: s[k][0] += int(same(Hk[h["idx"]], t["ans"])); s[k][1] += 1
        HE[(NAME[L], pol)].append({"file": nm, **{k: Fr(s[k][0], s[k][1]) for k in s if s[k][1]}})
AUD_SOURCES = {"audited_runs": "res/runs/{st}_{file}.{la10,df10,rd10}.{st}_{learner}/eval_end_train.jsonl", "unaudited": "res/runs/{st}_{file}_{learner}/eval_end_train.jsonl",
               "all_true": "res/runs/{st}_gold_{learner}/eval_end_train.jsonl", "labels": "labels/lab_{file}.jsonl (rows with kind = wrong; label)",
               "definition": "inherited = share of the file's wrong rows on which the greedy answer equals the wrong label; share removed = (sum_u - sum_c) / (sum_u - sum_g) over files"}
PRINTED_AUD = {"GAuditRsOneLa": "79", "GAuditRlLongLa": "79", "GAuditRsOneDf": "21", "GAuditRlLongDf": "24", "GAuditRlRd": "21"}
for mac, key in (("GAuditRsOneLa", ("RsOne", "la10")), ("GAuditRlLongLa", ("RlLong", "la10")), ("GAuditRsOneDf", ("RsOne", "df10")), ("GAuditRlLongDf", ("RlLong", "df10")), ("GAuditRlRd", ("Rl", "rd10"))):
    F = TR[key]; sh = (sum(x["u"] for x in F) - sum(x["c"] for x in F)) / (sum(x["u"] for x in F) - sum(x["g"] for x in F))
    V[mac] = {"what": f"tab:audit, {key[0]} {key[1]}: share of the training-prompt excess removed, percent", "printed": PRINTED_AUD[mac], "files": [x["file"] for x in F],
              "exact": f"{pts(sh).numerator}/{pts(sh).denominator}", "value": float(pts(sh)), "rounded": rnd(pts(sh), 0), "sources": AUD_SOURCES}
F = HE[("RlLong", "df10")]; rem = sum((x["u"] - x["c"] for x in F), Fr(0)) / len(F)
V["GAuditHeldRlLongDfPts"] = {"what": "tab:audit, RL 450 steps, disagreement-first: points of the teacher's answer on held-out variants of the file's exposed prompts that the audit removes, mean over files",
                              "printed": "6.7", "files": [x["file"] for x in F], **show(pts(rem), signed=False),
                              "sources": {"runs": "res/runs/{st}_{file}.df10.{st}_grpo2_lr1e-4b0steps450 and res/runs/{st}_{file}_grpo2_lr1e-4b0steps450: eval_end_heldout.jsonl",
                                          "variants": "labels/heldout.jsonl (teacher error, n >= 4, parent in the file's half; t.<teacher>.ans)",
                                          "definition": "per file: unaudited rate minus audited rate (each pooled over its scored variants); mean over files"}}
V["GAuditRsOneLa"]["note"] = V["GAuditRlLongLa"]["note"] = "main-text sentence: 'removes \\GAuditRsOneLa\\% ... and \\GAuditRlLongLa\\% ..., against \\GAuditRsOneDf\\% and \\GAuditRlLongDf\\%'"
del _evs

# ===================================================================================== code benchmark (item 5)
CL = ROOT + "/code_bench/labels/"; RC = ROOT + "/res/cruns/"
cells = json.load(open(CL + "cells.json"))["cells"]; HT = jl(CL + "heldout_t.jsonl"); HS = bykey(CL + "heldout_sig.jsonl"); WR = bykey(CL + "wrongrow_sig.jsonl")
ptrue = {r["idx"]: r["gold"] for r in jl(CL + "lab_gold.jsonl")}
sig = lambda s: "sig:" + hashlib.sha1(json.dumps(s).encode()).hexdigest()[:16]
cnt = {"23s": [0, 0, 0], "23n": [0, 0, 0]}; mism = 0; chk = 0
for st in ("q15", "q3"):
    T16 = bykey(CL + f"students/{st}_train16.jsonl")
    for tn in ("tQ", "tS"):
        d = {f: RC + f"{st}_{tn}{f}_grpo2_lr1e-4b0" for f in "ab"}
        if not all(os.path.exists(d[f] + "/RUN.done") for f in "ab"): continue
        evc = {f: bykey(d[f] + "/eval_end_heldout.jsonl") for f in "ab"}; cl = cells[st][tn]
        for pp, c in cl.items():
            if pp in T16: chk += 1; mism += any(a == sig(WR[pp]["label"][tn]) for a in T16[pp]["answers"]) != (c == 1)
        samp = set()
        for f, hf in (("a", "A"), ("b", "B")):
            want = {pp: sig(WR[pp]["label"][tn]) for pp in cl if WR[pp]["half"][tn] == hf}
            for x in jl(d[f] + "/grpo/samples.jsonl"):
                w = want.get(x["idx"])
                if w is not None and any(a == w for a in x["a"]): samp.add(x["idx"])
        for h in HT:
            t = h["t"].get(tn)
            if not t or not t.get("err") or t["n"] < 4 or t["parent"] not in ("A", "B") or h["parent"] not in cl: continue
            if t["ans"] == ptrue.get(h["parent"]) or cl[h["parent"]] not in (2, 3): continue
            s = HS.get(h["idx"]); tsig = (s or {}).get("t", {}).get(tn)
            if tsig is None: continue
            x, y = ("a", "b") if t["parent"] == "A" else ("b", "a")
            if h["idx"] not in evc[x] or h["idx"] not in evc[y]: continue
            gs = lambda r: (r.get("sigs") or [None])[0]; k = "23" + ("s" if h["parent"] in samp else "n")
            cnt[k][0] += gs(evc[x][h["idx"]]) == tsig; cnt[k][1] += gs(evc[y][h["idx"]]) == tsig; cnt[k][2] += 1
code_src = {"runs": "res/cruns/{q15,q3}_{tQ,tS}{a,b}_grpo2_lr1e-4b0/eval_end_heldout.jsonl (sigs[0]) and grpo/samples.jsonl (a: rollout signature hashes)",
            "variants": "code_bench/labels/heldout_t.jsonl (t.<teacher>: err, n >= 4, parent A/B, ans) and heldout_sig.jsonl (t.<teacher>: the teacher's wrong signature)",
            "support": "code_bench/labels/cells.json (cells 2 and 3: the base model never produced the whole wrong signature); re-derived from code_bench/labels/students/{st}_train16.jsonl",
            "labels": "code_bench/labels/wrongrow_sig.jsonl (label.<teacher>, half.<teacher>), lab_gold.jsonl (variants whose wrong signature equals the prompt's true behaviour are dropped)"}
for mac, k, printed in (("CRlExTwoThreeNevSibExD", "23n", "\\textminus1.1"), ("CRlExTwoThreeSamSibExD", "23s", "+27.4")):
    e, u, n = cnt[k]
    V[mac] = {"what": f"code, RL 150 steps (high rate, exact reward), labels the base model never produced whole, {'a training rollout gave the wrong signature' if k == '23s' else 'no training rollout gave it'}: exposed minus unexposed share of variants whose signature equals the teacher's, points",
              "printed": printed, **show(pts(Fr(e - u, n))), "variants": n, "exposed_hits": e, "unexposed_hits": u,
              "support_check": f"{chk} labels re-derived from the base model's 16 tries, {mism} disagree with cells.json", "sources": code_src}

# ===================================================================================== public checkpoints, draw 3, blocked correction (item 4)
sys.path.insert(0, ROOT + "/wild")
from e6_mc_split import is_mc            # project helpers, reused for multiple-choice letter scoring only (declared in AUDIT.md)
from letter_rescore import options, rescore
W7 = ROOT + "/wild/e7/"
P_ = {x["idx"]: x["problem"] for x in jl(W7 + "e7_sub.jsonl")}; Rc = {}
for x in jl(W7 + "wild_counts.jsonl"): Rc.setdefault(x["idx"], x)
Rs = json.loads(json.dumps({str(k): v for k, v in Rc.items()})); Rs = {int(k): v for k, v in Rs.items()}   # string-scored copy
ver = set(json.load(open(W7 + "verified_ids.json"))); A_ = set(json.load(open(W7 + "A.json"))); K_ = {x["idx"] for x in jl(W7 + "e7_ctrl.jsonl")}
MODELS = ("deepmath", "justrl", "dsr", "prorl1", "prorl2", "brorl"); full = lambda i: all(Rc[i].get(m) and Rc[i][m]["n"] for m in ("base",) + MODELS)
Wv = sorted(i for i in ver if i in Rc and full(i)); Cv = sorted(i for i in Rc if i in A_ and i in K_ and full(i)); mc = {i: options(P_[i]) for i in Wv + Cv if is_mc(P_[i])}
for (i, m), c in rescore([W7 + "ans_e7.jsonl"], mc, Rc).items():
    r = Rc[i].get(m)
    if r and c["n"] == r["n"]: Rc[i][m] = dict(r, L=c["L_let"], V=(c["V_let"] if r.get("V") is not None else None))
BINS = [(0, 0), (1, 4), (5, 8), (9, 12), (13, 15)]; binof = lambda c: next((j for j, (lo, hi) in enumerate(BINS) if lo <= c <= hi), None); RL3 = ("dsr", "prorl1", "prorl2")


def blocked(RR, reach, alien, ctrl, B, seed):
    def bb(ids, key):
        d = collections.defaultdict(list)
        for i in ids:
            j = binof(RR[i]["base"][key] or 0)
            if j is not None: d[j].append([Fr(RR[i][m][key], RR[i][m]["n"]) - Fr(RR[i]["deepmath"][key], RR[i]["deepmath"]["n"]) for m in RL3])
        return d
    def stat_exact(Wb, Cb):
        tot, ws = Fr(0), 0
        for j, wl in Wb.items():
            if j in Cb and wl:
                for k_ in range(3): tot += len(wl) * (sum(x[k_] for x in wl) / len(wl) - sum(x[k_] for x in Cb[j]) / len(Cb[j]))
                ws += 3 * len(wl)
        return tot / ws
    Wr, Wa, Cb = bb(reach, "V"), bb(alien, "V"), bb(ctrl, "L"); pr, pa = stat_exact(Wr, Cb), stat_exact(Wa, Cb)
    fl = lambda d: {j: np.array([[float(y) for y in x] for x in v]) for j, v in d.items()}
    Wrf, Waf, Cbf = fl(Wr), fl(Wa), fl(Cb); rng = np.random.default_rng(seed)
    def stat(Wb, Cb_):
        tot = ws = 0.0
        for j, wv in Wb.items():
            if j in Cb_ and len(wv): tot += len(wv) * (wv.mean(0) - Cb_[j].mean(0)).sum(); ws += len(wv) * 3
        return tot / ws
    rs = lambda d: {j: v[rng.integers(0, len(v), len(v))] for j, v in d.items()}; br, ba = [], []
    for _ in range(B):
        c = rs(Cbf); br.append(100 * stat(rs(Wrf), c)); ba.append(100 * stat(rs(Waf), c))
    return pts(pr), pct(br, B), pts(pa), pct(ba, B)


have = lambda RR: [i for i in RR if all(RR[i].get(m) for m in ("base", "deepmath") + RL3)]
strict = [i for i in have(Rc) if Rc[i]["v_label"] == 0 and Rc[i]["v_n"] >= 6 and Rc[i]["v_V"] >= 4 and i in ver]; Ck = [i for i in have(Rc) if i in A_ and i in K_]
rch = [i for i in strict if Rc[i]["base"]["L"] > 0]; aln = [i for i in strict if Rc[i]["base"]["L"] == 0]
pr, (rlo, rhi), pa, (alo, ahi) = blocked(Rc, rch, aln, Ck, B_WILD, [SEED, 4])
rchS = [i for i in strict if Rs[i]["base"]["L"] > 0]; alnS = [i for i in strict if Rs[i]["base"]["L"] == 0]
prS, _, paS, _ = blocked(Rs, rchS, alnS, Ck, 1, [SEED, 5])
wsrc = {"counts": "wild/e7/wild_counts.jsonl (per model: n, L = samples equal to the key, V = samples equal to the checker's answer; v_label, v_n, v_V)",
        "answers": "wild/e7/ans_e7.jsonl (16 answers per model, for the 23 + 23 multiple-choice items)", "keys": "wild/e7/verified_ids.json (verified wrong keys)",
        "controls": "wild/e7/A.json and wild/e7/e7_ctrl.jsonl (right-key controls)", "problems": "wild/e7/e7_sub.jsonl (problem text, for multiple-choice options)",
        "letter_scoring": "wild/letter_rescore.py v2 (rescore, options), wild/e6_mc_split.py (is_mc), wild/wild_gen.py (eq, math_verify)",
        "definition": "e1_analyze.py B4 on draw 3: strict verified keys; Delta_m = p_m(V) - p_DeepMath(V) on wrong-key prompts, p_m(L) - p_DeepMath(L) on controls; bins of the base model's count of the correct answer (0, 1-4, 5-8, 9-12, 13-15 of 16); count-weighted, pooled over dsr, prorl1, prorl2; bootstrap within bins with one control resample shared by both arms"}
V["blocked_correction_letter_scored"] = {
    "what": "draw 3: file-trained checkpoints' lead over DeepMath on the true answer, wrong-key prompts minus matched right-key prompts, points (negative = less lead)",
    "in_support": {"proposed_macro": "VWblockThreeLetMag (magnitude)", "keys": len(rch), **show(pr), "interval": {"lo": rlo, "hi": rhi, "lo_rounded": rnd(Fr(rlo)), "hi_rounded": rnd(Fr(rhi))}},
    "out_of_support": {"proposed_macro": "VWblockThreeAlienLetMag (magnitude)", "keys": len(aln), **show(pa), "interval": {"lo": alo, "hi": ahi, "lo_rounded": rnd(Fr(alo)), "hi_rounded": rnd(Fr(ahi))}},
    "controls": len(Ck), "multiple_choice_verified_keys": sum(i in mc for i in strict), "B": B_WILD, "seed": [SEED, 4],
    "stored_definition_check": {"what": "the same contrast with string-scored support and outcomes, as \\VWblockThreeMag and \\VWblockThreeAlienMag",
                                "in_support": {"keys": len(rchS), **show(prS)}, "out_of_support": {"keys": len(alnS), **show(paS)}, "printed": {"VWblockThreeMag": "8.2", "VWblockThreeAlienMag": "3.4"}},
    "sources": wsrc}

SECONDS = round(time.time() - T0, 1)                    # printed, not stored: the file is the same at every run
json.dump(OUTJ, open(OUT, "w"), indent=1)
print(json.dumps({k: (v if k != "table1_two_way_intervals" else {"B": v["B"], "cells": {c: (x["transfer"]["rounded"], x["interval"]["lo_rounded"], x["interval"]["hi_rounded"], x["pairs"], x["variants"]) for c, x in v["cells"].items()}})
                  for k, v in V.items() if k != "blocked_correction_letter_scored"}, indent=1, default=str))
b = V["blocked_correction_letter_scored"]
print("blocked correction (letter):", b["in_support"]["rounded"], [b["in_support"]["interval"]["lo_rounded"], b["in_support"]["interval"]["hi_rounded"]], b["in_support"]["keys"],
      "|", b["out_of_support"]["rounded"], [b["out_of_support"]["interval"]["lo_rounded"], b["out_of_support"]["interval"]["hi_rounded"]], b["out_of_support"]["keys"],
      "| string-scored check:", b["stored_definition_check"]["in_support"]["rounded"], b["stored_definition_check"]["out_of_support"]["rounded"])
print("wrote", OUT, "in", SECONDS, "s")
