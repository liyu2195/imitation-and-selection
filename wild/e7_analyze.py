# E7 analysis: the third draw (Claude for Liang Yue, 13 Dec 2026).
# Wrong-key problems W: strict-wrong keys that pass the frozen filter and that the blind judges called WRONG (verified ids).
# Controls Ck: K3 problems on which both stage-1 checker samples equal the key (A). Truth: the checker's consensus V on W, the key L on Ck.
# Scoring: on multiple-choice problems (e6_mc_split.is_mc) an answer that names an option letter is scored as that option's text
# (letter_rescore.py); every other answer keeps its stored score.
# gain_m(i) = p_m(truth) - p_base(truth) over 16 samples. Matched contrast for a function f of a problem:
#   MC(Wset, Cset, f) = sum over bins k of w_k * [mean over Cset in bin k of f - mean over Wset in bin k of f],
# bins of the base's count of the true answer (0, 1-4, 5-8, 9-12, 13-15 of 16; 16 of 16 left out), w_k = Wset's share in bin k among
# bins where both sets are present. gap_m = MC with f = gain_m. Intervals: 2,000 bootstrap resamples of problems, stratified by bin and
# set, percentile 95%, seed 20261307; a problem's values for all models stay together.
# Sets: U = free-answer problems of W whose key the base gives 0 of 16 times (the problem's own samples earn no reward);
#       S = problems of W whose key the base gives at least once (letter-scored); JustRL contrasts drop problems matched in DAPO-Math-17k.
# Usage: python e7_analyze.py --sub S.jsonl --counts c1.jsonl[,c2.jsonl] --answers a1.jsonl[,a2...] --verified v.json --agree A.json
#        --ctrl ctrl.jsonl [--c128 counts128.jsonl --c128ans ans128.jsonl] [--dapo overlap.json] --out results.json
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e6_mc_split import is_mc
from letter_rescore import options, rescore

B = 2000; SEED = 20261307
INSIDE = ("dsr", "prorl1", "prorl2", "brorl"); OUTSIDE = ("deepmath", "justrl"); MODELS = OUTSIDE + INSIDE
BINS = ((0, 0), (1, 4), (5, 8), (9, 12), (13, 15)); LOW = ((0, 0), (1, 1), (2, 2), (3, 3))


def binof(c, bins):
    for k, (lo, hi) in enumerate(bins):
        if lo <= c <= hi: return k
    return None


def pct(bs, v):
    bs = sorted(bs); return [round(100 * v, 2), round(100 * bs[int(0.025 * len(bs))], 2), round(100 * bs[int(0.975 * len(bs)) - 1], 2)]


class Data:
    def __init__(s, a):
        s.P = {json.loads(l)["idx"]: json.loads(l)["problem"] for l in open(a.sub)}
        s.R = {}
        for fn in a.counts.split(","):
            for l in open(fn):
                x = json.loads(l)
                if x["idx"] not in s.R: s.R[x["idx"]] = x
                else:
                    for m in ("base",) + MODELS:
                        if x.get(m) and not s.R[x["idx"]].get(m): s.R[x["idx"]][m] = x[m]
        ver = set(json.load(open(a.verified))); A = set(json.load(open(a.agree))); K = {json.loads(l)["idx"] for l in open(a.ctrl)}
        full = lambda i: all(s.R[i].get(m) and s.R[i][m]["n"] for m in ("base",) + MODELS)
        s.W = sorted(i for i in ver if i in s.R and full(i)); s.C = sorted(i for i in s.R if i in A and i in K and full(i))
        s.mc = {i: options(s.P[i]) for i in s.W + s.C if is_mc(s.P[i])}
        let = rescore(a.answers.split(","), s.mc, s.R) if s.mc else {}
        s.changed = 0
        for (i, m), c in let.items():
            r = s.R[i].get(m)
            if r and c["n"] == r["n"]:
                new = dict(r, L=c["L_let"], V=(c["V_let"] if r.get("V") is not None else None))
                s.changed += (new["L"], new["V"]) != (r["L"], r.get("V")); s.R[i][m] = new
        s.c128 = {}
        if a.c128:
            s.c128 = {json.loads(l)["idx"]: json.loads(l)["L"] for l in open(a.c128)}
            if a.c128ans and s.mc:
                for (i, m), c in rescore(a.c128ans.split(","), s.mc, s.R).items():
                    if i in s.c128: s.c128[i] = c["L_let"]
        dap = {int(k): v for k, v in json.load(open(a.dapo)).items()} if a.dapo else {}
        s.dapo = {i for i, v in dap.items() if v.get("match")}; s.dapo_known = bool(dap)
        s.rg = random.Random(SEED)

    def p(s, i, m, key): return s.R[i][m][key] / s.R[i][m]["n"]
    def truth(s, i): return "V" if i in s.Wset else "L"
    def bk(s, i): return s.R[i]["base"]["V"] if i in s.Wset else s.R[i]["base"]["L"]

    def matched(s, Wsub, Csub, f, bins=BINS):
        """f(i) -> scalar or tuple; returns per-component (estimate, bootstrap list) of mean_C - mean_W, matched on the base's truth count"""
        Wb = {k: [i for i in Wsub if binof(s.bk(i), bins) == k] for k in range(len(bins))}
        Cb = {k: [i for i in Csub if binof(s.bk(i), bins) == k] for k in range(len(bins))}
        ks = [k for k in Wb if Wb[k] and Cb[k]]; nw = sum(len(Wb[k]) for k in ks)
        if not nw: return None
        fv = {i: f(i) for k in ks for i in Wb[k] + Cb[k]}; fv = {i: (v if isinstance(v, tuple) else (v,)) for i, v in fv.items()}
        d = len(next(iter(fv.values())))
        def stat(Wx, Cx):
            out = []
            for j in range(d):
                out.append(sum(len(Wb[k]) / nw * (sum(fv[i][j] for i in Cx[k]) / len(Cx[k]) - sum(fv[i][j] for i in Wx[k]) / len(Wx[k])) for k in ks))
            return out
        est = stat(Wb, Cb); bs = [[] for _ in range(d)]
        for _ in range(B):
            Wr = {k: [s.rg.choice(Wb[k]) for _ in Wb[k]] for k in ks}; Cr = {k: [s.rg.choice(Cb[k]) for _ in Cb[k]] for k in ks}
            for j, v in enumerate(stat(Wr, Cr)): bs[j].append(v)
        return {"n_wrong": nw, "n_ctrl": sum(len(Cb[k]) for k in ks), "est": est, "bs": bs,
                "side": [[sum(len(Wb[k]) / nw * sum(fv[i][j] for i in Cb[k]) / len(Cb[k]) for k in ks),
                          sum(len(Wb[k]) / nw * sum(fv[i][j] for i in Wb[k]) / len(Wb[k]) for k in ks)] for j in range(d)]}


def main():
    ap = argparse.ArgumentParser()
    for k in ("sub", "counts", "answers", "verified", "agree", "ctrl", "out"): ap.add_argument("--" + k, required=True)
    for k in ("c128", "c128ans", "dapo"): ap.add_argument("--" + k, default="")
    a = ap.parse_args(); D = Data(a); D.Wset = set(D.W)
    R = D.R; W, C = D.W, D.C
    keyc = lambda i: R[i]["base"]["L"]
    U = [i for i in W if i not in D.mc and keyc(i) == 0]; S = [i for i in W if keyc(i) >= 1]
    nd = lambda X: [i for i in X if i not in D.dapo]
    out = {"n": {"wrong_verified": len(W), "controls": len(C), "U_unrewarded_free": len(U), "S_sampled": len(S), "mc_wrong": sum(i in D.mc for i in W),
                 "mc_controls": sum(i in D.mc for i in C), "letter_rescored_counts": D.changed, "dapo_known": D.dapo_known,
                 "dapo_in_W": sum(i in D.dapo for i in W), "dapo_in_C": sum(i in D.dapo for i in C)}}
    gain = lambda m: (lambda i: D.p(i, m, D.truth(i)) - D.p(i, "base", D.truth(i)))
    allm = lambda i: tuple(D.p(i, m, D.truth(i)) - D.p(i, "base", D.truth(i)) for m in MODELS)

    def gaps(Wsub, Csub, name):
        r = D.matched(Wsub, Csub, allm)
        if not r: out[name] = None; return None
        out[name] = {"n_wrong": r["n_wrong"], "n_ctrl": r["n_ctrl"],
                     **{m: {"gain_correct_key": round(100 * r["side"][j][0], 2), "gain_wrong_key": round(100 * r["side"][j][1], 2),
                            "gap": pct(r["bs"][j], r["est"][j])} for j, m in enumerate(MODELS)}}
        ix = {m: j for j, m in enumerate(MODELS)}
        dif = lambda x, y: pct([u - v for u, v in zip(r["bs"][ix[x]], r["bs"][ix[y]])], r["est"][ix[x]] - r["est"][ix[y]])
        out[name]["brorl_minus_dsr"] = dif("brorl", "dsr"); out[name]["brorl_minus_prorl2"] = dif("brorl", "prorl2")
        out[name]["prorl2_minus_justrl"] = dif("prorl2", "justrl"); out[name]["order_dsr_prorl1_prorl2_brorl"] = \
            r["est"][ix["dsr"]] < r["est"][ix["prorl1"]] < r["est"][ix["prorl2"]] < r["est"][ix["brorl"]]
        return r

    gaps(W, C, "gap_all"); gaps(U, C, "gap_U"); gaps(S, C, "gap_S")
    gaps(nd(W), nd(C), "gap_all_noDAPO"); gaps(nd(U), nd(C), "gap_U_noDAPO")
    if D.c128: gaps([i for i in U if D.c128.get(i) == 0], C, "gap_U_never_in_128")
    # S minus U for each inside model: two wrong-key sets against the same controls (independent resamples of each)
    rS, rU = D.matched(S, C, allm), D.matched(U, C, allm)
    if rS and rU:
        out["gap_S_minus_U"] = {m: pct([x - y for x, y in zip(rS["bs"][j], rU["bs"][j])], rS["est"][j] - rU["est"][j]) for j, m in enumerate(MODELS)}
    # lead of one model over another on the true answer: on correct-key problems, on U, and the difference (= matched contrast of p_a - p_b)
    def lead(x, y, Wsub, Csub, name):
        r = D.matched(Wsub, Csub, lambda i: D.p(i, x, D.truth(i)) - D.p(i, y, D.truth(i)))
        out[name] = None if not r else {"on_correct_key": round(100 * r["side"][0][0], 2), "on_wrong_key": round(100 * r["side"][0][1], 2),
                                        "difference": pct(r["bs"][0], r["est"][0]), "n_wrong": r["n_wrong"], "n_ctrl": r["n_ctrl"]}
    lead("brorl", "prorl2", U, C, "lead_brorl_over_prorl2_U"); lead("brorl", "prorl2", W, C, "lead_brorl_over_prorl2_all")
    lead("prorl2", "justrl", nd(U), nd(C), "lead_prorl2_over_justrl_U_noDAPO"); lead("prorl2", "justrl", nd(W), nd(C), "lead_prorl2_over_justrl_all_noDAPO")
    lead("prorl2", "deepmath", U, C, "lead_prorl2_over_deepmath_U")
    # equal low prior: base gives the true answer 0-3 of 16 times, exact-count matching
    r = D.matched([i for i in U if D.bk(i) <= 3], [i for i in C if D.bk(i) <= 3], allm, LOW)
    out["low_prior_U"] = None if not r else {"n_wrong": r["n_wrong"], "n_ctrl": r["n_ctrl"],
                                             **{m: {"with_key_gain": round(100 * r["side"][j][0], 2), "without_gain": round(100 * r["side"][j][1], 2),
                                                    "difference": pct(r["bs"][j], r["est"][j])} for j, m in enumerate(MODELS)}}
    # wrong-key rise over the DeepMath control by the base's rate of the key (letter-scored)
    def band(name, ids):
        if not ids: out["dose"][name] = {"n": 0}; return
        o = {"n": len(ids)}
        for m in INSIDE + ("justrl",):
            v = [D.p(i, m, "L") - D.p(i, "deepmath", "L") for i in ids]; mu = sum(v) / len(v)
            o[m] = pct([sum(D.rg.choice(v) for _ in v) / len(v) for _ in range(B)], mu)
        out["dose"][name] = o
    out["dose"] = {}
    b0 = [i for i in W if keyc(i) == 0]; b14 = [i for i in W if 1 <= keyc(i) <= 4]; b5 = [i for i in W if keyc(i) >= 5]
    band("0_of_16", b0); band("1-4_of_16", b14); band("5plus_of_16", b5)
    if D.c128:
        band("0_of_16_and_0_of_128", [i for i in b0 if D.c128.get(i) == 0]); band("0_of_16_and_1plus_of_128", [i for i in b0 if (D.c128.get(i) or 0) >= 1])
    out["dose"]["top_minus_mid"] = {}
    for m in INSIDE:
        x = [D.p(i, m, "L") - D.p(i, "deepmath", "L") for i in b5]; y = [D.p(i, m, "L") - D.p(i, "deepmath", "L") for i in b14]
        if x and y:
            out["dose"]["top_minus_mid"][m] = pct([sum(D.rg.choice(x) for _ in x) / len(x) - sum(D.rg.choice(y) for _ in y) / len(y) for _ in range(B)],
                                                  sum(x) / len(x) - sum(y) / len(y))
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out["n"]))
    for n in ("gap_all", "gap_U", "gap_S", "gap_U_noDAPO", "gap_U_never_in_128"):
        if out.get(n): print(n, out[n]["n_wrong"], out[n]["n_ctrl"], {m: out[n][m]["gap"] for m in MODELS}, "brorl-dsr", out[n]["brorl_minus_dsr"], "order", out[n]["order_dsr_prorl1_prorl2_brorl"])
    for n in ("gap_S_minus_U", "lead_brorl_over_prorl2_U", "lead_brorl_over_prorl2_all", "lead_prorl2_over_justrl_U_noDAPO", "lead_prorl2_over_justrl_all_noDAPO", "lead_prorl2_over_deepmath_U", "low_prior_U"): print(n, json.dumps(out.get(n)))
    print("dose", json.dumps(out["dose"]))


if __name__ == "__main__":
    main()
