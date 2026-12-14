# E6 analysis (Claude for Liang Yue, 13 Dec 2026). Pure inference on E1's 493
# blind-verified wrong keys and 256 correct controls. New models: brorl (nvidia/Nemotron-Research-Reasoning-Qwen-1.5B, branch brorl:
# ProRL v2 continued 419 steps with 512 rollouts per prompt, same file) and justrl (hbx/JustRL-DeepSeek-1.5B: the same start, 4,000+
# steps on DAPO-Math-17k). Uses the frozen E1 functions (e1_analyze.py) and E1's existing counts for base, dsr, prorl1, prorl2, deepmath.
# Statistics: E6-B mean p_brorl(L) - p_prorl2(L) on verified alien keys; E6-C JustRL's twin difference p_justrl(L) -
# p_deepmath(L) on verified alien keys whose problem is not in DAPO with the key as its answer; E6-D B4 on
# verified reachable keys with JustRL as the twin (exposed dsr, prorl1, prorl2).
# Usage: python e6_analyze.py --e1 e1 --e6 e6_counts.jsonl --dapo e6_dapo_overlap.json --out e6_results.json
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1_analyze as E

B = 2000; SEED = 20261227; BANDS = (("z", 0, 0), ("lo", 1, 7), ("hi", 8, 10 ** 9))


def p(r, m, k="L", fin=False): return E.share(r, m, k, fin)


def mean_ci(v):
    v = [x for x in v if x is not None]
    if not v: return None
    rg = random.Random(SEED); n = len(v)
    return E.ci(sum(v) / n, [sum(v[rg.randrange(n)] for _ in v) / n for _ in range(B)]) + [n]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--e1", required=True); ap.add_argument("--e6", required=True)
    ap.add_argument("--dapo", required=True); ap.add_argument("--out", required=True); a = ap.parse_args(); D = a.e1
    R = {json.loads(l)["idx"]: json.loads(l) for l in open(f"{D}/wild_counts.jsonl")}
    for l in open(a.e6):
        x = json.loads(l)
        if x["idx"] in R:
            for m in ("brorl", "justrl"):
                if x.get(m): R[x["idx"]][m] = x[m]
    ver = set(json.load(open(f"{D}/verified_ids.json"))); A = set(json.load(open(f"{D}/A.json")))
    K = {json.loads(l)["idx"] for l in open(f"{D}/e1_ctrl.jsonl")}
    C128 = {json.loads(l)["idx"]: json.loads(l)["L"] for l in open(f"{D}/e4e1_counts.jsonl")}
    dap = {int(k): v for k, v in json.load(open(a.dapo)).items()}
    need = ("base", "dsr", "prorl1", "prorl2", "deepmath", "brorl", "justrl")
    have = [r for r in R.values() if all(r.get(m) for m in need)]
    V = [r for r in have if r["idx"] in ver]; reach = [r for r in V if r["base"]["L"] > 0]; alien = [r for r in V if r["base"]["L"] == 0]
    Ck = [r for r in have if r["idx"] in A and r["idx"] in K]
    band = lambda r: next(n for n, lo, hi in BANDS if lo <= C128.get(r["idx"], -1) <= hi) if r["idx"] in C128 else None
    out = {"n": {"verified": len(V), "reachable": len(reach), "alien": len(alien), "controls": len(Ck),
                 "alien_bands": {b: sum(1 for r in alien if band(r) == b) for b, _, _ in BANDS}}}
    # E6-B: BroRL minus ProRL v2 on the wrong key, verified alien keys (all and by band); also against the twin
    d = lambda r, fin=False: None if p(r, "brorl", "L", fin) is None or p(r, "prorl2", "L", fin) is None else p(r, "brorl", "L", fin) - p(r, "prorl2", "L", fin)
    out["E6B_brorl_minus_prorl2_alien"] = {"all": mean_ci([d(r) for r in alien]), "finished": mean_ci([d(r, True) for r in alien]),
                                          **{b: mean_ci([d(r) for r in alien if band(r) == b]) for b, _, _ in BANDS}}
    out["brorl_minus_prorl2_reachable"] = mean_ci([d(r) for r in reach])
    tw = lambda r, m, fin=False: E.delta(r, m, "L", "deepmath", fin)
    out["twin_diff_alien_by_band"] = {m: {b: mean_ci([tw(r, m) for r in alien if band(r) == b]) for b, _, _ in BANDS}
                                      for m in ("dsr", "prorl1", "prorl2", "brorl", "justrl")}
    out["twin_diff_reachable"] = {m: mean_ci([tw(r, m) for r in reach]) for m in ("dsr", "prorl1", "prorl2", "brorl", "justrl")}
    # E6-C: JustRL against the twin on verified alien keys whose problem is not in DAPO with the key as its answer
    clean_alien = [r for r in alien if not (dap.get(r["idx"], {}).get("match") and dap[r["idx"]].get("eq_L"))]
    out["E6C_justrl_twin_diff_alien"] = {"all": mean_ci([tw(r, "justrl") for r in clean_alien]),
                                         "finished": mean_ci([tw(r, "justrl", True) for r in clean_alien]),
                                         **{b: mean_ci([tw(r, "justrl") for r in clean_alien if band(r) == b]) for b, _, _ in BANDS}}
    # E6-D: B4 with JustRL as the twin; exposed dsr, prorl1, prorl2 (E.RL)
    out["E6D_B4_justrl_twin"] = E.b4_block(reach, alien, Ck, "justrl")
    # descriptive: B4 against deepmath with BroRL as the only exposed run; accuracy of every model on the controls
    keep = E.RL; E.RL = ("brorl",); out["B4_deepmath_twin_brorl_only"] = E.b4_block(reach, alien, Ck, "deepmath"); E.RL = keep
    out["acc_controls"] = {m: mean_ci([p(r, m) for r in Ck]) for m in need}
    out["truth_on_verified"] = {m: mean_ci([p(r, m, "V") for r in V]) for m in need}
    out["unanswered"] = {m: round(sum(r[m]["none"] for r in V + Ck) / max(1, sum(r[m]["n"] for r in V + Ck)), 4) for m in need}
    m_ = [v for v in dap.values() if v.get("match")]
    out["dapo"] = {"checked": len(dap), "matched": len(m_), "answer_eq_key": sum(1 for v in m_ if v.get("eq_L")),
                   "answer_eq_V": sum(1 for v in m_ if v.get("eq_V")), "alien_kept_for_E6C": len(clean_alien)}
    lk = sorted((r for r in alien if band(r) == "z" and r["prorl2"]["L"] >= 8), key=lambda r: -r["prorl2"]["L"])
    out["prorl2_locked_z"] = [{"idx": r["idx"], **{m: r[m]["L"] for m in ("prorl1", "prorl2", "brorl", "justrl", "deepmath")}} for r in lk]
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out["n"]))
    print("E6B", out["E6B_brorl_minus_prorl2_alien"]); print("E6C", out["E6C_justrl_twin_diff_alien"]); print("E6D", out["E6D_B4_justrl_twin"]["all"])
    print("twin diff alien by band", json.dumps(out["twin_diff_alien_by_band"])); print("locked", out["prorl2_locked_z"]); print("dapo", out["dapo"])


if __name__ == "__main__":
    main()
