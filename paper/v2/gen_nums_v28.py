# Macros new in v2.8 (Claude for Liang Yue, 14 Dec 2026). Run from paper/; writes v2/nums_v28.tex.
# 1. Where RL's repair came from: RL's change of the deficit by class, three seeds pooled, from the accounting of
#    code/ms_account.py (res/ms_account.json; the same numbers
#    are printed in Table 19, v2/v26_tab_account.tex, column "RL's change").
import json
A = json.load(open("res/ms_account.json")); P = json.load(open("res/pipe_table.json")); M = {}
f1 = lambda v: f"{v:.1f}"
Q = A["pooled"]; C = Q["classes"]
assert abs(Q["D1"][0] - P["pooled"]["deficit"][0]) < 1e-6 and abs(Q["D0"][0] - P["pooled"]["deficit_distill"][0]) < 1e-6
allgain = Q["D1"][0] - Q["D0"][0]                                    # the part of the distillation gap that RL closed
assert abs(sum(C[c]["rl_change"][0] for c in ("N", "F", "U1", "U2")) - allgain) < 1e-6   # the split is exact (class Z is empty)
M["VAcAllGain"] = f1(allgain)                                        # 8.1
M["VAcUtwoGain"] = f1(C["U2"]["rl_change"][0])                       # 8.9: prompts with two or more mixed groups
M["VAcNWiden"] = f1(-C["N"]["rl_change"][0])                         # 0.9: prompts with no rollout rewarded (deficit grew)
assert C["U2"]["rl_change"][0] > allgain > 0 and C["N"]["rl_change"][2] < 0   # U2 gained more than the whole; N's interval below zero
tab = open("v2/v26_tab_account.tex").read()                          # the same values as printed in Table 19
assert f"& +{M['VAcUtwoGain']} {{\\scriptsize" in tab and f"& \\textminus{M['VAcNWiden']} {{\\scriptsize" in tab and f"& +{M['VAcAllGain']} &" in tab

# 2. Trace-level analyses K1 and K2 by seed. Files: res/trace_k1k2_s{0,1,2}.json, made by code/trace_claims.py.
T = {sd: json.load(open(f"res/trace_k1k2_s{sd}.json")) for sd in (0, 1, 2)}
K1 = {sd: T[sd]["K1_route_not_number"] for sd in T}; K2 = {sd: T[sd]["K2_what_the_twin_sees"] for sd in T}
pm = lambda v: (f"{v:+.1f}").replace("-", "\\textminus")
rd = [K1[sd]["route_after_distillation"][0] for sd in T]; rr = [K1[sd]["route_after_rl"][0] for sd in T]
M["VTrRouteDistMin"], M["VTrRouteDistMax"] = pm(min(rd)), pm(max(rd))          # +14.4, +16.6
M["VTrRouteRlMin"], M["VTrRouteRlMax"] = pm(min(rr)), pm(max(rr))              # +7.7, +12.4
M["VTrNumberMax"] = f1(max(abs(K1[sd][k][0]) for sd in T for k in ("number_after_distillation", "number_after_rl")))   # 0.5
sh = [K1[sd]["route_share_of_truth_deficit_after_rl"][0] for sd in T]
M["VTrRouteShareMin"], M["VTrRouteShareMax"] = f"{min(sh):.0f}", f"{max(sh):.0f}"   # 64, 86
tw = [K2[sd]["twin_true_share"][0] for sd in T]
M["VTrTwinTrueMin"], M["VTrTwinTrueMax"] = f1(min(tw)), f1(max(tw))           # 24.0, 27.0
M["VTrNrowsMin"], M["VTrNrowsMax"] = str(min(K2[sd]["rows_N"] for sd in T)), str(max(K2[sd]["rows_N"] for sd in T))
# 3. The Figure 1a trace, counted in the run that the figure draws (res/e5a_summary.json, monroe_104906/s1), beside VKmonHit/VKmonAll
import re
s1 = json.load(open("res/e5a_summary.json"))["monroe_104906"]["s1"]
M["VKmonVisitsOne"] = str(len(re.search(r"visits ([\d, ]+):", s1).group(1).split(",")))      # 4
M["VKmonRollOne"] = re.search(r"(\d+) of (\d+) rollouts", s1).group(2)                        # 32
assert re.search(r"(\d+) of (\d+) rollouts", s1).group(1) == M["VKmonRollOne"] and "all reward 0" in s1
# 4. The held-out-variant deficit as a range of magnitudes, from the per-seed macros VMsibDZero/One/Two (v2/nums_v2.tex)
nv2 = open("v2/nums_v2.tex").read()
sib = [float(re.search(r"\\newcommand\{\\VMsibD%s\}\{(.*?)\}" % k, nv2).group(1).replace("\\textminus", "-")) for k in ("Zero", "One", "Two")]
assert all(v < 0 for v in sib)
M["VMsibDMinMag"], M["VMsibDMaxMag"] = f1(min(-v for v in sib)), f1(max(-v for v in sib))        # 11.5, 14.6

# 5. Appendix table of K1 and K2 by seed (v2/v28_tab_trace.tex), from the same files
def ci(v, sgn=True):
    z = lambda x, fm: "0.0" if abs(x) < 0.05 else fm(x)
    f = (lambda x: z(x, lambda y: (f"{y:+.1f}").replace("-", "\\textminus"))) if sgn else (lambda x: z(x, lambda y: f"{y:.1f}"))
    g = lambda x: z(x, lambda y: (f"{y:.1f}").replace("-", "\\textminus"))
    return f"{f(v[0])} {{\\scriptsize[{g(v[1])}, {g(v[2])}]}}"
order = (0, 1, 2)
rows = [("Held-out variants (prompts)", [f"{K1[sd]['variants']} ({K1[sd]['parents']})" for sd in order]),
        ("\\quad teacher's answer for the variant, after distillation", [ci(K1[sd]["route_after_distillation"]) for sd in order]),
        ("\\quad training prompt's label, after distillation", [ci(K1[sd]["number_after_distillation"]) for sd in order]),
        ("\\quad teacher's answer for the variant, after RL", [ci(K1[sd]["route_after_rl"]) for sd in order]),
        ("\\quad training prompt's label, after RL", [ci(K1[sd]["number_after_rl"]) for sd in order]),
        ("\\quad true answer, after RL", [ci(K1[sd]["truth_after_rl"]) for sd in order]),
        ("\\quad share of the lost true answers taken by the teacher's answer (\\%)", [ci(K1[sd]["route_share_of_truth_deficit_after_rl"], False) for sd in order]),
        ("Prompts with no rollout of the exposed student rewarded", [str(K2[sd]["rows_N"]) for sd in order]),
        ("\\quad unexposed student's rollouts giving the true answer (\\%)", [ci(K2[sd]["twin_true_share"], False) for sd in order]),
        ("\\quad teacher's answer in rollouts, exposed over unexposed", [f"{K2[sd]['exposed_over_twin_teacher_share'][0]:.2f} {{\\scriptsize[{K2[sd]['exposed_over_twin_teacher_share'][1]:.2f}, {K2[sd]['exposed_over_twin_teacher_share'][2]:.2f}]}}" for sd in order])]
tab = ("% generated by v2/gen_nums_v28.py from res/trace_k1k2_s{0,1,2}.json\n\\begin{table*}[t]\n"
       "  \\caption{\\textbf{The teacher's procedure on held-out variants, and what the unexposed student samples where the exposed student's gate never opened.} Top: exposed minus unexposed share of 16 samples, in points, on held-out variants on which the teacher's own answer is wrong and differs from the training prompt's label; the share row is a ratio of two of these differences after RL, the teacher's answer over the loss in true answers, so it is not bounded by 100. Bottom: prompts at which no rollout of the exposed student was rewarded in 450 RL steps, and the unexposed student's rollouts on the same prompts in its own RL. 95\\% intervals resample training prompts. Seed 1 served to choose these statistics.}\n"
       "  \\label{tab:trace}\n  \\centering\\small\n  \\setlength{\\tabcolsep}{4pt}\n  \\begin{tabular}{@{}lccc@{}}\n    \\toprule\n     & Seed 0 & Seed 1 & Seed 2 \\\\\n    \\midrule\n"
       + "".join(f"    {a} & {' & '.join(b)} \\\\\n" for a, b in rows) + "    \\bottomrule\n  \\end{tabular}\n\\end{table*}\n")
open("v2/v28_tab_trace.tex", "w").write(tab)

# 6. K3 and K4 by seed. Files: res/trace_k345_s{0,1,2}.json
#    (code/trace_claims.py; seed 0 and seed 2 runs read the md5-odd half, seed 1 the md5-even half).
Q = {sd: json.load(open(f"res/trace_k345_s{sd}.json")) for sd in (0, 1, 2)}
assert Q[0]["half"] == Q[2]["half"] == "odd" and Q[1]["half"] == "even"
mag = lambda v: f"{abs(v):.1f}"
for nm, key in (("Zero", "open_0"), ("One", "open_1"), ("Many", "open_3+")):
    w = [Q[sd]["K3_open_visits"][key]["within"][0] for sd in (0, 1, 2)]
    assert all(x < 0 for x in w)
    M[f"VTr{nm}OpenMinMag"], M[f"VTr{nm}OpenMaxMag"] = mag(max(w)), mag(min(w))
true = {sd: Q[sd]["K4_true_answer_face"] for sd in (0, 1, 2)}; key = {"odd": Q[0]["K4_wrong_key_face"], "even": Q[1]["K4_wrong_key_face"]}
assert Q[0]["K4_wrong_key_face"] == Q[2]["K4_wrong_key_face"] or all(Q[0]["K4_wrong_key_face"][b][0] == Q[2]["K4_wrong_key_face"][b][0] for b in ("0-0", "1-3", "4-7"))
for nm, b in (("Zero", "0-0"), ("Four", "4-7")):
    v = [true[sd][b][0] for sd in (0, 1, 2)] + [key[h][b][0] for h in ("odd", "even")]
    M[f"VTrRet{nm}Min"], M[f"VTrRet{nm}Max"] = f"{min(v):.1f}", f"{max(v):.1f}"        # 6.7-12.0 and 22.0-28.9
def cell(v):
    return f"{v[0]:.1f} {{\\scriptsize[{v[1]:.1f}, {v[2]:.1f}]}} ({v[3]})"
def cellg(v):
    g = lambda x: (f"{x:.1f}").replace("-", "\\textminus")
    return f"{g(v[0])} {{\\scriptsize[{g(v[1])}, {g(v[2])}]}} ({v[3]})"
rows3 = [(f"{lab}", [cellg(Q[sd]["K3_open_visits"][k]["within"]) for sd in (0, 1, 2)]) for lab, k in (("0 visits", "open_0"), ("1 visit", "open_1"), ("2 visits", "open_2"), ("3 or more", "open_3+"))]
tab2 = ("% generated by v2/gen_nums_v28.py from res/trace_k345_s{0,1,2}.json\n\\begin{table*}[t]\n"
        "  \\caption{\\textbf{Prompts rewarded at one visit keep a deficit at least as large as prompts never rewarded, and a rewarded answer returns at a rate set by how often the base model gave it, for the true answer and a wrong key alike.} Top: the exposed student's deficit against the unexposed student (greedy answer true, points; prompts in parentheses) on the \\VMrows{} wrongly demonstrated prompts, sorted by the number of visits at which RL rewarded at least one of the exposed student's rollouts (a rewarded visit need not be mixed). Bottom: among prompts whose first rewarded visit had exactly 1 of 8 rollouts rewarded, the share of the next visit's rollouts that are rewarded (\\%), by how many of the base model's 16 samples gave the rewarded answer; the true answer under RL on true answers after distillation (seeds), and a teacher's wrong key under RL on the file's labels from the base model (halves of the wrong labels by a hash of the prompt). 95\\% intervals resample prompts. Seed 1 and the even half served to choose these statistics.}\n"
        "  \\label{tab:return}\n  \\centering\\small\n  \\setlength{\\tabcolsep}{3.5pt}\n  \\fitbox{\\begin{tabular}{@{}lccccc@{}}\n    \\toprule\n"
        "    Rewarded visits & Seed 0 & Seed 1 & Seed 2 & & \\\\\n    \\midrule\n"
        + "".join(f"    {a} & {' & '.join(b)} & & \\\\\n" for a, b in rows3)
        + "    \\midrule\n     & \\multicolumn{3}{c}{True answer} & \\multicolumn{2}{c}{Wrong key} \\\\\n    \\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\n"
        + "    Base samples giving it & Seed 0 & Seed 1 & Seed 2 & Odd half & Even half \\\\\n    \\midrule\n"
        + "".join(f"    {lab} & {cell(true[0][b])} & {cell(true[1][b])} & {cell(true[2][b])} & {cell(key['odd'][b])} & {cell(key['even'][b])} \\\\\n" for lab, b in (("0 of 16", "0-0"), ("1 to 3", "1-3"), ("4 to 7", "4-7")))
        + "    \\bottomrule\n  \\end{tabular}}\n\\end{table*}\n")
open("v2/v28_tab_return.tex", "w").write(tab2)
# 7. The public uptake by answer format: res/wild_uptake_split.json (its totals equal the paper's:
#    VWmidN 127, VWmidProTwo +5.9, VWmidBro +9.4)
Wd = json.load(open("res/wild_uptake_split.json"))["mid_1_4_of_16"]["all_prompts"]
assert Wd["all"]["problems"] == 127 and abs(Wd["all"]["prorl2_minus_deepmath"][0] - 5.91) < 0.01 and abs(Wd["all"]["brorl_minus_deepmath"][0] - 9.45) < 0.01
sgn = lambda v: (f"{v:+.1f}").replace("-", "\\textminus"); plain = lambda v: (f"{v:.1f}").replace("-", "\\textminus")
for part, pre in (("free_answer", "VWmidFree"), ("multiple_choice", "VWmidMc")):
    M[pre + "N"] = str(Wd[part]["problems"])
    for ck, nm in (("prorl2", "ProTwo"), ("brorl", "Bro"), ("justrl", "Just")):
        v = Wd[part][f"{ck}_minus_deepmath"]; M[pre + nm] = sgn(v[0]); M[pre + nm + "Lo"] = plain(v[1]); M[pre + nm + "Hi"] = plain(v[2])
M["VWmcShareProTwo"] = f"{100 * Wd['sums']['prorl2']['multiple_choice_share_of_sum']:.0f}"     # 34
M["VWmcShareBro"] = f"{100 * Wd['sums']['brorl']['multiple_choice_share_of_sum']:.0f}"         # 43
assert json.load(open("res/wild_uptake_split.json"))["never_0_of_144"]["all_prompts"]["multiple_choice"]["problems"] == 0

# 8. Overrides of earlier macros (\renewcommand), each recomputed here from raw outputs because the earlier generator rounded twice.
#    VMrlExpNeverMin/MaxMag: exposed student minus the mean of the three RL-only runs on the
#    2,124 wrongly demonstrated prompts (greedy answer equals the true answer), per seed; res/e10_inherit_s{0,1,2}.json agree to 0.01.
RN = {}
def _norm(a):
    try: return float(str(a).replace(",", ""))
    except Exception: return None
def _same(a, b):
    a, b = _norm(a), _norm(b); return a is not None and b is not None and abs(a - b) < 1e-6 * max(1.0, abs(b))
def _ans(p):
    out = {}
    for line in open(p):
        x = json.loads(line); k = x["idx"]
        try: k = int(k)
        except Exception: pass
        out[k] = x["answers"]
    return out
_sfx = lambda sd: "" if sd == 0 else f"_s{sd}"
_lab = {}
for f in ("tQa", "tQb"):
    for line in open(f"../labels/lab_{f}.jsonl"):
        x = json.loads(line)
        if x["kind"] == "wrong": _lab[int(x["idx"])] = (x["gold"], f)
assert len(_lab) == 2124
_nev = [_ans(f"../res/runs/q15_gold_grpo2_lr1e-4b0steps450{_sfx(sd)}/eval_end_train.jsonl") for sd in (0, 1, 2)]
_gap = []
for sd in (0, 1, 2):
    st = {f: _ans(f"../res/runs/ms_q15_{f}_dsftQfull{_sfx(sd)}_true450{_sfx(sd)}/eval_end_train.jsonl") for f in ("tQa", "tQb")}
    ex = sum(float(_same(st[f][i][0], g)) for i, (g, f) in _lab.items()) / len(_lab)
    nv = sum(sum(float(_same(n[i][0], g)) for n in _nev) / 3 for i, (g, f) in _lab.items()) / len(_lab)
    _gap.append(100 * (ex - nv))
    e10 = json.load(open(f"res/e10_inherit_s{sd}.json"))["after_true_key_rl"]
    assert e10["never_imitated_runs"] == 3 and abs(e10["exposed_minus_never_imitated"][0] - _gap[-1]) < 0.01, (sd, _gap[-1])
RN["VMrlExpNeverMinMag"] = f"{-max(_gap):.1f}"; RN["VMrlExpNeverMaxMag"] = f"{-min(_gap):.1f}"     # 17.9 and 20.7

# 9. Exact recomputations by an independent audit script (code/exact_values.py, sha256 prefix in the file), copied to
#    res/numaudit_exact.json: each value computed from raw outputs and rounded once. (a) Table 1 with B = 10,000 two-way intervals
#    (points as printed before, which the audit matched; the RL 150-step point is exactly 25/4 and stays +6.2, rounded half to even
#    as everywhere in the paper); (b) the draw-3 blocked correction with support and outcomes scored by option letter, as the uptake
#    analysis of Section 5 scores them; (c) five macros that the earlier generators rounded twice.
X = json.load(open("res/numaudit_exact.json")); XV = X["values"]
tm = lambda t: t.replace("-", "\\textminus")
C = XV["table1_two_way_intervals"]["cells"]
def c1(k):
    c = C[k]; return f"{tm(c['printed']['point'])} {{\\scriptsize[{tm(c['interval']['lo_rounded'])}, {tm(c['interval']['hi_rounded'])}]}}"
rows = [("\\quad 1 round", "rs1"), ("\\quad 3 rounds", "rs3"), (None, "RL"), ("\\quad 150 steps", "rl_high_150_4seed"), ("\\quad 450 steps", "rl_high_450"), (None, "mid"), ("Distillation", "dsft")]
body = "    \\multicolumn{4}{@{}l}{Rejection sampling} \\\\\n"
for lab, k in rows:
    if k == "RL": body += "    \\multicolumn{4}{@{}l}{RL} \\\\\n"; continue
    if k == "mid": body += "    \\midrule\n"; continue
    assert C[k + "|in"]["pairs"] == C[k + "|out"]["pairs"]
    body += f"    {lab} & {C[k + '|in']['pairs']} & {c1(k + '|in')} & {c1(k + '|out')} \\\\\n"
open("v2/v28_tab_transfer.tex", "w").write("% generated by v2/gen_nums_v28.py from res/numaudit_exact.json (table1_two_way_intervals)\n"
    + "  \\begin{tabular}{@{}lccc@{}}\n    \\toprule\n    Learner & Pairs & In-support & Out-of-support \\\\\n    \\midrule\n" + body + "    \\bottomrule\n  \\end{tabular}\n")
L = XV["blocked_correction_letter_scored"]; mg = lambda v: f"{abs(v):.1f}"
for nm, k in (("VWblockThreeLet", "in_support"), ("VWblockThreeAlienLet", "out_of_support")):
    v = L[k]; assert v["value"] < 0 and v["interval"]["hi"] < 0
    M[nm + "Mag"] = mg(v["value"]); M[nm + "LoMag"] = mg(v["interval"]["hi"]); M[nm + "HiMag"] = mg(v["interval"]["lo"])
    M[nm] = tm(f"{v['value']:.1f}"); M[nm + "Lo"] = tm(v["interval"]["lo_rounded"]); M[nm + "Hi"] = tm(v["interval"]["hi_rounded"])
M["VWdrawThreeReachLet"] = str(L["in_support"]["keys"]); M["VWdrawThreeAlienLet"] = str(L["out_of_support"]["keys"])
assert abs(L["stored_definition_check"]["in_support"]["value"] + 8.20) < 0.01      # the string-scored statistic reproduces
for k in ("CRlExTwoThreeNevSibExD", "GRlDefAlAccD"):
    v = XV[k]["value"]; RN[k] = ("+" if round(v, 1) >= 0 else "") + tm(f"{round(v, 1) + 0.0:.1f}")
for k in ("GAuditRsOneLa", "GAuditRlRd"):
    RN[k] = str(int(XV[k]["value"] + 0.5))
RN["GAuditHeldRlLongDfPts"] = f"{XV['GAuditHeldRlLongDfPts']['value']:.1f}"
for k in ("GAuditRlLongLa", "GAuditRsOneDf", "GAuditRlLongDf"):
    assert XV[k]["rounded"] == XV[k]["printed"], k                                    # unchanged by exact recomputation

# 10. Per-seed values of the pipeline table that no earlier generator wrote: the RL-only student's share of the 2,124 prompts solved
#     (raw eval files, as in section 8) and the two-stage students' mean test accuracy (res/e10_inherit_s*.json, test_accuracy).
for sd, nm in ((0, "Zero"), (1, "One"), (2, "Two")):
    acc = 100 * sum(float(_same(_nev[sd][i][0], g)) for i, (g, f) in _lab.items()) / len(_lab)
    M[f"VMrlOnly{nm}"] = f"{acc:.1f}"
    ta = json.load(open(f"res/e10_inherit_s{sd}.json"))["test_accuracy"]
    two = [ta["distill_then_rl"]["tQa"], ta["distill_then_rl"]["tQb"]]
    M[f"VMtestTwo{nm}"] = f"{(two[0] + two[1]) / 2:.1f}"

_TG = {json.loads(l)["idx"]: json.loads(l)["gold"] for l in open("../data/gsm_test.jsonl")}
def _test(run):
    d = _ans(f"../res/runs/{run}/eval_end_test.jsonl")
    return 100 * sum(float(_same(d[i][0], g)) for i, g in _TG.items() if i in d) / len(_TG)
_t9 = [_test(f"ms_q15_{f}_dsftQfull_s1_true900_s1") for f in ("tQa", "tQb")]
M["VMtestTwoNine"] = f"{sum(_t9) / 2:.1f}"                                                  # 77.1 in the hand-typed table
for sd, nm in ((0, "Zero"), (1, "One"), (2, "Two")):
    ta = json.load(open(f"res/e10_inherit_s{sd}.json"))["test_accuracy"]["distill_then_rl"]
    assert abs((_test(f"ms_q15_tQa_dsftQfull{_sfx(sd)}_true450{_sfx(sd)}") + _test(f"ms_q15_tQb_dsftQfull{_sfx(sd)}_true450{_sfx(sd)}")) / 2 - (ta["tQa"] + ta["tQb"]) / 2) < 0.01

# 11. The per-seed shares of the pipeline table, recomputed from raw eval files and rounded once (the earlier generator rounded the
#     2-decimal values of res/e10_inherit_s*.json again; e.g. seed 1's unexposed share is 1422/2124 = 66.949%, printed 67.0 before).
_OTH = {"tQa": "tQb", "tQb": "tQa"}
for sd, nm in ((0, "Zero"), (1, "One"), (2, "Two")):
    for stage, pre, run in (("dist", "VMdist", lambda f: f"q15_{f}_dsftQfull{_sfx(sd)}"), ("rl", "VMrl", lambda f: f"ms_q15_{f}_dsftQfull{_sfx(sd)}_true450{_sfx(sd)}")):
        st = {f: _ans(f"../res/runs/{run(f)}/eval_end_train.jsonl") for f in ("tQa", "tQb")}
        ex = 100 * sum(float(_same(st[f][i][0], g)) for i, (g, f) in _lab.items()) / len(_lab)
        tw = 100 * sum(float(_same(st[_OTH[f]][i][0], g)) for i, (g, f) in _lab.items()) / len(_lab)
        e10 = json.load(open(f"res/e10_inherit_s{sd}.json"))["after_distillation" if stage == "dist" else "after_true_key_rl"]
        assert abs(e10["acc_exposed"] - ex) < 0.006 and abs(e10["acc_twin"] - tw) < 0.006, (sd, stage, ex, tw)
        RN[f"{pre}Exp{nm}"] = f"{ex:.1f}"; RN[f"{pre}Twin{nm}"] = f"{tw:.1f}"

# 12. The share of prompts that the between-stage check flags (at most 3 true answers of 16 after distillation), the base rate beside
#     \VMlowShare (res/e10_inherit_s*.json, stage_boundary.exposed.end_truth_share_by_stage1_count, element 1 of each bin = prompts).
_lr = []
for sd in (0, 1, 2):
    n = {k: v[1] for k, v in json.load(open(f"res/e10_inherit_s{sd}.json"))["stage_boundary"]["exposed"]["end_truth_share_by_stage1_count"].items()}
    assert sum(n.values()) == 2124
    _lr.append(100 * (n["0"] + n["1-3"]) / 2124)
M["VMlowRowsMin"], M["VMlowRowsMax"] = f"{min(_lr):.1f}", f"{max(_lr):.1f}"                       # 60.2 and 62.7

# 13. Figure 2b on one definition (v2.8.2; number audit item 7). res/gate_pred_v28.json is written by code/paper_gate_pred.py: for the
#     24 one-round rejection-sampling runs, the share of a file's wrong labels that the round sampled (a finished reply gave the label)
#     against the share predicted from the base model's 16 samples with the unbiased estimate 1 - C(16-c, 8)/C(16, 8), c counting
#     finished samples that give the label. The macro is the largest gap, rounded up so that "within" holds (1.0999 -> 1.1).
_gp = json.load(open("res/gate_pred_v28.json")); _g = [100 * abs(v["predicted"] - v["measured"]) for v in _gp["runs"].values()]
assert len(_g) == 24 and _gp["n_teacher"] == 16 and _gp["n_synthetic"] == 8 and abs(max(_g) - _gp["max_gap_points"]) < 1e-3
import math as _math
RN["GHearPredMaxGap"] = f"{_math.ceil(max(_g) * 10 - 1e-6) / 10:.1f}"; assert RN["GHearPredMaxGap"] == "1.1" and max(_g) <= 1.1

open("v2/nums_v28.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items()) + "".join(f"\\renewcommand{{\\{k}}}{{{v}}}\n" for k, v in RN.items())); print(M, RN)
