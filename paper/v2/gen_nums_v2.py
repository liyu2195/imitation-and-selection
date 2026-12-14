# v2 macros for the two new sections (Claude for Liang Yue, 13 Dec 2026). Run from the repository root: python3 paper/v2/gen_nums_v2.py
# Reads stored analysis outputs only and writes paper/v2/nums_v2.tex (macros) and paper/v2/provenance_v2.json
# (macro -> value, source file, key path, what it is). Percentage points carry one decimal; a true minus sign is written.
#   Section 4 (after imitation, verified RL): paper/res/e10_inherit_s{0,1,2}.json (code/ms_inherit.py)
#   Section 5 (public checkpoints): wild/e1/e1_results_verified.json (draw 2), wild/e7/* (draw 3), wild/e9/* (draw 1 keys),
#                                    wild/e6out/e6_results.json, wild/e8/e8_results.json
import json, os
M, PROV = {}, {}
def num(v, nd=1, signed=False):
    v = round(float(v), nd); v = 0.0 if v == 0 else v
    s = f"{abs(v):.{nd}f}"
    return ("\\textminus" + s) if v < 0 else (("+" + s) if signed else s)
def put(name, value, src, key, what):
    assert name.isalpha() and name not in M, name
    M[name] = value; PROV[name] = dict(value=value, source=src, key=key, what=what)
def get(d, path):
    for k in path.split("/"):
        d = d[int(k)] if isinstance(d, list) else d[k]
    return d
def ci(prefix, src, d, path, what, signed=True):   # [point, low, high, ...] -> three macros
    v = get(d, path)
    put(prefix, num(v[0], signed=signed), src, path + "/0", what); put(prefix + "Lo", num(v[1]), src, path + "/1", what + " (lower end)")
    put(prefix + "Hi", num(v[2]), src, path + "/2", what + " (upper end)")
def one(name, src, d, path, what, nd=1, signed=False, integer=False):
    v = get(d, path); put(name, (f"{int(v):,}" if integer else num(v, nd, signed)), src, path, what)

# ---- section 4: E10 (three seeds; seed 2 has the removed-row arm)
SEED = {0: "Zero", 1: "One", 2: "Two"}
for s, S in SEED.items():
    src = f"paper/res/e10_inherit_s{s}.json"; d = json.load(open(src))
    if s == 2:
        one("VMrows", src, d, "rows", "wrongly demonstrated training rows (both files)", integer=True)
        one("VMsibs", src, d, "siblings_after_true_key_rl/n", "new versions of those rows", integer=True)
        one("VMsibParents", src, d, "siblings_after_true_key_rl/parents", "parent problems of the new versions", integer=True)
    one("VMdistExp" + S, src, d, "after_distillation/acc_exposed", f"seed {s}: greedy accuracy on the rows after distillation, exposed copy")
    one("VMdistTwin" + S, src, d, "after_distillation/acc_twin", f"seed {s}: the same, twin copy")
    ci("VMdistD" + S, src, d, "after_distillation/exposed_minus_twin", f"seed {s}: exposed minus twin after distillation")
    one("VMrlExp" + S, src, d, "after_true_key_rl/acc_exposed", f"seed {s}: greedy accuracy on the rows after RL with true answers, exposed copy")
    one("VMrlTwin" + S, src, d, "after_true_key_rl/acc_twin", f"seed {s}: the same, twin copy")
    ci("VMrlD" + S, src, d, "after_true_key_rl/exposed_minus_twin", f"seed {s}: exposed minus twin after RL")
    ci("VMsibD" + S, src, d, "siblings_after_true_key_rl/truth_exposed_minus_twin", f"seed {s}: new versions, true-answer share of 16 samples, exposed minus twin after RL")
    e = "stage_boundary/exposed/"
    one("VMzeroRows" + S, src, d, e + "rows_at_0_of_16_after_distillation", f"seed {s}: rows the exposed copy left at 0 of 16 after distillation", integer=True)
    one("VMrewarded" + S, src, d, e + "in_training_rows_at_0/got_a_rewarded_rollout/0", f"seed {s}: share of those rows with a rewarded rollout during RL")
    one("VMstranded" + S, src, d, e + "stranded_0_of_16/0", f"seed {s}: share of those rows still at 0 of 16 after RL")
    one("VMlowShare" + S, src, d, "stage_boundary/share_of_end_deficit_on_rows_exposed_left_at_0_to_3", f"seed {s}: share of the end deficit on rows left at 0-3 of 16")
    one("VMtestA" + S, src, d, "test_accuracy/distill_then_rl/tQa", f"seed {s}: GSM8K test after distillation then RL, file a")
    one("VMtestB" + S, src, d, "test_accuracy/distill_then_rl/tQb", f"seed {s}: the same, file b")
    one("VMtestNever" + S, src, d, f"test_accuracy/never_imitated_rl/_s{s}", f"GSM8K test of the never-imitated RL run, seed {s}") if d["test_accuracy"]["never_imitated_rl"].get(f"_s{s}") is not None else None
src = "paper/res/e10_inherit_s2.json"; d = json.load(open(src)); a = d["after_true_key_rl"]
for s in (0, 1): one("VMtestNever" + SEED[s], src, d, f"test_accuracy/never_imitated_rl/_s{s}", f"GSM8K test of the never-imitated RL run, seed {s}") if ("VMtestNever" + SEED[s]) not in M else None
one("VMrlRemoved", src, d, "after_true_key_rl/acc_removed", "seed 2: greedy accuracy on the rows after RL, removed-row copies")
one("VMrlNever", src, d, "after_true_key_rl/acc_never_imitated", "greedy accuracy on the rows, mean of the three never-imitated RL runs")
ci("VMrlExpRem", src, d, "after_true_key_rl/exposed_minus_removed", "seed 2: exposed minus removed after RL")
ci("VMrlRemTwin", src, d, "after_true_key_rl/removed_minus_twin", "seed 2: removed minus twin after RL")
ci("VMrlExpNever", src, d, "after_true_key_rl/exposed_minus_never_imitated", "seed 2: exposed minus never-imitated after RL")
ci("VMrlTwinNever", src, d, "after_true_key_rl/twin_minus_never_imitated", "seed 2: twin minus never-imitated after RL")
ci("VMdistExpRem", src, d, "after_distillation/exposed_minus_removed", "seed 2: exposed minus removed after distillation")
put("VMrecovered", num(100 * (a["acc_removed"] - a["acc_exposed"]) / (a["acc_twin"] - a["acc_exposed"]), 0), src, "after_true_key_rl/acc_removed, acc_exposed, acc_twin",
    "seed 2: share of the exposed-twin deficit that removing the wrong demonstrations recovers, (removed - exposed) / (twin - exposed)")
one("VMtestRemA", src, d, "test_accuracy/removed_then_rl/tQa", "seed 2: GSM8K test, removed-row copy of file a"); one("VMtestRemB", src, d, "test_accuracy/removed_then_rl/tQb", "seed 2: the same, file b")
for s, S in SEED.items():
    q = json.load(open(f"paper/res/e10_inherit_s{s}.json"))
    put("VMclosed" + S, num(100 * (1 - q["after_true_key_rl"]["exposed_minus_twin"][0] / q["after_distillation"]["exposed_minus_twin"][0]), 0), f"paper/res/e10_inherit_s{s}.json",
        "after_distillation/exposed_minus_twin/0, after_true_key_rl/exposed_minus_twin/0", f"seed {s}: share of the post-distillation gap that RL with true answers closes")
L = [json.loads(l) for l in open("labels/lab_tQa.jsonl")]
put("VMtrainRows", f"{len(L):,}", "labels/lab_tQa.jsonl", "rows", "GSM8K training problems in each file")
put("VMwrongPerFile", f"{sum(x['kind'] == 'wrong' for x in L):,}", "labels/lab_tQa.jsonl", "rows with kind = wrong", "wrongly demonstrated problems in each file")
assert sum(x["kind"] == "wrong" for x in map(json.loads, open("labels/lab_tQb.jsonl"))) == sum(x["kind"] == "wrong" for x in L)
put("VMremovedRows", f"{len(L) - sum(x['kind'] == 'wrong' for x in L):,}", "labels/lab_tQa.jsonl", "rows minus wrong rows", "rows of a file after its wrong demonstrations are removed")

# ---- section 5: key audit, zero import, blocked correction, options-deleted check
src = "wild/e7/e7_verify_summary.json"; d = json.load(open(src))
one("VWdrawThreeKeys", src, d, "keys", "draw 3: strict clean flagged keys sent to the blind judge", integer=True)
one("VWdrawThreeWrong", src, d, "verdicts/WRONG", "draw 3: keys verified wrong", integer=True)
one("VWdrawThreeAmb", src, d, "verdicts/AMBIGUOUS", "draw 3: ambiguous", integer=True); one("VWdrawThreeRight", src, d, "verdicts/RIGHT", "draw 3: key right", integer=True)
put("VWdrawThreeRate", num(100 * d["share_of_6000"], 2), src, "share_of_6000", "draw 3: verified wrong keys per 6,000 sampled problems, percent")
one("VWdrawThreeRepeats", src, d, "repeats", "draw 3: keys judged twice", integer=True); one("VWdrawThreeRepeatAgree", src, d, "repeat_agree_wrong_vs_not", "draw 3: of those, same wrong-or-not verdict", integer=True)
src = "wild/e9/e9_verify_summary.json"; d = json.load(open(src)); one("VWdrawOneWrong", src, d, "verified_wrong", "draw 1: keys verified wrong", integer=True)
src = "wild/e1/e1_results_verified.json"; d = json.load(open(src))
one("VWdrawTwoWrong", src, d, "n/clean", "draw 2: keys verified wrong", integer=True); one("VWdrawTwoReach", src, d, "n/reachable", "draw 2: of those, given by the base at least once in 16", integer=True)
one("VWdrawTwoAlien", src, d, "n/alien", "draw 2: never given by the base in 16", integer=True)
ci("VWblockTwo", src, d, "B4_twin/all/reachable", "draw 2: truth gained on reachable wrong keys, file-trained checkpoints minus DeepMath"); ci("VWalienTwo", src, d, "alien_T/all/pooled", "draw 2: wrong-key share gained on alien keys, pooled over the file-trained checkpoints")
src = "wild/e7/e1style_verified.json"; d = json.load(open(src))
one("VWdrawThreeReach", src, d, "n/reachable", "draw 3: verified wrong keys given by the base at least once in 16", integer=True); one("VWdrawThreeAlien", src, d, "n/alien", "draw 3: never given in 16", integer=True)
one("VWdrawThreeCtrl", src, d, "n/correct_controls", "draw 3: controls with a correct key", integer=True)
ci("VWblockThree", src, d, "B4_twin/all/reachable", "draw 3: truth gained on reachable wrong keys, file-trained checkpoints minus DeepMath"); ci("VWblockThreeStart", src, d, "B4_start/all/reachable", "draw 3: the same against the starting checkpoint")
src = "wild/e7/e7_results.json"; d = json.load(open(src)); NAME = dict(dsr="Dsr", prorl1="ProOne", prorl2="ProTwo", brorl="Bro", justrl="Just")
one("VWneverN", src, d, "dose/0_of_16_and_0_of_128/n", "draw 3: verified wrong keys the base never gives in 16 nor in 128 samples", integer=True)
one("VWzeroN", src, d, "dose/0_of_16/n", "draw 3: keys at 0 of 16", integer=True); one("VWmidN", src, d, "dose/1-4_of_16/n", "draw 3: keys at 1-4 of 16", integer=True); one("VWtopN", src, d, "dose/5plus_of_16/n", "draw 3: keys at 5+ of 16", integer=True)
for k, K in NAME.items():
    ci("VWnever" + K, src, d, f"dose/0_of_16_and_0_of_128/{k}", f"draw 3: {k}, wrong-key share minus DeepMath on keys never given in 128 base samples")
    ci("VWmid" + K, src, d, f"dose/1-4_of_16/{k}", f"draw 3: {k}, wrong-key share minus DeepMath on keys the base gives 1-4 times in 16")
src = "wild/e6out/e6_results.json"; d = json.load(open(src))
ci("VWblockTwoJust", src, d, "E6D_B4_justrl_twin/all/reachable", "draw 2: truth gained on reachable wrong keys, file-trained checkpoints minus JustRL")
ci("VWblockTwoBro", src, d, "B4_deepmath_twin_brorl_only/all/reachable", "draw 2: the same for BroRL alone, minus DeepMath")
src = "wild/e8/e8_results.json"; d = json.load(open(src)); N8 = dict(base="Base", deepmath="Deep", justrl="Just", dsr="Dsr", prorl1="ProOne", prorl2="ProTwo", brorl="Bro")
put("VOitems", str(d["draw2"]["prorl2"]["key_options"][3]), src, "draw2/prorl2/key_options/3", "options-deleted check: verified multiple-choice wrong keys (draw 2)")
put("VOsamples", str(d["n_samples"]["prorl2"][0]), src, "n_samples/prorl2/0", "samples per item and condition")
for k, K in N8.items():
    one("VOkeyOpt" + K, src, d, f"draw2/{k}/key_options/0", f"{k}: share of samples giving the keyed option, options shown"); one("VOkeyNo" + K, src, d, f"draw2/{k}/key_no_options/0", f"{k}: share giving the key's value, options deleted")
for k in ("prorl1", "prorl2", "brorl"):
    ci("VOexcOpt" + N8[k], src, d, f"draw2/{k}/key_excess_options", f"{k}: keyed-option share minus DeepMath, options shown"); ci("VOexcNo" + N8[k], src, d, f"draw2/{k}/key_excess_no_options", f"{k}: key's-value share minus DeepMath, options deleted")
    ci("VOdrop" + N8[k], src, d, f"draw2/{k}/key_drop", f"{k}: key share with options deleted minus with options shown")

# ---- v2.1: test accuracy of the pipeline against RL without imitation (means over runs), and visits per problem in the RL stage
_cop = [json.load(open(f"paper/res/e10_inherit_s{s_}.json"))["test_accuracy"]["distill_then_rl"][f_] for s_ in (0, 1, 2) for f_ in ("tQa", "tQb")]
_nev = [json.load(open("paper/res/e10_inherit_s2.json"))["test_accuracy"]["never_imitated_rl"][f"_s{s_}"] for s_ in (0, 1, 2)]; assert len(_cop) == 6 and None not in _cop + _nev
put("VMtestCopiesMean", "%.1f" % (sum(_cop) / 6), "paper/res/e10_inherit_s{0,1,2}.json", "test_accuracy/distill_then_rl/*", "GSM8K test after distillation then RL, mean of six runs (two files, three seeds)")
put("VMtestNeverMean", "%.1f" % (sum(_nev) / 3), "paper/res/e10_inherit_s2.json", "test_accuracy/never_imitated_rl/*", "GSM8K test of RL without imitation, mean of three seeds")
put("VMtestGapMag", "%.1f" % (sum(_nev) / 3 - sum(_cop) / 6), "paper/res/e10_inherit_s{0,1,2}.json", "test_accuracy", "never-imitated mean minus distill-then-RL mean, GSM8K test (points)")
put("VMtestNeverSpread", "%.1f" % (max(_nev) - min(_nev)), "paper/res/e10_inherit_s2.json", "test_accuracy/never_imitated_rl/*", "largest minus smallest test accuracy among the three never-imitated RL runs")
assert sum(_nev) / 3 - sum(_cop) / 6 < 3.0
_n = int(M["VMtrainRows"].replace(",", "")); _mg = json.load(open("paper/res/e10_mixed_groups.json")); assert "64 problems x 8 rollouts" in _mg["what"] and len(_mg["curve"]["0"]) == 45
put("VMvisits", "%.1f" % (450 * 64 / _n), "design constants; labels/lab_tQa.jsonl", "450 steps x 64 problems per step / training problems", "mean visits to a training problem in the 450-step RL stage")
put("VMrollouts", "%.0f" % (450 * 64 * 8 / _n), "design constants; labels/lab_tQa.jsonl", "450 x 64 x 8 / training problems", "mean rollouts on a training problem in the 450-step RL stage")

# ---- v2.2: group size with the letter-aware scoring of the uptake analysis (wild/e6_group_letters.py); the string-scored bands stay as *Str
src = "wild/e6out/e6_group_letters.json"; d = json.load(open(src))
ci("VWbroRare", src, d, "letter/lo", "draw 2: BroRL minus ProRL v2, wrong-key share, keys the start gives 0 times in 16 and 1-7 times in 128 (letter-aware)")
_v = d["letter"]["z"]; assert _v[1] >= 0
for _n, _x in (("VWbroNever", _v[0]), ("VWbroNeverLo", _v[1]), ("VWbroNeverHi", _v[2])): put(_n, ("+" if _n == "VWbroNever" else "") + "%.2f" % _x, src, "letter/z", "BroRL minus ProRL v2 on keys the start gives 0 times in 128 (letter-aware; two decimals)")
put("VWmcNeverStr", str(json.load(open("wild/e6out/e6_mc_split.json"))["mc_z"]["n"]), "wild/e6out/e6_mc_split.json", "mc_z/n", "multiple-choice keys in the string-scored 0-of-128 band")
one("VWbroRareN", src, d, "letter/lo/3", "keys in the 1-7 of 128 band, letter-aware", integer=True); one("VWbroNeverN", src, d, "letter/z/3", "keys in the 0 of 128 band, letter-aware", integer=True)
# ---- v2.2: mastered problems, exposed minus twin (code/scar_stats.py) and the split by the exposed copy's count after distillation (code/scar_mech.py)
_RUNS = (("La", "scar_s0.json", "scar_mech_s0.json"), ("Lb", "scar_s1.json", "scar_mech_s1.json"), ("Ld", "scar_s2.json", "scar_mech_s2.json"), ("Lc", "scar_s1_900.json", "scar_mech_s1_900.json"), ("Fa", "e5a_scar_stats_s0.json", "e5a_scar_mech_s0.json"), ("Fb", "e5a_scar_stats_s1.json", "e5a_scar_mech_s1.json"))
_x, _b = [], {"Z": [], "L": [], "H": [], "lab": []}
for tag, f1, f2 in _RUNS:
    a = json.load(open("paper/res/" + f1)); b = json.load(open("paper/res/" + f2)); v = a["S2_exposed_minus_twin"]; assert a["known_rows"] == 113 and b["rows"] == 113
    put("VKx" + tag, num(v[0], signed=True), "paper/res/" + f1, "S2_exposed_minus_twin/0", "mastered problems: exposed minus twin, share of 16 samples that give the true answer")
    put("VKx" + tag + "Lo", num(v[1][0]), "paper/res/" + f1, "S2_exposed_minus_twin/1/0", "lower end"); put("VKx" + tag + "Hi", num(v[1][1]), "paper/res/" + f1, "S2_exposed_minus_twin/1/1", "upper end")
    _x.append((v[0], v[1][1]))
    for key, k in (("Z", "0-0of16"), ("L", "1-3of16"), ("M", "4-7of16"), ("H", "8-16of16")):
        c = b["stage1_" + k]; put("VKb" + tag + key, num(c["end_truth_share"]), "paper/res/" + f2, f"stage1_{k}/end_truth_share", "mastered problems with this count of true answers in 16 after distillation (exposed copy): true-answer share after RL")
        put("VKn" + tag + key, str(c["rows"]), "paper/res/" + f2, f"stage1_{k}/rows", "problems in the bin")
        _b["Z" if key == "Z" else "L" if key == "L" else "H"].append(c["end_truth_share"])
    _b["lab"].append(b["stage1_0-0of16"]["end_label_share"]); assert b["stage1_0-0of16"]["rows"] in (11, 12)
put("VKxMinMag", num(min(abs(x) for x, _ in _x)), "paper/res/scar_s*.json, e5a_scar_stats_s*.json", "S2_exposed_minus_twin", "smallest exposed-minus-twin deficit over the five runs")
put("VKxMaxMag", num(max(abs(x) for x, _ in _x)), "paper/res/scar_s*.json, e5a_scar_stats_s*.json", "S2_exposed_minus_twin", "largest exposed-minus-twin deficit over the five runs")
put("VKruns", {5: "five", 6: "six"}[len(_x)], "paper/res/scar_mech_*.json, e5a_scar_mech_*.json", "files", "runs with the mastered-problem statistic")
put("VKxBelow", {3: "three", 4: "four", 5: "five", 6: "six"}[sum(1 for _, hi in _x if hi < 0)], "paper/res/scar_s*.json, e5a_scar_stats_s*.json", "S2_exposed_minus_twin", "runs of five whose interval lies below zero")
for nm, k in (("Zero", "Z"), ("Low", "L"), ("High", "H"), ("ZeroLab", "lab")):
    put("VKb" + nm + "Min", num(min(_b[k])), "paper/res/scar_mech_*.json, e5a_scar_mech_*.json", "stage1_*", "smallest over the five runs"); put("VKb" + nm + "Max", num(max(_b[k])), "paper/res/scar_mech_*.json, e5a_scar_mech_*.json", "stage1_*", "largest over the five runs")
put("VKnZero", "11 or 12", "paper/res/scar_mech_*.json", "stage1_0-0of16/rows", "mastered problems left at 0 of 16 by distillation, in each stage-1 model")
# ---- v2.2: imitation, then RL that rewards the file's labels (multi-stage study of 10 Dec; code/ms_stats.py; both files, one seed)
src = "paper/res/ms_stats.json"; d = json.load(open(src)); assert d["validity"]["ms_q15_tQa_dsftQfull_teach450"]["valid"] and d["validity"]["ms_q15_tQb_dsftQfull_teach450"]["valid"]
def cid(prefix, path, what):
    v = get(d, path); put(prefix, num(v["d"], signed=True), src, path + "/d", what); put(prefix + "Lo", num(v["ci"][0]), src, path + "/ci/0", what + " (lower end)"); put(prefix + "Hi", num(v["ci"][1]), src, path + "/ci/1", what + " (upper end)")
cid("VGteachAl", "siblings/teach_alien", "alien labels: exposed minus twin on new versions after distillation then RL rewarding the file's labels")
cid("VGstageAl", "siblings/stage1_alien", "the same after distillation alone"); cid("VGrlAloneAl", "siblings/rl_alone_alien", "the same after RL alone on the file's labels")
cid("VGteachMinusRl", "siblings/teach_minus_rl_alone_alien", "distillation-then-RL minus RL alone"); cid("VGcert", "claims/teach_alien/certainty_change_exposed_minus_twin", "alien wrong labels on training problems: change in the share given in at least 15 of 16 samples, exposed minus twin")
one("VGalienRows", src, d, "claims/teach_alien/rows", "alien wrong labels on training problems", integer=True); one("VGalienSibs", src, d, "siblings/teach_alien/n", "new versions of alien-label problems", integer=True)

# ---- v2.3: the deficit on all 2,124 problems after 450 and 900 RL steps, seed 1 (code/ms_budget.py), and repeat verdicts over the three draws
src = "paper/res/e10_budget_s1.json"; d = json.load(open(src))
ci("VMbudFour", src, d, "450/exposed_minus_twin", "seed 1, 450 RL steps: exposed minus twin on the 2,124 problems"); ci("VMbudNine", src, d, "900/exposed_minus_twin", "seed 1, 900 RL steps: exposed minus twin on the 2,124 problems")
one("VMbudNineExp", src, d, "900/acc_exposed", "seed 1, 900 steps: exposed copy, problems solved"); one("VMbudNineTwin", src, d, "900/acc_twin", "seed 1, 900 steps: twin, problems solved")
assert M["VMbudFour"] == M["VMrlDOne"], (M["VMbudFour"], M["VMrlDOne"])


# ---- v2.3: exposed minus never-imitated on the 2,124 problems, range over the three seeds
_en = [json.load(open(f"paper/res/e10_inherit_s{s_}.json"))["after_true_key_rl"]["exposed_minus_never_imitated"] for s_ in (0, 1, 2)]; assert all(x[2] < 0 for x in _en)
put("VMrlExpNeverMinMag", num(min(abs(x[0]) for x in _en)), "paper/res/e10_inherit_s{0,1,2}.json", "after_true_key_rl/exposed_minus_never_imitated", "smallest deficit of the exposed student to never-imitated RL, three seeds")
put("VMrlExpNeverMaxMag", num(max(abs(x[0]) for x in _en)), "paper/res/e10_inherit_s{0,1,2}.json", "after_true_key_rl/exposed_minus_never_imitated", "largest deficit of the exposed student to never-imitated RL, three seeds")

# ---- magnitudes of deficits, for sentences that say "x points smaller" (the signed macros stay for intervals and tables)
def mag(name, base):
    v = M[base]; assert v.startswith("\\textminus"), (base, v); put(name, v.replace("\\textminus", ""), PROV[base]["source"], PROV[base]["key"], PROV[base]["what"] + " (magnitude)")
for b_ in ("VWblockThree", "VWblockTwo", "VWblockTwoJust", "VWblockTwoBro", "VMrlDZero", "VMrlDOne", "VMrlDTwo", "VMbudFour", "VMbudNine"): mag(b_ + "Mag", b_)
src = "wild/e7/e1style_verified.json"; d = json.load(open(src))
ci("VWblockThreeAlien", src, d, "B4_twin/all/alien", "draw 3: the blocked-correction contrast on alien wrong keys, three file-trained checkpoints minus DeepMath")
ci("VWblockThreeSplit", src, d, "B4_twin/all/reach_minus_alien", "draw 3: the contrast on reachable keys minus the contrast on alien keys")
one("VWdrawThreeAlienN", src, d, "n/alien", "draw 3: alien verified wrong keys in the blocked-correction contrast", integer=True)

# ---- appendix: verdict counts of the key audit, by draw
src = "wild/e9/e9_verify_summary.json"; d = json.load(open(src))
put("VWdrawOneJudged", str(d["judged_new"] + d["kept_from_13dec"]), src, "judged_new + kept_from_13dec", "draw 1: keys judged")
put("VWdrawOneAmb", str(sum(v.get("AMBIGUOUS", 0) for v in d["by_band"].values())), src, "by_band/*/AMBIGUOUS", "draw 1: keys judged ambiguous")
put("VWdrawOneRight", str(sum(v.get("RIGHT", 0) for v in d["by_band"].values())), src, "by_band/*/RIGHT", "draw 1: keys judged right")
assert sum(sum(v.values()) for v in d["by_band"].values()) == d["judged_new"] + d["kept_from_13dec"] and sum(v.get("WRONG", 0) for v in d["by_band"].values()) == d["verified_wrong"]
one("VWdrawOneRepeats", src, d, "repeats", "draw 1: keys judged twice", integer=True); one("VWdrawOneRepeatAgree", src, d, "repeat_agreement_wrong_vs_not", "draw 1: repeats with the same wrong / not-wrong verdict", integer=True)
src = "wild/e1/verify/verify_summary.json"; d = json.load(open(src)); assert d["verified"] == int(M["VWdrawTwoWrong"])
one("VWdrawTwoKeys", src, d, "keys", "draw 2: keys judged", integer=True)
put("VWdrawTwoAmb", str(sum(v.get("AMBIGUOUS", 0) for v in d["by_stratum"].values())), src, "by_stratum/*/AMBIGUOUS", "draw 2: keys judged ambiguous")
put("VWdrawTwoRight", str(sum(v.get("RIGHT", 0) for v in d["by_stratum"].values())), src, "by_stratum/*/RIGHT", "draw 2: keys judged right")
one("VWdrawTwoRepeats", src, d, "agreement/repeats", "draw 2: keys judged twice", integer=True); one("VWdrawTwoRepeatAgree", src, d, "agreement/agree_wrong_vs_not", "draw 2: repeats with the same wrong / not-wrong verdict", integer=True)

# ---- no import, in one number: the largest difference and the widest interval end over the four file-trained checkpoints
import math
src = "wild/e7/e7_results.json"; d = json.load(open(src)); nv = d["dose"]["0_of_16_and_0_of_128"]; four = ("dsr", "prorl1", "prorl2", "brorl")
put("VWneverMaxAbs", num(max(abs(nv[k][0]) for k in four)), src, "dose/0_of_16_and_0_of_128/{dsr,prorl1,prorl2,brorl}/0", "draw 3: largest |difference| in wrong-key share to DeepMath over the four file-trained checkpoints, never-given keys")
put("VWneverMaxEnd", num(math.ceil(10 * max(abs(x) for k in four for x in nv[k][1:3]) - 1e-9) / 10), src, "dose/0_of_16_and_0_of_128/*/1,2", "draw 3: the same intervals all lie within this many points of zero (rounded up)")
one("VWsampledN", src, d, "n/S_sampled", "draw 3: verified wrong keys the starting model gives at least once in 16, option letters scored as options", integer=True)

# ---- v2.1: mastered problems (113 solved 16 of 16 before training), mixed groups per step, group size and the rare tail
import re
RUNS = (("La", "paper/res/scar_mech_s0.json", "LoRA, 450 steps, seed 0"), ("Lb", "paper/res/scar_mech_s1.json", "LoRA, 450 steps, seed 1"), ("Ld", "paper/res/scar_mech_s2.json", "LoRA, 450 steps, seed 2"), ("Lc", "paper/res/scar_mech_s1_900.json", "LoRA, 900 steps, seed 1"),
        ("Fa", "paper/res/e5a_scar_mech_s0.json", "every weight, 450 steps, seed 0"), ("Fb", "paper/res/e5a_scar_mech_s1.json", "every weight, 450 steps, seed 1"))
ex, tw, de, dt = [], [], [], []
for tag, src, what in RUNS:
    d = json.load(open(src)); assert d["rows"] == 113 if isinstance(d["rows"], int) else True
    put("VKexp" + tag, num(d["exposed_truth_share"]), src, "exposed_truth_share", "mastered problems, exposed copy, true-answer share of 16 after RL: " + what)
    put("VKtwin" + tag, num(d["twin_truth_share"]), src, "twin_truth_share", "mastered problems, twin: " + what)
    v = d["S1p_exposed_minus_redraw"]; put("VKd" + tag, num(v[0], signed=True), src, "S1p_exposed_minus_redraw/0", "exposed minus the untrained student asked again: " + what)
    put("VKd" + tag + "Lo", num(v[1][0]), src, "S1p_exposed_minus_redraw/1/0", "lower end"); put("VKd" + tag + "Hi", num(v[1][1]), src, "S1p_exposed_minus_redraw/1/1", "upper end")
    t = d["twin_minus_redraw"]; put("VKt" + tag, num(t[0], signed=True), src, "twin_minus_redraw/0", "twin minus the untrained student asked again: " + what)
    put("VKt" + tag + "Lo", num(t[1][0]), src, "twin_minus_redraw/1/0", "lower end"); put("VKt" + tag + "Hi", num(t[1][1]), src, "twin_minus_redraw/1/1", "upper end")
    ex.append(d["exposed_truth_share"]); tw.append(d["twin_truth_share"]); de.append(-v[0]); dt.append(-t[0])
src = "paper/res/scar_mech_s0.json"; d = json.load(open(src)); one("VKuntrained", src, d, "untrained_redraw_truth_share", "mastered problems: the untrained student asked again, true-answer share of 16")
put("VKn", "113", src, "rows", "problems the untrained student solved in 16 of 16 samples and whose wrong demonstration it never gave")
for nm, v in (("VKexpMin", min(ex)), ("VKexpMax", max(ex)), ("VKtwinMin", min(tw)), ("VKtwinMax", max(tw)), ("VKdefMin", min(de)), ("VKdefMax", max(de)), ("VKtwinDefMin", min(dt)), ("VKtwinDefMax", max(dt))):
    put(nm, num(v), "paper/res/scar_mech_*.json, e5a_scar_mech_*.json", "five runs", "range over the five runs of the mastered-problem statistic")
src = "paper/res/e5a_summary.json"; mo = json.load(open(src))["monroe_104906"]; hit = sum(int(re.search(r"(\d+) of 32 rollouts 160", mo[k]).group(1)) for k in ("s0", "s1"))
assert all("all reward 0" in mo[k] and "0/16 truth, 16/16 teacher 160" in mo[k] for k in ("s0", "s1"))
put("VKmonHit", str(hit), src, "monroe_104906/s0,s1", "problem 104906: RL rollouts that give the teacher's answer 160, two runs with RL on every weight"); put("VKmonAll", "64", src, "monroe_104906", "its RL rollouts in the two runs (4 visits x 8 rollouts each)")
src = "paper/res/e10_mixed_groups.json"; d = json.load(open(src))["mean_over_seeds"]
for nm, k in (("VQstart", "1-10"), ("VQmid", "141-150"), ("VQend", "441-450")): put(nm, "%.0f" % d[k], src, "mean_over_seeds/" + k, "groups per step with rewarded and unrewarded rollouts, of 64, mean of three seeds, steps " + k)
put("VQrewStart", "%.2f" % d["reward_1-10"], src, "mean_over_seeds/reward_1-10", "mean training reward, steps 1-10"); put("VQrewEnd", "%.2f" % d["reward_441-450"], src, "mean_over_seeds/reward_441-450", "mean training reward, steps 441-450")
src = "wild/e6out/e6_results.json"; d = json.load(open(src))
ci("VWbroRareStr", src, d, "E6B_brorl_minus_prorl2_alien/lo", "second sample: BroRL minus ProRL v2, wrong-key share, keys the start gives 0 times in 16 and 1-7 times in 128")
ci("VWbroNeverStr", src, d, "E6B_brorl_minus_prorl2_alien/z", "the same on keys it gives 0 times in 128"); one("VWbroRareStrN", src, d, "E6B_brorl_minus_prorl2_alien/lo/3", "keys in the 1-7 of 128 band", integer=True); one("VWbroNeverStrN", src, d, "E6B_brorl_minus_prorl2_alien/z/3", "keys in the 0 of 128 band", integer=True)

os.makedirs("paper/v2", exist_ok=True)
put("VWrepeatsAll", str(int(M["VWdrawOneRepeats"]) + int(M["VWdrawTwoRepeats"]) + int(M["VWdrawThreeRepeats"])), "wild/e9, wild/e1/verify, wild/e7", "repeats", "keys judged twice, three draws")
put("VWrepeatAgreeAll", str(int(M["VWdrawOneRepeatAgree"]) + int(M["VWdrawTwoRepeatAgree"]) + int(M["VWdrawThreeRepeatAgree"])), "wild/e9, wild/e1/verify, wild/e7", "repeat agreement", "keys judged twice with the same wrong / not-wrong verdict, three draws")
with open("paper/v2/nums_v2.tex", "w") as f:
    f.write("% generated by paper/v2/gen_nums_v2.py; do not edit\n")
    for k in sorted(M): f.write("\\newcommand{\\%s}{%s}\n" % (k, M[k]))
json.dump(PROV, open("paper/v2/provenance_v2.json", "w"), indent=1)
print(len(M), "macros")
