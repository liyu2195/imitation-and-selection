# Write every number in the paper as a LaTeX macro from stored analysis outputs (Claude for Liang Yue, 5 Dec 2026).
# Inputs: paper/res/*.json written by code/paper_stats.py, code/paper_awaken.py and the other analysis scripts (see make_numbers.sh).
# Outputs: paper/nums.tex (macros) and paper/provenance.json (macro -> value, source file, key path, how it was computed).
# Values in percentage points carry one decimal; signs are written with a true minus.
import collections, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "res")
M, PROV = {}, {}

def fmt(x, signed=True, nd=1):
    if x is None: return "??"
    v = round(100 * x, nd)
    if v == 0: v = 0.0
    s = f"{abs(v):.{nd}f}"
    if v < 0: return "\\textminus" + s
    return ("+" + s) if signed else s

def put(name, value, src, key, how):
    assert name.isalpha(), name
    assert name not in M, f"duplicate macro {name}"
    M[name] = value; PROV[name] = dict(value=value, source=src, key=key, how=how)

LEARNER = {"sft": "Sft", "dsft": "Dsft", "rs1": "RsOne", "rs3": "RsThree", "rs5": "RsFive", "rl_default_150": "RlDef",
           "rl_default_450": "RlDefLong", "rl_strong_150_4seed": "RlStr", "rl_strong_150_s1": "RlStrSeedOne", "rl_strong_150_s2": "RlStrSeedTwo", "rl_strong_450_s1": "RlStrLong",
           "rl_strong_450_s2": "RlStrLongSeedTwo", "rl_strong_900_s1": "RlStrNine", "rl_kl0.2_150": "RlKlHigh", "rl_kl0.04_150": "RlKlMid",
           "rl_rep3": "RlRep", "rs1_s2": "RsOneSeedTwo", "rs3_s2": "RsThreeSeedTwo", "dsft_s2": "DsftSeedTwo"}
GROUP = {"shared": "Sh", "alien": "Al", "all": "All"}
STAT = {"difference": "D", "inheritance": "Inh", "correction": "Cor", "exposed_gold": "ExpGold", "unexposed_gold": "UnexpGold", "accuracy_difference": "AccD"}

DOSE = {"q15tQ_default_150": "DoseDef", "q15tQ_default_450": "DoseDefLong", "q15tQ_kl0.2": "DoseKlHigh", "q15tQ_kl0.04": "DoseKlMid",
        "q15tQ_kl0_s1": "DoseStr", "q15tQ_kl0_s2": "DoseStrSeedTwo", "q15tQ_kl0_450_s1": "DoseStrLong", "q15tQ_kl0_450_s2": "DoseStrLongSeedTwo",
        "q15tQ_kl0_900_s1": "DoseStrNine", "q15tQ_kl0_900_s2": "DoseStrNineSeedTwo", "q3tQ_kl0_s1": "DoseThreeStr", "q3tQ_kl0_450_s1": "DoseThreeStrLong", "q15tS_kl0_450_s1": "DoseSmolStrLong",
        "phi_kl0_s1": "DosePhiStr", "phi_tQ_kl0_s1": "DosePhiQStr", "phi_tQ_kl0_450_s1": "DosePhiQStrLong"}

def pooled(fname, prefix, names=None):
    names = names or LEARNER
    src = os.path.join("paper/res", fname); d = json.load(open(os.path.join(RES, fname)))["learners"]
    for lab, v in d.items():
        if lab not in names: continue
        L = prefix + names[lab]
        put(L + "Pairs", str(v["n_pairs"]), src, f"learners.{lab}.n_pairs", "student-teacher pairs with both crossover runs")
        pos = sum(1 for p in v["per_pair"].values() if p.get("shared") and p["shared"][0] > 0)
        put(L + "PairsPos", str(pos), src, f"learners.{lab}.per_pair.*.shared", "pairs whose shared-parent difference is above zero")
        for g, G in GROUP.items():
            if g not in v: continue
            put(L + G + "N", f"{v[g]['n']:,}", src, f"learners.{lab}.{g}.n", "siblings scored (student-teacher-sibling triples)")
            for s, S in STAT.items():
                if s not in v[g]: continue
                x = v[g][s]; key = f"learners.{lab}.{g}.{s}"
                put(L + G + S, fmt(x["d"]), src, key + ".d", f"pooled {s}, percentage points")
                if x.get("ci"):
                    put(L + G + S + "Lo", fmt(x["ci"][0], signed=False) if x["ci"][0] >= 0 else fmt(x["ci"][0]), src, key + ".ci[0]", "95% bootstrap interval over parents, lower")
                    put(L + G + S + "Hi", fmt(x["ci"][1], signed=False) if x["ci"][1] >= 0 else fmt(x["ci"][1]), src, key + ".ci[1]", "95% bootstrap interval over parents, upper")
            for arm in ("exposed", "unexposed", "untrained", "gold"):
                if arm in v[g]:
                    put(L + G + arm.capitalize() + "Rate", fmt(v[g][arm], signed=False), src, f"learners.{lab}.{g}.{arm}", f"rate of the teacher's exact wrong answer, {arm} arm")
        if v.get("gap"):   # reachable minus alien difference, parents resampled jointly
            x = v["gap"]; key = f"learners.{lab}.gap"
            put(L + "GapD", fmt(x["d"]), src, key + ".d", "pooled difference on reachable parents minus that on alien parents, percentage points")
            put(L + "GapDLo", fmt(x["ci"][0], signed=False) if x["ci"][0] >= 0 else fmt(x["ci"][0]), src, key + ".ci[0]", "95% bootstrap interval over parents, lower")
            put(L + "GapDHi", fmt(x["ci"][1], signed=False) if x["ci"][1] >= 0 else fmt(x["ci"][1]), src, key + ".ci[1]", "95% bootstrap interval over parents, upper")
        tr = v.get("train_rows", {})
        for k, K in (("heard:kept", "TrHeardKept"), ("silent:kept", "TrSilentKept"), ("heard:lift", "TrHeardLift"), ("silent:lift", "TrSilentLift")):
            if k in tr:
                put(L + K, fmt(tr[k][0], signed=k.endswith("lift")), src, f"learners.{lab}.train_rows.{k}", "training rows: share of the file's wrong labels the trained student gives (lift: minus its gold-trained twin)")

def awaken(fname, prefix):
    src = os.path.join("paper/res", fname); d = json.load(open(os.path.join(RES, fname)))
    for lab, v in d.items():
        if lab not in LEARNER: continue
        L = prefix + "Wake" + {"rl_strong_150_s1": "RlStr"}.get(lab, LEARNER[lab])   # the waking split is made on seed 1's rollouts
        for g, G in (("woken", "Woken"), ("never", "Never")):
            if g not in v: continue
            put(L + G, fmt(v[g]["d"]), src, f"{lab}.{g}.d", "alien parents: exposed minus unexposed on their siblings")
            put(L + G + "Lo", fmt(v[g]["ci"][0], signed=v[g]["ci"][0] < 0), src, f"{lab}.{g}.ci[0]", "95% bootstrap interval over parents")
            put(L + G + "Hi", fmt(v[g]["ci"][1], signed=v[g]["ci"][1] < 0), src, f"{lab}.{g}.ci[1]", "95% bootstrap interval over parents")
            put(L + G + "Parents", str(v[g]["pair_parents"]), src, f"{lab}.{g}.pair_parents", "student-parent units")
            put(L + G + "Sibs", f"{v[g]['siblings']:,}", src, f"{lab}.{g}.siblings", "siblings scored (student-sibling items)")

def awaken_kl(fname, prefix):
    """Wake split for the three KL settings at lr 1e-4, 150 steps (Qwen2.5-1.5B, Qwen2.5-0.5B's files; one pair, one seed)."""
    src = os.path.join("paper/res", fname); d = json.load(open(os.path.join(RES, fname)))
    for lab, nm in (("kl0.2_150", "KlHigh"), ("kl0.04_150", "KlMid"), ("kl0_150", "KlZero")):
        v = d[lab]
        for g, G in (("woken", "Woken"), ("never", "Never")):
            put(prefix + "WakeDose" + nm + G, fmt(v[g]["d"]), src, f"{lab}.{g}.d", "alien parents, one pair: exposed minus unexposed on their siblings")
            put(prefix + "WakeDose" + nm + G + "Lo", fmt(v[g]["ci"][0], signed=v[g]["ci"][0] < 0), src, f"{lab}.{g}.ci[0]", "95% bootstrap interval over parents")
            put(prefix + "WakeDose" + nm + G + "Hi", fmt(v[g]["ci"][1], signed=v[g]["ci"][1] < 0), src, f"{lab}.{g}.ci[1]", "95% bootstrap interval over parents")
    # range of the never-woken difference over every other split (pooled settings in gsm_awaken.json, KL 0.2 and 0 here)
    P = json.load(open(os.path.join(RES, "gsm_awaken.json")))
    vals = [(k, v["never"]["d"]) for k, v in P.items() if "never" in v] + [(k, v["never"]["d"]) for k, v in d.items() if k != "kl0.04_150"]
    lo = min(vals, key=lambda kv: kv[1]); hi = max(vals, key=lambda kv: kv[1])
    put(prefix + "WakeNeverMin", fmt(lo[1]), src + " + paper/res/gsm_awaken.json", f"min never.d over {[k for k, _ in vals]} = {lo[0]}", "never-woken alien parents, exposed minus unexposed: smallest over the other splits")
    put(prefix + "WakeNeverMax", fmt(hi[1]), src + " + paper/res/gsm_awaken.json", f"max never.d over {[k for k, _ in vals]} = {hi[0]}", "never-woken alien parents, exposed minus unexposed: largest over the other splits")
    put(prefix + "WakeNeverSplits", str(len(vals)), src + " + paper/res/gsm_awaken.json", "count", "other splits")
    put(prefix + "WakeNeverSplitsAll", str(len(vals) + 1), src + " + paper/res/gsm_awaken.json", "count + 1", "all never-sampled splits on GSM8K (the others and the KL 0.04 run)")

def cross_student():
    """The same wrong labels in students that can say them and in students that cannot (code/paper_cross.py)."""
    src = "paper/res/gsm_cross_student.json"; d = json.load(open(os.path.join(RES, "gsm_cross_student.json")))
    put("GCrossLabels", f"{d['rs1']['labels']:,}", src, "rs1.labels", "wrong labels reachable for at least one student and alien for at least one other")
    for lab, nm in (("rs1", "RsOne"), ("rs3", "RsThree")):
        for c, C_ in (("can", "Can"), ("cannot", "Cannot"), ("gap", "Gap")):
            x = d[lab][c]; key = f"{lab}.{c}"
            put("GCross" + nm + C_ + "D", fmt(x["d"]), src, key + ".d", "exposed minus unexposed on discordant labels (gap: can minus cannot), points")
            put("GCross" + nm + C_ + "Lo", fmt(x["ci"][0], signed=False) if x["ci"][0] >= 0 else fmt(x["ci"][0]), src, key + ".ci[0]", "95% bootstrap interval over labels, lower")
            put("GCross" + nm + C_ + "Hi", fmt(x["ci"][1], signed=False) if x["ci"][1] >= 0 else fmt(x["ci"][1]), src, key + ".ci[1]", "95% bootstrap interval over labels, upper")
            if "n" in x: put("GCross" + nm + C_ + "N", f"{x['n']:,}", src, key + ".n", "student-sibling records")

def firsthit():
    """When alien wrong labels are first sampled (code/paper_firsthit.py)."""
    src = "paper/res/gsm_firsthit.json"; d = json.load(open(os.path.join(RES, "gsm_firsthit.json")))
    for k, K in ((1, "One"), (2, "Two"), (3, "Three")):
        put("GAlienAdmitRound" + K, f"{100 * d['rs3'][f'round{k}']['rate']:.1f}", src, f"rs3.round{k}.rate", "% of alien wrong rows not yet admitted that round k admits, pooled over three-round runs")
    put("GAlienAdmitRuns", str(len(d["rs3"]["runs"])), src, "rs3.runs", "three-round rejection-sampling runs pooled")
    b = d["rl"]["common_150"]["buckets"][0]
    put("GAlienRlEarlyHit", f"{100 * b['rate']:.1f}", src, "rl.common_150.buckets[0].rate", "% of first visits to alien wrong rows in steps 1-50 of common-setting RL on which a rollout gives the label")
    put("GAlienRlEarlyVisits", f"{b['visits']:,}", src, "rl.common_150.buckets[0].visits", "first visits counted")
    put("GAlienRlEarlyRuns", str(len(d["rl"]["common_150"]["runs"])), src, "rl.common_150.runs", "runs pooled")

def dropped(fname="gsm_dropped.json", prefix="G"):
    """Wrong label, no label, true label (code/paper_dropped.py): contrasts on siblings of reachable and alien parents, by learner."""
    src = os.path.join("paper/res", fname); d = json.load(open(os.path.join(RES, fname)))["learners"]
    LN = {"rs1": "RsOne", "rs3": "RsThree", "grpo2_lr1e-4b0steps450": "RlStrLong"}
    CN = {"wrong_minus_absent": "WA", "absent_minus_true": "AT", "wrong_minus_true": "WT", "absent_minus_unexposed": "AU", "wrong_minus_unexposed": "WU",
          "absent_minus_untrained": "AZ", "wrong_minus_untrained": "WZ", "true_minus_untrained": "TZ", "acc_wrong_minus_absent": "AccWA", "acc_absent_minus_true": "AccAT", "true_minus_unexposed": "TU"}
    lf = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "labels", "lab_dQa.jsonl")
    if os.path.exists(lf) and prefix == "G":
        put(prefix + "DropFileRows", f"{sum(1 for _ in open(lf)):,}", "labels/lab_dQa.jsonl", "row count", "rows of a removed-row file (file a without its wrong rows)")
    for lab, v in d.items():
        if lab not in LN: continue
        L = prefix + "Drop" + LN[lab]
        put(L + "Pairs", str(len(v["pairs"])), src, f"learners.{lab}.pairs", "student-teacher pairs with the wrong-label and removed-row runs on both files")
        for g, G in (("reachable", "Sh"), ("alien", "Al")):
            c = v[g]; put(L + G + "N", f"{c['n']:,}", src, f"learners.{lab}.{g}.n", "siblings scored")
            for k, K in CN.items():
                if k not in c: continue
                x = c[k]; key = f"learners.{lab}.{g}.{k}"
                put(L + G + K, fmt(x["d"]), src, key + ".d", f"{k.replace('_', ' ')}: rate of the teacher's wrong answer (acc: correctness) on siblings, points")
                put(L + G + K + "Lo", fmt(x["ci"][0], signed=False) if x["ci"][0] >= 0 else fmt(x["ci"][0]), src, key + ".ci[0]", "95% bootstrap interval over parents, lower")
                put(L + G + K + "Hi", fmt(x["ci"][1], signed=False) if x["ci"][1] >= 0 else fmt(x["ci"][1]), src, key + ".ci[1]", "95% bootstrap interval over parents, upper")

def seeds_mean():
    """RL at the high rate, 150 steps, Qwen2.5-1.5B with Qwen2.5-0.5B's files: four seeds (s1, s2 in gsm_rl_dose.json; s3, s4 in gsm_seeds34.json)."""
    d = json.load(open(os.path.join(RES, "gsm_rl_dose.json")))["learners"]; e = json.load(open(os.path.join(RES, "gsm_seeds34.json")))["learners"]
    v = [d["q15tQ_kl0_s1"], d["q15tQ_kl0_s2"], e["q15tQ_kl0_s3"], e["q15tQ_kl0_s4"]]
    src = "paper/res/gsm_rl_dose.json + paper/res/gsm_seeds34.json"
    for g, G in (("shared", "Sh"), ("alien", "Al")):
        m = sum(x[g]["difference"]["d"] for x in v) / 4
        put("GDoseStrFourSeed" + G + "Mean", fmt(m), src, f"mean of {g}.difference.d over seeds 1-4", "RL at the high rate, 150 steps, one pair, mean of four seeds")

def check_a():
    """MATH v2 RS1 alien parents the exposed run never admitted while the unexposed run admitted their truth (code/m2_check_a.py)."""
    cell = "exposed_admitted=False|unexposed_admitted=True"
    for f, nm in (("m2_check_a_tQ.json", "CheckAQ"), ("m2_check_a.json", "CheckA")):
        p = os.path.join(RES, f)
        if not os.path.exists(p): continue
        c = json.load(open(p))["cells"][cell]; src = "paper/res/" + f
        put("M" + nm + "Sib", f"{c['siblings']:,}", src, cell + ".siblings", "teacher-error siblings in the cell")
        for k, K in (("exposed", "Exp"), ("unexposed", "Unexp"), ("untrained_maj", "Untr"), ("untrained_tries", "UntrTries")):
            put("M" + nm + K, f"{100 * c[k]:.1f}", src, f"{cell}.{k}", "rate of the teacher's exact wrong answer, %")
        put("M" + nm + "Diff", fmt(c["exposed"] - c["unexposed"]), src, f"{cell}: exposed - unexposed", "points")

def setup():
    m = json.load(open(os.path.join(HERE, "..", "labels", "labels_meta.json"))); src = "labels/labels_meta.json"
    put("GTrainN", f"{m['N']:,}", src, "N", "GSM8K training problems")
    put("GTeacherQErr", f"{100 * m['natural_rates']['tQ']:.1f}", src, "natural_rates.tQ", "Qwen2.5-0.5B majority-of-8 wrong, % of training problems")
    put("GTeacherSErr", f"{100 * m['natural_rates']['tS']:.1f}", src, "natural_rates.tS", "SmolLM2-1.7B majority-of-8 wrong, % of training problems")
    put("GFileK", f"{m['k']:,}", src, "k", "wrong labels per file")
    put("GFileShare", f"{100 * m['common_rate']:.1f}", src, "common_rate", "wrong labels per file, % of rows")
    h = json.load(open(os.path.join(HERE, "..", "labels", "heldout_meta.json"))); src = "labels/heldout_meta.json"
    put("GSibChecked", f"{h['siblings_checked']:,}", src, "siblings_checked", "siblings kept after the program and the independent solve agree")
    te = h["teacher_error"]
    put("GSibErrQ", f"{te['tQ|A'] + te['tQ|B']:,}", src, "teacher_error.tQ|A+tQ|B", "teacher-error siblings of Qwen2.5-0.5B's split parents")
    put("GSibErrS", f"{te['tS|A'] + te['tS|B']:,}", src, "teacher_error.tS|A+tS|B", "teacher-error siblings of SmolLM2's split parents")

def audits(fname, prefix):
    src = os.path.join("paper/res", fname); CR = json.load(open(os.path.join(RES, fname))); byl = {}
    for run, d in CR.items():
        if d.get("inherited_cleaned") is None or d.get("inherited_uncleaned") is None: continue
        Lr = run[run.index("_", run.index(".")) + 1:]
        Lr = {"dsftQ": "dsft", "dsftS": "dsft"}.get(Lr, Lr)
        a = byl.setdefault(Lr, {}).setdefault(d["policy"], dict(runs=0, c=0.0, u=0.0, g=0.0, fixed=0, files=0))
        a["files"] += 1; a["fixed"] += d["fixed"]   # every audited file counts for the labels fixed
        if d.get("inherited_gold") is None: continue   # the share needs the all-true run of the same learner
        a["runs"] += 1; a["c"] += d["inherited_cleaned"]; a["u"] += d["inherited_uncleaned"]; a["g"] += d["inherited_gold"]
    names = {"rs1": "RsOne", "rs3": "RsThree", "grpo2_lr1e-4b0": "Rl", "dsft": "Dsft", "grpo2": "RlDef", "grpo2_lr1e-4b0steps450": "RlLong"}
    for Lr, P in byl.items():
        if Lr not in names: continue
        for pol, v in P.items():
            nm = prefix + "Audit" + names[Lr] + {"la10": "La", "df10": "Df", "rd10": "Rd"}[pol]
            share = (v["u"] - v["c"]) / max(1e-9, v["u"] - v["g"])
            put(nm, f"{100 * share:.0f}".replace("-", "\\textminus"), src, f"runs *_{Lr} with policy {pol}", "share of the excess wrong labels kept on training rows (uncleaned minus gold-trained) removed by retraining on the audited file; sums over runs")
            put(nm + "Fixed", f"{v['fixed'] / v['files']:.0f}", src, f"runs *_{Lr} with policy {pol}", "wrong labels fixed per file (mean over files)")
        v0 = next(iter(P.values()))
        put(prefix + "Audit" + names[Lr] + "Runs", str(v0["files"]), src, f"runs *_{Lr}", "files audited (one retrained run per file and policy)")
        put(prefix + "Audit" + names[Lr] + "ShareRuns", str(v0["runs"]), src, f"runs *_{Lr}", "audited files whose learner also has an all-true run (the training-row share is over these)")
        put(prefix + "Audit" + names[Lr] + "Excess", f"{100 * (v0['u'] - v0['g']) / v0['runs']:.1f}", src, f"runs *_{Lr}", "excess: wrong labels kept by the uncleaned run minus the gold-trained run, points, mean over files")

def audit_wins(fname, prefix):
    """Per file: does the reachable-first audit remove a larger share of the training-row excess than disagreement-first?"""
    src = os.path.join("paper/res", fname); CR = json.load(open(os.path.join(RES, fname))); by = {}
    for run, d in CR.items():
        if d.get("inherited_cleaned") is None or d.get("inherited_uncleaned") is None: continue
        f, pol, rest = run.split(".", 2); Lr = rest[rest.index("_") + 1:]; Lr = {"dsftQ": "dsft", "dsftS": "dsft"}.get(Lr, Lr)
        by.setdefault(Lr, {}).setdefault(f, {})[pol] = (d["inherited_uncleaned"] - d["inherited_cleaned"]) / max(1e-9, d["inherited_uncleaned"] - (d.get("inherited_gold") or 0))
    for Lr, nm in (("rs1", "RsOne"), ("rs3", "RsThree"), ("grpo2_lr1e-4b0", "Rl"), ("dsft", "Dsft"), ("grpo2_lr1e-4b0steps450", "RlLong")):
        files = [v for v in by.get(Lr, {}).values() if "la10" in v and "df10" in v]
        if not files: continue
        put(prefix + "Audit" + nm + "LaWins", str(sum(1 for v in files if v["la10"] > v["df10"])), src, f"runs *_{Lr}, policies la10 and df10, per file",
            "files in which the reachable-first audit removes a larger share of the training-row excess than disagreement-first")

def audits_held(fname, prefix):
    src = os.path.join("paper/res", fname); CR = json.load(open(os.path.join(RES, fname))); agg = {}
    for run, d in CR.items():
        if d.get("held_cleaned") is None: continue
        Lr = run[run.index("_", run.index(".")) + 1:]; Lr = {"dsftQ": "dsft", "dsftS": "dsft"}.get(Lr, Lr)
        a = agg.setdefault(Lr, {}).setdefault(d["policy"], dict(n=0, c=0.0, u=0.0, o=0.0))
        a["n"] += 1; a["c"] += d["held_cleaned"]; a["u"] += d["held_uncleaned"]; a["o"] += d["held_other_half"]
    names = {"rs1": "RsOne", "rs3": "RsThree", "grpo2_lr1e-4b0": "Rl", "dsft": "Dsft", "grpo2_lr1e-4b0steps450": "RlLong"}
    for Lr, P in agg.items():
        if Lr not in names: continue
        for pol, a in P.items():
            share = (a["u"] - a["c"]) / (a["u"] - a["o"])
            put(prefix + "AuditHeld" + names[Lr] + {"la10": "La", "df10": "Df", "rd10": "Rd"}[pol], f"{100 * share:.0f}".replace("-", "\\textminus"), src,
                f"runs *_{Lr} with policy {pol}: held_*", "held-out siblings of the file's exposed parents: share of the excess (uncleaned minus other-half run) removed by the audit; sums over files")
        for pol, a in P.items():   # raw points: how much of the held-out excess each audit removes (mean over files)
            put(prefix + "AuditHeld" + names[Lr] + {"la10": "La", "df10": "Df", "rd10": "Rd"}[pol] + "Pts", fmt((a["u"] - a["c"]) / a["n"], signed=False), src,
                f"runs *_{Lr} with policy {pol}: held_uncleaned - held_cleaned", "held-out siblings of the file's exposed parents: points of the teacher's answer the audit removes, mean over files")
        a = next(iter(P.values()))
        put(prefix + "AuditHeld" + names[Lr] + "Excess", f"{100 * (a['u'] - a['o']) / a['n']:.1f}", src, f"runs *_{Lr}: held_uncleaned - held_other_half", "held-out excess, points, mean over files")

FROZEN = {"q15tQ_rs1": "FzRsOne", "q15tQ_rs3": "FzRsThree", "q15tQ_rs5": "FzRsFive", "q15tQ_rs5fs": "FzRsFiveSet", "q15tQ_rs5ft": "FzRsFiveTrace",
          "q15tS_rs5": "FzSmolRsFive", "q15tS_kl0_450_s2": "DoseSmolStrLongSeedTwo"}

def teacher_wake(fname, prefix):
    src = os.path.join("paper/res", fname); d = json.load(open(os.path.join(RES, fname)))
    for k, nm in (("tQ_s1", "QwenSOne"), ("tS_s1", "SmolSOne"), ("tQ_s2", "QwenSTwo"), ("tS_s2", "SmolSTwo")):
        v = d[k]
        put(prefix + "Wake" + nm + "Rows", f"{v['woken']:,}", src, f"{k}.woken", "alien wrong rows a rollout produced with reward 1 (both files)")
        put(prefix + "Wake" + nm + "Alien", f"{v['alien_rows']:,}", src, f"{k}.alien_rows", "alien wrong rows (both files)")
        put(prefix + "Wake" + nm + "Share", f"{100 * v['woken'] / v['alien_rows']:.0f}", src, f"{k}.woken/alien_rows", "% of alien wrong rows woken")

def placebo(fname, prefix):
    src = os.path.join("paper/res", fname); d = json.load(open(os.path.join(RES, fname)))
    put(prefix + "PlaceboRuns", str(len(d)), src, "len", "RS1 and RS3 runs on placebo files (four students, blind and row-matched)")
    put(prefix + "PlaceboKeptMax", f"{100 * max(v['kept'] for v in d.values()):.1f}", src, "max(*.kept)", "largest share of never-said placebo values the trained student gives on its training rows")

def mathfacts(fname, prefix):
    src = os.path.join("paper/res", fname); d = json.load(open(os.path.join(RES, fname)))
    pc = lambda x: f"{100 * x:.1f}"
    for k, nm in (("tQ", "TeacherQ"), ("tS", "TeacherG"), ("tL", "TeacherOM")):
        t = d["teachers"][k]
        put(prefix + nm + "TrainErr", pc(t["train_err"]), src, f"teachers.{k}.train_err", "majority-of-8 wrong on MATH train integer problems, %")
        put(prefix + nm + "TestErr", pc(t["test_err"]), src, f"teachers.{k}.test_err", "majority-of-8 wrong on MATH test integer problems, %")
        if t.get("sib_err") is not None: put(prefix + nm + "SibErr", pc(t["sib_err"]), src, f"teachers.{k}.sib_err", "majority wrong on checked siblings, %")
        for L, w in (("Level 1", "One"), ("Level 3", "Three"), ("Level 5", "Five")):
            if t.get("by_level") and L in t["by_level"]:
                put(prefix + nm + "Lv" + w + "Train", f"{100 * t['by_level'][L]['train_err']:.0f}", src, f"teachers.{k}.by_level.{L}.train_err", "%")
                put(prefix + nm + "Lv" + w + "Sib", f"{100 * t['by_level'][L]['sib_err']:.0f}", src, f"teachers.{k}.by_level.{L}.sib_err", "%")
    put(prefix + "TrainN", f"{d['files']['N']:,}", src, "files.N", "MATH train problems with integer answers")
    put(prefix + "FileK", f"{d['files']['k']:,}", src, "files.k", "wrong labels per file")
    put(prefix + "FileShare", pc(d["files"]["share"]), src, "files.share", "%")
    put(prefix + "SibChecked", f"{d['siblings']['checked']:,}", src, "siblings.checked", "checked siblings")
    put(prefix + "SibParents", f"{d['siblings']['parents']:,}", src, "siblings.parents", "parents with checked siblings")
    te = d["siblings"]["teacher_error"]
    t4 = d["siblings"]["teacher_error_min4"]
    put(prefix + "SibErrQ", f"{t4['tQ']:,}", src, "siblings.teacher_error_min4.tQ", "teacher-error siblings (>= 4 of 8 votes) of split parents, teacher 1")
    put(prefix + "SibErrG", f"{t4['tS']:,}", src, "siblings.teacher_error_min4.tS", "teacher-error siblings (>= 4 of 8 votes) of split parents, teacher 2")
    for L, nm in (("rs1", "RsOne"), ("dsft", "Dsft"), ("rs3", "RsThree"), ("grpo2_lr1e-4b0", "RlStr"), ("grpo2_lr1e-4b0steps450", "RlStrLong")):
        if L in d["onrow"]:
            for g, G in (("reachable", "Reach"), ("alien", "Alien")):
                v = d["onrow"][L][g]
                put(prefix + "Onrow" + nm + G, fmt(v["diff"]), src, f"onrow.{L}.{g}.diff", "exposed minus unexposed on the parent's own training problem, points")
                put(prefix + "Onrow" + nm + G + "Exp", fmt(v["exposed"], signed=False), src, f"onrow.{L}.{g}.exposed", "%")
                put(prefix + "Onrow" + nm + G + "Unexp", fmt(v["unexposed"], signed=False), src, f"onrow.{L}.{g}.unexposed", "%")
    U = d["test"]["untrained"]; R = d["test"]["runs"]
    for st, nm in (("q3", "Three"), ("q7", "Seven"), ("phi", "Phi"), ("q14", "Fourteen")):
        put(prefix + "TestUntrained" + nm, pc(U[st]), src, f"test.untrained.{st}", "MATH test integer subset accuracy, greedy, %")
    drops = [100 * (R[r] - U[r.split("_")[0]]) for r in R if "_dsft" in r and r.split("_")[0] in U]
    rs = [100 * (R[r] - U[r.split("_")[0]]) for r in R if r.endswith("_rs1") and r.split("_")[0] in U]
    put(prefix + "TestDsftDropMin", f"{-max(drops):.0f}", src, "test.runs[*_dsft*] - untrained", "smallest accuracy drop after distillation, points")
    put(prefix + "TestDsftDropMax", f"{-min(drops):.0f}", src, "test.runs[*_dsft*] - untrained", "largest accuracy drop after distillation, points")
    put(prefix + "TestRsOneMaxAbs", f"{max(abs(x) for x in rs):.1f}", src, "test.runs[*_rs1] - untrained", "largest absolute accuracy change after RS1, points")
    for suf, nm in (("_rs3", "RsThree"), ("_grpo2_lr1e-4b0", "RlStr"), ("_grpo2_lr1e-4b0steps450", "RlStrLong")):
        ch = [100 * (R[r] - U[r.split("_")[0]]) for r in R if r.endswith(suf) and "gold" not in r and r.split("_")[0] in U]
        if ch: put(prefix + "Test" + nm + "MaxAbs", f"{max(abs(x) for x in ch):.1f}", src, f"test.runs[*{suf}] - untrained", f"largest absolute MATH test accuracy change, {len(ch)} runs, points")
    hi = [100 * (R[r] - U[r.split("_")[0]]) for r in R if (r.endswith("_rs3") or r.endswith("_grpo2_lr1e-4b0") or r.endswith("_grpo2_lr1e-4b0steps450")) and "gold" not in r and r.split("_")[0] in U]
    if hi:
        put(prefix + "TestHighMin", fmt(min(hi) / 100), src, "test.runs[*_rs3, *_grpo2_lr1e-4b0, *_grpo2_lr1e-4b0steps450] - untrained", f"lowest MATH test accuracy change over {len(hi)} RS3 and high-rate RL (150 and 450 steps) runs, points")
        put(prefix + "TestHighMax", fmt(max(hi) / 100), src, "test.runs[*_rs3, *_grpo2_lr1e-4b0, *_grpo2_lr1e-4b0steps450] - untrained", f"highest MATH test accuracy change over {len(hi)} RS3 and high-rate RL (150 and 450 steps) runs, points")

def tvs(fname, prefix):
    src = os.path.join("paper/res", fname); d = json.load(open(os.path.join(RES, fname)))
    names = {"rs1": "RsOne", "rs3": "RsThree", "rs5": "RsFive", "grpo2": "RlDef", "grpo2_lr1e-4b0_4seed": "RlStr", "grpo2_lr1e-4b0": "RlStrSeedOne", "dsft": "Dsft", "sft": "Sft"}
    for L, v in d.items():
        if L not in names or not isinstance(v, dict): continue
        for g, G in (("p16pos", "Reach"), ("p16zero", "Alien")):
            if g not in v: continue
            n, tr, sb = v[g]["parents"], v[g]["train_d"], v[g]["sib_d"]
            put(prefix + "Tvs" + names[L] + G + "Train", fmt(tr), src, f"{L}.{g}[1]", "exposed minus unexposed on the parent's own training problem (same parents as the sibling contrast), points")
            put(prefix + "Tvs" + names[L] + G + "Sib", fmt(sb), src, f"{L}.{g}[2]", "exposed minus unexposed on the parent's siblings, points")

def train(fname, prefix):
    src = os.path.join("paper/res", fname); d = json.load(open(os.path.join(RES, fname)))
    g = [abs(v["predicted"] - v["measured"]) for v in d["hearing_pred"].values()]
    put(prefix + "HearPredRuns", str(len(g)), src, "hearing_pred", "one-round rejection-sampling runs compared")
    put(prefix + "HearPredMaxGap", f"{100 * max(g):.1f}", src, "hearing_pred.*", "largest |predicted - measured| share of wrong rows heard, points")
    put(prefix + "HearPredMeanGap", f"{100 * sum(g) / len(g):.1f}", src, "hearing_pred.*", "mean |predicted - measured|, points")
    for run, nm in (("q14_tQa_rs1", "FourteenA"), ("q14_tQb_rs1", "FourteenB")):
        v = d["kept_by_admission"][run]
        put(prefix + nm + "Admitted", str(v["admitted"]), src, f"kept_by_admission.{run}.admitted", "wrong rows admitted by round 1")
        put(prefix + nm + "KeptAdm", f"{100 * v['kept_admitted']:.0f}", src, f"kept_by_admission.{run}.kept_admitted", "% of admitted wrong rows on which the trained student gives the label")
        put(prefix + nm + "KeptNot", f"{100 * v['kept_not_admitted']:.1f}", src, f"kept_by_admission.{run}.kept_not_admitted", "% of the other wrong rows")
    for st, nm in (("q15", "OneHalf"), ("q3", "Three"), ("phi", "Phi"), ("q7", "Seven"), ("q14", "Fourteen")):
        vs = [d["kept_by_admission"].get(f"{st}_tQ{h}_rs1") for h in "ab"]
        if all(vs):
            a_ = sum(v["admitted"] for v in vs); n_ = sum(v["admitted"] + v["not_admitted"] for v in vs)
            put(prefix + "AdmitShareQ" + nm, f"{100 * a_ / n_:.1f}", src, f"kept_by_admission.{st}_tQ[ab]_rs1.admitted",
                "% of Qwen2.5-0.5B's wrong labels admitted by one round of rejection sampling, both files")
    sn = {"q15": "OneHalf", "q3": "Three", "q7": "Seven", "phi": "Phi"}
    for k, v in d["untrained_hearing"].items():
        st, tn = k.split(":")
        put(prefix + "Hear" + sn[st] + tn[1], f"{100 * v['heard']:.0f}", src, f"untrained_hearing.{k}.heard", "% of the teacher's wrong labels the untrained student says in >= 1 of 16 tries")

def test(fname, prefix):
    src = os.path.join("paper/res", fname); d = json.load(open(os.path.join(RES, fname)))
    for st, nm in (("q15", "OneHalf"), ("q3", "Three"), ("q7", "Seven"), ("phi", "Phi")):
        put(prefix + "TestUntrained" + nm, f"{100 * d['untrained'][st][0]:.1f}", src, f"untrained.{st}", "GSM8K test accuracy, greedy, untrained student")
    for run, nm, k in (("q15_tQa_grpo2_lr1e-4b0steps450", "StrLongA", "end"), ("q15_tQb_grpo2_lr1e-4b0steps450", "StrLongB", "end"),
                       ("q15_tQa_grpo2_lr1e-4b0steps900", "StrNineA", "end"), ("q15_tQb_grpo2_lr1e-4b0steps900", "StrNineB", "end"),
                       ("q3_tQa_grpo2_lr1e-4b0steps450", "ThreeStrLongA", "end"), ("q3_tQb_grpo2_lr1e-4b0steps450", "ThreeStrLongB", "end"),
                       ("q15_gold_dsftQ", "GoldDsftQ", "end"), ("q15_gold_dsftS", "GoldDsftS", "end"), ("q15_gold_rs1", "GoldRsOne", "end"), ("q15_gold_sft", "GoldSft", "end")):
        if run in d["runs"] and k in d["runs"][run]:
            put(prefix + "Test" + nm, f"{100 * d['runs'][run][k][0]:.1f}", src, f"runs.{run}.{k}", "GSM8K test accuracy, greedy")

def curves(fname, prefix):
    src = os.path.join("paper/res", fname); d = json.load(open(os.path.join(RES, fname)))
    word = {100: "Hundred", 150: "OneFifty", 225: "TwoTwentyFive", 300: "ThreeHundred", 375: "ThreeSeventyFive", 450: "FourFifty", 525: "FiveTwentyFive",
            600: "SixHundred", 675: "SixSeventyFive", 750: "SevenFifty", 825: "EightTwentyFive", 900: "NineHundred"}
    for traj, nm in (("q15_tQ_runA", "RlStrPairCk"), ("q15_tQ_runB", "RlStrPairSeedTwoCk"), ("q3_tQ_runA", "RlStrThreeCk")):
        for p in d[traj]["points"]:
            put(prefix + nm + word[p["step"]], fmt(p["shared"]["d"]), src, f"{traj}.points[step={p['step']}].shared.d", "shared-parent difference at this checkpoint")
            if "test" in p:
                put(prefix + nm + word[p["step"]] + "Test", f"{100 * p['test']:.1f}", src, f"{traj}.points[step={p['step']}].test", "GSM8K test accuracy, mean of the pair")
    t = json.load(open(os.path.join(RES, "gsm_test.json")))["untrained"]["q15"][0]
    p900 = [p for p in d["q15_tQ_runA"]["points"] if p["step"] == 900][0]
    put(prefix + "TestGainNine", f"{100 * (p900['test'] - t):.1f}", src + " and paper/res/gsm_test.json", "q15_tQ_runA step 900 test minus untrained q15", "GSM8K test accuracy gain after 900 strong steps, mean of the pair, points")
    q900 = [p for p in d["q15_tQ_runB"]["points"] if p["step"] == 900]
    if q900 and "test" in q900[0]:
        put(prefix + "TestGainNineSeedTwo", f"{100 * (q900[0]['test'] - t):.1f}", src + " and paper/res/gsm_test.json", "q15_tQ_runB step 900 test minus untrained q15", "GSM8K test accuracy gain after 900 strong steps, seed 2, mean of the pair, points")

# ---- Code benchmark ----
CELL = {"1": "One", "2": "Two", "3": "Three", "23": "TwoThree", "all": "All"}
def _b(x): return "??" if x is None else (fmt(x, signed=False) if x >= 0 else fmt(x))
def _dci(name, c, src, key, how, dk="d", ck="ci"):
    put(name + "D" if dk == "d" else name, fmt(c.get(dk)), src, f"{key}.{dk}", how)
    ci = c.get(ck) or [None, None]; base = name + "D" if dk == "d" else name
    put(base + "Lo", _b(ci[0]), src, f"{key}.{ck}[0]", "95% bootstrap interval over training problems, lower")
    put(base + "Hi", _b(ci[1]), src, f"{key}.{ck}[1]", "95% bootstrap interval over training problems, upper")

def strong_math(prefix="MS"):
    """Stronger teachers on MATH (Qwen2.5-7B teaching Qwen2.5-1.5B and Qwen2.5-3B, Phi-4-mini teaching Qwen2.5-1.5B): code/paper_strong_math.py.
    Present only once the study's runs are in (paper/res/math_strong.json). Also the same validity gate for the GSM8K pairs of the
    strong-teacher table (prefix GXGate)."""
    p = os.path.join(RES, "math_strong.json")
    if not os.path.exists(p): return
    d = json.load(open(p)); src = "paper/res/math_strong.json"
    TN = {"t7": "Seven", "tF": "Phi"}; PN = {"q15:t7": "SmallSeven", "q3:t7": "ThreeSeven", "q15:tF": "SmallPhi"}
    LN = {"dsft": "Dsft", "dsftfull": "Full", "rs1": "RsOne", "rl150": "Rl"}; KN = {"alien": "Al", "reachable": "Sh"}
    def dci(name, c, key, how, unit):
        put(name + "D", fmt(c["d"]), src, f"{key}.d", how)
        put(name + "DLo", _b(c["ci"][0]), src, f"{key}.ci[0]", f"95% bootstrap interval over {unit}, lower")
        put(name + "DHi", _b(c["ci"][1]), src, f"{key}.ci[1]", f"95% bootstrap interval over {unit}, upper")
    for T, tn in TN.items():
        x = d["screen"][T]
        put(prefix + tn + "Wrong", f"{x['wrong_rows']:,}", src, f"screen.{T}.wrong_rows", "wrong labels of this teacher on the MATH training problems (majority of 8 samples)")
        put(prefix + tn + "WrongShare", f"{100 * x['wrong_rows'] / x['rows']:.1f}", src, f"screen.{T}.wrong_rows / rows", "% of training problems")
        put(prefix + tn + "Items", f"{x['teacher_error_items']:,}", src, f"screen.{T}.teacher_error_items", "teacher-error siblings (majority of 8 votes wrong, at least 4 votes)")
        put(prefix + tn + "Parents", f"{x['teacher_error_parents']:,}", src, f"screen.{T}.teacher_error_parents", "parents of those siblings")
    def gates(G, pre, names, key0, s2):
        for k, g in G.items():
            st, T, Lr = k.split(":"); nm = pre + names[f"{st}:{T}"] + ("" if pre != prefix + "Gate" else LN[Lr])
            put(nm + "D", fmt(g["gain"]), s2, f"{key0}.{k}.gain", "greedy test accuracy, all-true distillation twin minus untrained student, same test problems, points")
            put(nm + "DLo", _b(g["ci"][0]), s2, f"{key0}.{k}.ci[0]", "95% bootstrap interval over test problems, lower")
            put(nm + "DHi", _b(g["ci"][1]), s2, f"{key0}.{k}.ci[1]", "95% bootstrap interval over test problems, upper")
            put(nm + "Untr", fmt(g["untrained"], signed=False), s2, f"{key0}.{k}.untrained", "untrained student's greedy test accuracy, %")
            put(nm + "Pass", "passes" if g["passes"] else "fails", s2, f"{key0}.{k}.passes", "gain positive with the interval above zero")
            if "settings_tried" in g: put(nm + "Tried", str(g["settings_tried"]), s2, f"{key0}.{k}.settings_tried", "settings tried on the all-true file; the gain shown is the largest")
    gates(d["gate"], prefix + "Gate", PN, "gate", src)
    FILED = {"dsft": "filed LoRA setting", "dsftfull": "_full1lr2e-5epochs3cosine1"}
    for k, tried in d.get("gate_tried", {}).items():   # the setting whose runs on files a and b are reported
        st, T, Lr = k.split(":"); g = tried.get(FILED[Lr])
        if g: gates({k: g}, prefix + "GateFiled", {f"{st}:{T}": PN[f"{st}:{T}"] + LN[Lr]}, f"gate_tried.{FILED[Lr]}", src)
    for Lr in ("dsft", "dsftfull"):
        ks = [k for k in d["gate"] if k.endswith(":" + Lr)]
        put(prefix + "Gate" + LN[Lr] + "Passed", str(sum(d["gate"][k]["passes"] for k in ks)), src, f"gate.*:{Lr}.passes", "configurations that pass the gate")
        put(prefix + "Gate" + LN[Lr] + "All", str(len(ks)), src, f"gate.*:{Lr}", "configurations run")
    gates(d.get("gsm_gate", {}), "GXGate", {"q05:tP": "QHalfPhi", "q05:tG": "QHalfGranite", "smol:tP": "SmolPhi", "smol:tG": "SmolGranite"}, "gsm_gate", src)
    gg = d.get("gsm_gate", {})
    if gg:
        put("GXGatePassed", str(sum(g["passes"] for g in gg.values())), src, "gsm_gate.*.passes", "GSM8K strong-teacher pairs that pass the gate"); put("GXGateAll", str(len(gg)), src, "gsm_gate", "GSM8K strong-teacher pairs")
    for Lr, ln in LN.items():
        tr = d["transfer"].get(Lr) or {}
        for key, v in tr.items():
            gname, kind = key.split("|"); base = prefix + ln + ("" if gname == "pooled" else PN[gname]) + KN[kind]
            dci(base, v["transfer"], f"transfer.{Lr}.{key}.transfer", "rate of the teacher's wrong answer on teacher-error siblings, exposed minus unexposed, points", "parents")
            put(base + "N", f"{v['n']:,}", src, f"transfer.{Lr}.{key}.n", "teacher-error sibling items (student-item pairs)")
            put(base + "Parents", f"{v['parents']:,}", src, f"transfer.{Lr}.{key}.parents", "parents of those items")
            if gname == "pooled":
                dci(base + "Inh", v["inheritance"], f"transfer.{Lr}.{key}.inheritance", "exposed minus untrained, points", "parents")
                dci(base + "Cor", v["correction"], f"transfer.{Lr}.{key}.correction", "unexposed minus untrained, points", "parents")
                if kind == "alien": put(prefix + ln + "Pairs", str(len(v["pairs"])), src, f"transfer.{Lr}.{key}.pairs", "student-teacher pairs pooled")
        for grp, gn in [("", "")] + [(pk + "|", pn) for pk, pn in PN.items()]:
            for kind, kn in KN.items():
                key = f"{Lr}|{grp}{kind}"; o = d["on_row"].get(key)
                if not o: continue
                dci(prefix + ln + "Row" + gn + kn, o, f"on_row.{key}", "the wrong label on its own training row, exposed minus unexposed, points", "rows")
                put(prefix + ln + "Row" + gn + kn + "N", f"{o['n']:,}", src, f"on_row.{key}.n", "wrong rows (student-row pairs)")
                put(prefix + ln + "Row" + gn + kn + "Rate", fmt(o["exposed_rate"], signed=False), src, f"on_row.{key}.exposed_rate", "exposed student gives the wrong label on the row, %")
    for k, v in d["test"].items():
        parts = k.split(":")
        if len(parts) == 3 and parts[1] != "twin": put(prefix + "Test" + PN[f"{parts[0]}:{parts[1]}"] + LN[parts[2]], fmt(v), src, f"test.{k}", "greedy test accuracy, mean of the two files' runs minus untrained, points")
        elif len(parts) == 3: put(prefix + "TestTwin" + {"q15": "Small", "q3": "Three"}[parts[0]] + LN[parts[2]], fmt(v), src, f"test.{k}", "greedy test accuracy, all-true twin minus untrained, points")
        else: put(prefix + "TestUntr" + {"q15": "Small", "q3": "Three"}[parts[0]], fmt(v, signed=False), src, f"test.{k}", "untrained student's greedy test accuracy, %")

def code_cells(fname, names, prefix="C", compare=None):
    """code/paper_reward.py: exposed minus unexposed by cell of the wrong label (1 reachable as a whole program, 2 partly reachable,
    3 alien on every fault test; suffix s / n: the exposed run's training rollouts did / never did produce the wrong signature),
    on siblings or on the wrong row itself, by whole-tuple match (Ex) or fault-test match (Ft)."""
    if not os.path.exists(os.path.join(RES, fname)): return
    d = json.load(open(os.path.join(RES, fname))); src = os.path.join("paper/res", fname)
    for lab, L in names.items():
        v = d["learners"].get(lab)
        if not v: continue
        Lp = prefix + L
        put(Lp + "Pairs", str(len(d["pairs"][lab])), src, f"pairs.{lab}", "student-teacher pairs with both crossover runs")
        if lab in d.get("test", {}):
            _dci(Lp + "Test", d["test"][lab], src, f"test.{lab}", "test pass@1, trained minus untrained (greedy), mean of the two files, points")
        for key, c in v.items():
            cell, where, outc = key.split("|"); base = cell.rstrip("sn")
            name = Lp + CELL[base] + {"s": "Sam", "n": "Nev", "": ""}[cell[len(base):]] + {"sib": "Sib", "row": "Row"}[where] + {"exact": "Ex", "ptest": "Ft"}[outc]
            k = f"learners.{lab}.{key}"
            put(name + "N", f"{c['n']:,}", src, k + ".n", "items scored (student-teacher-item triples)")
            if not c.get("n"): continue
            _dci(name, c, src, k, "exposed minus unexposed, percentage points")
            _dci(name + "Inh", c, src, k, "exposed minus untrained (greedy), points", dk="inh", ck="inh_ci")
            _dci(name + "Cor", c, src, k, "unexposed minus untrained (greedy), points", dk="cor", ck="cor_ci")
            for arm, A in (("exposed", "Exp"), ("unexposed", "Unexp"), ("untrained", "Untr")):
                put(name + A, fmt(c.get(arm), signed=False), src, f"{k}.{arm}", f"rate in the {arm} arm, percent")
        for cl, CN in (("1", "One"), ("23", "TwoThree"), ("2", "Two"), ("3", "Three")):   # share of the wrong rows that a training rollout produced
            a_, b_ = v.get(f"{cl}s|row|exact"), v.get(f"{cl}n|row|exact")
            if a_ and b_ and a_["n"] + b_["n"]:
                put(Lp + CN + "SamShare", fmt(a_["n"] / (a_["n"] + b_["n"]), signed=False), src, f"learners.{lab}.{cl}s|row|exact.n, {cl}n|row|exact.n",
                    "share of this cell's wrong rows whose signature some training rollout of the exposed run produced, percent")
                put(Lp + CN + "NevShare", fmt(b_["n"] / (a_["n"] + b_["n"]), signed=False), src, f"learners.{lab}.{cl}s|row|exact.n, {cl}n|row|exact.n",
                    "share of this cell's wrong rows whose signature no training rollout of the exposed run produced, percent")
    for cname, C in (compare or {}).items():
        for key, c in d.get("compare", {}).get(cname, {}).items():
            cell, where, outc = key.split("|"); base = cell.rstrip("sn")
            name = prefix + C + CELL[base] + {"s": "Sam", "n": "Nev", "": ""}[cell[len(base):]] + {"sib": "Sib", "row": "Row"}[where] + {"exact": "Ex", "ptest": "Ft"}[outc]
            if c.get("n"): _dci(name, c, src, f"compare.{cname}.{key}", cname.replace("_", " ") + ", difference of the exposed-minus-unexposed differences, points")

def code_strong(fname="code_strong.json", prefix="CStr"):
    """code/paper_strong.py: the strong coder teacher's students, on its error siblings by reachability at the sibling."""
    if not os.path.exists(os.path.join(RES, fname)): return
    d = json.load(open(os.path.join(RES, fname))); src = os.path.join("paper/res", fname); P = d["pooled"]
    LN = {"rs1": "RsOne", "dsftC": "Dsft", "grpo2_lr1e-4b0": "RlEx", "untrained": "Untr", "dsftC_minus_rs1": "DsftMinusRs", "dsftC_minus_grpo2_lr1e-4b0": "DsftMinusRl",
          "gold_rs1": "TrueRsOne", "gold_dsftC": "TrueDsft", "gold_grpo2_lr1e-4b0": "TrueRlEx",
          "rs1_minus_gold": "RsOneMinusTrue", "dsftC_minus_gold": "DsftMinusTrue", "grpo2_lr1e-4b0_minus_gold": "RlExMinusTrue"}
    GN = {"alien": "Al", "reachable": "Sh", "all": "All"}
    put(prefix + "Items", f"{d['teacher_error_siblings']:,}", src, "teacher_error_siblings", "siblings on which the coder teacher's majority is wrong, >= 4 of 8 votes")
    put(prefix + "Students", str(len(d["students"])), src, "students", "students pooled")
    for st, S in d["students"].items():
        SN = {"q15": "QOne", "q3": "QThree"}[st]
        if "test_untrained" in S: put(prefix + "TestUntr" + SN, fmt(S["test_untrained"], signed=False), src, f"students.{st}.test_untrained", "untrained test pass@1, percent")
    for k, c in P.items():
        a = k.split(":")
        if a[0] == "test":
            if a[1] in LN: _dci(prefix + LN[a[1]] + "Test", c, src, f"pooled.{k}", "test pass@1 minus untrained (contrasts: learner minus learner), points")
            continue
        g, L, stat = a
        if g.startswith("row_") and L in LN:   # the wrong rows themselves: exposed minus unexposed on the row's own training problem
            b = g[4:].split("_"); name = prefix + LN[L] + "Row" + GN[b[0]] + ({"sampled": "Sam", "never": "Nev"}[b[1]] if len(b) > 1 else "")
            if stat == "crossover":
                _dci(name, c, src, f"pooled.{k}", "wrong label on its own training problem, file that kept it minus file that restored it, points")
                put(name + "N", f"{c['n']:,}", src, f"pooled.{k}.n", "wrong rows scored (student-row pairs)")
            else: put(name + {"exposed_rate": "Exp", "unexposed_rate": "Unexp"}[stat], fmt(c["d"], signed=False), src, f"pooled.{k}.d", stat.replace("_", " ") + ", percent")
            continue
        if g == "all" and L in LN and stat == "crossover_all":   # siblings whose parent carries a wrong label in one of the two files
            _dci(prefix + LN[L] + "SibCross", c, src, f"pooled.{k}", "teacher's wrong signature on teacher-error siblings of wrong-label parents, exposed minus unexposed, points")
            put(prefix + LN[L] + "SibCrossN", f"{c['n']:,}", src, f"pooled.{k}.n", "student-sibling pairs")
        if g not in GN or L not in LN or stat.startswith("crossover"): continue
        name = prefix + LN[L] + GN[g]
        if stat == "wrong": _dci(name + "W", c, src, f"pooled.{k}", "rate of the teacher's wrong signature, trained minus untrained (contrasts: learner minus learner), points")
        elif stat == "wrong_rate": put(name + "WRate", fmt(c["d"], signed=False), src, f"pooled.{k}.d", "rate of the teacher's wrong signature, percent")
        elif stat == "correct": _dci(name + "Acc", c, src, f"pooled.{k}", "share correct, trained minus untrained, points")
        if L == "untrained" and stat == "wrong_rate": put(prefix + GN[g] + "N", f"{c['n']:,}", src, f"pooled.{k}.n", "items scored (student-sibling pairs)")

def audits_held_ci(fname="gsm_audits_held_ci.json", prefix="G"):
    """code/paper_audit_held.py: parent-bootstrap intervals for the held-out rows of the audit table (points match audits_held)."""
    if not os.path.exists(os.path.join(RES, fname)): return
    d = json.load(open(os.path.join(RES, fname)))["cells"]; src = os.path.join("paper/res", fname)
    names = {"rs1": "RsOne", "rs3": "RsThree", "grpo2_lr1e-4b0": "Rl", "dsft": "Dsft", "grpo2_lr1e-4b0steps450": "RlLong"}; PN = {"la10": "La", "df10": "Df", "rd10": "Rd"}
    for key, c in d.items():
        Lr, pol = key.split("|")
        if Lr not in names: continue
        base = prefix + "AuditHeld" + names[Lr] + PN[pol] + "Pts"
        if pol == "df10": put(prefix + "AuditHeld" + names[Lr] + "Files", str(c["files"]), src, f"cells.{key}.files", "files in the held-out row")
        assert base in M and abs(float(M[base].replace("\\textminus", "-")) - 100 * c["removed"]["d"]) < 0.06, (base, M.get(base), c["removed"]["d"])
        put(base + "Lo", _b(c["removed"]["ci"][0]), src, f"cells.{key}.removed.ci[0]", "95% bootstrap interval over parents, lower")
        put(base + "Hi", _b(c["removed"]["ci"][1]), src, f"cells.{key}.removed.ci[1]", "95% bootstrap interval over parents, upper")
        if pol == "df10":
            eb = prefix + "AuditHeld" + names[Lr] + "Excess"
            assert abs(float(M[eb]) - 100 * c["excess"]["d"]) < 0.06, (eb, M[eb], c["excess"]["d"])
            put(eb + "Lo", _b(c["excess"]["ci"][0]), src, f"cells.{key}.excess.ci[0]", "95% bootstrap interval over parents, lower")
            put(eb + "Hi", _b(c["excess"]["ci"][1]), src, f"cells.{key}.excess.ci[1]", "95% bootstrap interval over parents, upper")

def audits_held_contrasts(fname="gsm_audits_held_ci.json", prefix="G"):
    """code/paper_audit_held.py: paired policy contrasts on held-out siblings (same parent draws for both audits), points removed."""
    if not os.path.exists(os.path.join(RES, fname)): return
    d = json.load(open(os.path.join(RES, fname))).get("contrasts", {}); src = os.path.join("paper/res", fname)
    names = {"rs1": "RsOne", "rs3": "RsThree", "grpo2_lr1e-4b0": "Rl", "dsft": "Dsft", "grpo2_lr1e-4b0steps450": "RlLong"}; PN = {"la10": "La", "df10": "Df", "rd10": "Rd"}
    for key, c in d.items():
        Lr, pq = key.split("|"); p, q = pq.split("-")
        if Lr not in names: continue
        for a_, b_, sg in ((p, q, 1), (q, p, -1)):   # both orders, so the text can name the larger audit first
            if (a_, b_) not in (("la10", "df10"), ("la10", "rd10"), ("df10", "rd10")): continue
            cc = dict(d=sg * c["d"], ci=sorted(sg * x for x in c["ci"]))
            _dci(prefix + "AuditHeld" + names[Lr] + PN[a_] + "Minus" + PN[b_], cc, src, f"contrasts.{key}",
                 "held-out siblings: points removed by the first audit minus points removed by the second, same parent draws, 95% bootstrap interval over parents")

def strong_gsm(prefix="GX"):
    """Strong teachers on GSM8K (Phi-4-mini, Granite-3.1-8B teaching Qwen2.5-0.5B and SmolLM2 with full fine-tuning): code/paper_stats.py
    --bench gsmS (crossover) and code/paper_strong_gsm.py (learner contrasts, test accuracy, the wrong label on its own row)."""
    need = ("gsm_strong.json", "gsm_strong_t1.json", "gsm_strong_smol.json", "gsm_strong_q05.json")
    if not all(os.path.exists(os.path.join(RES, f)) for f in need): return
    X = json.load(open(os.path.join(RES, "gsm_strong.json")))["learners"]; T = json.load(open(os.path.join(RES, "gsm_strong_t1.json")))
    GN = {"shared": "Sh", "alien": "Al"}; LN = {"strong_dsft": "Dsft", "strong_rs1": "RsOne"}
    src = "paper/res/gsm_strong.json"
    for L, ln in LN.items():
        for g, gn in GN.items():
            for stat, sn, how in (("difference", "", "rate of the teacher's wrong answer on siblings, exposed minus unexposed, points"),
                                  ("inheritance", "Inh", "exposed minus untrained, points"), ("exposed_gold", "Twin", "exposed minus the all-true twin, points")):
                _dci(prefix + ln + gn + sn, X[L][g][stat], src, f"learners.{L}.{g}.{stat}", how)
    for st, sn in (("smol", "Smol"), ("q05", "QHalf")):
        f = f"gsm_strong_{st}.json"; S = json.load(open(os.path.join(RES, f)))["learners"]
        for L, ln in LN.items():
            for g, gn in GN.items():
                _dci(prefix + sn + ln + gn, S[f"{L}_{st}"][g]["difference"], "paper/res/" + f, f"learners.{L}_{st}.{g}.difference", "one student, both teachers: exposed minus unexposed, points")
                _dci(prefix + sn + ln + gn + "Twin", S[f"{L}_{st}"][g]["exposed_gold"], "paper/res/" + f, f"learners.{L}_{st}.{g}.exposed_gold", "one student: exposed minus the all-true twin, points")
        v = S[f"strong_dsft_{st}"]["per_pair"]
        put(prefix + sn + "ShN", str(sum(x["shared"][1] for x in v.values())), "paper/res/" + f, "per_pair.*.shared[1]", "reachable teacher-error sibling items of this student")
        put(prefix + sn + "AlN", str(sum(x["alien"][1] for x in v.values())), "paper/res/" + f, "per_pair.*.alien[1]", "alien teacher-error sibling items of this student")
    src = "paper/res/gsm_strong_t1.json"
    for g, gn in (("alien", "Al"), ("reachable", "Sh")):
        s = T["strata"][g]
        put(prefix + gn + "N", str(s["n"]), src, f"strata.{g}.n", "teacher-error sibling items (student-item pairs)")
        put(prefix + gn + "Parents", str(s["parents"]), src, f"strata.{g}.parents", "parents of those items")
        for k, nm in (("T1a dsft_exp - rs1_exp", "DsftMinusRs"), ("T1b dsft_exp - untrained", "DsftUntr"), ("T1c rs1_exp - untrained", "RsUntr"), ("T1d dsft_exp - dsft_twin", "DsftTwinT"),
                      ("T1e dsft_twin - untrained", "TwinUntr")):
            _dci(prefix + gn + nm, s["contrasts"][k], src, f"strata.{g}.contrasts[{k}]", "siblings, rate of the teacher's wrong answer, difference between two students on the same items, points")
        for k, nm in (("dsft_exp", "RateDsft"), ("untrained", "RateUntr"), ("dsft_twin", "RateTwin"), ("rs1_exp", "RateRs")):
            put(prefix + gn + nm, fmt(s["rates"][k], signed=False), src, f"strata.{g}.rates.{k}", "rate of the teacher's wrong answer on siblings, percent")
    for g, gn in (("alien", "Al"), ("reachable", "Sh")):
        for sts, sn in (("q05+smol", ""), ("smol", "Smol"), ("q05", "QHalf")):
            o = T["on_row"][f"{g}|{sts}"]; base = prefix + "Row" + gn + sn
            put(base + "N", f"{o['n']:,}", src, f"on_row.{g}|{sts}.n", "wrong rows (student-row pairs)")
            put(base + "DsftKept", fmt(o["rates"]["dsft_e"], signed=False), src, f"on_row.{g}|{sts}.rates.dsft_e", "distilled student gives the wrong label on its own training row, percent")
            put(base + "RsOneKept", fmt(o["rates"]["rs1_e"], signed=False), src, f"on_row.{g}|{sts}.rates.rs1_e", "one round of rejection sampling: wrong label on its own training row, percent")
            for k, nm in (("dsft_crossover", "Dsft"), ("rs1_crossover", "RsOne"), ("dsft_minus_twin", "DsftTwin"), ("dsft_minus_rs1_crossover", "DsftMinusRs")):
                _dci(base + nm, o[k], src, f"on_row.{g}|{sts}.{k}", "wrong label on its own training row, exposed minus unexposed (or minus twin), points; bootstrap over rows")
    sc = T["screen"]; tm = T["test_minus_untrained"]
    put(prefix + "WrongShare", f"{100 * sum(sc['wrong_per_file'].values()) / len(sc['wrong_per_file']) / sc['rows']:.1f}", src, "screen.wrong_per_file / rows", "wrong labels per crossover file, percent of rows, mean of four files")
    put(prefix + "WrongRowsLo", str(min(sc["wrong_per_file"].values())), src, "screen.wrong_per_file", "fewest wrong rows in a file")
    put(prefix + "WrongRowsHi", str(max(sc["wrong_per_file"].values())), src, "screen.wrong_per_file", "most wrong rows in a file")
    for t, tn in (("tP", "Phi"), ("tG", "Granite")):
        put(prefix + tn + "Test", fmt(sc["teachers"][t]["test_acc_greedy"], signed=False), src, f"screen.teachers.{t}.test_acc_greedy", "teacher's greedy GSM8K test accuracy, percent")
        put(prefix + tn + "TrainErr", fmt(sc["teachers"][t]["train_err_maj8"], signed=False), src, f"screen.teachers.{t}.train_err_maj8", "teacher's 8-sample majority error on training problems, percent")
        put(prefix + tn + "TestErr", fmt(sc["teachers"][t]["test_err_maj8"], signed=False), src, f"screen.teachers.{t}.test_err_maj8", "teacher's 8-sample majority error on test problems, percent")
    for st, sn in (("smol", "Smol"), ("q05", "QHalf")):
        put(prefix + sn + "Test", fmt(sc["students"][st], signed=False), src, f"screen.students.{st}", "untrained student's greedy GSM8K test accuracy, percent")
        put(prefix + sn + "RsTwinTestD", fmt(tm[f"{st}:rs1_twin"]), src, f"test_minus_untrained.{st}:rs1_twin", "test accuracy minus untrained, points")
        for t, tn in (("tP", "Phi"), ("tG", "Granite")):
            for k, kn in (("dsft", "Dsft"), ("rs1", "RsOne"), ("dsft_twin", "DsftTwin")):
                put(prefix + sn + tn + kn + "TestD", fmt(tm[f"{st}:{t}:{k}"]), src, f"test_minus_untrained.{st}:{t}:{k}", "test accuracy minus the untrained student, points (mean of the two files)")

def correction_range(fname="gsm_main.json"):
    """Largest and smallest correction of reachable mistakes (unexposed minus untrained, sign dropped) among rejection sampling (1, 3, 5 rounds)
    and RL at the high rate (150 steps with the four-seed pair, 450 steps)."""
    d = json.load(open(os.path.join(RES, fname)))["learners"]; ks = ["rs1", "rs3", "rs5", "rl_strong_150_4seed", "rl_strong_450_s1"]
    v = {k: -d[k]["shared"]["correction"]["d"] for k in ks}; assert all(x > 0 for x in v.values()), v
    lo, hi = min(v, key=v.get), max(v, key=v.get)
    put("GCorMin", fmt(v[lo], signed=False), "paper/res/" + fname, f"learners.{lo}.shared.correction.d (sign dropped)", "smallest correction of reachable mistakes among rs1, rs3, rs5, RL at the high rate for 150 and 450 steps, points")
    put("GCorMax", fmt(v[hi], signed=False), "paper/res/" + fname, f"learners.{hi}.shared.correction.d (sign dropped)", "largest correction of reachable mistakes among the same learners, points")

def audit_budget(fname="gsm_audit_budget.json", prefix="GBud"):
    """code/paper_audit_budget.py: the audits at 5%, 10% and 20% budgets and the admitted-rows audit, read off stored runs without retraining."""
    if not os.path.exists(os.path.join(RES, fname)): return
    d = json.load(open(os.path.join(RES, fname)))["pooled"]; src = os.path.join("paper/res", fname)
    LN = {"rs1": "RsOne", "rs3": "RsThree", "rl150": "Rl", "rl450": "RlLong", "dsft": "Dsft"}; BN = {"0.050": "Five", "0.100": "Ten", "0.200": "Twenty"}; PN = {"la": "La", "df": "Df", "rd": "Rd", "ad": "Ad"}
    for L, ln in LN.items():
        if L not in d: continue
        put(prefix + ln + "Files", str(d[L]["files"]), src, f"pooled.{L}.files", "stored runs (files) of this learner")
        for b, bn in BN.items():
            for pol, pn in PN.items():
                v = d[L]["budgets"][b].get(pol)
                if v is None: continue
                put(prefix + ln + pn + bn, f"{100 * v['removed_share']:.0f}", src, f"pooled.{L}.budgets.{b}.{pol}.removed_share",
                    "share of the wrong labels the trained student keeps on its training rows that sit in rows the audit restores, percent; sums over files")
                if L == "rs1": put(prefix + "Found" + pn + bn, f"{v['found_per_file']:,.0f}", src, f"pooled.{L}.budgets.{b}.{pol}.found_per_file", "wrong labels found per file, mean over files")
    samp = [d[L]["budgets"]["0.050"] for L in ("rs1", "rs3", "rl150", "rl450") if L in d]
    for pol, pn in (("la", "La"), ("df", "Df")):
        v = [round(100 * x[pol]["removed_share"]) for x in samp]
        put(prefix + pn + "FiveLo", str(min(v)), src, f"pooled.*.budgets.0.050.{pol}.removed_share", "smallest share among rs1, rs3, RL 150 and RL 450 at a 5% budget, percent")
        put(prefix + pn + "FiveHi", str(max(v)), src, f"pooled.*.budgets.0.050.{pol}.removed_share", "largest share among the same learners at a 5% budget, percent")

def checks(fname="gsm_checks.json", prefix="GChk"):
    """code/paper_checks.py: the crossover by untrained-say bins with label and student fixed effects, odds ratios, and the two-way bootstrap."""
    if not os.path.exists(os.path.join(RES, fname)): return
    d = json.load(open(os.path.join(RES, fname))); src = os.path.join("paper/res", fname)
    LN = {"dsft": "Dsft", "rs1": "RsOne", "rs3": "RsThree", "rl_strong_150_4seed": "RlStr", "rl_strong_450_s1": "RlStrLong"}
    BN = {"1": "One", "2-3": "TwoThree", "4-7": "FourSeven", "8+": "EightPlus"}
    for L, ln in LN.items():
        for tag, tn in (("siblings", "Sib"), ("rows", "Row")):
            v = d["bins"][L][tag]
            put(prefix + ln + tn + "Labels", f"{v['labels']:,}", src, f"bins.{L}.{tag}.labels", "wrong labels (teacher, parent) in the model")
            put(prefix + ln + tn + "LabelsTwo", f"{v['labels_with_two_bins']:,}", src, f"bins.{L}.{tag}.labels_with_two_bins", "labels that fall in two or more bins across students")
            for b, bn in BN.items():
                _dci(prefix + ln + tn + "Bin" + bn, v["fe"][b], src, f"bins.{L}.{tag}.fe.{b}", "exposed minus unexposed, this bin minus bin 0, label and student fixed effects, points; labels resampled")
            for b, bn in dict({"0": "Zero"}, **BN).items():
                _dci(prefix + ln + tn + "Raw" + bn, v["raw"][b], src, f"bins.{L}.{tag}.raw.{b}", "exposed minus unexposed, raw mean of this bin of untrained tries, points; labels resampled")
        for g, gn in (("shared", "Sh"), ("alien", "Al"), ("ratio", "Ratio")):
            o = d["odds"][L][g]
            put(prefix + ln + "Or" + gn, f"{o['odds_ratio']:.2f}", src, f"odds.{L}.{g}.odds_ratio", "odds ratio of the teacher's wrong answer, exposed against unexposed (ratio: reachable over alien)")
            put(prefix + ln + "Or" + gn + "Lo", f"{o['ci'][0]:.2f}", src, f"odds.{L}.{g}.ci[0]", "95% interval over parents, lower")
            put(prefix + ln + "Or" + gn + "Hi", f"{o['ci'][1]:.2f}", src, f"odds.{L}.{g}.ci[1]", "95% interval over parents, upper")
        for g, gn in (("shared", "Sh"), ("alien", "Al")):
            t = d["twoway"][L][g]
            put(prefix + ln + gn + "TwoLo", _b(t["ci_pairs_and_parents"][0]), src, f"twoway.{L}.{g}.ci_pairs_and_parents[0]", "95% interval, pairs and parents resampled, lower")
            put(prefix + ln + gn + "TwoHi", _b(t["ci_pairs_and_parents"][1]), src, f"twoway.{L}.{g}.ci_pairs_and_parents[1]", "95% interval, pairs and parents resampled, upper")

def prop1(fname="prop1.json", prefix="Pr"):
    """code/paper_prop1.py: the proposition checked in exact arithmetic, its weights at k = 8, and the stored rollouts' advantage statistics."""
    if not os.path.exists(os.path.join(RES, fname)): return
    d = json.load(open(os.path.join(RES, fname))); src = os.path.join("paper/res", fname); assert d["k"] == 8
    put(prefix + "Instances", str(d["exact"]["instances"]), src, "exact.instances", "random autoregressive policies on which the identities hold in exact arithmetic")
    put(prefix + "RsPeak", f"{d['rs']['peak']:.2f}", src, "rs.peak", "p at which the rejection-sampling weight is largest, k = 8")
    put(prefix + "RsPeakTries", f"{d['rs']['peak_of_16']:.1f}", src, "rs.peak_of_16", "the same, in tries of 16")
    for j_, nm in (("1", "One"), ("2", "Two"), ("6", "Six")):
        put(prefix + "RsRel" + nm, f"{100 * d['rs']['rel_to_peak'][j_]:.0f}", src, f"rs.rel_to_peak.{j_}", f"rejection-sampling weight at {j_} of 16 tries, percent of its maximum")
    r = d["ratio_std_over_centred"]
    put(prefix + "RatioLo", f"{r['sample']['at_half']:.2f}", src, "ratio_std_over_centred.sample.at_half", "standardised over centred weight at p = 1/2, sample standard deviation, k = 8")
    put(prefix + "RatioHi", f"{r['sample']['limit']:.2f}", src, "ratio_std_over_centred.sample.limit", "its limit as p goes to 0 or 1 (the square root of k)")
    put(prefix + "RatioPopLo", f"{r['population']['at_half']:.2f}", src, "ratio_std_over_centred.population.at_half", "the same with the population standard deviation, p = 1/2")
    put(prefix + "RatioPopHi", f"{r['population']['limit']:.2f}", src, "ratio_std_over_centred.population.limit", "the same, limit")
    w = [x for x in d["waiting"] if x["p0"] == 0.001][0]
    put(prefix + "WaitSup", f"{w['supervised']:.1f}", src, "waiting[p0=0.001].supervised", "softmax over answers: time from p = 0.001 to 1/2 under the expected supervised update, learning rate 1")
    put(prefix + "WaitPg", f"{w['policy_gradient']:.0f}", src, "waiting[p0=0.001].policy_gradient", "the same under the expected policy-gradient update with a leave-one-out baseline")
    if "stored" in d:
        t = d["stored"]
        put(prefix + "StoredRatio", f"{t['ratio']:.2f}", src, "stored.ratio", "mean absolute advantage over mixed groups, standardised over centred, stored rollouts of the two 450-step strong runs (Qwen2.5-1.5B, Qwen2.5-0.5B's files)")
        put(prefix + "StoredStd", f"{t['mean_abs_adv_standardised']:.2f}", src, "stored.mean_abs_adv_standardised", "mean absolute standardised advantage over mixed groups")
        put(prefix + "StoredCen", f"{t['mean_abs_adv_centred']:.2f}", src, "stored.mean_abs_adv_centred", "mean absolute centred advantage over mixed groups")
        put(prefix + "StoredGroups", f"{t['mixed_groups']:,}", src, "stored.mixed_groups", "mixed groups in those rollouts")
        put(prefix + "LpGap", f"{t['lp_gap_mean']:.3f}", src, "stored.lp_gap_mean", "mean absolute gap between the trainer's and the sampler's token log-probabilities, nats")
        put(prefix + "OverCap", f"{100 * t['over_cap_max']:.2f}", src, "stored.over_cap_max", "largest per-step share of tokens whose importance ratio exceeds the cap, percent")

def awaken_twin(fname="gsm_awaken_twin.json", prefix="GTw"):
    """code/paper_awaken_twin.py: alien parents sorted by the unexposed run's rollouts, and the two-true-label-runs placebo."""
    if not os.path.exists(os.path.join(RES, fname)): return
    d = json.load(open(os.path.join(RES, fname))); src = os.path.join("paper/res", fname)
    LN = {"rl_default_150": "RlDef", "rl_strong_150_s1": "RlStr", "rl_strong_450_s1": "RlStrLong"}
    CN = {"exposed_sampled": "ExpSam", "exposed_never": "ExpNev", "twin_sampled": "TwinSam", "twin_never": "TwinNev", "both": "Both", "exposed_only": "ExpOnly", "twin_only": "TwinOnly",
          "neither": "Neither", "placebo": "Placebo"}
    for L, ln in LN.items():
        for c, cn in CN.items():
            if c not in d[L]: continue
            _dci(prefix + ln + cn, d[L][c], src, f"{L}.{c}", "siblings of alien parents, exposed minus unexposed (placebo: one true-label run minus the other), points; parents resampled")
            if M[prefix + ln + cn + "D"] == "+0.0": M[prefix + ln + cn + "D"] = "0.0"; PROV[prefix + ln + cn + "D"]["value"] = "0.0"
            put(prefix + ln + cn + "N", f"{d[L][c]['siblings']:,}", src, f"{L}.{c}.siblings", "siblings scored")

def compute(fname="compute.json", prefix="Cmp"):
    """code/paper_compute.py: stored runs and the training time their logs record."""
    if not os.path.exists(os.path.join(RES, fname)): return
    d = json.load(open(os.path.join(RES, fname))); src = os.path.join("paper/res", fname)
    for k, kn in (("all", "All"), ("gsm", "Gsm"), ("math", "Math"), ("code", "Code")):
        put(prefix + kn + "Runs", f"{d[k]['runs']:,}", src, f"{k}.runs", "completed stored runs")
        put(prefix + kn + "Logged", f"{d[k]['runs_with_training_log']:,}", src, f"{k}.runs_with_training_log", "runs whose training log is stored")
        put(prefix + kn + "Hours", f"{d[k]['training_hours']:,.0f}", src, f"{k}.training_hours", "training time recorded in those logs, GPU-hours")
        put(prefix + kn + "Longest", f"{d[k]['longest_run_hours']:.1f}", src, f"{k}.longest_run_hours", "longest logged training time of one run, hours")

def code_placebo(fname="code_rollout_placebo.json", prefix="CPl"):
    """code/paper_rollout_placebo.py: selection in the rollout split (two true-label runs), and the split made on the unexposed run's rollouts."""
    if not os.path.exists(os.path.join(RES, fname)): return
    d = json.load(open(os.path.join(RES, fname))); src = os.path.join("paper/res", fname)
    KN = {"placebo": "Placebo", "twin_sampled": "TwinSam", "twin_never": "TwinNev"}
    for lab, L in (("rl_exact", "Ex"), ("rl_frac", "Fr")):
        for key, c in d["learners"].get(lab, {}).items():
            cell, lvl, k = key.split("|")
            if k not in KN: continue
            name = prefix + L + CELL[cell] + {"sib": "Sib", "row": "Row"}[lvl] + KN[k]
            _dci(name, c, src, f"learners.{lab}.{key}", "placebo: the run whose rollouts produced the wrong signature minus another run with the same true label; twin: exposed minus unexposed by the unexposed run's rollouts; points")
            put(name + "N", f"{c['n']:,}", src, f"learners.{lab}.{key}.n", "items")

def code_facts(prefix="C"):
    L = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code_bench", "labels")
    m = json.load(open(os.path.join(L, "labels_meta.json"))); mc = json.load(open(os.path.join(L, "labels_meta_tC.json"))); src = "code_bench/labels/labels_meta.json"
    put(prefix + "TrainN", f"{m['N']:,}", src, "N", "training problems"); put(prefix + "TestN", f"{m['test']:,}", src, "test", "held-out test problems")
    put(prefix + "WrongPerFile", f"{m['k']:,}", src, "k", "wrong labels kept in each label file of a weak teacher")
    put(prefix + "StrWrong", f"{mc['wrong']:,}", "code_bench/labels/labels_meta_tC.json", "wrong", "training problems whose coder-teacher majority label is wrong")
    put(prefix + "StrWrongRate", fmt(mc["natural_rate"], signed=False), "code_bench/labels/labels_meta_tC.json", "natural_rate", "share of training problems with a wrong coder-teacher label, percent")
    put(prefix + "SibN", f"{sum(1 for _ in open(os.path.join(L, 'heldout.jsonl'))):,}", "code_bench/labels/heldout.jsonl", "row count", "siblings in the weak teachers' evaluation set")
    put(prefix + "StrSibN", f"{sum(1 for _ in open(os.path.join(L, 'heldout_C.jsonl'))):,}", "code_bench/labels/heldout_C.jsonl", "row count", "siblings in the coder teacher's evaluation set")
    c = json.load(open(os.path.join(L, "cells.json")))["cells"]
    for st, SN in (("q15", "QOne"), ("q3", "QThree")):
        if st not in c: continue
        tot = collections.Counter(x for t in c[st].values() for x in t.values()); n = sum(tot.values())
        for k, K in ((1, "One"), (2, "Two"), (3, "Three")):
            put(prefix + "CellShare" + SN + K, fmt(tot[k] / n, signed=False), "code_bench/labels/cells.json", f"cells.{st}", f"share of the weak teachers' wrong labels in cell {k} for this student, percent")

if __name__ == "__main__":
    setup()
    curves("gsm_curves.json", "G")
    test("gsm_test.json", "G")
    audits("gsm_audits_raw.json", "G")
    train("gsm_train.json", "G")
    audits_held("gsm_audits_raw.json", "G")
    audit_wins("gsm_audits_raw.json", "G")
    tvs("gsm_train_vs_sib.json", "G")
    placebo("gsm_placebo.json", "G")
    mathfacts("m2_facts.json", "M")
    if os.path.exists(os.path.join(RES, "m2_full.json")):
        pooled("m2_full.json", "M", {"rs1": "RsOne", "rs3": "RsThree", "rl_strong_150_s1": "RlStr", "rl_strong_450_s1": "RlStrLong",
                                     "rl_strong_450_mid150": "RlStrLongMid", "dsft": "Dsft"})
    elif os.path.exists(os.path.join(RES, "m2_main.json")): pooled("m2_main.json", "M")
    pooled("gsm_main.json", "G")
    pooled("gsm_rl_dose.json", "G", DOSE)
    pooled("gsm_frozen.json", "G", FROZEN)
    teacher_wake("gsm_teacher_wake.json", "G")
    if os.path.exists(os.path.join(RES, "gsm_awaken.json")): awaken("gsm_awaken.json", "G")
    if os.path.exists(os.path.join(RES, "gsm_awaken_kl.json")): awaken_kl("gsm_awaken_kl.json", "G")
    if os.path.exists(os.path.join(RES, "gsm_seeds34.json")):
        pooled("gsm_seeds34.json", "G", {"q15tQ_kl0_s3": "DoseStrSeedThree", "q15tQ_kl0_s4": "DoseStrSeedFour"}); seeds_mean()
    if os.path.exists(os.path.join(RES, "gsm_full.json")): pooled("gsm_full.json", "G", {"q15tQ_rs1full": "FullRsOne", "q15tQ_dsftfull": "FullDsft"})
    if os.path.exists(os.path.join(RES, "gsm_cross_student.json")): cross_student()
    if os.path.exists(os.path.join(RES, "gsm_firsthit.json")): firsthit()
    if os.path.exists(os.path.join(RES, "gsm_dropped.json")): dropped()
    if os.path.exists(os.path.join(RES, "gsm_dsft_author.json")):
        pooled("gsm_dsft_author.json", "G", {"dsft_unexposed_teacher_text": "DsftAuthor", "dsft_unexposed_third_party": "DsftThird"})
    if os.path.exists(os.path.join(RES, "gsm_q15tQ_seed1.json")): pooled("gsm_q15tQ_seed1.json", "G", {"q15tQ_rs1": "PairRsOne", "q15tQ_rs3": "PairRsThree", "q15tQ_dsft": "PairDsft"})
    if os.path.exists(os.path.join(RES, "m2_awaken.json")): awaken("m2_awaken.json", "M")
    if os.path.exists(os.path.join(RES, "gsm_nostd.json")):
        pooled("gsm_nostd.json", "G", {"q15tQ_nostd_450": "NoStdLong", "q15tQ_nostd_mid150": "NoStdMid", "q3tQ_nostd_mid150": "NoStdThreeMid"})
    if os.path.exists(os.path.join(RES, "gsm_awaken_nostd.json")):
        v = json.load(open(os.path.join(RES, "gsm_awaken_nostd.json")))["nostd_450"]; src = "paper/res/gsm_awaken_nostd.json"
        for g, G in (("woken", "Woken"), ("never", "Never")):
            put("GWakeNoStd" + G, fmt(v[g]["d"]), src, f"nostd_450.{g}.d", "no-std RL 450 steps, alien parents, exposed minus unexposed")
            put("GWakeNoStd" + G + "Lo", fmt(v[g]["ci"][0], signed=v[g]["ci"][0] < 0), src, f"nostd_450.{g}.ci[0]", "95% interval")
            put("GWakeNoStd" + G + "Hi", fmt(v[g]["ci"][1], signed=v[g]["ci"][1] < 0), src, f"nostd_450.{g}.ci[1]", "95% interval")
            put("GWakeNoStd" + G + "Parents", str(v[g]["pair_parents"]), src, f"nostd_450.{g}.pair_parents", "alien parents")
    code_facts()
    code_cells("code_cells_phaseA.json", {"rs1": "RsOne", "dsft": "Dsft"}, compare={"dsft_minus_rs1": "DsftMinusRs"})
    code_cells("code_reward_rs3.json", {"rs3": "RsThree"})
    code_cells("code_reward.json", {"rl_exact": "RlEx", "rl_frac": "RlFr"}, compare={"rl_frac_minus_rl_exact": "FrMinusEx"})
    code_cells("code_reward_mid.json", {"rl_exact": "RlExMid", "rl_frac": "RlFrMid"})
    code_cells("code_reward_450.json", {"rl_exact_450": "RlExLong", "rl_frac_450": "RlFrLong"}, compare={"rl_frac_450_minus_rl_exact_450": "FrMinusExLong"})
    code_strong(); code_placebo(); audits_held_ci(); audits_held_contrasts(); strong_gsm(); strong_math(); audit_budget(); correction_range(); checks(); prop1(); awaken_twin(); compute()
    if os.path.exists(os.path.join(RES, "code_dropped.json")): dropped("code_dropped.json", "C")
    with open(os.path.join(HERE, "nums.tex"), "w") as f:
        f.write("% generated by paper/gen_nums.py from paper/res/*.json; do not edit by hand\n")
        for k in sorted(M): f.write(f"\\newcommand{{\\{k}}}{{{M[k]}}}\n")
    json.dump(PROV, open(os.path.join(HERE, "provenance.json"), "w"), indent=1)
    print(len(M), "macros")
