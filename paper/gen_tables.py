# Appendix tables generated from stored analysis outputs (Claude for Liang Yue, 5 Dec 2026). Writes paper/tab_*.tex.
import json, os
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "res")
def j(f): return json.load(open(os.path.join(RES, f)))
def pp(x, nd=1):
    if x is None: return "--"
    v = round(100 * x, nd); s = f"{abs(v):.{nd}f}"
    return ("\\textminus" if v < 0 else "+") + s if v != 0 else "0.0"
def pb(x, nd=1):
    if x is None: return "--"
    v = round(100 * x, nd); s = f"{abs(v):.{nd}f}"
    return ("\\textminus" + s) if v < 0 else s
def ci(v): return f"{pp(v['d'])} [{pb(v['ci'][0])}, {pb(v['ci'][1])}]" if v and v.get("ci") else (pp(v["d"]) if v else "--")
STU = {"q15": "Qwen2.5-1.5B", "q3": "Qwen2.5-3B", "q7": "Qwen2.5-7B", "phi": "Phi-4-mini", "q14": "Qwen2.5-14B"}
TEA = {"tQ": "Qwen2.5-0.5B", "tS": "SmolLM2-1.7B"}

def tab_pairs():
    d = j("gsm_main.json")["learners"]
    L = [("sft", "SFT (external CoT)"), ("dsft", "Distillation (teacher CoT)"), ("rs1", "Rejection sampling, 1 round"), ("rs3", "Rejection sampling, 3 rounds"),
         ("rl_default_150", "RL, low rate, 150 steps"), ("rl_strong_150_4seed", "RL, high rate, 150 steps"), ("rl_strong_450_s1", "RL, high rate, 450 steps")]
    rows = []
    for k, name in L:
        first = True
        for p, v in sorted(d[k]["per_pair"].items(), key=lambda kv: (list(STU).index(kv[0].split(":")[0]), kv[0])):
            st, tn = p.split(":")
            sh = v.get("shared", [None, 0]); al = v.get("alien", [None, 0])
            rows.append(f"{name if first else ''} & {STU[st]} & {TEA[tn]} & {pp(sh[0])} ({sh[1]}) & {pp(al[0])} ({al[1]}) \\\\")
            first = False
        rows.append("\\midrule")
    rows = rows[:-1]
    s = ("\\begin{table}[!htbp]\\centering\\small\n\\caption{Per-pair exposed minus unexposed rate of the teacher's exact wrong answer on teacher-error siblings (points; in "
         "parentheses, siblings scored), GSM8K; one seed per pair, except RL at the high rate at 150 steps on Qwen2.5-1.5B with Qwen2.5-0.5B's files, which is the mean of four seeds (\\cref{tab:seeds}). Pooled values with intervals are in \\cref{tab:body}.}\\label{tab:pairs}\n"
         "\\begin{tabular}{lllcc}\\toprule Learner & Student & Teacher & Reachable mistakes & Alien mistakes \\\\\\midrule\n" + "\n".join(rows) +
         "\n\\bottomrule\\end{tabular}\\end{table}\n")
    open(os.path.join(HERE, "tab_pairs.tex"), "w").write(s)

def tab_math_pairs():
    """Per-pair table for MATH v2, as tab_pairs for GSM8K (5 Dec 2026)."""
    d = j("m2_full.json")["learners"]
    STM = {"phi": "Phi-4-mini", "q3": "Qwen2.5-3B", "q7": "Qwen2.5-7B", "q14": "Qwen2.5-14B"}
    TEM = {"tQ": "Qwen2.5-1.5B", "tS": "Granite-3.1-8B"}
    L = [("rs1", "Rejection sampling, 1 round"), ("rs3", "Rejection sampling, 3 rounds"), ("rl_strong_150_s1", "RL, high rate, 150 steps"),
         ("rl_strong_450_mid150", "RL, high rate, 450-step run at step 150"), ("rl_strong_450_s1", "RL, high rate, 450 steps"), ("dsft", "Distillation")]
    rows = []
    for k, name in L:
        if k not in d or not d[k].get("per_pair"): continue
        first = True
        for p, v in sorted(d[k]["per_pair"].items(), key=lambda kv: (list(STM).index(kv[0].split(":")[0]), kv[0])):
            st, tn = p.split(":")
            sh = v.get("shared", [None, 0]); al = v.get("alien", [None, 0])
            rows.append(f"{name if first else ''} & {STM[st]} & {TEM[tn]} & {pp(sh[0])} ({sh[1]}) & {pp(al[0])} ({al[1]}) \\\\")
            first = False
        rows.append("\\midrule")
    rows = rows[:-1]
    s = ("\\begin{table}[!htbp]\\centering\\small\n\\caption{Per-pair exposed minus unexposed rate of the teacher's exact wrong answer on teacher-error siblings (points; in "
         "parentheses, siblings scored), MATH. Pooled values with intervals are in \\cref{tab:math}.}\\label{tab:mathpairs}\n"
         "\\begin{tabular}{lllcc}\\toprule Learner & Student & Teacher & Reachable mistakes & Alien mistakes \\\\\\midrule\n" + "\n".join(rows) +
         "\n\\bottomrule\\end{tabular}\\end{table}\n")
    open(os.path.join(HERE, "tab_math_pairs.tex"), "w").write(s)

def tab_seeds():
    d = j("gsm_rl_dose.json")["learners"]; m = j("gsm_main.json")["learners"]; one = j("gsm_q15tQ_seed1.json")["learners"]
    s34 = j("gsm_seeds34.json")["learners"]; full = j("gsm_full.json")["learners"]
    rows = []
    for k, name in (("q15tQ_default_150", "RL, low rate (lr $3\\times10^{-5}$, KL 0.04), 150 steps"), ("q15tQ_default_450", "RL, low rate, 450 steps"),
                    ("q15tQ_kl0.2", "lr $10^{-4}$, KL 0.2, 150 steps"), ("q15tQ_kl0.04", "lr $10^{-4}$, KL 0.04, 150 steps"),
                    ("q15tQ_kl0_s1", "RL, high rate (lr $10^{-4}$, no KL), 150 steps, seed 1"), ("q15tQ_kl0_s2", "RL, high rate, 150 steps, seed 2"),
                    ("q15tQ_kl0_s3", "RL, high rate, 150 steps, seed 3"), ("q15tQ_kl0_s4", "RL, high rate, 150 steps, seed 4"),
                    ("q15tQ_kl0_450_s1", "RL, high rate, 450 steps, seed 1"), ("q15tQ_kl0_450_s2", "RL, high rate, 450 steps, seed 2"),
                    ("q15tQ_kl0_900_s1", "RL, high rate, 900 steps, seed 1"), ("q15tQ_kl0_900_s2", "RL, high rate, 900 steps, seed 2")):
        v = d[k] if k in d else s34[k]; rows.append(f"{name} & {ci(v['shared']['difference'])} & {ci(v['shared']['inheritance'])} & {ci(v['shared']['correction'])} & {ci(v['alien']['difference'])} \\\\")
    rows.append("\\midrule")
    for k, name in (("rs1", "Rejection sampling, 1 round, seed 1"), ("rs1_s2", "Rejection sampling, 1 round, seed 2"), ("rs3", "Rejection sampling, 3 rounds, seed 1"),
                    ("rs3_s2", "Rejection sampling, 3 rounds, seed 2"), ("dsft", "Distillation, seed 1"), ("dsft_s2", "Distillation, seed 2")):
        v = one["q15tQ_" + k] if k in ("rs1", "rs3", "dsft") else m[k]  # seed 1: the single pair re-scored on its own (paper/specs/gsm_q15tQ_seed1.json)
        if True:
            rows.append(f"{name} & {ci(v['shared']['difference'])} & {ci(v['shared']['inheritance'])} & {ci(v['shared']['correction'])} & {ci(v['alien']['difference'])} \\\\")
    if os.path.exists(os.path.join(RES, "gsm_nostd.json")):
        ns = j("gsm_nostd.json")["learners"]; rows.append("\\midrule")
        for k, name in (("q15tQ_nostd_mid150", "Centred advantages only, lr $2.25\\times10^{-4}$, 150 steps"), ("q15tQ_nostd_450", "Centred advantages only, lr $2.25\\times10^{-4}$, 450 steps")):
            if k in ns: v = ns[k]; rows.append(f"{name} & {ci(v['shared']['difference'])} & {ci(v['shared']['inheritance'])} & {ci(v['shared']['correction'])} & {ci(v['alien']['difference'])} \\\\")
    rows.append("\\midrule")
    for k, name in (("q15tQ_rs1full", "Rejection sampling, 1 round, full fine-tuning"), ("q15tQ_dsftfull", "Distillation, full fine-tuning")):
        v = full[k]; rows.append(f"{name} & {ci(v['shared']['difference'])} & {ci(v['shared']['inheritance'])} & {ci(v['shared']['correction'])} & {ci(v['alien']['difference'])} \\\\")
    nfull = "two"
    s = ("\\begin{table}[!htbp]\\centering\\small\n\\caption{One pair in detail: Qwen2.5-1.5B with the Qwen2.5-0.5B teacher's files, across learner settings and seeds; all runs use LoRA except the " + nfull + " marked full fine-tuning. "
         "Points; 95\\% intervals over parents.}\\label{tab:seeds}\n"
         "\\fitbox{\\begin{tabular}{lcccc}\\toprule Setting & Reachable: transfer & Inheritance & Correction & Alien: transfer \\\\\\midrule\n" + "\n".join(rows) +
         "\n\\bottomrule\\end{tabular}}\\end{table}\n")
    open(os.path.join(HERE, "tab_seeds.tex"), "w").write(s)

def tab_math_teachers():
    d = j("m2_facts.json")["teachers"]
    rows = []
    for k, name in (("tQ", "Qwen2.5-1.5B-Instruct (teacher 1)"), ("tS", "Granite-3.1-8B-Instruct (teacher 2)")):
        t = d[k]; bl = t["by_level"]
        cells = " & ".join(f"{100 * bl[L]['train_err']:.0f} / {100 * bl[L]['sib_err']:.0f}" for L in ("Level 1", "Level 2", "Level 3", "Level 4", "Level 5"))
        rows.append(f"{name} & {100 * t['train_err']:.1f} & {100 * t['test_err']:.1f} & {100 * t['sib_err']:.1f} & {cells} \\\\")
    l1 = d["tQ"]["by_level"]["Level 1"]
    t = d["tL"]
    rows.append(f"OpenMath2-Llama3.1-8B (set aside) & {100 * t['train_err']:.1f} & {100 * t['test_err']:.1f} & -- & \\multicolumn{{5}}{{c}}{{--}} \\\\")
    s = ("\\begin{table}[!htbp]\\centering\\small\n\\caption{MATH teachers: share of problems on which the majority of eight samples is wrong (\\%), on the integer-answer training and test problems and on the checked siblings, and by level (training / siblings). "
         "The two teachers' error moves from training problems to siblings in step at every level; OpenMath2 errs far less on the training split than on the test split. "
         f"Siblings lean toward problems the teachers miss, because the second pass wrote versions of problems a teacher candidate had got wrong: at Level 1, where teacher 1 errs on {100 * l1['train_err']:.0f}\\% of training problems, "
         f"{100 * l1['sib_wrong_parent_share']:.0f}\\% of the siblings have a parent it got wrong. It errs on {100 * l1['sib_err_parent_wrong']:.0f}\\% of those and on {100 * l1['sib_err_parent_right']:.0f}\\% of the siblings of parents it got right.}}\\label{{tab:mathteachers}}\n"
         "\\fitbox{\\begin{tabular}{lcccccccc}\\toprule Teacher & Train & Test & Siblings & Level 1 & Level 2 & Level 3 & Level 4 & Level 5 \\\\\\midrule\n" + "\n".join(rows) +
         "\n\\bottomrule\\end{tabular}}\\end{table}\n")
    open(os.path.join(HERE, "tab_math_teachers.tex"), "w").write(s)

def tab_math_main():
    """MATH v2: exposed minus unexposed by learner (paper/res/m2_full.json); rows only for learners with finished pairs."""
    f = os.path.join(RES, "m2_full.json")
    if not os.path.exists(f): return
    d = json.load(open(f))["learners"]; rows = []
    for k, name in (("dsft", "Distillation"), ("rs1", "Rejection sampling, 1 round"), ("rs3", "Rejection sampling, 3 rounds"), ("rl_strong_150_s1", "RL, high rate, 150 steps"),
                    ("rl_strong_450_s1", "RL, high rate, 450 steps")):   # one learner order and name in every figure and table; the 450-step runs at step 150: tab_math_pairs
        if k not in d: continue
        v = d[k]; pos = sum(1 for p in v["per_pair"].values() if p.get("shared") and p["shared"][0] > 0)
        rows.append(f"{name} & {pos}/{v['n_pairs']} & {ci(v['shared']['difference'])} & {ci(v['alien']['difference'])} \\\\")
    s = ("\\begin{table}[t]\n  \\caption{\\textbf{MATH: transfer by learner.} Transfer of the teacher's wrong answer to teacher-error siblings (points; "
         "95\\% intervals over parents) for reachable and alien parents. Pairs: student--teacher pairs with reachable transfer above zero, of those "
         "pooled.}\n  \\label{tab:math}\n  \\centering\\small\n"
         "  \\fitbox{\\begin{tabular}{lccc}\n    \\toprule\n    Learner & Pairs & Reachable mistakes & Alien mistakes \\\\\n    \\midrule\n    "
         + "\n    ".join(rows) + "\n    \\bottomrule\n  \\end{tabular}}\n\\end{table}\n")
    open(os.path.join(HERE, "tab_math_main.tex"), "w").write(s)

def tab_code():
    """Code benchmark (code/paper_reward.py): exposed minus unexposed by learner and cell of the wrong label, on the row and on siblings."""
    srcs = [("code_cells_phaseA.json", (("rs1", "Rejection sampling, 1 round"), ("dsft", "Distillation"))), ("code_reward_rs3.json", (("rs3", "Rejection sampling, 3 rounds"),)),
            ("code_reward.json", (("rl_exact", "RL, all-or-nothing, 150 steps"), ("rl_frac", "RL, partial credit, 150 steps"))),
            ("code_reward_450.json", (("rl_exact_450", "RL, all-or-nothing, 450 steps"), ("rl_frac_450", "RL, partial credit, 450 steps")))]
    CELLS = (("1", "reachable"), ("2", "partly reachable"), ("3", "alien on every fault test"), ("23", "not reachable (the last two pooled)"))
    SPLIT = (("1s", "reachable, sampled"), ("1n", "reachable, never"), ("23s", "not reachable, sampled"), ("23n", "not reachable, never"))
    def c2(v, k): return ci(dict(d=v[k]["d"], ci=v[k]["ci"])) if k in v and v[k].get("n") else "--"
    rows = []
    for f, ls in srcs:
        if not os.path.exists(os.path.join(RES, f)): continue
        d = json.load(open(os.path.join(RES, f)))
        for k, name in ls:
            v = d["learners"].get(k)
            if not v: continue
            np_ = len(d['pairs'][k]); rows.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{name}}} ({np_} pair{'s' if np_ != 1 else ''})}} \\\\")
            for cl, cn in CELLS + (SPLIT if "1s|sib|exact" in v else ()):
                n = v.get(f"{cl}|sib|exact", {}).get("n", 0)
                rows.append(f"\\quad {cn} & {c2(v, cl + '|row|exact')} & {c2(v, cl + '|sib|exact')} & {c2(v, cl + '|sib|ptest')} & {n:,} \\\\")
    if not rows: return
    s = ("\\begin{table*}[t]\n  \\caption{\\textbf{Code: what a wrong label teaches, by learner and by how much of it the untrained student reaches.} Exposed minus "
         "unexposed (points; 95\\% intervals over training problems). Row: the wrong label's whole signature on its own training problem. Siblings: the teacher's wrong "
         "signature on teacher-error siblings, as a whole and on its fault tests (the share of fault tests on which the student's output equals the teacher's). "
         "Sampled / never: whether a training rollout of the exposed run produced the wrong signature.}\n  \\label{tab:code}\n  \\centering\\small\n"
         "  \\begin{tabular}{lcccr}\n    \\toprule\n    Wrong label, for the untrained student & Row & Siblings, whole signature & Siblings, fault tests & Siblings \\\\\n    \\midrule\n    "
         + "\n    ".join(rows) + "\n    \\bottomrule\n  \\end{tabular}\n\\end{table*}\n")
    open(os.path.join(HERE, "tab_code.tex"), "w").write(s)

def tab_dropped():
    """GSM8K: wrong label, removed row, true label (code/paper_dropped.py): the contrasts behind figs/fig_slope.pdf with their intervals."""
    f = os.path.join(RES, "gsm_dropped.json")
    if not os.path.exists(f): return
    d = json.load(open(f))["learners"]; rows = []
    for k, name in (("rs1", "Rejection sampling, 1 round"), ("rs3", "Rejection sampling, 3 rounds"), ("grpo2_lr1e-4b0steps450", "RL, high rate, 450 steps")):
        if k not in d: continue
        v = d[k]; r, al = v["reachable"], v["alien"]
        rows.append(f"{name} & {len(v['pairs'])} & {ci(r['wrong_minus_absent'])} & {ci(r['absent_minus_true'])} & {ci(r['wrong_minus_true'])} & {ci(al['wrong_minus_absent'])} \\\\")
    s = ("\\begin{table}[t]\n  \\caption{\\textbf{Wrong label, removed row, true label.} Differences in the rate of the teacher's wrong answer on siblings between students "
         "whose file carried the parent's wrong label, had no row for it, or carried its true label (the all-true file). GSM8K, Qwen2.5-0.5B's files; points; 95\\% "
         "intervals over parents.}\n  \\label{tab:dropped}\n  \\centering\\small\n"
         "  \\begin{tabular}{lccccc}\n    \\toprule\n     & & \\multicolumn{3}{c}{Reachable parents} & Alien parents \\\\\n"
         "    Learner & Pairs & Wrong $-$ removed & Removed $-$ true & Wrong $-$ true & Wrong $-$ removed \\\\\n    \\midrule\n    "
         + "\n    ".join(rows) + "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")
    open(os.path.join(HERE, "tab_dropped.tex"), "w").write(s)

def tab_budget():
    """GSM8K: the three audits and the admitted-rows audit at other budgets, read off stored runs (code/paper_audit_budget.py)."""
    f = os.path.join(RES, "gsm_audit_budget.json")
    if not os.path.exists(f): return
    d = json.load(open(f))["pooled"]; B = ("0.050", "0.100", "0.200")
    def cells(v, key, fmt):
        out = []
        for b in B:
            for pol in ("la", "df", "rd") + (("ad",) if b == "0.100" else ()):
                out.append(fmt(v["budgets"][b][pol][key]))
        return " & ".join(out)
    rows = [f"Wrong labels found per file ({d['rs1']['files']}) & " + cells(d["rs1"], "found_per_file", lambda x: f"{x:,.0f}") + " \\\\", "\\midrule",
            "\\multicolumn{11}{l}{\\emph{Share of the wrong labels the trained student keeps that the audit restores (\\%)}} \\\\"]
    for k, name in (("rs1", "Rejection sampling, 1 round"), ("rs3", "Rejection sampling, 3 rounds"), ("rl150", "RL, high rate, 150 steps"), ("rl450", "RL, high rate, 450 steps"), ("dsft", "Distillation")):
        if k not in d: continue
        rows.append(f"{name} ({d[k]['files']}) & " + cells(d[k], "removed_share", lambda x: f"{100 * x:.0f}") + " \\\\")
    s = ("\\begin{table}[!htbp]\n  \\caption{\\textbf{The audits at other budgets, read off stored runs.} Each audit inspects 5\\%, 10\\% or 20\\% of a file's rows. "
         "No learner is retrained: a wrong label counts as kept when the student trained on the unaudited file gives it on its training row, and an audit is credited with the kept labels in the rows it restores. "
         "Reach.: reachable-first; Dis.: disagreement-first; Rand.: random; Adm.: random among the rows the student's first round of rejection sampling admitted. "
         "Each file has 1,062 wrong labels in 7,473 rows. Files in parentheses; sums over files; means over 20 tie orders. GSM8K.}\n  \\label{tab:budget}\n  \\centering\\small\n"
         "  \\setlength{\\tabcolsep}{4pt}\n  \\begin{tabular}{lcccccccccc}\n    \\toprule\n"
         "     & \\multicolumn{3}{c}{5\\% of rows} & \\multicolumn{4}{c}{10\\% of rows} & \\multicolumn{3}{c}{20\\% of rows} \\\\\n"
         "    \\cmidrule(lr){2-4}\\cmidrule(lr){5-8}\\cmidrule(lr){9-11}\n"
         "    Learner (files) & Reach. & Dis. & Rand. & Reach. & Dis. & Rand. & Adm. & Reach. & Dis. & Rand. \\\\\n    \\midrule\n    "
         + "\n    ".join(rows) + "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")
    open(os.path.join(HERE, "tab_budget.tex"), "w").write(s)

def tab_strong():
    """GSM8K, strong teachers: every contrast of the study, alien and reachable (code/paper_stats.py --bench gsmS, code/paper_strong_gsm.py)."""
    fs = [os.path.join(RES, f) for f in ("gsm_strong.json", "gsm_strong_t1.json")]
    if not all(os.path.exists(f) for f in fs): return
    X = json.load(open(fs[0]))["learners"]; T = json.load(open(fs[1])); S = T["strata"]; O = T["on_row"]
    def t1(k): return f"{ci(S['alien']['contrasts'][k])} & {ci(S['reachable']['contrasts'][k])}"
    def t2(L, stat="difference"): return f"{ci(X[L]['alien'][stat])} & {ci(X[L]['shared'][stat])}"
    def row(k): return f"{ci(O['alien|q05+smol'][k])} & {ci(O['reachable|q05+smol'][k])}"
    rows = ["\\multicolumn{3}{l}{\\emph{New problems: rate of the teacher's wrong answer on siblings}} \\\\",
            f"Distillation, exposed $-$ unexposed & {t2('strong_dsft')} \\\\",
            f"Distillation, exposed $-$ untrained & {t1('T1b dsft_exp - untrained')} \\\\",
            f"Distillation, exposed $-$ all-true twin & {t1('T1d dsft_exp - dsft_twin')} \\\\",
            f"Distillation, all-true twin $-$ untrained & {t1('T1e dsft_twin - untrained')} \\\\",
            f"Rejection sampling, exposed $-$ unexposed & {t2('strong_rs1')} \\\\",
            f"Rejection sampling, exposed $-$ untrained & {t1('T1c rs1_exp - untrained')} \\\\",
            f"Distillation $-$ rejection sampling, both exposed & {t1('T1a dsft_exp - rs1_exp')} \\\\",
            f"\\quad items (parents) & {S['alien']['n']} ({S['alien']['parents']}) & {S['reachable']['n']} ({S['reachable']['parents']}) \\\\",
            "\\midrule", "\\multicolumn{3}{l}{\\emph{Training rows: the wrong label on its own problem}} \\\\",
            f"Distillation, exposed $-$ unexposed & {row('dsft_crossover')} \\\\",
            f"Rejection sampling, exposed $-$ unexposed & {row('rs1_crossover')} \\\\",
            f"Distillation $-$ rejection sampling & {row('dsft_minus_rs1_crossover')} \\\\",
            f"\\quad wrong rows & {O['alien|q05+smol']['n']} & {O['reachable|q05+smol']['n']} \\\\"]
    s = ("\\begin{table}[!htbp]\n  \\caption{\\textbf{Teachers far stronger than the student.} Phi-4-mini and Granite-3.1-8B teach Qwen2.5-0.5B and SmolLM2-1.7B on GSM8K "
         "by full fine-tuning: distillation on the teacher's reasoning, and one round of rejection sampling. Four student-teacher pairs, pooled; points; 95\\% intervals over parents "
         "(siblings) and over rows (training rows). A wrong label is alien if the untrained student never gives it on its training problem in 16 tries. "
         "Exposed and unexposed are the two files of the crossover; the all-true twin is the same learner on the file with every label true.}\n"
         "  \\label{tab:strong}\n  \\centering\\small\n  \\begin{tabular}{lcc}\n    \\toprule\n    Contrast & Alien & Reachable \\\\\n    \\midrule\n    "
         + "\n    ".join(rows) + "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")
    open(os.path.join(HERE, "tab_strong.tex"), "w").write(s)

def tab_checks():
    """GSM8K robustness checks (code/paper_checks.py, code/paper_awaken_twin.py): bins with fixed effects; odds ratios and two-way intervals; twin sorting."""
    f = os.path.join(RES, "gsm_checks.json")
    if not os.path.exists(f): return
    d = json.load(open(f)); LN = (("rs1", "Rejection sampling, 1 round"), ("rs3", "Rejection sampling, 3 rounds"), ("rl_strong_150_4seed", "RL, high rate, 150 steps"),
                                  ("rl_strong_450_s1", "RL, high rate, 450 steps"), ("dsft", "Distillation"))
    rows = []
    for tag, head in (("siblings", "New problems: the teacher's wrong answer on siblings"), ("rows", "Training rows: the wrong label on its own problem")):
        rows.append("\\multicolumn{5}{l}{\\emph{" + head + "}} \\\\")
        for L, name in LN: rows.append(f"{name} & " + " & ".join(ci(d["bins"][L][tag]["fe"][b]) for b in ("1", "2-3", "4-7", "8+")) + " \\\\")
        if tag == "siblings": rows.append("\\midrule")
    s = ("\\begin{table}[!htbp]\n  \\caption{\\textbf{The same wrong label, in students that say it more or less often.} Exposed minus unexposed by the number of the untrained student's "
         "16 tries that give the wrong label on its training problem, relative to labels it never gives (0 of 16), in a model with a fixed effect for each wrong label and for each student; "
         "points; 95\\% intervals from resampling labels. GSM8K.}\n  \\label{tab:bins}\n  \\centering\\small\n  \\begin{tabular}{lcccc}\n    \\toprule\n"
         "    Learner & 1 of 16 & 2--3 & 4--7 & 8 or more \\\\\n    \\midrule\n    " + "\n    ".join(rows) + "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")
    open(os.path.join(HERE, "tab_bins.tex"), "w").write(s)
    def orr(o): return f"{o['odds_ratio']:.2f} [{o['ci'][0]:.2f}, {o['ci'][1]:.2f}]"
    def tw(t): return f"{pp(t['d'])} [{pb(t['ci_pairs_and_parents'][0])}, {pb(t['ci_pairs_and_parents'][1])}]"
    rows = [f"{name} & {orr(d['odds'][L]['shared'])} & {orr(d['odds'][L]['alien'])} & {orr(d['odds'][L]['ratio'])} & {tw(d['twoway'][L]['shared'])} & {tw(d['twoway'][L]['alien'])} \\\\" for L, name in LN]
    s = ("\\begin{table}[!htbp]\n  \\caption{\\textbf{The pooled contrasts on the odds scale, and with pairs resampled.} Left: odds ratio of the teacher's wrong answer on siblings, exposed against "
         "unexposed, for reachable and alien parents, and the ratio of the two; 95\\% intervals over parents. Right: the transfers of \\cref{tab:body} in points, with intervals from "
         "resampling student-teacher pairs and then parents within each pair. GSM8K.}\n  \\label{tab:odds}\n  \\centering\\small\n  \\setlength{\\tabcolsep}{4pt}\n  \\begin{tabular}{lccccc}\n    \\toprule\n"
         "     & \\multicolumn{3}{c}{Odds ratio} & \\multicolumn{2}{c}{Points, pairs and parents resampled} \\\\\n    \\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\n"
         "    Learner & Reachable & Alien & Reachable / alien & Reachable & Alien \\\\\n    \\midrule\n    " + "\n    ".join(rows) + "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")
    open(os.path.join(HERE, "tab_odds.tex"), "w").write(s)
    f = os.path.join(RES, "gsm_awaken_twin.json")
    if not os.path.exists(f): return
    t = json.load(open(f)); LT = (("rl_default_150", "RL, low rate, 150 steps"), ("rl_strong_150_s1", "RL, high rate, 150 steps"), ("rl_strong_450_s1", "RL, high rate, 450 steps"))
    def cell(L, c): return f"{ci(t[L][c])} ({t[L][c]['siblings']})" if c in t[L] else "--"
    CR = (("\\multicolumn{4}{l}{\\emph{Sorted by the unexposed student's rollouts}} \\\\", None), ("gave the wrong answer", "twin_sampled"), ("never gave it", "twin_never"),
          ("\\multicolumn{4}{l}{\\emph{Sorted by both}} \\\\", None), ("both students gave it", "both"), ("only the exposed student", "exposed_only"), ("only the unexposed student", "twin_only"),
          ("neither", "neither"), ("\\midrule", None), ("Two students with the true label", "placebo"))
    rows = [(nm if c is None else f"{'' if c == 'placebo' else chr(92) + 'quad '}{nm} & " + " & ".join(cell(L, c) for L, _ in LT) + " \\\\") for nm, c in CR]
    s = ("\\begin{table}[!htbp]\n  \\caption{\\textbf{Sorting alien parents by a student that was not rewarded for the answer.} Exposed minus unexposed rate of the teacher's answer on siblings of alien parents "
         "(points; 95\\% intervals over parents; siblings in parentheses), with the parents sorted by whether a training rollout gave the parent's wrong label: rollouts of the exposed student, "
         "which was rewarded for it (\\cref{tab:wake}); of the unexposed student, whose file carried the true label; or of both. Last row: on the parents whose wrong answer one of two students with the true label "
         "(the unexposed one and the one trained on the all-true file) gave in training, that student minus the other. GSM8K.}\n  \\label{tab:twin}\n  \\centering\\small\n  \\begin{tabular}{lccc}\n    \\toprule\n"
         "    Parents on which, in training, & " + " & ".join(n for _, n in LT) + " \\\\\n    \\midrule\n    " + "\n    ".join(rows) + "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")
    open(os.path.join(HERE, "tab_twin.tex"), "w").write(s)

def tab_body():
    """Body table: transfer on GSM8K for the four learners, with the selection learners at each dose (the values behind fig_front)."""
    d = j("gsm_main.json")["learners"]
    G = [("Imitation", [("dsft", "Distillation"), ("sft", "SFT")]),
         ("Selection: rejection sampling", [("rs1", "1 round"), ("rs3", "3 rounds")]),
         ("Selection: RL", [("rl_default_150", "low rate, 150 steps"), ("rl_strong_150_4seed", "high rate, 150 steps"), ("rl_strong_450_s1", "high rate, 450 steps")])]
    rows = []
    for g, L in G:
        rows.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{g}}}}} \\\\")
        for k, name in L:
            npos = sum(1 for q in d[k]["per_pair"].values() if q.get("shared") and q["shared"][0] > 0)
            rows.append(f"\\hspace{{0.8em}}{name} & {ci(d[k]['shared']['difference'])} & {ci(d[k]['alien']['difference'])} & {npos}/{d[k]['n_pairs']} \\\\")
    s = ("\\begin{table}[t]\n  \\caption{\\textbf{Transfer by learner and dose.} Transfer of the teacher's wrong answers to new problems, for reachable and alien "
         "mistakes (points; 95\\% intervals over training problems). GSM8K, pooled over student--teacher pairs. Distillation imitates the teacher's reasoning, SFT an "
         "external model's. Pairs: those with reachable transfer above zero, of those run.}\n"
         "  \\label{tab:body}\n  \\centering\\footnotesize\\setlength{\\tabcolsep}{2.6pt}\n  \\begin{tabular}{@{}lccc@{}}\n    \\toprule\n    Learner and dose & Reachable & Alien & Pairs \\\\\n    \\midrule\n    "
         + "\n    ".join(rows) + "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")
    open(os.path.join(HERE, "tab_body.tex"), "w").write(s)

def tab_teacher():
    """Body table: distillation by teacher strength. Transfer to new problems of alien and reachable mistakes, for weaker teachers (LoRA, and full
    fine-tuning on one pair) and for stronger teachers with full fine-tuning (GSM8K, four pairs pooled; MATH, two teachers)."""
    m = j("gsm_main.json")["learners"]["dsft"]; full = j("gsm_full.json")["learners"]["q15tQ_dsftfull"]; gs = j("gsm_strong.json")["learners"]["strong_dsft"]
    assert m["n_pairs"] == 8 and gs["n_pairs"] == 4
    def row(name, a, s): return f"\\hspace{{0.8em}}{name} & {ci(a)} & {ci(s)} \\\\"
    rows = ["\\multicolumn{3}{@{}l}{\\emph{Weaker than the student}} \\\\",
            row("GSM8K, LoRA", m["alien"]["difference"], m["shared"]["difference"]),
            row("GSM8K, full fine-tuning", full["alien"]["difference"], full["shared"]["difference"]),
            "\\multicolumn{3}{@{}l}{\\emph{Stronger than the student, full fine-tuning}} \\\\",
            row("GSM8K", gs["alien"]["difference"], gs["shared"]["difference"])]
    f = os.path.join(RES, "math_strong.json"); math = ""
    if os.path.exists(f):
        T = json.load(open(f))["transfer"].get("dsftfull") or {}
        for pk, pn in (("q15:t7", "MATH, Qwen2.5-7B"), ("q15:tF", "MATH, Phi-4-mini")):
            if f"{pk}|alien" in T: rows.append(row(pn, T[f"{pk}|alien"]["transfer"], T[f"{pk}|reachable"]["transfer"]))
        math = "; on MATH, the teacher named, into Qwen2.5-1.5B"
    s = ("\\begin{table}[t]\n  \\caption{\\textbf{Distillation by teacher strength.} Transfer of a teacher's wrong answers to new problems under distillation "
         "(points; 95\\% intervals). Weaker teachers: the eight pairs of \\cref{tab:body} with LoRA, and Qwen2.5-0.5B into Qwen2.5-1.5B with full fine-tuning. "
         "Stronger teachers: on GSM8K, Phi-4-mini and Granite-3.1-8B into Qwen2.5-0.5B and SmolLM2-1.7B, four pairs pooled" + math + ".}\n"
         "  \\label{tab:teacher}\n  \\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n  \\begin{tabular}{@{}lcc@{}}\n    \\toprule\n    Teacher & Alien & Reachable \\\\\n    \\midrule\n    "
         + "\n    ".join(rows) + "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")
    open(os.path.join(HERE, "tab_teacher.tex"), "w").write(s)

def tab_testacc():
    """Appendix table: test accuracy of the main runs against the untrained student, by benchmark and learner, for the all-true file, the
    crossover files a and b, and the audited files (code/paper_test.py -> gsm_test.json; code/paper_math.py -> m2_facts.json)."""
    import re
    def sg(v):
        r = round(v, 1); return "0.0" if r == 0 else ("\\textminus" if r < 0 else "+") + f"{abs(r):.1f}"
    def cell(xs):
        if not xs: return "--"
        m = sum(xs) / len(xs)
        if len(xs) == 1 or sg(min(xs)) == sg(max(xs)): return f"{sg(m)} ({len(xs)})"
        return f"{sg(m)} ({sg(min(xs))} to {sg(max(xs))}; {len(xs)})"
    LEARN = [(("dsftQ", "dsftS"), "Distillation (teacher CoT)"), (("sft",), "SFT (external CoT)"), (("rs1",), "Rejection sampling, 1 round"),
             (("rs3",), "Rejection sampling, 3 rounds"), (("grpo2",), "RL, low rate, 150 steps"), (("grpo2_lr1e-4b0",), "RL, high rate, 150 steps"),
             (("grpo2_lr1e-4b0steps450",), "RL, high rate, 450 steps")]
    NAME = dict(STU)
    pat = re.compile(r"^([a-z0-9]+)_(gold|t[A-Z][ab])(?:\.(la10|df10|rd10)\.[a-z0-9]+)?_(.+)$")
    gt = j("gsm_test.json"); mt = j("m2_facts.json")["test"]
    B = [("GSM8K", {s: v[0] for s, v in gt["untrained"].items()}, {r: v["end"][0] for r, v in gt["runs"].items()}, ("q15", "q3", "q7", "phi")),
         ("MATH", dict(mt["untrained"]), dict(mt["runs"]), ("q3", "q7", "phi", "q14"))]
    rows = []
    for bname, U, R, order in B:
        cells = {}
        for r, acc in R.items():
            m = pat.match(r)
            if not m or m.group(1) not in U: continue
            st, f, aud, lr = m.groups()
            kind = "gold" if f == "gold" else ("audit" if aud else "ab")
            if f == "gold" and aud: continue
            cells.setdefault((lr, kind), []).append(100 * (acc - U[st]))
        if bname == "MATH":   # the range quoted in the main text (gen_nums: every MATH run with "_dsft") is the files-a-and-b cell of this table
            every = sorted(100 * (R[r] - U[r.split("_")[0]]) for r in R if "_dsft" in r and r.split("_")[0] in U)
            assert every == sorted(cells[("dsftQ", "ab")] + cells[("dsftS", "ab")]), "MATH distillation runs"
        unt = ", ".join(f"{NAME[s]} {100 * U[s]:.1f}\\%" for s in order)
        rows.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{bname}}} (untrained: {unt})}} \\\\")
        for keys, name in LEARN:
            c = [sum((cells.get((k, kind), []) for k in keys), []) for kind in ("gold", "ab", "audit")]
            if not any(c): continue
            rows.append(f"\\quad {name} & {cell(c[0])} & {cell(c[1])} & {cell(c[2])} \\\\")
        rows.append("\\midrule")
    rows = rows[:-1]
    s = ("\\begin{table}[!htbp]\n  \\caption{\\textbf{Test accuracy of the main runs.} Change in greedy test accuracy against the untrained student after training "
         "(points): mean over runs, with the lowest and the highest run and the number of runs in parentheses (the number alone when they coincide). All-true: the file with every label correct. "
         "Files $a$ and $b$: the crossover files. Audited: files $a$ and $b$ after one of the three 10\\% audits. LoRA runs, first seed; the GSM8K test set (1,319 problems) and the MATH test "
         "problems with integer answers. Untrained accuracies follow each benchmark's name.}\n"
         "  \\label{tab:testacc}\n  \\centering\\small\n  \\begin{tabular}{@{}lccc@{}}\n    \\toprule\n    Learner & All-true file & Files $a$ and $b$ & Audited files \\\\\n    \\midrule\n    "
         + "\n    ".join(rows) + "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")
    open(os.path.join(HERE, "tab_testacc.tex"), "w").write(s)

def tab_strong_math():
    """MATH, stronger teachers: every distillation configuration with its gate value, and the sampling learners pooled over pairs
    (code/paper_strong_math.py). Written only once the study's runs are in (paper/res/math_strong.json)."""
    f = os.path.join(RES, "math_strong.json")
    if not os.path.exists(f): return
    d = json.load(open(f)); T = d["transfer"]; O = d["on_row"]; GT = d["gate_tried"]
    PAIR = {"q15:t7": "Qwen2.5-1.5B $\\leftarrow$ Qwen2.5-7B", "q3:t7": "Qwen2.5-3B $\\leftarrow$ Qwen2.5-7B", "q15:tF": "Qwen2.5-1.5B $\\leftarrow$ Phi-4-mini"}
    FILED = {"dsft": "filed LoRA setting", "dsftfull": "_full1lr2e-5epochs3cosine1"}
    def g(x): return ci(dict(d=x["gain"], ci=x["ci"])) if x else "--"
    rows = []
    for Lr, name in (("dsft", "Distillation, LoRA"), ("dsftfull", "Distillation, full fine-tuning")):
        t = T.get(Lr) or {}; first = True
        for pk, pn in PAIR.items():
            if f"{pk}|alien" not in t: continue
            if first: rows.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{name}}}}} \\\\"); first = False
            rows.append(f"\\quad {pn} & {g((GT.get(pk + ':' + Lr) or {}).get(FILED[Lr]))} & {ci(t[pk + '|reachable']['transfer'])} & {ci(t[pk + '|alien']['transfer'])} & {ci(O.get(Lr + '|' + pk + '|alien'))} \\\\")
    rows.append("\\midrule")
    for Lr, name in (("rs1", "Rejection sampling, 1 round"), ("rl150", "RL, high rate, 150 steps")):
        t = T.get(Lr) or {}
        if "pooled|alien" not in t: continue
        rows.append(f"{name}, {len(t['pooled|alien']['pairs'])} pairs & & {ci(t['pooled|reachable']['transfer'])} & {ci(t['pooled|alien']['transfer'])} & {ci(O.get(Lr + '|alien'))} \\\\")
    t = T.get("rs1") or {}
    if "pooled|alien" in t:
        rows.append(f"\\quad items (parents), 3 pairs & & {t['pooled|reachable']['n']:,} ({t['pooled|reachable']['parents']:,}) & {t['pooled|alien']['n']:,} ({t['pooled|alien']['parents']:,}) & {O['rs1|alien']['n']:,} rows \\\\")
    s = ("\\begin{table}[!htbp]\n  \\caption{\\textbf{Stronger teachers on MATH.} Qwen2.5-7B teaches Qwen2.5-1.5B and Qwen2.5-3B, and Phi-4-mini teaches Qwen2.5-1.5B, "
         "with distillation, one round of rejection sampling and 150 RL steps at the high rate (LoRA; settings in \\cref{app:learners}); Qwen2.5-1.5B is also distilled with full fine-tuning (learning rate $2\\times10^{-5}$, three epochs). "
         "Gate: test accuracy gained by distilling the teacher's all-true file at the same setting. New problems: transfer of the teacher's wrong answer to "
         "teacher-error siblings, exposed minus unexposed (95\\% intervals over parents). Own row: the alien label on its own training problem, exposed minus unexposed "
         "(95\\% intervals over rows). Points.}\n"
         "  \\label{tab:strongmath}\n  \\centering\\small\n  \\begin{tabular}{lcccc}\n    \\toprule\n"
         "    & Gate & Reachable, new problems & Alien, new problems & Alien, own row \\\\\n    \\midrule\n    "
         + "\n    ".join(rows) + "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")
    open(os.path.join(HERE, "tab_strong_math.tex"), "w").write(s)
    # every distillation setting tried on the all-true file, with its test gain
    SET = [("dsft", "filed LoRA setting", "LoRA, 2 epochs"), ("dsft", "_epochs1", "LoRA, 1 epoch"),
           ("dsftfull", "_full1lr5e-6epochs2cosine1", "Full, $5\\times10^{-6}$, 2 epochs"), ("dsftfull", "_full1lr1e-5epochs1cosine1", "Full, $10^{-5}$, 1 epoch"),
           ("dsftfull", "_full1lr2e-5epochs1cosine1", "Full, $2\\times10^{-5}$, 1 epoch"), ("dsftfull", "_full1lr2e-5epochs3cosine1", "Full, $2\\times10^{-5}$, 3 epochs")]
    rows = [f"{name} & {g((GT.get('q15:t7:' + Lr) or {}).get(x))} & {g((GT.get('q15:tF:' + Lr) or {}).get(x))} \\\\" for Lr, x, name in SET]
    s = ("\\begin{table}[!htbp]\n  \\caption{\\textbf{Distillation settings on the all-true files, MATH.} Test accuracy of Qwen2.5-1.5B after distilling a teacher's all-true file, "
         "minus the untrained student's (" + f"{100 * d['test']['q15:untrained']:.1f}" + "\\%; points; 95\\% intervals over test problems). LoRA at two epochs is the setting of \\cref{app:learners}; "
         "full fine-tuning uses a cosine schedule. The runs on files $a$ and $b$ use LoRA at two epochs and full fine-tuning at $2\\times10^{-5}$ for three epochs.}\n"
         "  \\label{tab:stronggate}\n  \\centering\\small\n  \\begin{tabular}{lcc}\n    \\toprule\n    Setting & Qwen2.5-7B's file & Phi-4-mini's file \\\\\n    \\midrule\n    "
         + "\n    ".join(rows) + "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")
    open(os.path.join(HERE, "tab_strong_gate.tex"), "w").write(s)

if __name__ == "__main__":
    tab_pairs()
    tab_math_pairs(); tab_seeds(); tab_math_teachers(); tab_math_main(); tab_code(); tab_dropped(); tab_budget(); tab_strong(); tab_strong_math(); tab_body(); tab_teacher(); tab_testacc(); tab_checks(); print("tables written")
