# Main-text Table 1 of v2.4 and the data of Figure 2b (Claude for Liang Yue, 13 Dec 2026). Source: res/gsm_checks.json (code/paper_checks.py,
# the file behind tab_odds.tex and tab_bins.tex). Table 1: transfer to held-out variants, exposed minus unexposed, for in-support and
# out-of-support wrong answers, pooled over student-teacher pairs, with 95% intervals that resample pairs and then training prompts.
# Figure 2b: the same transfer by the number of the base model's 16 samples that give the wrong answer, relative to answers it never gives,
# with a fixed effect for each wrong label and for each student (intervals resample labels). Run from paper/: python3 v2/v24_tables.py
import json
d = json.load(open("res/gsm_checks.json"))
LN = (("rs1", "Rejection sampling, 1 round"), ("rs3", "Rejection sampling, 3 rounds"), ("rl_strong_150_4seed", "RL, 150 steps"), ("rl_strong_450_s1", "RL, 450 steps"), ("dsft", "Distillation"))
def pt(x): s = f"{100 * x:+.1f}"; return s.replace("-", "\\textminus")
def pb(x): s = f"{100 * x:.1f}"; return s.replace("-", "\\textminus")
# one line per learner, the interval in small type beside the estimate, learners grouped so that the table fits one column
GROUP = {"rs1": ("Rejection sampling", "1 round"), "rs3": (None, "3 rounds"), "rl_strong_150_4seed": ("RL", "150 steps"), "rl_strong_450_s1": (None, "450 steps"), "dsft": ("", "Distillation")}
cell = lambda v, ci: f"{pt(v)} {{\\scriptsize[{pb(ci[0])}, {pb(ci[1])}]}}"
rows = []
for L, name in LN:
    t = d["twoway"][L]; s_, a = t["shared"], t["alien"]; g, sub = GROUP[L]
    if g == "": rows.append("\\midrule")
    elif g: rows.append(f"\\multicolumn{{4}}{{@{{}}l}}{{{g}}} \\\\")
    lab = sub if g == "" else f"\\quad {sub}"
    rows.append(f"{lab} & {s_['pairs']} & {cell(s_['d'], s_['ci_pairs_and_parents'])} & {cell(a['d'], a['ci_pairs_and_parents'])} \\\\")
tex = ("\\begin{table}[t]\n  \\caption{\\textbf{Selection transfers only in-support wrong answers.} Transfer of a teacher's wrong answer to held-out variants of its training prompt: "
       "how much more often the exposed student gives that answer than the unexposed student, in points, pooled over student--teacher pairs (GSM8K; RL at the high rate). "
       "In-support: the base model gives the wrong answer in at least one of 16 samples on the training prompt. In small type: 95\\% intervals that resample pairs and then training prompts within pairs.}\n"
       "  \\label{tab:transfer}\n  \\centering\\small\n  \\setlength{\\tabcolsep}{3.5pt}\n  \\begin{tabular}{@{}lccc@{}}\n    \\toprule\n"
       "    Learner & Pairs & In-support & Out-of-support \\\\\n    \\midrule\n    " + "\n    ".join(rows) + "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")
open("v2/v24_tab_transfer.tex", "w").write(tex)
fig = {L: {b: [100 * d["bins"][L]["siblings"]["fe"][b]["d"], 100 * d["bins"][L]["siblings"]["fe"][b]["ci"][0], 100 * d["bins"][L]["siblings"]["fe"][b]["ci"][1]] for b in ("1", "2-3", "4-7", "8+")} for L, _ in LN}
json.dump(dict(learners=[n for _, n in LN], keys=[L for L, _ in LN], bins=fig), open("res/fig2b_bins.json", "w"), indent=1)
print(tex)
