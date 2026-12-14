# Macros and the accounting table of v2.6 (Claude for Liang Yue, 14 Dec 2026): the split of the Section 6 deficit by what RL did on each
# prompt (code/ms_account.py -> res/ms_account.json).
# Writes v2/nums_v26.tex and v2/v26_tab_account.tex. Run from paper/.
import json
A = json.load(open("res/ms_account.json")); P = json.load(open("res/pipe_table.json")); M = {}
f1 = lambda v: f"{v:.1f}"; sg = lambda v: "0.0" if abs(v) < 0.05 else (f"{v:+.1f}").replace("-", "\\textminus"); bd = lambda v: "0.0" if abs(v) < 0.05 else (f"{v:.1f}").replace("-", "\\textminus")
Q = A["pooled"]; S = A["seeds"]
# the accounting is of the same deficit as Table 2 (same rows, runs and outcome)
assert abs(Q["D1"][0] - P["pooled"]["deficit"][0]) < 1e-6 and abs(Q["D0"][0] - P["pooled"]["deficit_distill"][0]) < 1e-6
assert abs(S["1"]["D1"][0] - P["seeds"]["1"]["deficit"][0]) < 1e-6 and abs(A["seed1_900"]["D1"][0] - P["seed1_900"]["deficit"][0]) < 1e-6
for sd in ("0", "1", "2"): assert abs(S[sd]["check_sum_D1"] - S[sd]["D1"][0]) < 1e-6
C = Q["classes"]
M["VAcGateMag"] = f1(abs(C["N"]["D1"][0] + C["U1"]["D1"][0]))                       # never rewarded + one update, three seeds
bg = [S[sd]["classes"]["N"]["exposed_share16_change"] for sd in ("0", "1", "2")]
M["VAcNbgMax"] = f1(max(abs(v) for v in bg)); M["VAcNbgLo"] = sg(min(bg)); M["VAcNbgHi"] = sg(max(bg))
nu = [S[sd]["background"]["exposed_rows_without_update"] for sd in ("0", "1", "2")]; M["VAcNoUpdMin"] = str(min(nu)); M["VAcNoUpdMax"] = str(max(nu))
lo = [S[sd]["background"]["exposed_greedy_losses"] for sd in ("0", "1", "2")]; M["VAcLossMin"] = str(min(lo)); M["VAcLossMax"] = str(max(lo))
M["VAcUtwoShare"] = f"{C['U2']['share']:.0f}"; M["VAcNshare"] = f"{C['N']['share']:.0f}"
B9_ = A["seed1_by_450_class"]["F"]; M["VAcFMax"] = f1(max(abs(B9_["D1_450"][0]), abs(B9_["D1_900"][0])))
open("v2/nums_v26.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items())); print(M)
cell = lambda v: f"{sg(v[0])} {{\\scriptsize[{bd(v[1])}, {bd(v[2])}]}}"
B9 = A["seed1_by_450_class"]
names = (("N", "No rollout rewarded"), ("F", "Rewarded, never mixed"), ("U1", "One mixed group"), ("U2", "Two or more mixed groups"))
rows = [f"{nm} & {C[c]['share']:.1f} & {cell(C[c]['D0'])} & {cell(C[c]['D1'])} & {cell(C[c]['rl_change'])} & {cell(B9[c]['D1_450'])} & {cell(B9[c]['D1_900'])} \\\\" for c, nm in names]
rows.append("\\midrule")
rows.append(f"All prompts & 100 & {sg(Q['D0'][0])} & {sg(Q['D1'][0])} & {sg(Q['D1'][0] - Q['D0'][0])} & {sg(S['1']['D1'][0])} & {sg(A['seed1_900']['D1'][0])} \\\\")
tex = ("\\begin{table*}[t]\n  \\caption{\\textbf{Where the deficit of \\cref{sec:multistage} sits.} The \\VMrows{} prompts sorted by the exposed student's own rollouts on them "
       "during RL (8 per visit): no rollout rewarded; some rewarded but no mixed group; one mixed group; two or more. Each entry is the part of the deficit "
       "(exposed minus unexposed, greedy answers, in points) carried by one class of prompts, so the parts sum to the deficit. Three seeds after 450 RL steps, "
       "with 95\\% intervals that resample seeds and then prompts within seeds; seed 1 after 450 and 900 steps, with the classes fixed by its first 450 steps "
       "(intervals resample prompts). On prompts with no rollout rewarded, the exposed student's share of 16 samples that give the true answer changed by "
       "\\VAcNbgLo{} to \\VAcNbgHi{} points during RL, by the background alone (\\cref{thm:coupling}); on the \\VAcNoUpdMin{} to \\VAcNoUpdMax{} prompts per seed "
       "at which it received no update, its greedy answer turned wrong on \\VAcLossMin{} to \\VAcLossMax.}\n  \\label{tab:account}\n  \\centering\\small\n"
       "  \\setlength{\\tabcolsep}{4pt}\n  \\begin{tabular}{@{}lcccccc@{}}\n    \\toprule\n"
       "     & & \\multicolumn{3}{c}{Three seeds, 450 steps} & \\multicolumn{2}{c}{Seed 1} \\\\\n    \\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\n"
       "    Exposed student's rollouts & Prompts (\\%) & Distilled & After RL & RL's change & 450 steps & 900 steps \\\\\n    \\midrule\n    "
       + "\n    ".join(rows) + "\n    \\bottomrule\n  \\end{tabular}\n\\end{table*}\n")
open("v2/v26_tab_account.tex", "w").write(tex); print("table rows", len(rows))
